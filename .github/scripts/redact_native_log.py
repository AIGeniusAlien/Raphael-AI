"""Stream native diagnostics without exposing the ephemeral test password."""
import os
import json
import re
from pathlib import Path
import sys
import platform
import subprocess
import tempfile
import threading
import time
from datetime import datetime


COPY_MARKER = "RAPHAEL_NATIVE_COPY_READY_V2"
PROBE_STATUS_FILE = "clipboard-probe-status"
MAX_PROBE_ATTEMPTS = 3
PROBE_TIMEOUT_SECONDS = 8
PROBE_BUDGET_SECONDS = 25
MAX_MARKER_AGE_SECONDS = 30
# Application expiry stays at sixty seconds. Never extend or rewrite it.
MAX_COPY_AGE_SECONDS = 50
MAX_EXPORT_BYTES = 5 * 1024 * 1024
FORBIDDEN_KEYS = {
    "password", "password_hash", "token_hash", "encrypted_secret", "mfa_secret",
    "recovery_codes", "access_token", "refresh_token", "session_token", "api_key",
}


def verify_export_bytes(data, private_values, *, copy_started_at, observed_at):
    """Check actual synthetic copy bytes, returning only a boolean."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_EXPORT_BYTES:
        return False
    try:
        text = data.decode("utf-8")
        if ("Synthetic native unlinked record" in text or
                "password_hash" in text or any(value in text for value in private_values)):
            return False
        payload = json.loads(text)
        def private_fields(value, depth=0):
            if depth > 32:
                return True
            if isinstance(value, dict):
                return any(key.lower() in FORBIDDEN_KEYS or private_fields(item, depth+1)
                           for key, item in value.items())
            if isinstance(value, list):
                return any(private_fields(item, depth+1) for item in value)
            if isinstance(value, str):
                return ("Synthetic native unlinked record" in value or
                        any(secret in value for secret in private_values))
            return False
        if not isinstance(payload, dict) or private_fields(payload):
            return False
        generated_at = payload.get("generated_at")
        if not isinstance(generated_at, str) or len(generated_at) > 40:
            return False
        generated = datetime.fromisoformat(generated_at)
        if generated.utcoffset() is None:
            return False
        # Fresh server-generated export must follow the actual confirm-copy
        # window, not be a previous otherwise-valid clipboard payload.
        generated_epoch = generated.timestamp()
        if not copy_started_at <= generated_epoch <= observed_at + 2:
            return False
        account = payload.get("account")
        patients = payload.get("patients")
        return (payload.get("format") == "raphael-synthetic-patient-export-v1"
                and isinstance(account, dict)
                and all(account.get(k) == v for k, v in {
                    "username": "native-patient", "tenant": "native-ci", "role": "patient"
                }.items())
                and isinstance(patients, list) and len(patients) == 1
                and isinstance(patients[0], dict)
                and patients[0].get("name") == "Synthetic native patient")
    except (UnicodeError, ValueError, RecursionError, OverflowError, OSError, TypeError):
        return False


def probe_selected_simulator(destination, private_values, copy_started_at):
    """Bounded actual clipboard read; return only (passed, fixed reason, attempts).

    Retry transport failures and empty successful reads, never an observed
    nonempty invalid payload. Bound total time before the unchanged OS expiry.
    """
    match = re.fullmatch(r"platform=iOS Simulator,id=([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", destination)
    if not match or platform.system() != "Darwin":
        return False, "invalid_destination", 0
    now = time.time()
    if (type(copy_started_at) is not int or not -2 <= now-copy_started_at <= MAX_MARKER_AGE_SECONDS):
        return False, "invalid_or_stale_marker", 0
    deadline = time.monotonic() + min(PROBE_BUDGET_SECONDS, MAX_COPY_AGE_SECONDS - (now-copy_started_at))
    reason = "budget_exhausted"
    attempts = 0
    while attempts < MAX_PROBE_ATTEMPTS:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, "budget_exhausted", attempts
        attempts += 1
        try:
            result = subprocess.run(
                ["xcrun", "simctl", "pbpaste", match.group(1)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=min(PROBE_TIMEOUT_SECONDS, remaining), check=False,
            )
            if result.returncode != 0:
                if result.stdout:
                    return False, "command_failed_with_output", attempts
                reason = "command_failed"
            elif result.stdout:
                observed_at = time.time()
                if time.monotonic() >= deadline or observed_at-copy_started_at >= MAX_COPY_AGE_SECONDS:
                    return False, "budget_exhausted", attempts
                passed = verify_export_bytes(result.stdout, private_values,
                                             copy_started_at=copy_started_at, observed_at=observed_at)
                return passed, "verified" if passed else "invalid_payload", attempts
            else:
                reason = "empty_read"
        except subprocess.TimeoutExpired as error:
            if error.output:
                return False, "timeout_with_partial_output", attempts
            reason = "command_timeout"
        except (OSError, subprocess.SubprocessError):
            return False, "tool_unavailable", attempts
        if attempts < MAX_PROBE_ATTEMPTS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, "budget_exhausted", attempts
            time.sleep(min(0.5, remaining))
    return False, reason, attempts


def publish_probe_status(private, passed):
    """Atomically expose only a fixed pass/fail value to the private CI harness."""
    path = Path(private) / PROBE_STATUS_FILE
    with tempfile.NamedTemporaryFile(dir=private, prefix=".clipboard-probe-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(b"passed" if passed else b"failed")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)



def requires_copy_probe():
    return (os.getenv("GITHUB_ACTIONS") == "true"
            and os.getenv("RAPHAEL_AUTHENTICATED_CI") == "1"
            and os.getenv("RAPHAEL_NATIVE_PROFILE") == "development")


def main():
    if sys.argv[1:] not in ([],['--progress']):raise SystemExit('Unsupported native log mode;raw output withheld.')
    private=os.getenv('RAPHAEL_NATIVE_CI_PRIVATE')
    if not private:raise SystemExit('Private native fixture is missing;raw log output withheld.')
    password=(Path(private)/'password').read_text()
    if not 20<=len(password)<=128:raise SystemExit('Invalid native redaction binding;raw log output withheld.')
    def bindings():
        values=json.loads((Path(private)/'redactions.json').read_text())
        if not isinstance(values,list) or password not in values or any(not isinstance(v,str) or not v for v in values):raise SystemExit('Private extended redaction bindings missing;raw logs withheld.')
        return values
    values=bindings()
    def redact(raw):
        # XCTest abbreviates long typed strings,so matching only the complete
        # registered password is insufficient. Withhold every typed argument.
        raw=re.sub(r'''\bType (?:'[^\n]*?'|"[^\n]*?")(?= into )''','Type [PRIVATE INPUT WITHHELD]',raw)
        for value in sorted(bindings(),key=len,reverse=True):raw=raw.replace(value,'[PRIVATE CI INPUT REDACTED]')
        # TOTP is generated on-device before it reaches the server. Withhold
        # standalone six-digit values even before a server registry update.
        return re.sub(r'(?<![A-Za-z0-9])\d{6}(?![A-Za-z0-9])','[PRIVATE FACTOR REDACTED]',raw)
    if sys.argv[1:]==['--progress']:
        # Native timeout/cancellation can leave an incomplete xcresult. Publish
        # bounded last progress from the already-redacted log,redacting again.
        source=Path('native-build.log')
        with source.open('rb') as stream:
            offset=max(0,source.stat().st_size-65536);stream.seek(offset);raw=stream.read().decode('utf-8',errors='replace')
        if offset:raw=raw.partition('\n')[2]
        raw=redact(raw)
        lines=raw.splitlines();started=[line for line in lines if line.startswith('Test Case ') and ' started' in line]
        tail=('Last started case: '+started[-1][:400]+'\n' if started else '')+'\n'.join(lines[-20:])[-1500:]
        encoded=tail.replace('%','%25').replace('\r','%0D').replace('\n','%0A')
        print('::notice title=Raphael bounded native progress::'+encoded[:4096])
        return
    require_probe=requires_copy_probe()
    probe_count=0
    probe_passed=False
    if require_probe:
        # A new private fixture directory is expected for development CI.
        # Never allow a previous acknowledgement to release this UI test.
        status_path=Path(private)/PROBE_STATUS_FILE
        if status_path.exists() or status_path.is_symlink():
            raise SystemExit("Stale native clipboard acknowledgement; raw output withheld.")
    # Keep draining Xcode logs during the simulator command; blocking the
    # stream can back-pressure XCTest just as it is waiting for the probe.
    lock=threading.Lock()
    probe_thread=None
    abandoned=False
    with Path('native-build.log').open('w') as output:
        def emit(line):
            safe=redact(line)
            output.write(safe);output.flush();sys.stdout.write(safe);sys.stdout.flush()

        def record(passed,reason,attempts):
            nonlocal probe_passed
            probe_passed=False
            try:
                publish_probe_status(private, passed)
            except OSError:
                passed, reason = False, "acknowledgement_unavailable"
            outcome = "passed" if passed else "failed"
            emit(f"Raphael synthetic clipboard probe: {outcome} (reason={reason}; attempts={attempts})\n")
            probe_passed=passed

        def verify(started, private_values):
            try:
                result=probe_selected_simulator(os.getenv("RAPHAEL_SIMULATOR_DESTINATION", ""), private_values, started)
            except Exception:
                # Never emit exception text, which could contain clipboard bytes.
                result=False,"probe_internal_error",0
            with lock:
                if probe_count==1 and not abandoned:
                    record(*result)

        for line in sys.stdin:
            with lock:
                if require_probe and line.strip().startswith(COPY_MARKER):
                    probe_count+=1
                    marker=re.fullmatch(re.escape(COPY_MARKER)+r" ([0-9]{10})", line.strip())
                    if probe_count == 1 and marker:
                        probe_thread=threading.Thread(target=verify,args=(int(marker.group(1)),bindings()),daemon=True)
                        probe_thread.start()
                    else:
                        record(False,"duplicate_marker" if probe_count > 1 else "malformed_marker",0)
                else:
                    emit(line)
        if probe_thread is not None:
            probe_thread.join(timeout=PROBE_BUDGET_SECONDS+5)
            if probe_thread.is_alive():
                with lock:
                    abandoned=True
                    record(False,"probe_worker_timeout",0)
    if require_probe and (probe_count != 1 or not probe_passed):
        raise SystemExit("Native synthetic clipboard verification failed; payload withheld.")


if __name__=='__main__':main()
