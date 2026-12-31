"""Stream native diagnostics without exposing the ephemeral test password."""
import os
import json
import re
from pathlib import Path
import sys
import platform
import subprocess


COPY_MARKER = "RAPHAEL_NATIVE_COPY_READY_V1"
MAX_EXPORT_BYTES = 5 * 1024 * 1024
FORBIDDEN_KEYS = {
    "password", "password_hash", "token_hash", "encrypted_secret", "mfa_secret",
    "recovery_codes", "access_token", "refresh_token", "session_token", "api_key",
}


def verify_export_bytes(data, private_values):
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
    except (UnicodeError, ValueError, RecursionError):
        return False


def probe_selected_simulator(destination, private_values):
    """Read only the selected synthetic simulator; never emit payload or tool errors."""
    match = re.fullmatch(r"platform=iOS Simulator,id=([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", destination)
    if not match or platform.system() != "Darwin":
        return False
    try:
        result = subprocess.run(
            ["xcrun", "simctl", "pbpaste", match.group(1)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, check=False,
        )
        return result.returncode == 0 and verify_export_bytes(result.stdout, private_values)
    except (OSError, subprocess.SubprocessError):
        return False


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
    with Path('native-build.log').open('w') as output:
        for line in sys.stdin:
            if require_probe and line.strip() == COPY_MARKER:
                probe_count+=1
                if probe_count == 1:
                    probe_passed=probe_selected_simulator(
                        os.getenv("RAPHAEL_SIMULATOR_DESTINATION", ""), bindings())
                # Continue draining and redacting Xcode output, even on failure.
                outcome = "passed" if probe_count == 1 and probe_passed else "failed"
                line = "Raphael synthetic clipboard probe: " + outcome + "\n"
            safe=redact(line)
            output.write(safe);output.flush();sys.stdout.write(safe);sys.stdout.flush()
    if require_probe and (probe_count != 1 or not probe_passed):
        raise SystemExit("Native synthetic clipboard verification failed; payload withheld.")


if __name__=='__main__':main()
