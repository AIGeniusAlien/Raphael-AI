"""Synthetic host-probe contract; no Xcode execution or actual clipboard access."""
import contextlib
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/redact_native_log.py"
SPEC = importlib.util.spec_from_file_location("native_log", SCRIPT)
native_log = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native_log)
SECRET = "SYNTHETIC-PRIVATE-NATIVE-PASSWORD"
UDID = "01234567-89ab-cdef-0123-456789abcdef"
DESTINATION = "platform=iOS Simulator,id=" + UDID
NOW = 1798760000
START = NOW - 3


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def export(**changes):
    payload = {"format": "raphael-synthetic-patient-export-v1", "generated_at": iso(NOW-1),
               "account": {"username": "native-patient", "tenant": "native-ci", "role": "patient"},
               "patients": [{"name": "Synthetic native patient"}]}
    payload.update(changes)
    return json.dumps(payload).encode()


def check(data):
    return native_log.verify_export_bytes(data, [SECRET], copy_started_at=START, observed_at=NOW)


class NativeClipboardProbeTests(unittest.TestCase):
    def test_valid_export_and_wrong_identity_or_record(self):
        self.assertTrue(check(export()))
        for key in ("username", "tenant", "role"):
            account = json.loads(export())["account"]
            account[key] = "other"
            self.assertFalse(check(export(account=account)))
        for records in ([], [{"name": "Synthetic native unlinked record"}], [{}, {}], [1]):
            self.assertFalse(check(export(patients=records)))

    def test_credentials_nested_secrets_and_unlinked_data_are_rejected(self):
        for key in native_log.FORBIDDEN_KEYS:
            self.assertFalse(check(export(entries=[{key.upper(): "dummy"}])))
        for value in (SECRET, "Synthetic native unlinked record"):
            self.assertFalse(check(export(entries=[{"text": value}])))
        escaped = export(entries=[{"text": SECRET}]).replace(b"SYNTHETIC-PRIVATE", b"\\u0053YNTHETIC-PRIVATE")
        self.assertFalse(check(escaped))

    def test_invalid_input_fails_closed(self):
        for payload in (b"", b"not JSON", b"[]", b"\xff", export(format="invalid"),
                        b"x" * (native_log.MAX_EXPORT_BYTES + 1)):
            self.assertFalse(check(payload))

    def test_export_generated_at_must_be_in_the_fresh_copy_window(self):
        for timestamp in (None, "not ISO", "2026-12-31T00:00:00", iso(START-1), iso(NOW+3)):
            self.assertFalse(check(export(generated_at=timestamp)), timestamp)
        self.assertTrue(check(export(generated_at=iso(START))))
        self.assertTrue(check(export(generated_at=iso(NOW+2))))
        payload=json.loads(export());del payload["generated_at"]
        self.assertFalse(check(json.dumps(payload).encode()))

    def probe(self, side_effect, *, destination=DESTINATION, started=START, system="Darwin",
              monotonic=None):
        with patch.object(native_log.platform, "system", return_value=system), \
             patch.object(native_log.time, "time", return_value=NOW), \
             patch.object(native_log.time, "sleep") as sleep, \
             patch.object(native_log.subprocess, "run", side_effect=side_effect) as run:
            if monotonic is None:
                result = native_log.probe_selected_simulator(destination, [SECRET], started)
            else:
                with patch.object(native_log.time, "monotonic", side_effect=monotonic):
                    result = native_log.probe_selected_simulator(destination, [SECRET], started)
            return result, run, sleep

    def test_probe_reads_only_explicit_selected_macos_simulator(self):
        result,run,_=self.probe([subprocess.CompletedProcess([],0,export())])
        self.assertEqual(result,(True,"verified",1))
        run.assert_called_once_with(["xcrun","simctl","pbpaste",UDID],
            stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=8,check=False)
        for destination in ("booted","","platform=iOS Simulator,name=iPhone",DESTINATION+",other=1"):
            result,run,_=self.probe([],destination=destination)
            self.assertEqual(result,(False,"invalid_destination",0));run.assert_not_called()
        result,run,_=self.probe([],system="Linux")
        self.assertEqual(result,(False,"invalid_destination",0));run.assert_not_called()

    def test_only_transient_transport_or_empty_read_may_retry(self):
        result,run,sleep=self.probe([subprocess.TimeoutExpired("xcrun",8),
                                    subprocess.CompletedProcess([],0,b""),
                                    subprocess.CompletedProcess([],0,export())])
        self.assertEqual(result,(True,"verified",3))
        self.assertEqual(run.call_count,3);self.assertEqual(sleep.call_count,2)
        self.assertTrue(all(c.args[0]==["xcrun","simctl","pbpaste",UDID] for c in run.call_args_list))
        result,run,_=self.probe([subprocess.CompletedProcess([],1,b"")]*3)
        self.assertEqual(result,(False,"command_failed",3));self.assertEqual(run.call_count,3)
        result,run,_=self.probe([subprocess.TimeoutExpired("xcrun",8)]*3)
        self.assertEqual(result,(False,"command_timeout",3));self.assertEqual(run.call_count,3)

    def test_any_nonempty_unverified_payload_or_missing_tool_is_terminal(self):
        cases=((subprocess.CompletedProcess([],0,b"bad"),"invalid_payload"),
               (subprocess.CompletedProcess([],0,export(generated_at=iso(START-1))),"invalid_payload"),
               (subprocess.CompletedProcess([],0,export(entries=[SECRET])),"invalid_payload"),
               (subprocess.CompletedProcess([],1,export()),"command_failed_with_output"),
               (subprocess.TimeoutExpired("xcrun",8,output=SECRET.encode()),"timeout_with_partial_output"),
               (OSError(SECRET),"tool_unavailable"))
        for value,reason in cases:
            result,run,sleep=self.probe([value,subprocess.CompletedProcess([],0,export())])
            self.assertEqual(result,(False,reason,1));run.assert_called_once();sleep.assert_not_called()
            self.assertNotIn(SECRET,str(result))

    def test_marker_and_total_budget_reject_expired_or_late_success(self):
        for started in (None,True,NOW-31,NOW+3):
            result,run,_=self.probe([],started=started)
            self.assertEqual(result,(False,"invalid_or_stale_marker",0));run.assert_not_called()
        result,run,_=self.probe([subprocess.CompletedProcess([],0,export())],monotonic=[100,100,126])
        self.assertEqual(result,(False,"budget_exhausted",1));run.assert_called_once()
        # Older (but permitted) marker constrains total budget under OS expiry.
        result,run,_=self.probe([subprocess.TimeoutExpired("xcrun",8)],started=NOW-30,
                                monotonic=[100,100,120])
        self.assertEqual(result,(False,"budget_exhausted",1));run.assert_called_once()

    def stream(self, lines, *, probe_pass=True, profile="development", authenticated="1", github="true", stale=False):
        with tempfile.TemporaryDirectory() as folder:
            private=Path(folder)
            (private/"password").write_text(SECRET)
            (private/"redactions.json").write_text(json.dumps([SECRET]))
            status=private/native_log.PROBE_STATUS_FILE
            if stale:status.write_text("passed")
            env={"RAPHAEL_NATIVE_CI_PRIVATE":folder,"RAPHAEL_NATIVE_PROFILE":profile,
                 "RAPHAEL_AUTHENTICATED_CI":authenticated,"GITHUB_ACTIONS":github,
                 "RAPHAEL_SIMULATOR_DESTINATION":DESTINATION}
            stdout=io.StringIO();before=Path.cwd()
            try:
                os.chdir(folder)
                with patch.dict(os.environ,env,clear=True), patch.object(sys,"argv",[str(SCRIPT)]), \
                     patch.object(sys,"stdin",io.StringIO(lines)),contextlib.redirect_stdout(stdout), \
                     patch.object(native_log,"probe_selected_simulator",
                                  return_value=(probe_pass,"verified" if probe_pass else "invalid_payload",1)) as probe:
                    error=""
                    try:native_log.main()
                    except SystemExit as exc:error=str(exc)
                    log=(private/"native-build.log").read_text() if (private/"native-build.log").exists() else ""
                    ack=status.read_text() if status.exists() else None
                    mode=status.stat().st_mode&0o777 if status.exists() else None
                    return error,stdout.getvalue(),log,probe.call_args_list,ack,mode
            finally:os.chdir(before)

    def test_ci_requires_exactly_one_successful_fresh_marker_and_drains_on_failure(self):
        marker=f"{native_log.COPY_MARKER} {START}\n"
        for lines,passed,expected_count,ack in ((marker,True,1,"passed"),("unrelated\n",True,0,None),
                (marker*2,True,1,"failed"),(marker,False,1,"failed"),("prefix "+marker,True,0,None),
                (native_log.COPY_MARKER+" invalid\n",True,0,"failed")):
            error,console,log,calls,status,mode=self.stream(lines+"end "+SECRET+"\n",probe_pass=passed)
            self.assertEqual(len(calls),expected_count)
            if calls:self.assertEqual(calls[0].args,(DESTINATION,[SECRET],START))
            self.assertEqual(bool(error),lines!=marker or not passed)
            self.assertEqual(status,ack)
            if ack is not None:self.assertEqual(mode,0o600)
            self.assertIn("end [PRIVATE CI INPUT REDACTED]",console)
            self.assertEqual(console,log)
            self.assertNotIn(SECRET,console+log+error)
            self.assertNotIn("Synthetic native patient",console+log+error)

    def test_other_profiles_and_non_ci_do_not_probe_or_write_ack(self):
        marker=f"{native_log.COPY_MARKER} {START}\n"
        for settings in ({"profile":"consumer_candidate"},{"authenticated":"0"},{"github":"false"}):
            error,console,log,calls,ack,_=self.stream(marker,**settings)
            self.assertFalse(error);self.assertFalse(calls);self.assertIsNone(ack)
            self.assertNotIn("clipboard probe:",console+log)

    def test_slow_probe_does_not_block_log_drain_or_override_duplicate_failure(self):
        marker=f"{native_log.COPY_MARKER} {START}\n"
        for duplicate in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                private=Path(folder)
                (private/"password").write_text(SECRET)
                (private/"redactions.json").write_text(json.dumps([SECRET]))
                env={"RAPHAEL_NATIVE_CI_PRIVATE":folder,"RAPHAEL_NATIVE_PROFILE":"development",
                     "RAPHAEL_AUTHENTICATED_CI":"1","GITHUB_ACTIONS":"true","RAPHAEL_SIMULATOR_DESTINATION":DESTINATION}
                started=threading.Event();release=threading.Event();stdout=io.StringIO()
                def run(*args):
                    started.set()
                    return (True,"verified",1) if release.wait(2) else (False,"command_timeout",1)
                def lines():
                    yield marker
                    self.assertTrue(started.wait(1))
                    yield "progress "+SECRET+"\n"
                    self.assertIn("progress [PRIVATE CI INPUT REDACTED]",stdout.getvalue())
                    if duplicate:yield marker
                    release.set()
                before=Path.cwd()
                try:
                    os.chdir(folder)
                    with patch.dict(os.environ,env,clear=True),patch.object(sys,"argv",[str(SCRIPT)]), \
                         patch.object(sys,"stdin",lines()),contextlib.redirect_stdout(stdout), \
                         patch.object(native_log,"probe_selected_simulator",side_effect=run):
                        if duplicate:
                            with self.assertRaises(SystemExit):native_log.main()
                        else:native_log.main()
                    self.assertEqual((private/native_log.PROBE_STATUS_FILE).read_text(),"failed" if duplicate else "passed")
                    self.assertNotIn(SECRET,stdout.getvalue())
                finally:
                    release.set();os.chdir(before)

    def test_stale_ack_fails_before_streaming_and_is_never_reused(self):
        error,console,log,calls,_,_=self.stream(f"{native_log.COPY_MARKER} {START}\n",stale=True)
        self.assertIn("Stale native clipboard acknowledgement",error)
        self.assertFalse(calls);self.assertEqual(console+log,"")


if __name__ == "__main__":
    unittest.main()
