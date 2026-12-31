"""Synthetic host-probe contract; does not execute Xcode or access a clipboard."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/redact_native_log.py"
SPEC = importlib.util.spec_from_file_location("native_log", SCRIPT)
native_log = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native_log)
SECRET = "SYNTHETIC-PRIVATE-NATIVE-PASSWORD"
UDID = "01234567-89ab-cdef-0123-456789abcdef"
DESTINATION = "platform=iOS Simulator,id=" + UDID


def export(**changes):
    payload = {"format": "raphael-synthetic-patient-export-v1",
               "account": {"username": "native-patient", "tenant": "native-ci", "role": "patient"},
               "patients": [{"name": "Synthetic native patient"}]}
    payload.update(changes)
    return json.dumps(payload).encode()


class NativeClipboardProbeTests(unittest.TestCase):
    def test_valid_export_and_wrong_identity_or_record(self):
        self.assertTrue(native_log.verify_export_bytes(export(), [SECRET]))
        for key in ("username", "tenant", "role"):
            account = json.loads(export())["account"]
            account[key] = "other"
            self.assertFalse(native_log.verify_export_bytes(export(account=account), [SECRET]))
        for records in ([], [{"name": "Synthetic native unlinked record"}], [{}, {}], [1]):
            self.assertFalse(native_log.verify_export_bytes(export(patients=records), [SECRET]))

    def test_credentials_nested_secrets_and_unlinked_data_are_rejected(self):
        for key in native_log.FORBIDDEN_KEYS:
            self.assertFalse(native_log.verify_export_bytes(export(entries=[{key.upper(): "dummy"}]), [SECRET]))
        for value in (SECRET, "Synthetic native unlinked record"):
            self.assertFalse(native_log.verify_export_bytes(export(entries=[{"text": value}]), [SECRET]))
        # JSON escapes must not bypass the recursive value checks.
        escaped = export(entries=[{"text": SECRET}]).replace(b"SYNTHETIC-PRIVATE", b"\\u0053YNTHETIC-PRIVATE")
        self.assertFalse(native_log.verify_export_bytes(escaped, [SECRET]))

    def test_invalid_input_fails_closed(self):
        for payload in (b"", b"not JSON", b"[]", b"\xff", export(format="invalid"),
                        b"x" * (native_log.MAX_EXPORT_BYTES + 1)):
            self.assertFalse(native_log.verify_export_bytes(payload, [SECRET]))

    def test_probe_reads_only_explicit_selected_macos_simulator(self):
        with patch.object(native_log.platform, "system", return_value="Darwin"), \
             patch.object(native_log.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, export())) as run:
            self.assertTrue(native_log.probe_selected_simulator(DESTINATION, [SECRET]))
            run.assert_called_once_with(["xcrun", "simctl", "pbpaste", UDID],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, check=False)
            for destination in ("booted", "", "platform=iOS Simulator,name=iPhone", DESTINATION + ",other=1"):
                self.assertFalse(native_log.probe_selected_simulator(destination, [SECRET]))
            self.assertEqual(run.call_count, 1)
        with patch.object(native_log.platform, "system", return_value="Linux"), \
             patch.object(native_log.subprocess, "run") as run:
            self.assertFalse(native_log.probe_selected_simulator(DESTINATION, [SECRET]))
            run.assert_not_called()

    def test_probe_rejects_nonzero_timeout_missing_tool_and_malformed_bytes(self):
        with patch.object(native_log.platform, "system", return_value="Darwin"):
            for result in (subprocess.CompletedProcess([], 1, export()), subprocess.CompletedProcess([], 0, b"bad")):
                with patch.object(native_log.subprocess, "run", return_value=result):
                    self.assertFalse(native_log.probe_selected_simulator(DESTINATION, [SECRET]))
            for error in (OSError(SECRET), subprocess.TimeoutExpired("xcrun", 10, output=SECRET.encode())):
                with patch.object(native_log.subprocess, "run", side_effect=error):
                    self.assertFalse(native_log.probe_selected_simulator(DESTINATION, [SECRET]))

    def stream(self, lines, *, probe_pass=True, profile="development", authenticated="1", github="true"):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            (private / "password").write_text(SECRET)
            (private / "redactions.json").write_text(json.dumps([SECRET]))
            env = {"RAPHAEL_NATIVE_CI_PRIVATE": folder, "RAPHAEL_NATIVE_PROFILE": profile,
                   "RAPHAEL_AUTHENTICATED_CI": authenticated, "GITHUB_ACTIONS": github,
                   "RAPHAEL_SIMULATOR_DESTINATION": DESTINATION}
            stdout = io.StringIO()
            before = Path.cwd()
            try:
                os.chdir(folder)
                with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", [str(SCRIPT)]), \
                     patch.object(sys, "stdin", io.StringIO(lines)), contextlib.redirect_stdout(stdout), \
                     patch.object(native_log, "probe_selected_simulator", return_value=probe_pass) as probe:
                    error = ""
                    try:
                        native_log.main()
                    except SystemExit as exc:
                        error = str(exc)
                    log = (private / "native-build.log").read_text()
                    return error, stdout.getvalue(), log, probe.call_count
            finally:
                os.chdir(before)

    def test_ci_requires_exactly_one_successful_marker_and_drains_on_failure(self):
        marker = native_log.COPY_MARKER + "\n"
        for lines, passed, expected_count in ((marker, True, 1), ("unrelated\n", True, 0),
                                               (marker * 2, True, 1), (marker, False, 1),
                                               ("prefix " + marker, True, 0)):
            error, console, log, calls = self.stream(lines + "end " + SECRET + "\n", probe_pass=passed)
            self.assertEqual(calls, expected_count)
            self.assertEqual(bool(error), lines != marker or not passed)
            self.assertIn("end [PRIVATE CI INPUT REDACTED]", console)
            self.assertEqual(console, log)
            self.assertNotIn(SECRET, console + log + error)
            self.assertNotIn("Synthetic native patient", console + log + error)

    def test_other_profiles_and_non_ci_do_not_probe(self):
        marker = native_log.COPY_MARKER + "\n"
        for settings in ({"profile": "consumer_candidate"}, {"authenticated": "0"}, {"github": "false"}):
            error, console, log, calls = self.stream(marker, **settings)
            self.assertFalse(error)
            self.assertEqual(calls, 0)
            self.assertNotIn("clipboard probe:", console + log)


if __name__ == "__main__":
    unittest.main()
