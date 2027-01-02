"""Exercise the report producer and stale artifact invalidation without service calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dev_verify import main


class VerificationSourceGateTests(unittest.TestCase):
    def test_required_source_gate_matches_both_snapshots(self):
        sha='a'*40
        for end, expected, result in [({'commit':sha,'clean':True},sha,0),
                                      ({'commit':sha,'clean':False},sha,1),
                                      ({'commit':'b'*40,'clean':True},sha,1),
                                      ({'commit':sha,'clean':True},'b'*40,1)]:
            with self.subTest(end=end,expected=expected), tempfile.TemporaryDirectory() as directory:
                def run(name,*args):
                    return {'name':name,'status':'passed'}
                with patch('dev_verify.source_snapshot',side_effect=[{'commit':sha,'clean':True},end]), \
                     patch('dev_verify.execute',side_effect=run), patch('dev_verify.shutil.which',return_value='/fixture'), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(['--output',directory,'--require-clean-source','--expected-source',expected]),result)
                report=json.loads((Path(directory)/'results.json').read_text())
                self.assertEqual(report['source_identity']['end'],end)
                self.assertEqual(report['status'],'passed' if not result else 'failed')

    def test_interrupted_rerun_invalidates_prior_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            report=Path(directory)/'results.json'
            report.write_text('{"status":"passed"}')
            with patch('dev_verify.execute',side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                main(['--output',directory])
            self.assertEqual(json.loads(report.read_text())['status'],'in_progress')
