"""Real temporary Git repositories exercise release-evidence source observation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from dev_verify import source_snapshot


class VerifySourceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git('init', '-q')
        self.git('config', 'user.email', 'synthetic@example.invalid')
        self.git('config', 'user.name', 'Synthetic tester')
        (self.root / 'code.py').write_text('original\n')
        (self.root / '.gitignore').write_text('ignored.log\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')
        self.sha = self.git('rev-parse', 'HEAD').strip()

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.root, text=True)

    def test_clean_checkout_and_ignored_output(self):
        (self.root / 'ignored.log').write_text('synthetic output')
        self.assertEqual(source_snapshot(self.root), {'commit': self.sha, 'clean': True})

    def test_unstaged_staged_and_untracked_changes(self):
        (self.root / 'code.py').write_text('changed\n')
        self.assertEqual(source_snapshot(self.root), {'commit': self.sha, 'clean': False})
        self.git('add', 'code.py')
        self.assertFalse(source_snapshot(self.root)['clean'])
        self.git('commit', '-qm', 'second')
        self.assertNotEqual(source_snapshot(self.root)['commit'], self.sha)
        (self.root / 'extra.py').touch()
        self.assertFalse(source_snapshot(self.root)['clean'])

    def test_missing_git_and_external_git_environment(self):
        with tempfile.TemporaryDirectory() as other:
            self.assertEqual(source_snapshot(Path(other)), {'commit': None, 'clean': False})
            with patch.dict(os.environ, {'GIT_DIR': other, 'GIT_WORK_TREE': other}):
                self.assertEqual(source_snapshot(self.root), {'commit': self.sha, 'clean': True})

    def test_subdirectory_of_an_unrelated_checkout_is_not_a_checkout(self):
        nested = self.root / 'nested'
        nested.mkdir()
        self.assertEqual(source_snapshot(nested), {'commit': None, 'clean': False})

    def test_head_change_during_snapshot_cannot_be_clean(self):
        with patch('dev_verify.subprocess.check_output', side_effect=[
                os.fsencode(str(self.root)+'\n'), (self.sha+'\n').encode(), b'', ('f'*40+'\n').encode()]):
            self.assertEqual(source_snapshot(self.root), {'commit': None, 'clean': False})
