"""Real temporary Git repositories exercise release-evidence source observation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from dev_verify import source_snapshot, isolated_environment


class VerifySourceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git('init', '-q')
        self.git('config', 'user.email', 'synthetic@example.invalid')
        self.git('config', 'user.name', 'Synthetic tester')
        self.git('config', 'commit.gpgsign', 'false')
        (self.root / 'code.py').write_text('original\n')
        (self.root / '.gitignore').write_text('ignored.log\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')
        self.sha = self.git('rev-parse', 'HEAD').strip()

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.root, text=True, env=isolated_environment())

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
                os.fsencode(str(self.root)+'\n'), (self.sha+'\n').encode(), b'H code.py\0', b'', b'', b'', ('f'*40+'\n').encode()]):
            self.assertEqual(source_snapshot(self.root), {'commit': None, 'clean': False})

    def test_index_flags_cannot_hide_changed_files(self):
        for flag, undo in (('--assume-unchanged','--no-assume-unchanged'),
                           ('--skip-worktree','--no-skip-worktree')):
            with self.subTest(flag=flag):
                self.git('update-index',flag,'code.py')
                (self.root/'code.py').write_text('changed\n')
                self.assertFalse(source_snapshot(self.root)['clean'])
                self.git('update-index',undo,'code.py')
                (self.root/'code.py').write_text('original\n')

    def test_repository_local_excludes_cannot_hide_code(self):
        (self.root/'.git/info/exclude').write_text('hidden.py\n')
        (self.root/'hidden.py').touch()
        self.assertFalse(source_snapshot(self.root)['clean'])
        (self.root/'hidden.py').unlink()
        with tempfile.TemporaryDirectory() as external:
            exclude=Path(external)/'external-ignore-synthetic.txt'
            exclude.write_text('hidden.py\n')
            self.git('config','core.excludesFile',str(exclude))
            (self.root/'hidden.py').touch()
            self.assertFalse(source_snapshot(self.root)['clean'])

    def test_replace_ref_and_filemode_override(self):
        original=self.sha
        (self.root/'code.py').chmod(0o755)
        self.git('config','core.filemode','false')
        self.assertFalse(source_snapshot(self.root)['clean'])
        (self.root/'code.py').chmod(0o644)
        (self.root/'code.py').write_text('other\n')
        self.git('add','code.py'); self.git('commit','-qm','other')
        other=self.git('rev-parse','HEAD').strip()
        self.git('reset','--hard',original)
        self.git('replace',original,other)
        self.assertFalse(source_snapshot(self.root)['clean'])

    def test_fixture_git_ignores_inherited_repo(self):
        with tempfile.TemporaryDirectory() as sentinel:
            subprocess.run(['git','init','-q',sentinel],check=True,env=isolated_environment())
            with patch.dict(os.environ,{'GIT_DIR':str(Path(sentinel)/'.git'),'GIT_WORK_TREE':sentinel}):
                self.assertEqual(self.git('rev-parse','HEAD').strip(),self.sha)
                self.assertNotIn('GIT_DIR',isolated_environment())
                self.assertNotIn('GIT_WORK_TREE',isolated_environment())
            self.assertNotEqual(subprocess.run(['git','-C',sentinel,'rev-parse','--verify','HEAD'],env=isolated_environment(),capture_output=True).returncode,0)
