import os
import tempfile
import unittest
from unittest import mock

from cvs.core.acceptance import launcher


class TestLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = os.path.join(self.tmp.name, 'bin')
        os.mkdir(self.bin)

    def make_script(self, folder, name='cvs'):
        path = os.path.join(folder, name)
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('#!/bin/sh\n')
        os.chmod(path, 0o755)
        return path

    def test_cvs_next_to_the_interpreter_wins(self):
        script = self.make_script(self.bin)
        with (
            mock.patch.object(launcher.sys, 'executable', os.path.join(self.bin, 'python')),
            mock.patch.object(launcher.shutil, 'which', return_value='/elsewhere/cvs'),
        ):
            self.assertEqual(launcher.cvs_executable(), script)

    def test_falls_back_to_path(self):
        with (
            mock.patch.object(launcher.sys, 'executable', os.path.join(self.bin, 'python')),
            mock.patch.object(launcher.shutil, 'which', return_value='/elsewhere/cvs'),
        ):
            self.assertEqual(launcher.cvs_executable(), '/elsewhere/cvs')

    def test_no_cvs_anywhere(self):
        with (
            mock.patch.object(launcher.sys, 'executable', os.path.join(self.bin, 'python')),
            mock.patch.object(launcher.shutil, 'which', return_value=None),
        ):
            with self.assertRaises(FileNotFoundError):
                launcher.cvs_executable()

    def test_command_and_exit_code(self):
        with (
            mock.patch.object(launcher, 'cvs_executable', return_value='/v/bin/cvs'),
            mock.patch.object(launcher.subprocess, 'run') as run,
        ):
            run.return_value.returncode = 2
            self.assertEqual(launcher.run_cvs('generate', 'x', 3), 2)
        run.assert_called_once_with(['/v/bin/cvs', 'generate', 'x', '3'], check=False)


if __name__ == '__main__':
    unittest.main()
