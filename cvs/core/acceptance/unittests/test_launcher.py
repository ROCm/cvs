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
        os.chmod(path, 0o700)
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

    def popen(self, waits):
        process = mock.Mock()
        process.wait.side_effect = waits
        patchers = (
            mock.patch.object(launcher, 'cvs_executable', return_value='/v/bin/cvs'),
            mock.patch.object(launcher.subprocess, 'Popen', return_value=process),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return process

    def test_pytest_environment_drops_pytest_addopts(self):
        with mock.patch.dict(os.environ, {'PYTEST_ADDOPTS': '-k x', 'KEEP': '1'}):
            env = launcher.pytest_environment()
        self.assertNotIn('PYTEST_ADDOPTS', env)
        self.assertEqual(env['KEEP'], '1')

    def test_command_and_exit_code(self):
        process = self.popen([2])
        self.assertEqual(launcher.run_cvs('generate', 'x', 3, env={'A': '1'}), 2)
        launcher.subprocess.Popen.assert_called_once_with(['/v/bin/cvs', 'generate', 'x', '3'], env={'A': '1'})
        process.send_signal.assert_not_called()

    def test_generator_environment_sets_cvs_beta(self):
        with mock.patch.dict(os.environ, {'CVS_BETA': '', 'KEEP': 'yes'}):
            env = launcher.generator_environment()
            self.assertEqual(os.environ['CVS_BETA'], '')
        self.assertEqual((env['CVS_BETA'], env['KEEP']), ('1', 'yes'))

    def captured(self, code, stdout, stderr):
        process = mock.Mock()
        process.communicate.return_value = (stdout, stderr)
        process.returncode = code
        return process

    def test_capture_returns_code_and_output(self):
        with (
            mock.patch.object(launcher, 'cvs_executable', return_value='/v/bin/cvs'),
            mock.patch.object(launcher.subprocess, 'Popen', return_value=self.captured(5, 'out\n', None)) as popen,
        ):
            self.assertEqual(launcher.capture_cvs('run', 'x', '--collect-only'), (5, 'out\n'))
        popen.assert_called_once_with(
            ['/v/bin/cvs', 'run', 'x', '--collect-only'],
            stdout=launcher.subprocess.PIPE,
            stderr=launcher.subprocess.PIPE,
            text=True,
            env=None,
        )

    def test_ctrl_c_while_capturing_stops_the_child_as_run_cvs_does(self):
        process = self.captured(0, '', '')
        process.communicate.side_effect = KeyboardInterrupt
        process.wait.side_effect = [0]
        with (
            mock.patch.object(launcher.subprocess, 'Popen', return_value=process),
            self.assertRaises(KeyboardInterrupt),
        ):
            launcher.capture_command(['spur', 'run', 'true'])
        process.wait.assert_called_with(timeout=launcher.STOP_GRACE_SECONDS)

    def test_a_step_prefix_goes_before_cvs(self):
        self.popen([0])
        launcher.run_cvs('run', 'x', prefix=['srun', '--jobid=7'])
        launcher.subprocess.Popen.assert_called_once_with(['srun', '--jobid=7', '/v/bin/cvs', 'run', 'x'], env=None)

    def test_ctrl_c_runs_the_interrupt_hook_before_stopping_the_child(self):
        process = self.popen([KeyboardInterrupt, 0])
        order = []
        process.wait.side_effect = [KeyboardInterrupt, 0]
        process.send_signal.side_effect = lambda sig: order.append('signal')
        with self.assertRaises(KeyboardInterrupt):
            launcher.run_cvs('run', 'x', on_interrupt=lambda: order.append('hook'))
        self.assertEqual(order, ['hook'])
        process.wait.assert_called_with(timeout=launcher.STOP_GRACE_SECONDS)

    def test_capture_with_a_prefix(self):
        with (
            mock.patch.object(launcher, 'cvs_executable', return_value='/v/bin/cvs'),
            mock.patch.object(launcher.subprocess, 'Popen', return_value=self.captured(0, 'a\n', 'b\n')) as popen,
        ):
            self.assertEqual(launcher.capture_cvs('--version', prefix=['srun'], env={'X': '1'}), (0, 'a\nb\n'))
        self.assertEqual(popen.call_args.args[0], ['srun', '/v/bin/cvs', '--version'])
        self.assertEqual(popen.call_args.kwargs['env'], {'X': '1'})

    def test_ctrl_c_lets_the_child_stop_on_its_own(self):
        process = self.popen([KeyboardInterrupt, 0])
        with self.assertRaises(KeyboardInterrupt):
            launcher.run_cvs('run', 'rvs_cvs')
        process.wait.assert_called_with(timeout=launcher.STOP_GRACE_SECONDS)
        process.send_signal.assert_not_called()
        process.kill.assert_not_called()

    def test_ctrl_c_escalates_to_sigint_then_kill(self):
        expired = launcher.subprocess.TimeoutExpired('cvs', 1)
        process = self.popen([KeyboardInterrupt, expired, 0])
        with self.assertRaises(KeyboardInterrupt):
            launcher.run_cvs('run', 'rvs_cvs')
        process.send_signal.assert_called_once_with(launcher.signal.SIGINT)
        process.kill.assert_not_called()

        process = self.popen([KeyboardInterrupt, expired, KeyboardInterrupt, 0])
        with self.assertRaises(KeyboardInterrupt):
            launcher.run_cvs('run', 'rvs_cvs')
        process.kill.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
