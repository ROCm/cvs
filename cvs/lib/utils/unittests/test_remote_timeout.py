'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import subprocess
import unittest

from cvs.lib.utils.remote_timeout import REMOTE_KILL_AFTER, REMOTE_TIMEOUT_MARGIN, bound_remote_command


class TestBoundRemoteCommand(unittest.TestCase):
    def test_remote_bound_expires_before_the_cvs_timeout(self):
        cmd = bound_remote_command('sleep 1', 600, 'MARK ')
        self.assertIn(f'timeout -k {REMOTE_KILL_AFTER} {600 - REMOTE_TIMEOUT_MARGIN} bash -c', cmd)
        self.assertLess(600 - REMOTE_TIMEOUT_MARGIN + REMOTE_KILL_AFTER, 600)

    def test_timeout_not_above_margin_is_rejected(self):
        for bad in (0, 5, REMOTE_TIMEOUT_MARGIN):
            with self.assertRaises(ValueError):
                bound_remote_command('true', bad, 'MARK ')

    def test_command_is_quoted(self):
        cmd = bound_remote_command("echo 'a b'", 100, 'MARK ')
        out = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False).stdout
        self.assertEqual(out.strip(), 'a b')

    def test_expiry_prints_the_marker_and_kills_the_command(self):
        cmd = bound_remote_command('sleep 30', 31, 'MARK ', margin=30, kill_after=1)
        result = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False)
        self.assertIn('MARK 1s rc=124', result.stdout)

    def test_sigkill_after_the_term_is_ignored_prints_the_marker_with_rc_137(self):
        cmd = bound_remote_command("trap '' TERM; while :; do sleep 0.1; done", 31, 'MARK ', margin=30, kill_after=1)
        result = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False)
        self.assertIn('MARK 1s rc=137', result.stdout)

    def test_command_killed_early_prints_no_marker(self):
        cmd = bound_remote_command('echo started; kill -9 $$', 3600, 'MARK ')
        result = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False)
        self.assertIn('started', result.stdout)
        self.assertNotIn('MARK', result.stdout)

    def test_command_exiting_124_early_prints_no_marker(self):
        cmd = bound_remote_command('exit 124', 3600, 'MARK ')
        result = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False)
        self.assertNotIn('MARK', result.stdout)

    def test_clean_exit_prints_no_marker(self):
        cmd = bound_remote_command('echo done', 100, 'MARK ')
        out = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False).stdout
        self.assertEqual(out.strip(), 'done')


if __name__ == '__main__':
    unittest.main()
