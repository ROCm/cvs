"""Unit tests for the Primus process sweep shared by the Node Smoke tiers."""

import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.primus_cleanup import (
    RUN_ID_ENV,
    build_primus_cleanup_command,
    cleanup_primus_processes,
    primus_run_env_export,
    primus_run_id,
)


def _spawn_sleeper(run_id=None):
    env = {key: value for key, value in os.environ.items() if key != RUN_ID_ENV}
    if run_id is not None:
        env[RUN_ID_ENV] = run_id
    return subprocess.Popen(["sleep", "60"], env=env)


class TestRunId(unittest.TestCase):
    def test_run_id_is_stable_within_a_run_and_unique_looking(self):
        self.assertEqual(primus_run_id(), primus_run_id())
        self.assertRegex(primus_run_id(), r"^[0-9a-f]{32}$")

    def test_export_tags_launch_with_run_id(self):
        self.assertEqual(primus_run_env_export(), f"export {RUN_ID_ENV}={primus_run_id()}")


class TestBuildPrimusCleanupCommand(unittest.TestCase):
    def test_matches_on_this_runs_environment_entry_only(self):
        cmd = build_primus_cleanup_command()
        self.assertIn(f"{RUN_ID_ENV}={primus_run_id()}", cmd)
        self.assertIn("/proc/[0-9]*/environ", cmd)
        self.assertNotIn("pkill", cmd)
        self.assertTrue(cmd.endswith("; true"))

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs a Linux /proc")
    def test_kills_only_processes_launched_by_this_run(self):
        mine = _spawn_sleeper(primus_run_id())
        other_run = _spawn_sleeper("0" * 32)
        untagged = _spawn_sleeper()
        self.addCleanup(lambda: [p.kill() or p.wait() for p in (mine, other_run, untagged)])

        subprocess.run(["bash", "-c", build_primus_cleanup_command()], check=True)

        self.assertEqual(mine.wait(timeout=5), -9)
        self.assertIsNone(other_run.poll())
        self.assertIsNone(untagged.poll())

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs a Linux /proc")
    def test_sweep_succeeds_when_nothing_is_running(self):
        result = subprocess.run(["bash", "-c", build_primus_cleanup_command()])

        self.assertEqual(result.returncode, 0)


class TestCleanupPrimusProcesses(unittest.TestCase):
    def test_runs_sweep_on_every_host_with_a_bounded_timeout(self):
        handle = MagicMock()
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        handle.exec.assert_called_once_with(build_primus_cleanup_command(), timeout=60)
        warn.assert_not_called()

    def test_failure_is_reported_not_raised(self):
        handle = MagicMock()
        handle.exec.side_effect = RuntimeError("ssh down")
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        warn.assert_called_once()
        self.assertIn("ssh down", warn.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
