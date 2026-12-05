"""Unit tests for the Primus process sweep shared by the Node Smoke tiers."""

import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.parallel.phandle import UNREACHABLE_MARKER
from cvs.lib.preflight import primus_cleanup
from cvs.lib.preflight.primus_cleanup import (
    INCOMPLETE_MARKER,
    RUN_ID_ENV,
    build_primus_cleanup_command,
    cleanup_primus_processes,
    primus_run_env_export,
    primus_run_id,
)

NEEDS_PROC = unittest.skipUnless(os.path.isdir("/proc/self"), "needs a Linux /proc")


def _tagged_env(run_id):
    env = {key: value for key, value in os.environ.items() if key != RUN_ID_ENV}
    if run_id is not None:
        env[RUN_ID_ENV] = run_id
    return env


def _spawn_sleeper(run_id=None):
    return subprocess.Popen(["sleep", "60"], env=_tagged_env(run_id))


def _run_sweep(prefix=""):
    return subprocess.run(
        ["bash", "-c", prefix + build_primus_cleanup_command()],
        check=True,
        capture_output=True,
        text=True,
    )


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

    @NEEDS_PROC
    def test_kills_only_processes_launched_by_this_run(self):
        mine = _spawn_sleeper(primus_run_id())
        other_run = _spawn_sleeper("0" * 32)
        untagged = _spawn_sleeper()
        self.addCleanup(lambda: [p.kill() or p.wait() for p in (mine, other_run, untagged)])

        result = _run_sweep()

        self.assertEqual(mine.wait(timeout=5), -9)
        self.assertIsNone(other_run.poll())
        self.assertIsNone(untagged.poll())
        self.assertNotIn(INCOMPLETE_MARKER, result.stdout)

    @NEEDS_PROC
    def test_sweep_succeeds_quietly_when_nothing_is_running(self):
        result = _run_sweep()

        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    @NEEDS_PROC
    def test_kills_workers_forked_while_the_sweep_is_running(self):
        spawner = subprocess.Popen(
            ["bash", "-c", "while true; do sleep 60 & sleep 0.02; done"],
            env=_tagged_env(primus_run_id()),
        )
        self.addCleanup(lambda: spawner.kill() or spawner.wait())
        self.addCleanup(_run_sweep)

        result = _run_sweep()

        self.assertEqual(spawner.wait(timeout=5), -9)
        self.assertNotIn(INCOMPLETE_MARKER, result.stdout)
        leftover = subprocess.run(
            ["bash", "-c", f"grep -lsaxzF '{RUN_ID_ENV}={primus_run_id()}' /proc/[0-9]*/environ"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(leftover.stdout.strip(), "")

    @NEEDS_PROC
    def test_reports_pids_that_survive_every_attempt(self):
        survivor = _spawn_sleeper(primus_run_id())
        self.addCleanup(lambda: survivor.kill() or survivor.wait())

        with (
            patch.object(primus_cleanup, "_SWEEP_ATTEMPTS", 2),
            patch.object(primus_cleanup, "_SETTLE_SEC", 0.1),
        ):
            result = _run_sweep(prefix="kill() { :; }; ")

        self.assertIn(f"{INCOMPLETE_MARKER}{survivor.pid}", result.stdout)
        self.assertIsNone(survivor.poll())


def _ok(output=""):
    return {"output": output, "exit_code": 0}


class TestCleanupPrimusProcesses(unittest.TestCase):
    def test_runs_sweep_on_every_host_with_detailed_results_and_a_bounded_timeout(self):
        handle = MagicMock()
        handle.exec.return_value = {"node0": _ok(), "node1": _ok()}
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        handle.exec.assert_called_once_with(build_primus_cleanup_command(), timeout=60, detailed=True)
        warn.assert_not_called()

    def test_raised_failure_is_reported_not_raised(self):
        handle = MagicMock()
        handle.exec.side_effect = RuntimeError("ssh down")
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        warn.assert_called_once()
        self.assertIn("ssh down", warn.call_args[0][0])

    def test_node_that_failed_is_reported_by_name_without_hiding_the_others(self):
        handle = MagicMock()
        handle.exec.return_value = {
            "node0": _ok(),
            "node1": {"output": "Connection reset by peer\n", "exit_code": -1},
            "node2": {"output": "boom", "exit_code": 2},
        }
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        messages = [call[0][0] for call in warn.call_args_list]
        self.assertEqual(len(messages), 2)
        self.assertIn("node1", messages[0])
        self.assertIn("Connection reset by peer", messages[0])
        self.assertIn("node2", messages[1])

    def test_unreachable_node_is_reported(self):
        handle = MagicMock()
        handle.exec.return_value = {"node0": {"output": UNREACHABLE_MARKER, "exit_code": -1}}
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        warn.assert_called_once()
        self.assertIn("node0", warn.call_args[0][0])

    def test_incomplete_cleanup_is_reported_per_host(self):
        handle = MagicMock()
        handle.exec.return_value = {
            "node0": _ok(),
            "node1": _ok(f"noise\n{INCOMPLETE_MARKER}4242 4243\n"),
        }
        warn = MagicMock()

        cleanup_primus_processes(handle, warn)

        warn.assert_called_once()
        message = warn.call_args[0][0]
        self.assertIn("node1", message)
        self.assertIn("4242 4243", message)
        self.assertNotIn("node0", message)


if __name__ == "__main__":
    unittest.main()
