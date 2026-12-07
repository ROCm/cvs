"""Unit tests for the Primus process sweep shared by the Node Smoke tiers.

The sweep is a shell command.  It is run here against a fake process tree in a
temporary directory with ``kill`` replaced by a shell function, so no real process
is started or signalled and the result does not depend on scheduling.
"""

import os
import shutil
import subprocess
import sys
import tempfile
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


SWEEP_TOOLS = ("bash", "grep", "sed", "seq")
NEEDS_SWEEP_TOOLS = unittest.skipUnless(
    all(shutil.which(tool) for tool in SWEEP_TOOLS), f"needs {', '.join(SWEEP_TOOLS)} on PATH"
)


class FakeProcTree:
    """A directory laid out like /proc: ``<pid>/environ`` holds NUL-separated entries."""

    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="fake_proc_")
        self.kill_log = os.path.join(self.root, "kill.log")

    def add(self, pid, *entries):
        os.makedirs(os.path.join(self.root, str(pid)), exist_ok=True)
        with open(os.path.join(self.root, str(pid), "environ"), "wb") as handle:
            handle.write(b"".join(entry.encode() + b"\0" for entry in entries))

    def remove(self, pid):
        shutil.rmtree(os.path.join(self.root, str(pid)), ignore_errors=True)

    def pids(self):
        return sorted(int(name) for name in os.listdir(self.root) if name.isdigit())

    def killed(self):
        if not os.path.exists(self.kill_log):
            return []
        with open(self.kill_log) as handle:
            return [line.split() for line in handle.read().splitlines()]

    def run_sweep(self, kill_function, extra_env=None):
        """Run the sweep with ``kill`` replaced by ``kill_function`` (shell source)."""
        env = {"PATH": os.environ.get("PATH", ""), "FAKE_PROC": self.root, "KILL_LOG": self.kill_log}
        env.update(extra_env or {})
        with patch.object(primus_cleanup, "_SETTLE_SEC", 0):
            command = build_primus_cleanup_command(proc_root=self.root)
        return subprocess.run(
            ["bash", "-c", f"{kill_function}\n{command}"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)


# Logs the PIDs it is asked to kill and makes them disappear, as a SIGKILL would.
KILL_REMOVES_PROCESS = r"""
kill() {
  shift
  echo "$@" >> "$KILL_LOG"
  for pid in "$@"; do rm -rf "$FAKE_PROC/$pid"; done
}
"""

# Same, and the first kill also lets the launcher fork one more tagged worker (PID 900)
# that was not in the list just scanned.
KILL_WHILE_LAUNCHER_FORKS = r"""
kill() {
  shift
  echo "$@" >> "$KILL_LOG"
  for pid in "$@"; do rm -rf "$FAKE_PROC/$pid"; done
  if [ ! -e "$FAKE_PROC/.forked" ]; then
    touch "$FAKE_PROC/.forked"
    mkdir "$FAKE_PROC/900"
    printf '%s\0' "$FORKED_ENTRY" > "$FAKE_PROC/900/environ"
  fi
}
"""

KILL_DOES_NOTHING = r"""
kill() { shift; echo "$@" >> "$KILL_LOG"; }
"""


def _mine():
    return f"{RUN_ID_ENV}={primus_run_id()}"


class TestRunId(unittest.TestCase):
    def test_run_id_is_stable_within_a_run_and_unique_looking(self):
        self.assertEqual(primus_run_id(), primus_run_id())
        self.assertRegex(primus_run_id(), r"^[0-9a-f]{32}$")

    def test_export_tags_launch_with_run_id(self):
        self.assertEqual(primus_run_env_export(), f"export {RUN_ID_ENV}={primus_run_id()}")


class TestBuildPrimusCleanupCommand(unittest.TestCase):
    def test_matches_on_this_runs_environment_entry_only(self):
        cmd = build_primus_cleanup_command()
        self.assertIn(_mine(), cmd)
        self.assertIn("/proc/[0-9]*/environ", cmd)
        self.assertNotIn("pkill", cmd)
        self.assertTrue(cmd.endswith("; true"))

    def test_scan_root_is_configurable(self):
        self.assertIn("/some/root/[0-9]*/environ", build_primus_cleanup_command(proc_root="/some/root"))


@NEEDS_SWEEP_TOOLS
class TestSweepAgainstFakeProcessTree(unittest.TestCase):
    def setUp(self):
        self.tree = FakeProcTree()
        self.addCleanup(self.tree.cleanup)

    def test_kills_only_processes_launched_by_this_run(self):
        self.tree.add(100, "PATH=/bin", _mine())
        self.tree.add(101, "PATH=/bin", f"{RUN_ID_ENV}={'0' * 32}")
        self.tree.add(102, "PATH=/bin")
        self.tree.add(103, f"{RUN_ID_ENV}={primus_run_id()}extra")
        self.tree.add(104, f"X{RUN_ID_ENV}={primus_run_id()}")

        result = self.tree.run_sweep(KILL_REMOVES_PROCESS)

        self.assertEqual(self.tree.killed(), [["100"]])
        self.assertEqual(self.tree.pids(), [101, 102, 103, 104])
        self.assertNotIn(INCOMPLETE_MARKER, result.stdout)

    def test_kills_every_tagged_process_in_one_pass(self):
        for pid in (10, 11, 12):
            self.tree.add(pid, _mine())
        self.tree.add(13, "PATH=/bin")

        self.tree.run_sweep(KILL_REMOVES_PROCESS)

        self.assertEqual(self.tree.killed(), [["10", "11", "12"]])
        self.assertEqual(self.tree.pids(), [13])

    def test_quiet_and_signals_nothing_when_nothing_is_tagged(self):
        self.tree.add(102, "PATH=/bin")

        result = self.tree.run_sweep(KILL_REMOVES_PROCESS)

        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")
        self.assertEqual(self.tree.killed(), [])

    def test_ignores_entries_that_are_not_process_directories(self):
        self.tree.add(100, _mine())
        os.makedirs(os.path.join(self.tree.root, "self"))
        with open(os.path.join(self.tree.root, "self", "environ"), "wb") as handle:
            handle.write(_mine().encode() + b"\0")

        self.tree.run_sweep(KILL_REMOVES_PROCESS)

        self.assertEqual(self.tree.killed(), [["100"]])

    def test_rescans_and_kills_a_worker_forked_during_the_sweep(self):
        self.tree.add(100, _mine())

        result = self.tree.run_sweep(KILL_WHILE_LAUNCHER_FORKS, extra_env={"FORKED_ENTRY": _mine()})

        self.assertEqual(self.tree.killed(), [["100"], ["900"]])
        self.assertEqual(self.tree.pids(), [])
        self.assertNotIn(INCOMPLETE_MARKER, result.stdout)

    def test_reports_pids_that_survive_every_attempt(self):
        self.tree.add(100, _mine())
        self.tree.add(101, _mine())

        with patch.object(primus_cleanup, "_SWEEP_ATTEMPTS", 2):
            result = self.tree.run_sweep(KILL_DOES_NOTHING)

        self.assertEqual(self.tree.killed(), [["100", "101"], ["100", "101"]])
        self.assertIn(f"{INCOMPLETE_MARKER}100 101", result.stdout)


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
