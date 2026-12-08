"""Unit tests for the launch scaffolding shared by the Node Smoke tiers."""

import os
import signal
import subprocess
import sys
import unittest
import uuid
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.remote_run import (
    CLEANUP_TIMEOUT_SEC,
    REMOTE_EXIT_TRAP,
    REMOTE_TIMEOUT_MARKER,
    RUN_TAG_ENV,
    SSH_TIMEOUT_MARKER,
    bounded_run,
    build_cleanup_command,
    cleanup_run,
    new_run_id,
    remote_limit_sec,
    run_tag_export,
    timed_out,
    timeout_reason,
    with_exit_trap,
)


def _run_in_new_session(script):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False, start_new_session=True)


def _run_bounded(command, ssh_timeout):
    return _run_in_new_session(bounded_run(command, ssh_timeout) + "; exit $rc")


class TestRunTag(unittest.TestCase):
    def test_run_ids_are_unique_and_shell_safe(self):
        first, second = new_run_id(), new_run_id()
        self.assertNotEqual(first, second)
        self.assertRegex(first, r"^[0-9a-f]{32}$")

    def test_export_line_carries_the_id(self):
        self.assertEqual(run_tag_export("abc"), f"export {RUN_TAG_ENV}=abc")

    def test_export_line_quotes_unsafe_ids(self):
        self.assertEqual(run_tag_export("a b"), f"export {RUN_TAG_ENV}='a b'")


class TestExitTrap(unittest.TestCase):
    def test_trap_prefixes_the_command(self):
        self.assertEqual(with_exit_trap("true"), f"{REMOTE_EXIT_TRAP}; true")

    def test_exit_trap_keeps_exit_status_and_kills_process_group(self):
        proc = _run_in_new_session(f"{REMOTE_EXIT_TRAP}; sleep 30 & exit 7")
        self.assertEqual(proc.returncode, 7)

    def test_exit_trap_lets_children_die_on_term(self):
        proc = _run_in_new_session(f"{REMOTE_EXIT_TRAP}; sleep 30 & pid=$!; kill -TERM $pid; wait $pid; echo $?")
        self.assertEqual(proc.stdout.strip(), "143")


class TestRemoteLimit(unittest.TestCase):
    def test_leaves_margin_under_the_ssh_timeout(self):
        self.assertEqual(remote_limit_sec(600), 590)
        self.assertEqual(remote_limit_sec(300), 290)

    def test_short_timeouts_keep_half_the_budget(self):
        self.assertEqual(remote_limit_sec(16), 8)
        self.assertEqual(remote_limit_sec(20), 10)

    def test_never_below_one_second(self):
        self.assertEqual(remote_limit_sec(1), 1)
        self.assertEqual(remote_limit_sec(0), 1)


class TestBoundedRun(unittest.TestCase):
    def test_fast_command_keeps_status_and_prints_no_marker(self):
        proc = _run_bounded("bash -c 'exit 3'", 600)
        self.assertEqual(proc.returncode, 3)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_passing_command_returns_zero(self):
        proc = _run_bounded('true', 600)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_slow_command_is_stopped_and_marked(self):
        proc = _run_bounded('sleep 60', 2)
        self.assertEqual(proc.returncode, 124)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_output_before_the_limit_is_kept(self):
        proc = _run_bounded("bash -c 'echo partial-result; sleep 60'", 2)
        self.assertIn("partial-result", proc.stdout)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_stops_descendants_of_the_command(self):
        duration = "71.%d" % (uuid.uuid4().int % 10**9)
        command = "bash -c 'sleep %s & wait'" % duration
        proc = _run_bounded(command, 2)
        self.assertEqual(proc.returncode, 124)
        survivors = subprocess.run(["pgrep", "-f", "sleep " + duration], capture_output=True, check=False)
        self.assertNotEqual(survivors.returncode, 0)


class TestTimedOut(unittest.TestCase):
    def test_either_marker_counts(self):
        self.assertTrue(timed_out(f"out\n{REMOTE_TIMEOUT_MARKER}\n"))
        self.assertTrue(timed_out(f"out\n{SSH_TIMEOUT_MARKER}: node0"))

    def test_plain_output_does_not(self):
        self.assertFalse(timed_out("status=OK\n"))

    def test_reason_names_the_setting_to_raise(self):
        self.assertIn("node_smoke_tier3.ssh_timeout", timeout_reason("node_smoke_tier3"))


class TestCleanupCommand(unittest.TestCase):
    def _spawn(self, tag=None, name="sleep"):
        env = dict(os.environ)
        env.pop(RUN_TAG_ENV, None)
        if tag is not None:
            env[RUN_TAG_ENV] = tag
        proc = subprocess.Popen(
            ["bash", "-c", f"exec -a {name} sleep 300"],
            env=env,
            start_new_session=True,
        )
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def _run_cleanup(self, run_id):
        subprocess.run(["bash", "-c", build_cleanup_command(run_id, grace_sec=0)], check=True)

    def test_kills_tagged_process_whatever_its_command_line(self):
        run_id = uuid.uuid4().hex
        worker = self._spawn(tag=run_id, name="spawn_worker")
        self._run_cleanup(run_id)
        self.assertIn(worker.wait(), (-signal.SIGTERM, -signal.SIGKILL))

    def test_leaves_other_runs_and_untagged_processes_alone(self):
        run_id = uuid.uuid4().hex
        mine = self._spawn(tag=run_id)
        concurrent_run = self._spawn(tag=uuid.uuid4().hex, name="torchrun-preflight")
        untagged = self._spawn(name="primus-preflight")
        self._run_cleanup(run_id)
        mine.wait()
        self.assertIsNone(concurrent_run.poll())
        self.assertIsNone(untagged.poll())

    def test_tag_must_match_exactly(self):
        run_id = uuid.uuid4().hex
        longer = self._spawn(tag=run_id + "0")
        self._run_cleanup(run_id)
        self.assertIsNone(longer.poll())

    def test_cleanup_does_not_match_its_own_shell(self):
        run_id = uuid.uuid4().hex
        worker = self._spawn(tag=run_id)
        env = dict(os.environ)
        env.pop(RUN_TAG_ENV, None)
        script = build_cleanup_command(run_id, grace_sec=0) + "; echo cleanup-finished"
        proc = subprocess.run(
            ["bash", "-c", script, RUN_TAG_ENV + "=" + run_id],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        worker.wait()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), "cleanup-finished")

    def test_cleanup_with_nothing_to_kill_succeeds(self):
        self._run_cleanup(uuid.uuid4().hex)


class TestCleanupRun(unittest.TestCase):
    def test_runs_on_the_host_for_the_given_hosts(self):
        orch = MagicMock()
        cleanup_run(orch, ["node0", "node1"], "run123", MagicMock())

        orch.exec.assert_not_called()
        orch.exec_on_host.assert_called_once()
        self.assertEqual(orch.exec_on_host.call_args.kwargs["hosts"], ["node0", "node1"])
        self.assertEqual(orch.exec_on_host.call_args.kwargs["timeout"], CLEANUP_TIMEOUT_SEC)
        self.assertIn(f"{RUN_TAG_ENV}=run123", orch.exec_on_host.call_args.args[0])

    def test_failure_is_logged_not_raised(self):
        orch = MagicMock()
        orch.exec_on_host.side_effect = RuntimeError("unreachable")
        log_warning = MagicMock()

        cleanup_run(orch, ["node0"], "run123", log_warning)

        self.assertIn("process cleanup failed", log_warning.call_args.args[0])
        self.assertIn("unreachable", log_warning.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
