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
    EXIT_MARKER,
    REMOTE_TIMEOUT_MARKER,
    RUN_TAG_ENV,
    SSH_TIMEOUT_MARKER,
    SURVIVORS_MARKER,
    bounded_run,
    build_cleanup_command,
    cleanup_run,
    exit_reason,
    launcher_exit_code,
    new_run_id,
    remote_limit_sec,
    run_tag_export,
    survivors,
    timed_out,
    timeout_reason,
)
from cvs.unittests.support import skip_unless_shell_tools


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


@skip_unless_shell_tools("bash", "timeout", "date", "sleep")
class TestBoundedRun(unittest.TestCase):
    def test_nonzero_exit_keeps_status_and_prints_exit_marker_only(self):
        proc = _run_bounded("bash -c 'exit 3'", 600)
        self.assertEqual(proc.returncode, 3)
        self.assertIn(EXIT_MARKER + "=3", proc.stdout)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_passing_command_returns_zero_and_prints_no_marker(self):
        proc = _run_bounded('true', 600)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn(EXIT_MARKER, proc.stdout)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_exit_marker_survives_output_without_a_trailing_newline(self):
        proc = _run_bounded("bash -c 'printf status=OK; exit 5'", 600)
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(launcher_exit_code(proc.stdout), 5)
        self.assertIn("status=OK", proc.stdout)

    def test_exit_marker_stands_on_its_own_line(self):
        for output in ("printf status=OK", 'printf "status=OK\\n"', "true"):
            with self.subTest(output=output):
                proc = _run_bounded("bash -c '%s; exit 5'" % output, 600)
                lines = proc.stdout.splitlines()
                self.assertIn("%s=5" % EXIT_MARKER, lines)

    def test_output_then_nonzero_exit_reports_both(self):
        proc = _run_bounded("bash -c 'echo status=OK; exit 5'", 600)
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(launcher_exit_code(proc.stdout), 5)
        self.assertIn("status=OK", proc.stdout)

    def test_slow_command_is_stopped_and_marked(self):
        proc = _run_bounded('sleep 60', 2)
        self.assertEqual(proc.returncode, 124)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)
        self.assertEqual(launcher_exit_code(proc.stdout), 124)

    def test_kill_before_the_limit_is_not_a_timeout(self):
        proc = _run_bounded("bash -c 'kill -9 $$'", 600)
        self.assertEqual(proc.returncode, 137)
        self.assertEqual(launcher_exit_code(proc.stdout), 137)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_exit_124_before_the_limit_is_not_a_timeout(self):
        proc = _run_bounded("bash -c 'exit 124'", 600)
        self.assertEqual(launcher_exit_code(proc.stdout), 124)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_command_that_ignores_term_is_killed_and_marked(self):
        proc = _run_bounded("bash -c 'trap \"\" TERM; sleep 60'", 2)
        self.assertEqual(proc.returncode, 137)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    def test_output_before_the_limit_is_kept(self):
        proc = _run_bounded("bash -c 'echo partial-result; sleep 60'", 2)
        self.assertIn("partial-result", proc.stdout)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)

    @skip_unless_shell_tools("pgrep")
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


class TestLauncherExitCode(unittest.TestCase):
    def test_reads_the_reported_status(self):
        self.assertEqual(launcher_exit_code("out\n%s=2\nmore\n" % EXIT_MARKER), 2)

    def test_no_marker_means_no_status(self):
        self.assertIsNone(launcher_exit_code("status=OK\n"))

    def test_zero_is_not_a_failure(self):
        self.assertIsNone(launcher_exit_code("%s=0\n" % EXIT_MARKER))

    def test_marker_must_stand_alone_on_its_line(self):
        self.assertIsNone(launcher_exit_code("echo %s=2 was printed\n" % EXIT_MARKER))

    def test_reason_names_the_status(self):
        self.assertIn("status 7", exit_reason(7))
        self.assertNotIn("signal", exit_reason(7))

    def test_reason_names_the_signal_for_a_killed_launcher(self):
        reason = exit_reason(137)
        self.assertIn("status 137", reason)
        self.assertIn("signal 9", reason)
        self.assertNotIn("timed out", reason)


@skip_unless_shell_tools("bash", "grep", "sed", "tr", "sleep", needs_proc=True)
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

    def _run_cleanup(self, run_id, **kwargs):
        return subprocess.run(
            ["bash", "-c", build_cleanup_command(run_id, grace_sec=0, **kwargs)],
            capture_output=True,
            text=True,
            check=True,
        )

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

    def test_rescans_and_kills_workers_forked_while_cleaning_up(self):
        run_id = uuid.uuid4().hex
        env = dict(os.environ)
        env[RUN_TAG_ENV] = run_id
        spawner = subprocess.Popen(
            ["bash", "-c", "while true; do sleep 300 & sleep 0.05; done"],
            env=env,
            start_new_session=True,
        )
        self.addCleanup(spawner.wait)
        self.addCleanup(spawner.kill)
        out = self._run_cleanup(run_id).stdout
        spawner.wait()
        self.assertNotIn(SURVIVORS_MARKER, out)
        remaining = subprocess.run(
            ["bash", "-c", build_cleanup_command(run_id, grace_sec=0, max_attempts=0)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(survivors(remaining), [])

    def test_reports_pids_still_tagged_when_attempts_run_out(self):
        run_id = uuid.uuid4().hex
        worker = self._spawn(tag=run_id)
        out = self._run_cleanup(run_id, max_attempts=0).stdout
        self.assertEqual(survivors(out), [str(worker.pid)])
        self.assertIsNone(worker.poll())

    def test_reports_nothing_when_everything_was_killed(self):
        run_id = uuid.uuid4().hex
        self._spawn(tag=run_id)
        self.assertNotIn(SURVIVORS_MARKER, self._run_cleanup(run_id).stdout)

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


class TestSurvivors(unittest.TestCase):
    def test_reads_the_pid_list(self):
        self.assertEqual(survivors("noise\n%s=12 34\n" % SURVIVORS_MARKER), ["12", "34"])

    def test_no_marker_means_no_survivors(self):
        self.assertEqual(survivors(""), [])
        self.assertEqual(survivors("done\n"), [])

    def test_marker_must_stand_alone_on_its_line(self):
        self.assertEqual(survivors("echo %s=12\n" % SURVIVORS_MARKER), [])


def _cleanup_result(output="", exit_code=0):
    return {"output": output, "exit_code": exit_code}


class TestCleanupRun(unittest.TestCase):
    def _orch(self, result):
        orch = MagicMock()
        orch.exec_on_host_isolated.return_value = result
        return orch

    def test_runs_on_the_host_through_a_handle_of_its_own_for_the_given_hosts(self):
        hosts = ["node0", "node1"]
        orch = self._orch({host: _cleanup_result() for host in hosts})
        cleanup_run(orch, hosts, "run123", MagicMock())

        orch.exec.assert_not_called()
        orch.exec_on_host.assert_not_called()
        orch.exec_on_host_isolated.assert_called_once()
        kwargs = orch.exec_on_host_isolated.call_args.kwargs
        self.assertEqual(kwargs["hosts"], hosts)
        self.assertEqual(kwargs["timeout"], CLEANUP_TIMEOUT_SEC)
        self.assertIs(kwargs["detailed"], True)
        self.assertIn(f"{RUN_TAG_ENV}=run123", orch.exec_on_host_isolated.call_args.args[0])

    def test_survivors_are_logged_per_node(self):
        orch = self._orch(
            {
                "node0": _cleanup_result("%s=123 456\n" % SURVIVORS_MARKER),
                "node1": _cleanup_result(),
            }
        )
        log_warning = MagicMock()

        cleanup_run(orch, ["node0", "node1"], "run123", log_warning)

        log_warning.assert_called_once()
        message = log_warning.call_args.args[0]
        self.assertIn("node0", message)
        self.assertIn("123 456", message)
        self.assertNotIn("node1", message)

    def test_clean_nodes_log_nothing(self):
        orch = self._orch({"node0": _cleanup_result(), "node1": _cleanup_result("\n")})
        log_warning = MagicMock()

        cleanup_run(orch, ["node0", "node1"], "run123", log_warning)

        log_warning.assert_not_called()

    def test_node_with_no_result_is_warned_about(self):
        orch = self._orch({"node0": _cleanup_result()})
        log_warning = MagicMock()

        cleanup_run(orch, ["node0", "node1"], "run123", log_warning)

        log_warning.assert_called_once()
        self.assertIn("node1", log_warning.call_args.args[0])
        self.assertIn("no result", log_warning.call_args.args[0])

    def test_unreachable_node_is_warned_about_with_its_output(self):
        orch = self._orch(
            {
                "node0": _cleanup_result(),
                "node1": _cleanup_result("ABORT: Host Unreachable Error", exit_code=-1),
            }
        )
        log_warning = MagicMock()

        cleanup_run(orch, ["node0", "node1"], "run123", log_warning)

        log_warning.assert_called_once()
        message = log_warning.call_args.args[0]
        self.assertIn("node1", message)
        self.assertIn("exit -1", message)
        self.assertIn("Host Unreachable", message)
        self.assertNotIn("node0", message)

    def test_nonzero_exit_without_output_is_warned_about(self):
        orch = self._orch({"node0": _cleanup_result("", exit_code=2)})
        log_warning = MagicMock()

        cleanup_run(orch, ["node0"], "run123", log_warning)

        self.assertIn("exit 2", log_warning.call_args.args[0])
        self.assertIn("no output", log_warning.call_args.args[0])

    def test_failed_node_and_survivors_are_both_reported(self):
        orch = self._orch({"node0": _cleanup_result("%s=9\n" % SURVIVORS_MARKER, exit_code=1)})
        log_warning = MagicMock()

        cleanup_run(orch, ["node0"], "run123", log_warning)

        messages = [call.args[0] for call in log_warning.call_args_list]
        self.assertEqual(len(messages), 2)
        self.assertTrue(any("exit 1" in message for message in messages))
        self.assertTrue(any("pids 9" in message for message in messages))

    def test_results_that_are_not_per_node_dicts_are_warned_about(self):
        for result in (None, {}, "oops"):
            with self.subTest(result=result):
                log_warning = MagicMock()

                cleanup_run(self._orch(result), ["node0"], "run123", log_warning)

                log_warning.assert_called_once()
                self.assertIn("node0", log_warning.call_args.args[0])

    def test_failure_is_logged_not_raised(self):
        orch = MagicMock()
        orch.exec_on_host_isolated.side_effect = RuntimeError("unreachable")
        log_warning = MagicMock()

        cleanup_run(orch, ["node0"], "run123", log_warning)

        self.assertIn("process cleanup failed", log_warning.call_args.args[0])
        self.assertIn("unreachable", log_warning.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
