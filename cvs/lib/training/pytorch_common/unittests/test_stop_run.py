"""Unit tests for the container-side process stopper.

The process table is a directory of ``<pid>/environ`` files and the signals go to an injected
``kill``, so no real process is started or signalled.
"""

import os
import shutil
import signal
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest import mock

from cvs.lib.training.pytorch_common import stop_run

VARIABLE = "CVS_PTV_RUN_ID"


class _ProcessTable:
    """A fake /proc whose processes disappear when a chosen signal reaches them."""

    def __init__(self, root, dies_on=()):
        self.root = Path(root)
        self.dies_on = set(dies_on)
        self.signals = []
        self.sleeps = []

    def add(self, pid, environment):
        directory = self.root / str(pid)
        directory.mkdir()
        (directory / "environ").write_bytes(
            b"".join(f"{key}={value}".encode() + b"\0" for key, value in environment.items())
        )

    def kill(self, pid, sig):
        self.signals.append((pid, sig))
        if sig in self.dies_on:
            shutil.rmtree(self.root / str(pid), ignore_errors=True)

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def stop(self, run_id):
        return stop_run.stop(
            VARIABLE, run_id, proc_root=str(self.root), signaller=FakeSignaller(self), sleep=self.sleep
        )


class FakeSignaller:
    """Pins a pid by its directory and signals through the table, like a pidfd would."""

    def __init__(self, table, signal_fn=None):
        self.table = table
        self.signal_fn = signal_fn or table.kill

    def pin(self, pid):
        return pid if (self.table.root / str(pid)).exists() else None

    def signal(self, token, sig):
        self.signal_fn(token, sig)

    def release(self, token):
        pass


class _TableTestCase(unittest.TestCase):
    def make_table(self, dies_on=()):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        return _ProcessTable(directory, dies_on)


class TestOwnedPids(_TableTestCase):
    def test_matches_only_the_exact_run_id_in_the_named_variable(self):
        table = self.make_table()
        table.add(101, {VARIABLE: "run-a", "PATH": "/bin"})
        table.add(102, {VARIABLE: "run-b"})
        table.add(103, {VARIABLE: "run-a-extra"})
        table.add(104, {"OTHER_VARIABLE": "run-a"})
        table.add(105, {"PATH": "/bin"})
        self.assertEqual(stop_run.owned_pids(VARIABLE, "run-a", str(table.root)), [101])

    def test_every_process_carrying_the_id_is_owned(self):
        table = self.make_table()
        table.add(201, {VARIABLE: "run-a"})
        table.add(202, {VARIABLE: "run-a"})
        self.assertEqual(sorted(stop_run.owned_pids(VARIABLE, "run-a", str(table.root))), [201, 202])

    def test_the_stopper_never_matches_itself(self):
        table = self.make_table()
        table.add(os.getpid(), {VARIABLE: "run-a"})
        self.assertEqual(stop_run.owned_pids(VARIABLE, "run-a", str(table.root)), [])

    def test_entries_that_are_not_readable_processes_are_skipped(self):
        table = self.make_table()
        (table.root / "self").mkdir()
        (table.root / "cpuinfo").write_text("not a process")
        (table.root / "301").mkdir()
        table.add(302, {VARIABLE: "run-a"})
        self.assertEqual(stop_run.owned_pids(VARIABLE, "run-a", str(table.root)), [302])


class TestStop(_TableTestCase):
    def test_nothing_to_stop_sends_no_signal(self):
        table = self.make_table()
        table.add(401, {VARIABLE: "other-run"})
        self.assertTrue(table.stop("run-a"))
        self.assertEqual(table.signals, [])
        self.assertEqual(table.sleeps, [])

    def test_a_process_that_exits_on_term_is_not_killed(self):
        table = self.make_table(dies_on={signal.SIGTERM})
        table.add(501, {VARIABLE: "run-a"})
        self.assertTrue(table.stop("run-a"))
        self.assertEqual(table.signals, [(501, signal.SIGTERM)])
        self.assertEqual(table.sleeps, [])

    def test_only_this_runs_processes_are_signalled(self):
        table = self.make_table(dies_on={signal.SIGTERM})
        table.add(601, {VARIABLE: "run-a"})
        table.add(602, {VARIABLE: "run-b"})
        table.add(603, {"PATH": "/bin"})
        self.assertTrue(table.stop("run-a"))
        self.assertEqual(table.signals, [(601, signal.SIGTERM)])
        self.assertTrue((table.root / "602").exists())
        self.assertTrue((table.root / "603").exists())

    def test_a_process_that_ignores_term_is_killed_after_the_wait(self):
        table = self.make_table(dies_on={signal.SIGKILL})
        table.add(701, {VARIABLE: "run-a"})
        self.assertTrue(table.stop("run-a"))
        self.assertEqual(table.signals, [(701, signal.SIGTERM), (701, signal.SIGKILL)])
        self.assertEqual(table.sleeps, [stop_run.POLL_INTERVAL_S] * stop_run.POLLS_PER_SIGNAL)

    def test_a_process_that_survives_kill_is_reported(self):
        table = self.make_table()
        table.add(801, {VARIABLE: "run-a"})
        self.assertFalse(table.stop("run-a"))
        self.assertEqual(table.signals, [(801, signal.SIGTERM), (801, signal.SIGKILL)])
        self.assertEqual(len(table.sleeps), 2 * stop_run.POLLS_PER_SIGNAL)

    def test_a_process_that_exits_before_the_signal_arrives_is_not_an_error(self):
        table = self.make_table()
        table.add(901, {VARIABLE: "run-a"})

        def gone(pid, sig):
            shutil.rmtree(table.root / str(pid))
            raise ProcessLookupError(pid)

        signaller = FakeSignaller(table, signal_fn=gone)
        self.assertTrue(
            stop_run.stop(VARIABLE, "run-a", proc_root=str(table.root), signaller=signaller, sleep=table.sleep)
        )

    def test_a_pid_reused_between_the_check_and_the_signal_is_not_signalled(self):
        table = self.make_table()
        table.add(1001, {VARIABLE: "run-a"})

        class Reused(FakeSignaller):
            def pin(self, pid):
                token = super().pin(pid)
                # Another process takes the pid after the first look, before the check.
                (table.root / str(pid) / "environ").write_bytes(f"{VARIABLE}=unrelated".encode() + b"\0")
                return token

        self.assertTrue(
            stop_run.stop(VARIABLE, "run-a", proc_root=str(table.root), signaller=Reused(table), sleep=table.sleep)
        )
        self.assertEqual(table.signals, [])


class TestMain(unittest.TestCase):
    def test_exit_status_follows_whether_every_process_stopped(self):
        with mock.patch.object(stop_run, "stop", return_value=True) as stop:
            self.assertEqual(stop_run.main(["-c", VARIABLE, "run-a"]), 0)
        stop.assert_called_once_with(VARIABLE, "run-a")
        with mock.patch.object(stop_run, "stop", return_value=False):
            with mock.patch.object(stop_run, "owned_pids", return_value=[7]):
                with mock.patch("sys.stdout", new_callable=StringIO) as out:
                    self.assertEqual(stop_run.main(["-c", VARIABLE, "run-a"]), 1)
        self.assertIn("run-a", out.getvalue())
        self.assertIn("[7]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
