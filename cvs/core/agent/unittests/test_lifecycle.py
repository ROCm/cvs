import asyncio
import json
import os
import signal
import socket
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from cvs.core.agent import lifecycle, messages
from cvs.core.agent.http_agent import AgentFailure, AgentInfo
from cvs.unittests.support import TMP


def _send_sigterm(*_args):
    os.kill(os.getpid(), signal.SIGTERM)


def _unhandled_sigterm(_signum, _frame):
    raise AssertionError("SIGTERM reached the test process without the runner's handler")


_path_exists = Path.exists


def _misses_done(path):
    """Path.exists as an NFS client with a cached "not found" answers it for rank0.done."""
    return path.name != lifecycle.RANK0_DONE_FILENAME and _path_exists(path)


# Only lifecycle's own sleeps deliver the signal; a process-wide time.sleep patch would reach other threads.
SIGTERM_ON_SLEEP = SimpleNamespace(monotonic=time.monotonic, sleep=_send_sigterm)


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        scheduler = patch.dict(os.environ, {"CVS_SCHEDULER": "slurm"})
        scheduler.start()
        self.addCleanup(scheduler.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.agent_dir = Path(self.temp_dir.name)
        # A runner that fails to install its handler must fail the test, not end the whole unittest process.
        previous = signal.signal(signal.SIGTERM, _unhandled_sigterm)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _worker_runner(self):
        runner = lifecycle.WorkerRunner(MagicMock(agent_dir=self.agent_dir), 1, 2, "node02")
        runner._http_agent = MagicMock(host="worker1", stop_requested=threading.Event())
        return runner

    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(0, 1))
    @patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["rank0"])
    def test_rank0_publishes_rendezvous_and_secret(self, _hosts, _rank, mock_http_agent):
        http_agent = mock_http_agent.return_value
        http_agent.host = "rank0"
        http_agent.wait_until_ready.return_value = 9000
        runner = lifecycle.AgentRunner(MagicMock(agent_dir=self.agent_dir))
        self.addCleanup(runner.stop)
        runner.start()
        worker = lifecycle.WorkerRunner(MagicMock(agent_dir=self.agent_dir), 1, 1, "rank0")
        self.assertEqual(
            worker._read_rendezvous(),
            ("rank0", 9000, float(lifecycle.HEARTBEAT_INTERVAL_SECONDS)),
        )
        self.assertEqual(len((self.agent_dir / "secret").read_text(encoding="utf-8").strip()), 64)
        self.assertEqual(stat.S_IMODE((self.agent_dir / "secret").stat().st_mode), 0o600)
        runner.stop()
        self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())

    def test_http_agent_starts_and_registers_rank0(self):
        (self.agent_dir / messages.AUTH_TOKEN_FILENAME).write_text("token\n")
        agent = lifecycle.HttpAgentServer(self.agent_dir, rank=0, world_size=1, host="localhost", run_id="job-1")
        self.addCleanup(agent.stop)
        agent.start()
        self.assertEqual(agent.wait_until_ready(timeout=5), agent.port)
        self.assertIn(0, agent.wait_for_registrations(timeout=1))
        self.assertIn(0, agent.registered_agents())
        response = httpx.get(
            f"http://127.0.0.1:{agent.port}{messages.HEALTH_PATH}",
            headers={messages.AUTH_HEADER: f"{messages.AUTH_SCHEME} token"},
        )
        self.assertEqual(response.json()["run_id"], "job-1")

    @patch("cvs.core.agent.lifecycle.socket.socket")
    def test_http_agent_prefers_scheduler_hostname(self, mock_socket):
        mock_socket.return_value.getsockname.return_value = ("0.0.0.0", 9000)  # nosec B104 - mocked socket address; nothing binds
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1", "SLURM_NODENAME": "scheduler-host"}, clear=True):
            agent = lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2)
        self.addCleanup(agent.stop)
        self.assertEqual(agent.host, "scheduler-host")

    @patch("cvs.core.agent.lifecycle.socket.gethostname", return_value="os-hostname")
    @patch("cvs.core.agent.lifecycle.socket.socket")
    def test_http_agent_falls_back_to_os_hostname(self, mock_socket, _gethostname):
        mock_socket.return_value.getsockname.return_value = ("0.0.0.0", 9000)  # nosec B104 - mocked socket address; nothing binds
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1"}, clear=True):
            agent = lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2)
        self.addCleanup(agent.stop)
        self.assertEqual(agent.host, "os-hostname")

    def test_agent_runner_rejects_host_count_other_than_world_size(self):
        # One agent per node: more tasks than nodes, or fewer, both break the
        # rank-to-host mapping, and the error must not assume Slurm.
        for hosts, world_size in ((["node01", "node02"], 3), (["node01", "node02", "node03"], 2)):
            with self.subTest(hosts=len(hosts), world_size=world_size):
                with (
                    patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(0, world_size)),
                    patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=hosts),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        lifecycle.AgentRunner(MagicMock(agent_dir=self.agent_dir))
                message = str(ctx.exception)
                self.assertIn(f"{len(hosts)} hosts", message)
                self.assertIn(f"world size is {world_size}", message)
                self.assertNotIn("SLURM", message)

    @patch("cvs.core.agent.lifecycle.httpx.Client")
    def test_worker_registration_uses_bearer_token(self, mock_client_class):
        client = mock_client_class.return_value.__enter__.return_value
        self._worker_runner()._register("http://rank0:9000", "token", 9001)
        mock_client_class.assert_called_once_with(headers={"Authorization": "Bearer token"})
        self.assertTrue(client.post.call_args.args[0].endswith("/v1/register"))
        client.post.return_value.raise_for_status.assert_called_once()

    @patch("cvs.core.agent.lifecycle.httpx.Client")
    @patch("cvs.core.agent.lifecycle.time.sleep")
    @patch("cvs.core.agent.lifecycle.time.monotonic", return_value=0)
    def test_worker_registration_retries_transient_failure(self, _monotonic, mock_sleep, mock_client_class):
        client = mock_client_class.return_value.__enter__.return_value
        response = MagicMock()
        response.raise_for_status.side_effect = [
            httpx.HTTPStatusError("unavailable", request=MagicMock(), response=httpx.Response(503)),
            None,
        ]
        client.post.return_value = response

        self._worker_runner()._register("http://rank0:9000", "token", 9001)

        self.assertEqual(client.post.call_count, 2)
        mock_sleep.assert_called_once_with(lifecycle.POLL_INTERVAL_SECONDS)

    @patch("cvs.core.agent.lifecycle.httpx.Client")
    @patch("cvs.core.agent.lifecycle.time.sleep")
    @patch("cvs.core.agent.lifecycle.time.monotonic", return_value=0)
    def test_worker_registration_retries_connection_failure(self, _monotonic, mock_sleep, mock_client_class):
        client = mock_client_class.return_value.__enter__.return_value
        client.post.side_effect = [httpx.ConnectError("down", request=MagicMock()), MagicMock()]

        self._worker_runner()._register("http://rank0:9000", "token", 9001)

        self.assertEqual(client.post.call_count, 2)
        mock_sleep.assert_called_once_with(lifecycle.POLL_INTERVAL_SECONDS)

    @patch("cvs.core.agent.lifecycle.WorkerRunner._read_rendezvous", side_effect=[ValueError, ("rank0", 9000, 10)])
    @patch("cvs.core.agent.lifecycle.time.sleep")
    @patch("cvs.core.agent.lifecycle.time.monotonic", return_value=0)
    def test_rendezvous_retries_then_succeeds(self, _monotonic, mock_sleep, mock_rendezvous):
        (self.agent_dir / "secret").write_text("token\n")

        actual = self._worker_runner()._rendezvous(timeout=1)

        self.assertEqual(actual, ("rank0", 9000, 10, "token"))
        self.assertEqual(mock_rendezvous.call_count, 2)
        mock_sleep.assert_called_once_with(lifecycle.POLL_INTERVAL_SECONDS)

    @patch("cvs.core.agent.lifecycle.WorkerRunner._read_rendezvous", side_effect=FileNotFoundError)
    @patch("cvs.core.agent.lifecycle.time.sleep")
    @patch("cvs.core.agent.lifecycle.time.monotonic", side_effect=[0, 0, 1])
    def test_rendezvous_times_out(self, _monotonic, mock_sleep, _mock_rendezvous):
        with self.assertRaisesRegex(TimeoutError, "rank-0 rendezvous did not appear"):
            self._worker_runner()._rendezvous(timeout=1)
        mock_sleep.assert_called_once_with(lifecycle.POLL_INTERVAL_SECONDS)

    @patch.dict(os.environ, {lifecycle.AGENT_PORT_ENV: "8470"})
    @patch("cvs.core.agent.lifecycle.WorkerRunner._watch", return_value=0)
    @patch("cvs.core.agent.lifecycle.WorkerRunner._register")
    @patch("cvs.core.agent.lifecycle.WorkerRunner._rendezvous", return_value=("rank0", 9000, 10, "token"))
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(1, 2))
    @patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"])
    def test_worker_starts_registers_and_stops(
        self, _hosts, _rank, mock_http_agent, mock_rendezvous, mock_register, mock_watch
    ):
        http_agent = mock_http_agent.return_value
        http_agent.host = "node02"
        http_agent.wait_until_ready.return_value = 9001
        layout = MagicMock(agent_dir=self.agent_dir)
        runner = lifecycle.AgentRunner(layout)
        self.assertFalse(runner.is_rank0)
        status = runner.start()

        self.assertEqual(status, 0)
        mock_http_agent.assert_called_once_with(self.agent_dir, 1, 2, host="node02", run_id=layout.run_id, port=8470)
        mock_rendezvous.assert_called_once_with(lifecycle.BOOTSTRAP_TIMEOUT_SECONDS)
        mock_register.assert_called_once_with("http://rank0:9000", "token", 9001)
        mock_watch.assert_called_once_with(10, "http://rank0:9000", "token")
        http_agent.stop.assert_called_once()

    @patch("cvs.core.agent.lifecycle.ParallelHTTPClient.health", autospec=True, return_value={"rank0": False})
    def test_worker_watcher_stops_for_done_or_unreadable_folder(self, _health):
        runner = self._worker_runner()
        (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).write_text("\n")
        self.assertEqual(runner._watch(1, "http://rank0:9000", "token"), 0)
        (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).unlink()
        with patch("cvs.core.agent.lifecycle.os.listdir", side_effect=OSError("stale file handle")):
            self.assertEqual(runner._watch(0, "http://rank0:9000", "token"), 1)

    @patch("cvs.core.agent.lifecycle.ParallelHTTPClient.health", autospec=True)
    def test_worker_keeps_watching_while_rank0_answers(self, mock_health):
        mock_health.side_effect = [{"rank0": True}, {"rank0": False}]
        self.assertEqual(self._worker_runner()._watch(0, "http://rank0:9000", "token"), 1)
        self.assertEqual(mock_health.call_count, 2)
        client = mock_health.call_args.args[0]
        self.assertEqual((client._agent_urls, client._token), ({"rank0": "http://rank0:9000"}, "token"))

    @patch("cvs.core.agent.lifecycle.ParallelHTTPClient.health", autospec=True)
    def test_worker_asks_rank0_before_listing_the_folder(self, mock_health):
        async def rank0_finishes_first(_client):
            (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).write_text("\n")
            return {"rank0": False}

        mock_health.side_effect = rank0_finishes_first
        with patch.object(Path, "exists", _misses_done):
            self.assertEqual(self._worker_runner()._watch(0, "http://rank0:9000", "token"), 0)

    @patch("cvs.core.agent.lifecycle.Heartbeat")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.ParallelHTTPClient.shutdown", autospec=True)
    def test_rank0_stop_shuts_workers_down_before_rank0_done(self, mock_shutdown, mock_http_agent, mock_heartbeat):
        seen = {}

        done = self.agent_dir / lifecycle.RANK0_DONE_FILENAME

        async def record(client):
            seen["request"] = (client._agent_urls, client._token)
            seen["done"] = done.exists()
            seen["heartbeat stopped"] = mock_heartbeat.return_value.stop.called
            return {"node02": True}

        mock_shutdown.side_effect = record
        mock_heartbeat.return_value.stop.side_effect = lambda: seen.update({"done at heartbeat stop": done.exists()})
        http_agent = mock_http_agent.return_value
        http_agent.stop.side_effect = lambda: seen.update({"done at HTTP stop": done.exists()})
        http_agent.wait_until_ready.return_value = 9000
        http_agent.registered_agents.return_value = {0: AgentInfo("node01", 9000), 1: AgentInfo("node02", 9001)}
        runner = lifecycle.Rank0Runner(MagicMock(agent_dir=self.agent_dir), "node01", ["node01", "node02"])
        runner.start()
        token = lifecycle._read_file(self.agent_dir / messages.AUTH_TOKEN_FILENAME)
        runner.stop()

        self.assertEqual(
            seen,
            {
                "request": ({"node02": "http://node02:9001"}, token),
                "done": False,
                "heartbeat stopped": False,
                "done at heartbeat stop": True,
                "done at HTTP stop": True,
            },
        )
        mock_heartbeat.return_value.stop.assert_called_once()
        http_agent.stop.assert_called_once()

    @patch("cvs.core.agent.lifecycle.Heartbeat")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.ParallelHTTPClient.shutdown", autospec=True, side_effect=KeyboardInterrupt)
    def test_rank0_stop_writes_rank0_done_when_shutdown_request_is_cut_off(
        self, _shutdown, mock_http_agent, mock_heartbeat
    ):
        http_agent = mock_http_agent.return_value
        http_agent.wait_until_ready.return_value = 9000
        http_agent.registered_agents.return_value = {0: AgentInfo("node01", 9000), 1: AgentInfo("node02", 9001)}
        runner = lifecycle.Rank0Runner(MagicMock(agent_dir=self.agent_dir), "node01", ["node01", "node02"])
        runner.start()
        with self.assertRaises(KeyboardInterrupt):
            runner.stop()
        self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())
        mock_heartbeat.return_value.stop.assert_called_once()
        http_agent.stop.assert_called_once()

    @patch("cvs.core.agent.lifecycle.Rank0Runner._shutdown_workers")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(0, 2))
    @patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"])
    def test_rank0_asks_workers_to_stop_unless_sigterm_reached_them(
        self, _hosts, _rank, _http_agent, mock_shutdown_workers
    ):
        for sigterm, asked in ((False, 1), (True, 0)):
            with self.subTest(sigterm=sigterm):
                mock_shutdown_workers.reset_mock()
                runner = lifecycle.AgentRunner(MagicMock(agent_dir=self.agent_dir))
                runner.sigterm_received = sigterm
                runner.stop()
                self.assertEqual(mock_shutdown_workers.call_count, asked)
                self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())

    @patch("cvs.core.agent.lifecycle.HEARTBEAT_INTERVAL_SECONDS", 0.1)
    def test_worker_exits_0_when_its_view_misses_rank0_done(self):
        layout = MagicMock(agent_dir=self.agent_dir, run_id="job-1")
        rank0 = lifecycle.Rank0Runner(layout, "127.0.0.1", ["127.0.0.1", "127.0.0.1"])
        worker = lifecycle.WorkerRunner(layout, 1, 2, "127.0.0.1")
        status = []
        with patch.object(Path, "exists", _misses_done):
            rank0.start()
            self.addCleanup(rank0.stop)
            thread = threading.Thread(target=lambda: status.append(worker.start()))
            thread.start()
            rank0._http_agent.wait_for_registrations(timeout=10)
            rank0.stop()
            thread.join(timeout=10)
        self.assertEqual(status, [0])
        self.assertTrue(worker._http_agent.stop_requested.is_set())

    @patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(1, 2))
    @patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"])
    def test_invalid_agent_port_is_named(self, _hosts, _rank):
        for value in ("abc", "0", "-1", "65536", "8470.0"):
            with self.subTest(value=value), patch.dict(os.environ, {lifecycle.AGENT_PORT_ENV: value}):
                with self.assertRaises(RuntimeError) as ctx:
                    lifecycle.AgentRunner(MagicMock(agent_dir=self.agent_dir))
                self.assertIn(lifecycle.AGENT_PORT_ENV, str(ctx.exception))
                self.assertIn(repr(value), str(ctx.exception))
        for value, expected in (("", 0), ("  ", 0), ("1", 1), ("65535", 65535)):
            with self.subTest(value=value), patch.dict(os.environ, {lifecycle.AGENT_PORT_ENV: value}):
                self.assertEqual(lifecycle._agent_port(), expected)

    def test_bind_failure_names_port(self):
        with socket.socket() as holder:
            holder.bind(("0.0.0.0", 0))  # nosec B104 - occupies the port the agent binds on every interface
            holder.listen()
            port = holder.getsockname()[1]
            with self.assertRaises(RuntimeError) as ctx:
                lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2, host="node02", port=port)
        self.assertIn(f"port {port}", str(ctx.exception))
        self.assertIn("node02", str(ctx.exception))

    def test_http_agent_stop_terminates_running_processes(self):
        (self.agent_dir / messages.AUTH_TOKEN_FILENAME).write_text("token\n")
        agent = lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2, host="localhost")
        self.addCleanup(agent.stop)
        agent.start()
        agent.wait_until_ready(timeout=5)

        async def spawn():
            process = await asyncio.create_subprocess_exec("sleep", "30", start_new_session=True)
            await agent._app.state.process_registry.register("cmd-1", process)
            return process

        process = asyncio.run_coroutine_threadsafe(spawn(), agent._event_loop).result(timeout=5)
        self.addCleanup(lambda: process.returncode is None and os.killpg(process.pid, signal.SIGKILL))
        agent.stop()
        self.assertEqual(process.returncode, -signal.SIGTERM)
        self.assertFalse(agent._thread.is_alive())

    def test_worker_exits_0_on_shutdown(self):
        (self.agent_dir / messages.AUTH_TOKEN_FILENAME).write_text("token\n")
        agent = lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2, host="localhost")
        self.addCleanup(agent.stop)
        agent.start()
        port = agent.wait_until_ready(timeout=5)
        response = httpx.post(
            f"http://127.0.0.1:{port}{messages.SHUTDOWN_PATH}",
            headers={messages.AUTH_HEADER: f"{messages.AUTH_SCHEME} token"},
        )
        self.assertEqual(response.status_code, 200)
        runner = lifecycle.WorkerRunner(MagicMock(agent_dir=self.agent_dir), 1, 2, "localhost")
        runner._http_agent = agent

        self.assertEqual(runner._watch(0, "http://rank0:9000", "token"), 0)

    def _start_worker_runner(self, layout):
        with (
            patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(1, 2)),
            patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"]),
        ):
            runner = lifecycle.AgentRunner(layout)
        return runner.start()

    @patch("cvs.core.agent.lifecycle.time", SIGTERM_ON_SLEEP)
    @patch("cvs.core.agent.lifecycle.WorkerRunner._register")
    @patch("cvs.core.agent.lifecycle.WorkerRunner._rendezvous", return_value=("rank0", 9000, 10, "token"))
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_worker_sigterm_while_watching(self, mock_http_agent, _rendezvous, _register):
        http_agent = mock_http_agent.return_value
        http_agent.stop_requested = threading.Event()
        http_agent.wait_until_ready.return_value = 9001
        (self.agent_dir / lifecycle.RANK0_ALIVE_FILENAME).touch()

        self.assertEqual(self._start_worker_runner(MagicMock(agent_dir=self.agent_dir)), 0)

        self.assertTrue((self.agent_dir / "rank1.stopped").exists())
        http_agent.stop.assert_called_once()

    @patch("cvs.core.agent.lifecycle.time", SIGTERM_ON_SLEEP)
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_worker_sigterm_before_agent_starts(self, mock_http_agent):
        self.assertEqual(self._start_worker_runner(MagicMock(agent_dir=self.agent_dir)), 0)

        self.assertTrue((self.agent_dir / "rank1.stopped").exists())
        mock_http_agent.assert_not_called()

    @patch("cvs.core.agent.lifecycle.time", SIGTERM_ON_SLEEP)
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_worker_sigterm_survives_marker_failure(self, _http_agent):
        blocker = self.agent_dir / "not-a-directory"
        blocker.write_text("")
        with self.assertLogs("cvs.core.agent.lifecycle", "WARNING") as logs:
            status = self._start_worker_runner(MagicMock(agent_dir=blocker / "agent"))
        self.assertEqual(status, 0)
        self.assertIn("rank1.stopped", logs.output[0])

    @patch("cvs.core.agent.lifecycle.WorkerRunner._register")
    @patch("cvs.core.agent.lifecycle.WorkerRunner._rendezvous", return_value=("rank0", 9000, 10, "token"))
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_worker_ignores_sigterm_while_stopping(self, mock_http_agent, _rendezvous, _register):
        http_agent = mock_http_agent.return_value
        http_agent.stop_requested = threading.Event()
        http_agent.stop.side_effect = _send_sigterm
        (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).write_text("\n")
        try:
            status = self._start_worker_runner(MagicMock(agent_dir=self.agent_dir))
        except lifecycle.SigtermInterrupt:
            self.fail("SIGTERM during the worker's stop escaped")
        self.assertEqual(status, 0)
        self.assertEqual(list(self.agent_dir.glob("rank*.stopped")), [])

    def _start_rank0_runner(self, mock_http_agent):
        http_agent = mock_http_agent.return_value
        http_agent.host = "node01"
        http_agent.wait_until_ready.return_value = 9000
        with (
            patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(0, 2)),
            patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"]),
        ):
            runner = lifecycle.AgentRunner(MagicMock(agent_dir=self.agent_dir))
        self.addCleanup(runner.stop)
        runner.start()
        return runner

    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_rank0_sigterm_raises_interrupt(self, mock_http_agent):
        runner = self._start_rank0_runner(mock_http_agent)
        with self.assertRaises(lifecycle.SigtermInterrupt):
            _send_sigterm()
        self.assertTrue(runner.sigterm_received)
        self.assertFalse((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())
        runner.stop()
        self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())
        mock_http_agent.return_value.stop.assert_called_once()

    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_second_sigterm_is_ignored(self, mock_http_agent):
        for earlier_sigterm in (True, False):
            with self.subTest(earlier_sigterm=earlier_sigterm):
                runner = self._start_rank0_runner(mock_http_agent)
                if earlier_sigterm:
                    with self.assertRaises(lifecycle.SigtermInterrupt):
                        _send_sigterm()
                    try:
                        _send_sigterm()
                    except lifecycle.SigtermInterrupt:
                        self.fail("second SIGTERM raised again")
                (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).unlink(missing_ok=True)
                mock_http_agent.return_value.stop.side_effect = _send_sigterm
                try:
                    runner.stop()
                except lifecycle.SigtermInterrupt:
                    self.fail("SIGTERM during runner.stop() escaped")
                finally:
                    mock_http_agent.return_value.stop.side_effect = None
                self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())

    def test_clear_removes_stale_stop_markers(self):
        for name in ("rank1.stopped", "rank12.stopped", "notes.txt"):
            (self.agent_dir / name).write_text("\n")
        lifecycle.Rank0Runner(MagicMock(agent_dir=self.agent_dir), "node01", ["node01"]).clear()
        self.assertEqual(sorted(path.name for path in self.agent_dir.iterdir()), ["notes.txt"])

    @patch.dict(os.environ, {lifecycle.AGENT_PORT_ENV: "8470"})
    @patch("cvs.core.agent.lifecycle.ClusterFile")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    @patch("cvs.core.agent.lifecycle.scheduler_rank", return_value=(0, 2))
    @patch("cvs.core.agent.lifecycle.scheduler_hosts", return_value=["node01", "node02"])
    def test_agent_runner_rank0_flow(self, _hosts, _rank, mock_http_agent, mock_managed_cluster):
        layout = MagicMock(agent_dir=self.agent_dir)
        http_agent = mock_http_agent.return_value
        http_agent.host = "node01"
        http_agent.wait_until_ready.return_value = 9000
        http_agent.wait_for_registrations.return_value = {0: MagicMock(), 1: MagicMock()}
        managed = mock_managed_cluster.return_value
        managed.create.return_value = "/run/cluster_agents.json"

        overlay = self.agent_dir / "cluster.json"
        overlay.write_text('{"username": "operator"}', encoding="utf-8")
        runner = lifecycle.AgentRunner(layout, cluster_file=str(overlay))
        self.assertTrue(runner.is_rank0)
        self.assertIsNone(runner.start())
        path = runner.wait()
        runner.stop()

        mock_http_agent.assert_called_once_with(self.agent_dir, 0, 2, host="node01", run_id=layout.run_id, port=8470)
        mock_managed_cluster.assert_called_once_with(["node01", "node02"], layout, {"username": "operator"})
        managed.create.assert_called_once_with(http_agent.wait_for_registrations.return_value)
        self.assertEqual(path, "/run/cluster_agents.json")
        http_agent.stop.assert_called_once()


class FakeClock:
    """Stands in for lifecycle's time module: sleep advances monotonic instead of waiting."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


KUBERNETES = {"CVS_SCHEDULER": "kubernetes"}
SEARCH_DOMAIN = "cvs-ns.svc.cluster.local"
HOSTS = ["job-0.svc", "job-1.svc", "job-2.svc"]


def _fqdn(host):
    return f"{host}.{SEARCH_DOMAIN}."


def _bind_error(code):
    cause = OSError(code, os.strerror(code))
    error = RuntimeError(f"cannot bind the agent to port 8470 on job-1.svc: {cause}")
    error.__cause__ = cause
    return error


class TestKubernetesStartup(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.run_dir = Path(temp_dir.name)
        self.agent_dir = self.run_dir / "agent"
        self.agent_dir.mkdir()
        (self.agent_dir / messages.AUTH_TOKEN_FILENAME).write_text("token\n")
        self.layout = SimpleNamespace(agent_dir=self.agent_dir, run_dir=self.run_dir, run_id="run-1")
        resolv_conf = self.run_dir / "resolv.conf"
        resolv_conf.write_text(f"nameserver 10.43.0.10\nsearch {SEARCH_DOMAIN} svc.cluster.local\noptions ndots:5\n")
        self.clock = FakeClock()
        for patcher in (
            patch("cvs.core.agent.lifecycle.time", self.clock),
            patch.object(lifecycle, "RESOLV_CONF_PATH", resolv_conf),
            patch.dict(os.environ, KUBERNETES),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop(lifecycle.NODE_WAIT_ENV, None)

    def _rank0(self, hosts, failures=None, registered=None):
        runner = lifecycle.Rank0Runner(self.layout, hosts[0], hosts)
        runner._http_agent = MagicMock()
        runner._http_agent.failed_registrations.return_value = failures or {}
        runner._http_agent.wait_for_registrations.return_value = registered or {
            rank: AgentInfo(hostname=host, port=8470) for rank, host in enumerate(hosts)
        }
        return runner

    def test_node_wait_default_and_units(self):
        for value, name_wait, file_wait in (
            (None, 1800, 1770),
            ("", 1800, 1770),
            ("90s", 90, 60),
            ("40s", 40, 20),
            ("30m", 1800, 1770),
            (" 1h ", 3600, 3570),
            ("2d", 172800, 172770),
            ("0", None, None),
            ("0m", None, None),
        ):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is not None:
                    os.environ[lifecycle.NODE_WAIT_ENV] = value
                waits = lifecycle._startup_waits()
                self.assertEqual((waits.name_wait, waits.file_wait), (name_wait, file_wait))
                self.assertEqual(waits.max_backoff, lifecycle.MAX_BACKOFF_SECONDS)
                self.assertTrue(waits.kubernetes)

    def test_invalid_node_wait_is_named(self):
        for value in ("30", "1.5m", "-1m", "m", "30M", "30 m", "infinity"):
            with self.subTest(value=value), patch.dict(os.environ, {lifecycle.NODE_WAIT_ENV: value}):
                with self.assertRaises(RuntimeError) as ctx:
                    lifecycle._startup_waits()
                self.assertIn(lifecycle.NODE_WAIT_ENV, str(ctx.exception))
                self.assertIn(repr(value), str(ctx.exception))

    def test_startup_waits_unchanged_off_kubernetes(self):
        for scheduler in ("slurm", "spur", "bare_metal"):
            env = {"CVS_SCHEDULER": scheduler, lifecycle.NODE_WAIT_ENV: "not-a-duration"}
            with self.subTest(scheduler=scheduler), patch.dict(os.environ, env):
                waits = lifecycle._startup_waits()
                self.assertEqual(
                    (waits.file_wait, waits.name_wait, waits.max_backoff, waits.kubernetes),
                    (lifecycle.BOOTSTRAP_TIMEOUT_SECONDS, None, lifecycle.POLL_INTERVAL_SECONDS, False),
                )

    def test_backoff_doubles_to_cap_with_jitter(self):
        with patch("cvs.core.agent.lifecycle.random.uniform", side_effect=lambda low, high: high):
            delays = lifecycle._backoff_delays(10)
            self.assertEqual([next(delays) for _ in range(7)], [1, 2, 4, 8, 10, 10, 10])
        with patch("cvs.core.agent.lifecycle.random.uniform", side_effect=lambda low, high: low):
            delays = lifecycle._backoff_delays(10)
            self.assertEqual([next(delays) for _ in range(5)], [1, 1, 1, 1, 1])
        with patch("cvs.core.agent.lifecycle.random.uniform") as uniform:
            delays = lifecycle._backoff_delays(lifecycle.POLL_INTERVAL_SECONDS)
            self.assertEqual([next(delays) for _ in range(3)], [1, 1, 1])
        uniform.assert_not_called()

    @patch("cvs.core.agent.lifecycle.WorkerRunner._watch", return_value=0)
    @patch("cvs.core.agent.lifecycle.WorkerRunner._register")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_kubernetes_worker_waits_node_wait_without_resolving_names(self, mock_http_agent, _register, _watch):
        mock_http_agent.return_value.wait_until_ready.return_value = 8470

        for node_wait, appears_at in (("2m", 80), ("0", 7200)):
            with self.subTest(node_wait=node_wait):
                self.clock.now, self.clock.sleeps = 0.0, []

                def appear(appears_at=appears_at):
                    if self.clock.now < appears_at:
                        raise FileNotFoundError
                    return "job-0.svc", 8470, 10

                os.environ[lifecycle.NODE_WAIT_ENV] = node_wait
                runner = lifecycle.WorkerRunner(self.layout, 1, 3, "job-1.svc", port=8470)
                with patch.object(runner, "_read_rendezvous", side_effect=appear):
                    self.assertEqual(runner.start(), 0)
                self.assertGreaterEqual(self.clock.now, appears_at)
                self.assertLessEqual(max(self.clock.sleeps), lifecycle.MAX_BACKOFF_SECONDS)
                self.assertGreater(max(self.clock.sleeps), lifecycle.POLL_INTERVAL_SECONDS)

    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_kubernetes_worker_times_out_before_startup_probe(self, mock_http_agent):
        os.environ[lifecycle.NODE_WAIT_ENV] = "2m"
        runner = lifecycle.WorkerRunner(self.layout, 1, 3, "job-1.svc", port=8470)
        with patch.object(runner, "_read_rendezvous", side_effect=FileNotFoundError):
            with self.assertRaises(TimeoutError) as ctx:
                runner.start()
        self.assertIn(f"{lifecycle.NODE_WAIT_ENV}=2m", str(ctx.exception))
        self.assertGreaterEqual(self.clock.now, 120 - lifecycle.PROBE_MARGIN_SECONDS)
        self.assertLess(self.clock.now, 120 - lifecycle.PROBE_MARGIN_SECONDS + lifecycle.MAX_BACKOFF_SECONDS + 1)
        mock_http_agent.assert_not_called()
        self.assertIn("rank-0 rendezvous did not appear", (self.agent_dir / "rank1.failed").read_text())

    @patch("cvs.core.agent.lifecycle.atexit")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer", side_effect=_bind_error(98))
    def test_rank0_bind_failure_ends_waiting_workers_on_kubernetes(self, _http_agent, _atexit):
        with self.assertRaises(RuntimeError):
            lifecycle.Rank0Runner(self.layout, HOSTS[0], HOSTS, port=8470).start()
        self.assertTrue((self.agent_dir / lifecycle.RANK0_DONE_FILENAME).exists())
        worker = lifecycle.WorkerRunner(self.layout, 1, 3, "job-1.svc", port=8470)
        with self.assertRaisesRegex(RuntimeError, "rank 0 ended before node job-1.svc found it"):
            worker.start()
        self.assertEqual(self.clock.now, 0)
        with patch.dict(os.environ, {"CVS_SCHEDULER": "slurm"}):
            slurm_worker = lifecycle.WorkerRunner(self.layout, 1, 3, "node02")
            with patch.object(slurm_worker, "_read_rendezvous", return_value=("node01", 9000, 10)):
                self.assertEqual(slurm_worker._rendezvous(60)[:3], ("node01", 9000, 10))

    @patch("cvs.core.agent.lifecycle.atexit")
    @patch("cvs.core.agent.lifecycle.Heartbeat")
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_rank0_publishes_pod_ip_on_kubernetes(self, mock_http_agent, _heartbeat, _atexit):
        mock_http_agent.return_value.host = "job-0.svc"
        mock_http_agent.return_value.wait_until_ready.return_value = 8470
        for scheduler, expected in (("kubernetes", "10.42.0.5"), ("slurm", "job-0.svc")):
            env = {"CVS_SCHEDULER": scheduler, lifecycle.POD_IP_ENV: "10.42.0.5"}
            with self.subTest(scheduler=scheduler), patch.dict(os.environ, env):
                lifecycle.Rank0Runner(self.layout, HOSTS[0], HOSTS, port=8470).start()
                self.assertEqual((self.agent_dir / lifecycle.RANK0_HOST_FILENAME).read_text(), f"{expected}\n")

    def test_dns_search_domain_from_resolv_conf(self):
        resolv_conf = self.run_dir / "other-resolv.conf"
        for contents, expected in (
            ("search ns.svc.local svc.local\n", "ns.svc.local"),
            ("domain example\nsearch   a.svc.local\n", "a.svc.local"),
            ("nameserver 10.0.0.1\n", None),
            ("search\n", None),
            (None, None),
        ):
            with self.subTest(contents=contents):
                resolv_conf.unlink(missing_ok=True)
                if contents is not None:
                    resolv_conf.write_text(contents)
                with patch.object(lifecycle, "RESOLV_CONF_PATH", resolv_conf):
                    self.assertEqual(lifecycle._dns_search_domain(), expected)
        self.assertEqual(lifecycle._fqdn("job-1.svc", "ns.svc.local"), "job-1.svc.ns.svc.local.")
        self.assertEqual(lifecycle._fqdn("job-1.svc", None), "job-1.svc")

    def test_rank0_resolves_worker_names_before_registration_timeout(self):
        events = []
        failures_left = [3]

        def getaddrinfo(name, *_args):
            events.append(("resolve", name))
            if name == _fqdn("job-2.svc") and failures_left[0]:
                failures_left[0] -= 1
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.42.0.7", 0))]

        runner = self._rank0(HOSTS)
        registered = runner._http_agent.wait_for_registrations.return_value
        runner._http_agent.wait_for_registrations.side_effect = lambda timeout: (
            events.append(("register", timeout)) or registered
        )
        with (
            patch("cvs.core.agent.lifecycle.socket.getaddrinfo", side_effect=getaddrinfo),
            patch.object(runner, "_check_peers"),
        ):
            runner.wait()

        resolved = [name for kind, name in events if kind == "resolve"]
        self.assertEqual(resolved.count(_fqdn("job-1.svc")), 1)
        self.assertEqual(resolved.count(_fqdn("job-2.svc")), 4)
        self.assertNotIn(_fqdn("job-0.svc"), resolved)
        self.assertEqual(events[-1], ("register", lifecycle.REGISTRATION_TIMEOUT_SECONDS))
        self.assertEqual(len(self.clock.sleeps), 3)
        self.assertLessEqual(max(self.clock.sleeps), lifecycle.MAX_BACKOFF_SECONDS)

    def test_unresolved_nodes_are_named(self):
        def getaddrinfo(name, *_args):
            if name == _fqdn("job-2.svc"):
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            return []

        os.environ[lifecycle.NODE_WAIT_ENV] = "2m"
        runner = self._rank0(HOSTS)
        with patch("cvs.core.agent.lifecycle.socket.getaddrinfo", side_effect=getaddrinfo):
            with self.assertRaises(TimeoutError) as ctx:
                runner.wait()
        message = str(ctx.exception)
        self.assertIn("job-2.svc", message)
        self.assertNotIn("job-1.svc", message)
        self.assertIn(f"{lifecycle.NODE_WAIT_ENV}=2m", message)
        self.assertGreaterEqual(self.clock.now, 120)
        self.assertLess(self.clock.now, 120 + lifecycle.MAX_BACKOFF_SECONDS)
        runner._http_agent.wait_for_registrations.assert_not_called()

    def test_ended_worker_ends_name_wait(self):
        unresolvable = socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        for marker, contents, expected in (
            (
                "rank2.failed",
                "rank-0 rendezvous did not appear within CVS_NODE_WAIT=30m\n",
                "agent on node job-2.svc could not start: rank-0 rendezvous did not appear",
            ),
            ("rank2.stopped", "\n", "node job-2.svc was stopped before its agent started"),
        ):
            with self.subTest(marker=marker):
                self.clock.now = 0.0
                (self.agent_dir / marker).write_text(contents)
                runner = self._rank0(HOSTS)
                with patch("cvs.core.agent.lifecycle.socket.getaddrinfo", side_effect=unresolvable):
                    with self.assertRaises(RuntimeError) as ctx:
                        runner.wait()
                self.assertIn(expected, str(ctx.exception))
                self.assertEqual(self.clock.now, 0)
                runner.clear()
                self.assertFalse((self.agent_dir / marker).exists())

    def test_failed_registration_ends_run(self):
        unresolvable = socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        for reason, expected in (
            (
                "[Errno 13] Permission denied",
                "agent on node job-1.svc could not start on port 8470: [Errno 13] Permission denied",
            ),
            (lifecycle.PORT_HELD_REASON, "port 8470 on node job-1.svc is held by another process"),
        ):
            failure = AgentFailure(hostname="job-1.svc", port=8470, reason=reason)
            for scheduler in ("kubernetes", "slurm"):
                with (
                    self.subTest(reason=reason, scheduler=scheduler),
                    patch.dict(os.environ, {"CVS_SCHEDULER": scheduler}),
                ):
                    self.clock.now = 0.0
                    runner = self._rank0(HOSTS, failures={1: failure}, registered={0: AgentInfo("job-0.svc", 9000)})
                    with patch("cvs.core.agent.lifecycle.socket.getaddrinfo", side_effect=unresolvable):
                        with self.assertRaises(RuntimeError) as ctx:
                            runner.wait()
                    self.assertEqual(str(ctx.exception), expected)
                    self.assertLess(self.clock.now, lifecycle.MAX_BACKOFF_SECONDS)

    @patch("cvs.core.agent.lifecycle.httpx.Client")
    def test_port_clash_by_401_or_run_id(self, mock_client_class):
        request = httpx.Request("GET", "http://job-1.svc:8470/v1/health")
        clash = "port 8470 on node job-1.svc is held by another process"
        for response, error in (
            (httpx.Response(401, request=request), clash),
            (httpx.Response(200, json={"ok": True, "run_id": "run-0"}, request=request), clash),
            (httpx.Response(200, text="<html>other service</html>", request=request), clash),
            (httpx.Response(200, json=["not", "an", "agent"], request=request), clash),
            (httpx.ConnectError("connection refused", request=request), "did not answer: connection refused"),
            (httpx.Response(200, json={"ok": True, "run_id": "run-1"}, request=request), None),
        ):
            with self.subTest(response=response):
                client = mock_client_class.return_value.__enter__.return_value
                client.get.reset_mock()
                if isinstance(response, Exception):
                    client.get.side_effect, client.get.return_value = response, None
                else:
                    client.get.side_effect, client.get.return_value = None, response
                runner = self._rank0(HOSTS[:2])
                with patch("cvs.core.agent.lifecycle.socket.getaddrinfo", return_value=[]):
                    if error:
                        with self.assertRaises(RuntimeError) as ctx:
                            runner.wait()
                        self.assertIn(error, str(ctx.exception))
                        self.assertIn("job-1.svc", str(ctx.exception))
                    else:
                        self.assertEqual(runner.wait(), str(self.run_dir / "cluster_agents.json"))
                client.get.assert_called_once_with(f"http://job-1.svc:8470{messages.HEALTH_PATH}")
                self.assertEqual(
                    mock_client_class.call_args.kwargs["headers"],
                    {messages.AUTH_HEADER: f"{messages.AUTH_SCHEME} token"},
                )

    @patch("cvs.core.agent.lifecycle.httpx.Client")
    @patch("cvs.core.agent.lifecycle.WorkerRunner._rendezvous", return_value=("job-0.svc", 9000, 10, "token"))
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_worker_reports_bind_failure(self, mock_http_agent, _rendezvous, mock_client_class):
        request = httpx.Request("POST", "http://job-0.svc:9000/v1/register")
        refused = httpx.HTTPStatusError("forbidden", request=request, response=httpx.Response(403, request=request))
        client = mock_client_class.return_value.__enter__.return_value
        for code, reason in ((98, lifecycle.PORT_HELD_REASON), (13, "[Errno 13] Permission denied")):
            for port, report_error in (
                (8470, None),
                (8470, httpx.ConnectError("refused", request=request)),
                (8470, refused),
                (0, None),
            ):
                with self.subTest(code=code, port=port, report_error=report_error):
                    self.clock.now = 0.0
                    error = _bind_error(code)
                    mock_http_agent.side_effect = error
                    client.post.reset_mock()
                    client.post.side_effect = report_error
                    client.post.return_value = httpx.Response(200, request=request)
                    runner = lifecycle.WorkerRunner(self.layout, 1, 3, "job-1.svc", port=port)
                    with self.assertRaises(RuntimeError) as ctx:
                        runner.start()
                    self.assertIs(ctx.exception, error)
                    if port:
                        self.assertEqual(client.post.call_args.args[0], "http://job-0.svc:9000/v1/register")
                        self.assertEqual(
                            client.post.call_args.kwargs["json"],
                            {"rank": 1, "hostname": "job-1.svc", "port": 8470, "status": "failed", "reason": reason},
                        )
                    else:
                        client.post.assert_not_called()
                    self.assertEqual((self.agent_dir / "rank1.failed").read_text(), f"{error}\n")

    @patch("cvs.core.agent.lifecycle.WorkerRunner._register")
    @patch("cvs.core.agent.lifecycle.WorkerRunner._rendezvous", return_value=("10.42.0.5", 8470, 10, "token"))
    @patch("cvs.core.agent.lifecycle.HttpAgentServer")
    def test_refused_registration_names_rank0_and_status(self, mock_http_agent, _rendezvous, mock_register):
        mock_http_agent.return_value.wait_until_ready.return_value = 8470
        request = httpx.Request("POST", "http://10.42.0.5:8470/v1/register")
        mock_register.side_effect = httpx.HTTPStatusError(
            "unauthorized", request=request, response=httpx.Response(401, request=request)
        )
        runner = lifecycle.WorkerRunner(self.layout, 1, 3, "job-1.svc", port=8470)
        with self.assertRaises(RuntimeError) as ctx:
            runner.start()
        self.assertEqual(
            str(ctx.exception), "rank 0 at http://10.42.0.5:8470 refused the registration of node job-1.svc: HTTP 401"
        )

    def test_rank0_reports_failed_registrations_from_its_registry(self):
        server = lifecycle.HttpAgentServer(self.agent_dir, 0, 3, host="job-0.svc", run_id="run-1", port=0)
        self.addCleanup(server.stop)
        registry = server._app.state.registry
        asyncio.run(registry.register(2, "job-2.svc", 8470, status=messages.RegisterStatus.FAILED, reason="in use"))
        self.assertEqual(server.failed_registrations(), {2: AgentFailure("job-2.svc", 8470, "in use")})

    def test_termination_message_written_only_when_file_exists(self):
        path = self.run_dir / "termination-log"
        with patch.object(lifecycle, "TERMINATION_MESSAGE_PATH", path):
            lifecycle.write_termination_message("port 8470 on node job-1.svc is held by another process")
            self.assertFalse(path.exists())
            path.write_text("")
            lifecycle.write_termination_message("port 8470 on node job-1.svc is held by another process")
        self.assertEqual(path.read_text(), "port 8470 on node job-1.svc is held by another process")
        unwritable = self.run_dir / "termination-dir"
        unwritable.mkdir()
        with patch.object(lifecycle, "TERMINATION_MESSAGE_PATH", unwritable):
            with self.assertLogs(lifecycle.logger, "WARNING"):
                lifecycle.write_termination_message("lost")


class TestInterruptMarker(unittest.TestCase):
    def test_interrupt_marker_writes_line_after_sigterm(self):
        marker = lifecycle.InterruptMarker(SimpleNamespace(sigterm_received=True))
        prefix = []
        marker.pytest_html_results_summary(prefix)
        self.assertEqual(len(prefix), 1)
        self.assertIn("Interrupted by SIGTERM", prefix[0])
        with self.assertLogs("cvs.core.agent.lifecycle", "ERROR") as logs:
            marker.pytest_sessionfinish()
        self.assertIn("Interrupted by SIGTERM", logs.output[0])

    def test_interrupt_marker_silent_without_sigterm(self):
        marker = lifecycle.InterruptMarker(SimpleNamespace(sigterm_received=False))
        prefix = []
        marker.pytest_html_results_summary(prefix)
        self.assertEqual(prefix, [])
        with self.assertNoLogs("cvs.core.agent.lifecycle"):
            marker.pytest_sessionfinish()


class TestClusterFile(unittest.TestCase):
    def test_cluster_file_cannot_add_nodes(self):
        layout = SimpleNamespace(run_dir=Path(TMP), agent_dir=Path(f"{TMP}/agent"))
        cluster_file = lifecycle.ClusterFile(["node01"], layout, {"node_dict": {"node02": {}}})
        with self.assertRaisesRegex(ValueError, "outside this scheduler job"):
            cluster_file.build()

    def test_uses_scheduler_hosts_and_cluster_metadata(self):
        layout = SimpleNamespace(run_dir=Path(TMP), agent_dir=Path(f"{TMP}/agent"))
        cluster_file = lifecycle.ClusterFile(
            ["node01", "node02"],
            layout,
            {
                "username": "operator",
                "container": {"image": "image"},
                "node_dict": {"node02": {"bmc_ip": "192.0.2.2"}},
            },
        )
        cluster = cluster_file.build()
        self.assertEqual(list(cluster["node_dict"]), ["node01", "node02"])
        self.assertEqual(cluster["node_dict"]["node01"]["vpc_ip"], "node01")
        self.assertEqual(cluster["node_dict"]["node02"]["bmc_ip"], "192.0.2.2")
        self.assertEqual(cluster["head_node_dict"], {"mgmt_ip": "node01"})
        self.assertEqual(cluster["username"], "operator")

    def test_create_annotates_ports_and_token_path(self):
        with tempfile.TemporaryDirectory() as root:
            layout = type(
                "Layout",
                (),
                {
                    "run_dir": Path(root) / "run",
                    "agent_dir": Path(root) / "run" / "agent",
                },
            )()
            layout.run_dir.mkdir(parents=True)
            layout.agent_dir.mkdir()
            cluster_file = lifecycle.ClusterFile(["node01", "node02"], layout)
            snapshot = {
                0: SimpleNamespace(hostname="node01", port=9000),
                1: SimpleNamespace(hostname="node02", port=9001),
            }
            path = cluster_file.create(snapshot)
            payload = json.loads(Path(path).read_text())
            self.assertEqual(payload["node_dict"]["node01"]["agent_port"], 9000)
            self.assertEqual(payload["agent_token_file"], str(layout.agent_dir / "secret"))

    def test_create_fails_when_agent_missing(self):
        with tempfile.TemporaryDirectory() as root:
            layout = type(
                "Layout",
                (),
                {
                    "run_dir": Path(root) / "run",
                    "agent_dir": Path(root) / "run" / "agent",
                },
            )()
            layout.run_dir.mkdir(parents=True)
            cluster_file = lifecycle.ClusterFile(["node01", "node02"], layout)
            snapshot = {0: SimpleNamespace(hostname="node01", port=9000)}
            with self.assertRaisesRegex(ValueError, "did not register"):
                cluster_file.create(snapshot)


if __name__ == "__main__":
    unittest.main()
