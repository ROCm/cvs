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
from cvs.unittests.support import TMP


def _send_sigterm(*_args):
    os.kill(os.getpid(), signal.SIGTERM)


# Only lifecycle's own sleeps deliver the signal; a process-wide time.sleep patch would reach other threads.
SIGTERM_ON_SLEEP = SimpleNamespace(monotonic=time.monotonic, sleep=_send_sigterm)


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.agent_dir = Path(self.temp_dir.name)
        previous = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _worker_runner(self):
        runner = lifecycle.WorkerRunner(MagicMock(agent_dir=self.agent_dir), 1, 2, "node02")
        runner._http_agent = MagicMock(host="worker1", stop_requested=threading.Event())
        return runner

    def _free_port(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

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
        mock_http_agent.assert_called_once_with(self.agent_dir, 1, 2, host="node02", run_id=layout.run_id, port=0)
        mock_rendezvous.assert_called_once_with(lifecycle.BOOTSTRAP_TIMEOUT_SECONDS)
        mock_register.assert_called_once_with("http://rank0:9000", "token", 9001)
        mock_watch.assert_called_once_with(10)
        http_agent.stop.assert_called_once()

    def test_worker_watcher_stops_for_done_or_stale_heartbeat(self):
        runner = self._worker_runner()
        (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).write_text("\n")
        self.assertEqual(runner._watch(heartbeat_interval=1), 0)
        (self.agent_dir / lifecycle.RANK0_DONE_FILENAME).unlink()
        self.assertEqual(runner._watch(heartbeat_interval=0), 1)

    def test_binds_agent_port(self):
        port = self._free_port()
        agent = lifecycle.HttpAgentServer(self.agent_dir, rank=1, world_size=2, host="node02", port=port)
        self.addCleanup(agent.stop)
        self.assertEqual(agent.port, port)
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass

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

        self.assertEqual(runner._watch(heartbeat_interval=0), 0)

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
        try:
            runner.stop()
        except lifecycle.SigtermInterrupt:
            self.fail("SIGTERM escaped runner.stop()")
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

        mock_http_agent.assert_called_once_with(self.agent_dir, 0, 2, host="node01", run_id=layout.run_id, port=0)
        mock_managed_cluster.assert_called_once_with(["node01", "node02"], layout, {"username": "operator"})
        managed.create.assert_called_once_with(http_agent.wait_for_registrations.return_value)
        self.assertEqual(path, "/run/cluster_agents.json")
        http_agent.stop.assert_called_once()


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
