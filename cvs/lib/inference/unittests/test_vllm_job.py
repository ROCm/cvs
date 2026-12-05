'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs/lib/inference/vllm_job.py: server PID file, lost-launch retry,
and fail-fast startup checks.
'''

import os
import shutil
import signal
import subprocess  # nosec B404 - Popen gives the test a real child PID to inspect
import sys
import tempfile
import unittest
from unittest import mock

from cvs.lib.inference.unittests.fake_orch import FakeOrch
from cvs.lib.inference.unittests.vllm_variant import old_vllm_config
from cvs.lib.inference.vllm_job import VllmJob
from cvs.unittests.support import FAKE_CRED, TMP, run_trusted

FAKE_CRED_FILE = "/models/.hf"
HEAD = "10.0.0.1"
WORKER = "10.0.0.2"


def _result(output="", exit_code=0):
    return {"output": output, "exit_code": exit_code}


def _state(log, pid):
    return _result(f"server-state log={log} pid={pid}\n")


LAUNCHED = _result()
LOST = _result("HTTPConnectionError('')\n", -1)
NOTHING_ON_DISK = _state("missing", "none")
ALIVE = _state("present", "alive")
DEAD = _state("present", "dead")


class ServerScript:
    def __init__(self, launch=(LAUNCHED,), state=(ALIVE,), tail="INFO Loading weights\n", ready=False):
        self.launch = list(launch)
        self.state = {h: list(s) for h, s in state.items()} if isinstance(state, dict) else list(state)
        self.tail = tail
        self.ready = ready
        self.events = []
        self.launches = []

    def __call__(self, cmd, hosts=None, detailed=False, **kwargs):
        host = hosts[0] if hosts else HEAD
        if "nohup" in cmd:
            self.launches.append(cmd)
            kind, result = "launch", self._next(self.launch)
        elif "server-state" in cmd:
            kind, result = "probe", self._next(self.state[host] if isinstance(self.state, dict) else self.state)
        elif cmd.startswith("tail "):
            kind, result = "tail", self.tail
        elif cmd.startswith("grep -m1 -iE ") and "Application startup complete" in cmd:
            kind, result = "ready_grep", _result("INFO Application startup complete.\n" if self.ready else "", 0)
        else:
            kind, result = "other", _result() if detailed else ""
        self.events.append(kind)
        return {host: result}

    @staticmethod
    def _next(queue):
        return queue.pop(0) if len(queue) > 1 else queue[0]


def _variant(log_dir, pp, wide_ep=None):
    tp = (wide_ep or {}).get("tensor_parallel_size", 8)
    cell = f"ISL=1024,OSL=1024,TP={tp},PP={pp},CONC=16"
    return old_vllm_config(
        enforce_thresholds=False,
        threshold_json="threshold.json",
        paths={"shared_fs": log_dir, "models_dir": "/models", "log_dir": log_dir, "hf_token_file": FAKE_CRED_FILE},
        container={"name": "test", "image": "test"},
        server_params={
            "model": "/models/test-model",
            "tensor_parallel_size": 8,
            "pipeline_parallel_size": pp,
            "port": 8000,
            **(wide_ep or {}),
        },
        sweeps={cell: {}},
        runs=[cell],
    )


def _job(responder=None, hosts=(HEAD,), log_dir="/logs", wide_ep=None):
    orch = FakeOrch(hosts=list(hosts))
    orch.exec = responder or ServerScript()
    return VllmJob(
        orch=orch,
        variant=_variant(log_dir, pp=1 if wide_ep else len(hosts), wide_ep=wide_ep),
        isl="1024",
        osl="1024",
        concurrency="16",
        num_prompts="64",
    )


WIDE_EP = {"tensor_parallel_size": 16, "ep": True, "dp": 8}


class TestWideEpServerArgv(unittest.TestCase):
    def test_multi_node_ranks_split_the_data_parallel_group(self):
        job = _job(hosts=(HEAD, WORKER), wide_ep=WIDE_EP)
        head, worker = job._server_argv(0), job._server_argv(1)
        for argv in (head, worker):
            self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "2")
            self.assertIn("--enable-expert-parallel", argv)
            self.assertEqual(argv[argv.index("--data-parallel-size") + 1], "8")
            self.assertEqual(argv[argv.index("--data-parallel-size-local") + 1], "4")
            self.assertEqual(argv[argv.index("--data-parallel-address") + 1], HEAD)
            self.assertNotIn("--node-rank", argv)
        self.assertNotIn("--headless", head)
        self.assertNotIn("--data-parallel-start-rank", head)
        self.assertIn("--headless", worker)
        self.assertEqual(worker[worker.index("--data-parallel-start-rank") + 1], "4")

    def test_one_gpu_per_rank_when_tp_equals_dp(self):
        argv = _job(hosts=(HEAD, WORKER), wide_ep={"tensor_parallel_size": 16, "ep": True, "dp": 16})._server_argv(0)
        self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "1")
        self.assertEqual(argv[argv.index("--data-parallel-size") + 1], "16")
        self.assertEqual(argv[argv.index("--data-parallel-size-local") + 1], "8")

    def test_expert_parallel_on_one_rank_keeps_the_full_tensor_parallel_size(self):
        argv = _job(wide_ep={"ep": True})._server_argv(0)
        self.assertIn("--enable-expert-parallel", argv)
        self.assertNotIn("--data-parallel-size", argv)
        self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "8")

    def test_single_node_has_no_rendezvous_flags(self):
        argv = _job(wide_ep=WIDE_EP)._server_argv(0)
        self.assertIn("--enable-expert-parallel", argv)
        self.assertNotIn("--data-parallel-address", argv)

    def test_all2all_backend_is_passed_through_once(self):
        argv = _job(wide_ep={**WIDE_EP, "all2all_backend": "deepep_high_throughput"})._server_argv(0)
        self.assertEqual(argv.count("--data-parallel-size"), 1)
        self.assertEqual(argv.count("--all2all-backend"), 1)
        self.assertEqual(argv[argv.index("--all2all-backend") + 1], "deepep_high_throughput")

    def test_default_has_no_data_parallel_flags(self):
        argv = _job(hosts=(HEAD,))._server_argv(0)
        self.assertNotIn("--enable-expert-parallel", argv)
        self.assertNotIn("--data-parallel-size", argv)
        self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "8")


HEAD_NAME = "node-a"
PEER_NAME = "node-b"


class PeerLookup:
    """Answers every exec as the peer would, recording each (cmd, hosts) call."""

    def __init__(self, output="", exit_code=0):
        self.result = _result(output, exit_code)
        self.calls = []

    def __call__(self, cmd, hosts=None, detailed=False, **kwargs):
        self.calls.append((cmd, hosts))
        host = hosts[0] if hosts else HEAD_NAME
        return {host: self.result if detailed else self.result["output"]}


class TestDataParallelAddress(unittest.TestCase):
    def _named_job(self, lookup):
        return _job(responder=lookup, hosts=(HEAD_NAME, PEER_NAME), wide_ep=WIDE_EP)

    @staticmethod
    def _address(argv):
        return argv[argv.index("--data-parallel-address") + 1]

    def test_head_name_resolves_on_a_peer_to_its_routable_address(self):
        lookup = PeerLookup("10.245.153.42   STREAM node-a\n10.245.153.42   DGRAM\n10.245.153.42   RAW\n")
        job = self._named_job(lookup)
        self.assertEqual(self._address(job._server_argv(0)), "10.245.153.42")
        self.assertEqual(self._address(job._server_argv(1)), "10.245.153.42")
        self.assertEqual(len(lookup.calls), 1)
        cmd, hosts = lookup.calls[0]
        self.assertEqual(hosts, [PEER_NAME])
        self.assertIn(HEAD_NAME, cmd)

    def test_routable_address_is_preferred_over_loopback(self):
        job = self._named_job(PeerLookup("127.0.1.1\n10.245.153.42\n"))
        self.assertEqual(self._address(job._server_argv(0)), "10.245.153.42")

    def test_ipv4_head_is_used_without_a_lookup(self):
        lookup = PeerLookup("192.0.2.9\n")
        job = _job(responder=lookup, hosts=(HEAD, WORKER), wide_ep=WIDE_EP)
        self.assertEqual(self._address(job._server_argv(1)), HEAD)
        self.assertEqual(lookup.calls, [])

    def test_loopback_only_resolution_fails_clearly(self):
        with self.assertRaisesRegex(RuntimeError, r"node-a.*127\.0\.0\.1"):
            self._named_job(PeerLookup("127.0.0.1\n"))._server_argv(0)
        with self.assertRaisesRegex(RuntimeError, r"127\.0\.0\.1"):
            _job(responder=PeerLookup(), hosts=("127.0.0.1", WORKER), wide_ep=WIDE_EP)._server_argv(0)

    def test_unresolvable_head_fails_clearly(self):
        for lookup in (PeerLookup(""), PeerLookup("getent: not found\n", exit_code=2)):
            with self.subTest(output=lookup.result["output"]):
                with self.assertRaisesRegex(RuntimeError, r"node-a.*node-b"):
                    self._named_job(lookup)._server_argv(0)


class TestDataParallelDivisibility(unittest.TestCase):
    def _job_with(self, tp, dp):
        variant = _variant("/logs", pp=1, wide_ep=WIDE_EP)
        variant.server_params.tp = tp
        variant.server_params.dp = dp
        return VllmJob(
            orch=FakeOrch(hosts=[HEAD]),
            variant=variant,
            isl="1024",
            osl="1024",
            concurrency="16",
            num_prompts="64",
        )

    def test_dp_larger_than_tp_is_refused_instead_of_rank_tp_zero(self):
        with self.assertRaisesRegex(ValueError, "must divide tensor_parallel_size 4"):
            self._job_with(tp=4, dp=8)

    def test_dp_that_does_not_divide_tp_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must divide tensor_parallel_size 16"):
            self._job_with(tp=16, dp=3)

    def test_zero_dp_is_refused(self):
        with self.assertRaisesRegex(ValueError, "data_parallel_size 0"):
            self._job_with(tp=16, dp=0)

    def test_dp_that_divides_tp_is_accepted(self):
        job = self._job_with(tp=16, dp=8)
        self.assertEqual(job.rank_tp, "2")

    def test_dp_that_does_not_split_evenly_across_nodes_is_refused(self):
        with self.assertRaisesRegex(ValueError, "data_parallel_size 8 must be a multiple of the 3 nodes"):
            _job(hosts=(HEAD, WORKER, "10.0.0.3"), wide_ep=WIDE_EP)


@mock.patch("cvs.lib.inference.vllm_job.time.sleep")
class TestStartServer(unittest.TestCase):
    def test_each_rank_clears_and_writes_its_own_pid_file(self, sleep):
        setup = []
        _job(lambda cmd, hosts=None, **kwargs: setup.append(cmd), hosts=(HEAD, WORKER)).build_server_cmd()
        script = ServerScript()
        _job(script, hosts=(HEAD, WORKER)).start_server()
        self.assertEqual(len(script.launches), 2)
        for rank, cmd in enumerate(script.launches):
            rank_dir = f"/logs/vllm/out-node{rank}/isl1024_osl1024_conc16"
            self.assertIn(f"mkdir -p {rank_dir} && rm -f {rank_dir}/vllm_serve_server.log {rank_dir}/server.pid", setup)
            self.assertIn(f"echo $! > {rank_dir}/server.pid;", cmd)

    def test_lost_launch_that_left_no_files_is_retried_after_a_settle_wait(self, sleep):
        script = ServerScript(launch=[LOST, LAUNCHED], state=[NOTHING_ON_DISK])
        sleep.side_effect = lambda seconds: script.events.append("sleep")
        job = _job(script)
        job.start_server()
        self.assertEqual(script.events, ["launch", "sleep", "probe", "launch"])
        sleep.assert_called_once_with(job._launch_retry_wait)

    def test_three_lost_launches_raise_not_started(self, sleep):
        script = ServerScript(launch=[LOST], state=[NOTHING_ON_DISK])
        with self.assertRaisesRegex(RuntimeError, "vllm server not started"):
            _job(script).start_server()
        self.assertEqual(script.events.count("launch"), 3)

    def test_lost_launch_that_may_have_run_is_not_repeated(self, sleep):
        # A second launch over a server that did start would race it for the port.
        for state in (_state("present", "none"), _state("missing", "alive"), LOST):
            with self.subTest(probe=state["output"].strip()):
                script = ServerScript(launch=[LOST, LAUNCHED], state=[state])
                _job(script).start_server()
                self.assertEqual(script.events, ["launch", "probe"])

    def test_launch_that_ran_and_failed_raises_without_retry(self, sleep):
        script = ServerScript(launch=[_result("Error response from daemon: container test is not running\n", 1)])
        with self.assertRaisesRegex(RuntimeError, "vllm server failed to launch"):
            _job(script).start_server()
        self.assertEqual(script.events, ["launch"])


@mock.patch("cvs.lib.inference.vllm_job.time.sleep")
class TestWaitReadyFailsFast(unittest.TestCase):
    def test_dead_server_raises_with_its_log_tail(self, sleep):
        script = ServerScript(state=[DEAD], tail="INFO Loading weights\nKilled\n", ready=True)
        with self.assertRaisesRegex(RuntimeError, r"(?s)vllm server exited during startup on .*Killed"):
            _job(script).wait_ready()

    def test_missing_log_raises_not_started(self, sleep):
        script = ServerScript(
            state=[NOTHING_ON_DISK], tail="tail: cannot open 'x' for reading: No such file or directory\n"
        )
        with self.assertRaisesRegex(RuntimeError, "vllm server not started"):
            _job(script).wait_ready()

    def test_log_without_pid_file_raises_not_started(self, sleep):
        with self.assertRaisesRegex(RuntimeError, "vllm server not started .*no PID file"):
            _job(ServerScript(state=[_state("present", "none")], ready=True)).wait_ready()

    def test_dead_worker_is_reported_with_its_host_and_rank(self, sleep):
        script = ServerScript(state={HEAD: [ALIVE], WORKER: [DEAD]})
        with self.assertRaisesRegex(RuntimeError, f"exited during startup on {WORKER} \\(rank 1\\)"):
            _job(script, hosts=(HEAD, WORKER)).wait_ready()


@unittest.skipUnless(sys.platform.startswith("linux"), "the server probe reads /proc")
class TestServerCommandsInBash(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env = dict(os.environ)
        self.env_script = None
        self.job = _job(responder=self._bash, log_dir=self.tmp)
        os.makedirs(self.job.out_dir)

    def _bash(self, cmd, hosts=None, detailed=False, **kwargs):
        if self.env_script:
            cmd = cmd.replace(f"{TMP}/server_env_script.sh", self.env_script)
        proc = run_trusted(["bash", "-c", cmd], capture_output=True, text=True, check=False, env=self.env)
        output = proc.stdout + proc.stderr
        return {HEAD: {"output": output, "exit_code": proc.returncode} if detailed else output}

    def _write(self, path, text):
        with open(path, "w") as f:
            f.write(text)

    def _state_of_exited(self, reap):
        proc = subprocess.Popen(["true"])  # nosec B603 B607 - fixed argv; the test needs a live, unreaped child
        self.addCleanup(proc.wait)
        if reap:
            proc.wait()
        else:
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
        self._write(self.job.server_log, "")
        self._write(self.job.server_pid_file, f"{proc.pid}\n")
        return self.job._server_state(0, HEAD)

    def test_exited_server_is_dead_whether_reaped_or_a_zombie(self):
        # CVS containers run `sleep infinity` as PID 1, so an exited server stays a
        # zombie there, and kill -0 succeeds on a zombie.
        for reap in (True, False):
            with self.subTest(reap=reap):
                self.assertEqual(self._state_of_exited(reap), ("present", "dead"))

    def test_server_env_reads_the_token_file_in_the_shell(self):
        token_file = os.path.join(self.tmp, "hf_token")
        self.job.hf_token_file = token_file
        self.env_script = os.path.join(self.tmp, "server_env_script.sh")
        sent = []
        self.job.orch.exec = lambda cmd, hosts=None, **kwargs: (sent.append(cmd), self._bash(cmd, hosts, **kwargs))[1]
        for content, expected in ((f"{FAKE_CRED}\n", FAKE_CRED), (None, "")):
            with self.subTest(file_present=content is not None):
                if content is None:
                    os.remove(token_file)
                else:
                    self._write(token_file, content)
                self.job.build_server_cmd()
                exported = run_trusted(
                    ["bash", "-c", f'. {self.env_script}; printf %s "$HF_TOKEN"'], capture_output=True, text=True
                )
                self.assertEqual(exported.stdout, expected)
                self.assertFalse([cmd for cmd in sent if FAKE_CRED in cmd])

    def test_nothing_on_disk(self):
        self.assertEqual(self.job._server_state(0, HEAD), ("missing", "none"))

    def test_is_ready_reads_the_log_line_in_bash(self):
        logs = {
            "INFO Started server process [42]\nINFO Application startup complete.\n": True,
            "INFO Started server process [42]\nINFO Waiting for application startup.\n": False,
        }
        for text, ready in logs.items():
            with self.subTest(ready=ready):
                self._write(self.job.server_log, text)
                self.assertIs(self.job.is_ready(), ready)
        os.remove(self.job.server_log)
        self.assertFalse(self.job.is_ready())

    def test_earlier_runs_files_do_not_stop_a_lost_launch_from_retrying(self):
        # Cell dirs are keyed only by isl/osl/conc, so an earlier run's files can be waiting.
        self._write(self.job.server_log, "INFO Application startup complete.\n")
        self._write(self.job.server_pid_file, "1\n")
        self.env_script = os.path.join(self.tmp, "server_env_script.sh")
        self.job.build_server_cmd()

        def lose_launches(cmd, hosts=None, **kwargs):
            return {HEAD: LOST} if "nohup" in cmd else self._bash(cmd, hosts, **kwargs)

        self.job.orch.exec = lose_launches
        with mock.patch("cvs.lib.inference.vllm_job.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "vllm server not started"):
                self.job.start_server()

    def test_launch_records_a_live_server_pid(self):
        bin_dir = os.path.join(self.tmp, "bin")
        os.makedirs(bin_dir)
        self._write(os.path.join(bin_dir, "vllm"), "#!/bin/sh\nexec sleep 300\n")
        os.chmod(os.path.join(bin_dir, "vllm"), 0o700)
        self.env["PATH"] = f"{bin_dir}:{self.env['PATH']}"
        self.env_script = os.path.join(self.tmp, "server_env_script.sh")
        self._write(self.env_script, "")

        self.job.start_server()

        with open(self.job.server_pid_file) as f:
            pid = int(f.read())
        self.addCleanup(os.kill, pid, signal.SIGKILL)
        self.assertEqual(self.job._server_state(0, HEAD)[1], "alive")


if __name__ == "__main__":
    unittest.main()
