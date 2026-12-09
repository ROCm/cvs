import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cvs.lib.inference import vllm_disagg_job
from cvs.lib.inference.unittests.fake_orch import FakeOrch
from cvs.lib.inference.utils.vllm_config_loader import CONNECTOR_BY_BACKEND, load_variant
from cvs.lib.inference.vllm_disagg_job import ScopedOrch, VllmDisaggJob, is_disaggregated
from cvs.lib.inference.vllm_topology import EffectiveVllmTopology, resolve_vllm_topology
from cvs.unittests.support import write_filled_config

SHIPPED = (
    Path(__file__).resolve().parents[2].parent
    / "input"
    / "config_file"
    / "inference"
    / "vllm"
    / "mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json"
)
PREFILL, DECODE = "10.0.0.1", "10.0.0.2"
BACKEND_OF = {connector: backend for backend, connector in CONNECTOR_BY_BACKEND.items()}


class ScriptedOrch(FakeOrch):
    """Answers the probes ``wait_ready`` makes; ``healthy`` and ``ready`` steer the outcome.

    ``health`` is a ``(status, body)`` the proxy port answers with, over what ``healthy`` implies; a healthy
    proxy answers with pid 4242. ``proxy_pid`` is the pid in the proxy pid file.
    """

    def __init__(self, hosts, ready=True, healthy=True, launch_exit=0, health=None, proxy_pid="4242"):
        super().__init__(hosts=hosts)
        self.ready = ready
        self.healthy = healthy
        self.launch_exit = launch_exit
        self.health = health
        self.proxy_pid = proxy_pid

    def health_answer(self):
        if self.health is not None:
            status, body = self.health
        elif self.healthy:
            status, body = 200, json.dumps({"prefill": 200, "decode": 200, "pid": 4242})
        else:
            status, body = 0, ""
        return f"{body}\n{status:03d}"

    def exec(self, cmd, hosts=None, **kwargs):
        self.commands.append((cmd, hosts))
        host = (hosts or self.hosts)[0]
        if "server-state" in cmd:
            return {host: {"output": "server-state log=present pid=alive", "exit_code": 0}}
        if cmd.startswith("grep -m1 -iE") and "Application startup" in cmd:
            return {host: {"output": "Application startup complete" if self.ready else "", "exit_code": 0}}
        if cmd.startswith("grep -m1 -iE"):
            return {host: {"output": "", "exit_code": 1}}
        if "base64 -d" in cmd:
            return {host: {"output": "launched", "exit_code": self.launch_exit}}
        if cmd.startswith("curl -s -w"):
            return {host: self.health_answer()}
        if cmd.startswith("cat ") and "proxy.pid" in cmd:
            return {host: self.proxy_pid}
        if cmd.startswith("tail -30"):
            return {host: "proxy traceback"}
        return {}


def load_config(connector=None, **server_overrides):
    with tempfile.TemporaryDirectory() as tmp:
        config = load_variant(write_filled_config(SHIPPED, tmp), {"username": "u"}, warn=False)
    config.server_params.engine_args = {**config.server_params.engine_args, **server_overrides}
    if connector is not None:
        config.server_params.kv_transfer_backend = BACKEND_OF[connector]
    topology = resolve_vllm_topology("disaggregated", config, [PREFILL, DECODE])
    config.bind_effective_topology(topology, suite="disaggregated")
    return config


def new_job(orch=None, config=None, **kwargs):
    config = config or load_config()
    orch = orch or FakeOrch(hosts=[PREFILL, DECODE])
    run = config.resolved_runs()[0]
    return VllmDisaggJob(
        orch,
        config,
        run.cell.isl,
        run.cell.osl,
        run.cell.concurrency,
        run.benchmark_params["num_prompts"],
        run.benchmark_params,
        **kwargs,
    )


def commands_for(orch, host, needle):
    return [cmd for cmd, hosts in orch.commands if hosts == [host] and needle in cmd]


class TestScopedOrch(unittest.TestCase):
    def test_exec_defaults_to_the_scoped_hosts(self):
        orch = FakeOrch(hosts=["a", "b", "c"])
        scoped = ScopedOrch(orch, ["b", "c"])
        scoped.exec("one")
        scoped.exec("two", hosts=["a"])
        self.assertEqual(orch.commands, [("one", ["b", "c"]), ("two", ["a"])])

    def test_exec_on_head_runs_on_the_first_scoped_host(self):
        orch = FakeOrch(hosts=["a", "b"])
        ScopedOrch(orch, ["b", "a"]).exec_on_head("cmd")
        self.assertEqual(orch.commands, [("cmd", ["b"])])

    def test_other_attributes_come_from_the_wrapped_orchestrator(self):
        orch = FakeOrch(hosts=["a", "b"])
        scoped = ScopedOrch(orch, ["b"])
        self.assertEqual(scoped.hosts, ("b",))
        self.assertIs(scoped.exec_return, orch.exec_return)


class TestIsDisaggregated(unittest.TestCase):
    def test_follows_the_bound_suite(self):
        config = load_config()
        self.assertTrue(is_disaggregated(config))
        config.bind_effective_topology(EffectiveVllmTopology("single", ("n",), 1), suite="single")
        self.assertFalse(is_disaggregated(config))
        self.assertFalse(is_disaggregated(object()))


class TestKvTransferConfig(unittest.TestCase):
    def test_moriio_keeps_user_options_and_sets_the_managed_ones(self):
        server = load_config(connector="MoRIIOConnector").server_params
        server.kv_connector_extra_config = {"read_mode": True, "backend": "rdma"}
        config = vllm_disagg_job.kv_transfer_config(server, "decode", PREFILL)
        self.assertEqual(config["kv_role"], "kv_consumer")
        self.assertEqual(
            config["kv_connector_extra_config"],
            {
                "read_mode": True,
                "backend": "rdma",
                "proxy_ip": PREFILL,
                "proxy_ping_port": "36367",
                "http_port": "8200",
                "handshake_port": "6301",
                "notify_port": "61005",
            },
        )

    def test_mooncake_sets_only_the_connector_and_role_without_options(self):
        server = load_config(connector="MooncakeConnector").server_params
        self.assertEqual(
            vllm_disagg_job.kv_transfer_config(server, "prefill", PREFILL),
            {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
        )

    def test_mooncake_passes_user_options_through(self):
        server = load_config(connector="MooncakeConnector").server_params
        server.kv_connector_extra_config = {"num_workers": 4}
        config = vllm_disagg_job.kv_transfer_config(server, "decode", PREFILL)
        self.assertEqual(config["kv_connector_extra_config"], {"num_workers": 4})

    def test_only_the_mooncake_prefill_role_has_connector_environment(self):
        mooncake = load_config(connector="MooncakeConnector").server_params
        self.assertEqual(vllm_disagg_job.role_env(mooncake, "prefill"), {"VLLM_MOONCAKE_BOOTSTRAP_PORT": "8998"})
        self.assertEqual(vllm_disagg_job.role_env(mooncake, "decode"), {})
        moriio = load_config(connector="MoRIIOConnector").server_params
        self.assertEqual(vllm_disagg_job.role_env(moriio, "prefill"), {})

    def test_nixl_sets_only_the_connector_and_role(self):
        server = load_config().server_params
        self.assertEqual(server.kv_transfer_backend, "nixl")
        self.assertEqual(
            vllm_disagg_job.kv_transfer_config(server, "decode", PREFILL),
            {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
        )

    def test_both_nixl_roles_get_the_side_channel_port(self):
        server = load_config().server_params
        for role in ("prefill", "decode"):
            self.assertEqual(vllm_disagg_job.role_env(server, role), {"VLLM_NIXL_SIDE_CHANNEL_PORT": "5600"}, role)


class TestVllmDisaggJobSetup(unittest.TestCase):
    def test_requires_a_disaggregated_topology(self):
        config = load_config()
        config.bind_effective_topology(EffectiveVllmTopology("distributed", (PREFILL, DECODE), 2), suite="distributed")
        with self.assertRaisesRegex(ValueError, "disaggregated topology"):
            new_job(config=config)

    def test_topology_hosts_must_match_the_orchestrator(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            new_job(orch=FakeOrch(hosts=[DECODE, PREFILL]))

    def test_roles_are_scoped_to_their_own_hosts(self):
        job = new_job()
        self.assertEqual(job.prefill.orch.hosts, (PREFILL,))
        self.assertEqual(job.decode.orch.hosts, (DECODE,))
        self.assertEqual((job.head, job.nnodes, job.port_no), (PREFILL, "2", "8888"))
        self.assertEqual(job.prefill_url, f"http://{PREFILL}:8100")
        self.assertEqual(job.decode_url, f"http://{DECODE}:8200")

    def test_server_argv_uses_vllm_flags_per_role(self):
        job = new_job()
        prefill = " ".join(job.prefill._server_argv(0))
        decode = " ".join(job.decode._server_argv(0))
        for argv in (prefill, decode):
            self.assertIn("--tensor-parallel-size 8", argv)
            self.assertIn("--max-model-len 2056", argv)
            self.assertIn("--gpu-memory-utilization 0.5", argv)
        self.assertIn("--port 8100", prefill)
        self.assertIn("--max-num-seqs 64", prefill)
        self.assertIn("--max-num-batched-tokens 8192", prefill)
        self.assertIn("--port 8200", decode)
        self.assertIn("--max-num-seqs 256", decode)
        self.assertIn("--max-num-batched-tokens 512", decode)

    def test_each_role_gets_its_own_kv_transfer_config(self):
        job = new_job(config=load_config(connector="MoRIIOConnector"))
        for role, kv_role, host, port in (
            (job.prefill, "kv_producer", PREFILL, "8100"),
            (job.decode, "kv_consumer", DECODE, "8200"),
        ):
            expected = {
                "kv_connector": "MoRIIOConnector",
                "kv_role": kv_role,
                "kv_connector_extra_config": {
                    "proxy_ip": PREFILL,
                    "proxy_ping_port": "36367",
                    "http_port": port,
                    "handshake_port": "6301",
                    "notify_port": "61005",
                },
            }
            self.assertEqual(role.variant.server_params.engine_args["kv_transfer_config"], expected, host)
            self.assertIn(
                "--kv-transfer-config " + json.dumps(expected, separators=(",", ":")), " ".join(role._server_argv(0))
            )

    def test_roles_do_not_change_the_shared_variant(self):
        job = new_job()
        self.assertEqual(job.variant.server_params.port, 8888)
        self.assertNotIn("max_num_seqs", job.variant.server_params.engine_args)
        self.assertNotIn("kv_transfer_config", job.variant.server_params.engine_args)

    def test_client_divides_throughput_by_both_roles_gpus(self):
        job = new_job()
        self.assertEqual((job.client.tp, job.client.pp), ("16", "1"))
        self.assertEqual(job.client.orch.hosts, (PREFILL,))

    def test_signature_changes_with_either_role_or_the_proxy_port(self):
        base = new_job().server_signature()
        self.assertEqual(base[0], "disaggregated")
        self.assertEqual(base, new_job().server_signature())

        config = load_config()
        config.server_params.decode_engine_args = {"max_num_seqs": 512}
        self.assertNotEqual(base, new_job(config=config).server_signature())

        config = load_config()
        config.server_params.port = 9000
        self.assertNotEqual(base, new_job(config=config).server_signature())

    def test_max_model_len_is_set_on_both_roles(self):
        job = new_job()
        job.max_model_len = 4096
        self.assertEqual((job.prefill.max_model_len, job.decode.max_model_len), (4096, 4096))
        self.assertEqual(job.max_model_len, 4096)


class TestVllmDisaggJobLaunch(unittest.TestCase):
    def test_build_server_cmd_writes_role_scripts_and_proxy_dir(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.build_server_cmd()
        for host in (PREFILL, DECODE):
            self.assertTrue(commands_for(orch, host, "server_env_script"), host)
        self.assertTrue(commands_for(orch, PREFILL, "mkdir -p"))
        self.assertFalse(commands_for(orch, DECODE, "proxy"))

    def test_each_role_launches_on_its_own_host_and_port(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.build_server_cmd()
        job.start_server()
        for host, port in ((PREFILL, "8100"), (DECODE, "8200")):
            launches = commands_for(orch, host, "vllm serve")
            self.assertEqual(len(launches), 1, host)
            self.assertIn(f"--port {port}", launches[0])
            self.assertIn("NixlConnector", launches[0])

    def test_each_nixl_role_advertises_its_own_host_as_the_side_channel(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.build_server_cmd()
        job.start_server()
        for host in (PREFILL, DECODE):
            launch = commands_for(orch, host, "vllm serve")[0]
            self.assertIn(f"export VLLM_NIXL_SIDE_CHANNEL_HOST={host}", launch)
            self.assertIn("VLLM_NIXL_SIDE_CHANNEL_PORT=5600", " ".join(commands_for(orch, host, "server_env_script")))

    def test_other_connectors_launch_without_a_side_channel_host(self):
        for connector in ("MoRIIOConnector", "MooncakeConnector"):
            with self.subTest(connector=connector):
                orch = FakeOrch(hosts=[PREFILL, DECODE])
                job = new_job(orch, config=load_config(connector=connector))
                job.build_server_cmd()
                job.start_server()
                for host in (PREFILL, DECODE):
                    self.assertNotIn("NIXL", commands_for(orch, host, "vllm serve")[0])

    def test_each_role_can_be_launched_on_its_own(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.build_server_cmd()
        job.start_prefill()
        self.assertEqual(len(commands_for(orch, PREFILL, "vllm serve")), 1)
        self.assertEqual(commands_for(orch, DECODE, "vllm serve"), [])
        job.start_decode()
        self.assertEqual(len(commands_for(orch, DECODE, "vllm serve")), 1)
        self.assertEqual(len(commands_for(orch, PREFILL, "vllm serve")), 1)

    def test_servers_become_ready_before_the_proxy_is_started(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch)
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            job.wait_servers_ready()
            self.assertEqual(commands_for(orch, PREFILL, "base64 -d"), [])
            job.start_proxy()
        self.assertEqual(len(commands_for(orch, PREFILL, "base64 -d")), 1)
        self.assertTrue(commands_for(orch, PREFILL, "/health"))

    def test_mooncake_prefill_sets_the_bootstrap_port_and_decode_sets_none(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch, config=load_config(connector="MooncakeConnector"))
        job.build_server_cmd()
        prefill_env = " ".join(commands_for(orch, PREFILL, "server_env_script"))
        decode_env = " ".join(commands_for(orch, DECODE, "server_env_script"))
        self.assertIn("VLLM_MOONCAKE_BOOTSTRAP_PORT=8998", prefill_env)
        self.assertNotIn("MOONCAKE", decode_env)

    def test_moriio_sets_no_connector_environment(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        new_job(orch, config=load_config(connector="MoRIIOConnector")).build_server_cmd()
        for host in (PREFILL, DECODE):
            self.assertNotIn("MOONCAKE", " ".join(commands_for(orch, host, "server_env_script")))

    def test_is_ready_needs_both_roles(self):
        job = new_job()
        with mock.patch.object(job.prefill, "is_ready", return_value=True):
            with mock.patch.object(job.decode, "is_ready", return_value=False):
                self.assertFalse(job.is_ready())
            with mock.patch.object(job.decode, "is_ready", return_value=True):
                self.assertTrue(job.is_ready())

    def test_wait_ready_starts_the_proxy_on_the_head_after_both_roles_are_up(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch, config=load_config(connector="MoRIIOConnector"))
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            job.wait_ready()
        launches = commands_for(orch, PREFILL, "base64 -d")
        self.assertEqual(len(launches), 1)
        self.assertIn("--connector MoRIIOConnector", launches[0])
        self.assertIn("--port 8888", launches[0])
        self.assertIn(f"--prefill-url http://{PREFILL}:8100", launches[0])
        self.assertIn(f"--decode-url http://{DECODE}:8200", launches[0])
        self.assertIn("--ping-port 36367", launches[0])
        self.assertNotIn("--bootstrap-port", launches[0])
        self.assertFalse(commands_for(orch, DECODE, "base64 -d"))
        self.assertTrue(commands_for(orch, PREFILL, "/health"))

    def test_the_mooncake_proxy_gets_the_bootstrap_port(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch, config=load_config(connector="MooncakeConnector"))
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            job.wait_ready()
        launch = commands_for(orch, PREFILL, "base64 -d")[0]
        self.assertIn("--connector MooncakeConnector", launch)
        self.assertIn("--bootstrap-port 8998", launch)
        self.assertNotIn("--ping-port", launch)

    def test_the_nixl_proxy_gets_no_connector_port(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch)
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            job.wait_ready()
        launch = commands_for(orch, PREFILL, "base64 -d")[0]
        self.assertIn("--connector NixlConnector", launch)
        self.assertNotIn("--bootstrap-port", launch)
        self.assertNotIn("--ping-port", launch)

    def test_wait_ready_times_out_without_starting_the_proxy(self):
        orch = ScriptedOrch([PREFILL, DECODE], ready=False)
        job = new_job(orch)
        for role in (job.prefill, job.decode):
            role._server_poll_count = 2
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            with self.assertRaisesRegex(
                RuntimeError, f"did not become ready before timeout: prefill on {PREFILL}, decode on {DECODE}"
            ):
                job.wait_ready()
        self.assertFalse(commands_for(orch, PREFILL, "base64 -d"))

    def test_only_the_role_still_waiting_is_named_on_timeout(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch)
        for role in (job.prefill, job.decode):
            role._server_poll_count = 2
        with mock.patch.object(job.prefill, "is_ready", return_value=True):
            with mock.patch.object(job.decode, "is_ready", return_value=False):
                with mock.patch.object(vllm_disagg_job.time, "sleep"):
                    with self.assertRaises(RuntimeError) as raised:
                        job.wait_servers_ready()
        message = str(raised.exception)
        self.assertTrue(message.endswith(f"decode on {DECODE}"), message)
        self.assertNotIn("prefill", message)
        self.assertFalse(commands_for(orch, PREFILL, "base64 -d"))

    def test_proxy_launch_failure_is_reported(self):
        orch = ScriptedOrch([PREFILL, DECODE], launch_exit=1)
        job = new_job(orch)
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "proxy failed to launch"):
                job.wait_ready()

    def test_unhealthy_proxy_reports_its_log(self):
        orch = ScriptedOrch([PREFILL, DECODE], healthy=False)
        job = new_job(orch)
        job.PROXY_HEALTH_POLLS = 2
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            with self.assertRaisesRegex(
                RuntimeError, r"not healthy \(last /health answer: HTTP 000\): proxy traceback"
            ):
                job.wait_ready()

    def test_a_role_that_is_down_is_named_in_the_error(self):
        down = json.dumps({"prefill": 200, "decode": None, "pid": 4242})
        orch = ScriptedOrch([PREFILL, DECODE], health=(503, down))
        job = new_job(orch)
        job.PROXY_HEALTH_POLLS = 2
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            with self.assertRaises(RuntimeError) as raised:
                job.wait_ready()
        self.assertIn('HTTP 503: {"prefill": 200, "decode": null, "pid": 4242}', str(raised.exception))
        self.assertIn("proxy traceback", str(raised.exception))

    def test_another_process_answering_the_port_is_not_the_proxy(self):
        answers = {
            "another pid": json.dumps({"prefill": 200, "decode": 200, "pid": 999}),
            "no pid": "",
            "not JSON": "ok",
            "not a map": "[1, 2]",
        }
        for name, body in answers.items():
            with self.subTest(answer=name):
                orch = ScriptedOrch([PREFILL, DECODE], health=(200, body))
                job = new_job(orch)
                with mock.patch.object(vllm_disagg_job.time, "sleep"):
                    with self.assertRaisesRegex(RuntimeError, "something other than the vllm disaggregated proxy"):
                        job.wait_ready()
                self.assertEqual(len(commands_for(orch, PREFILL, "curl -s -w")), 1)

    def test_an_empty_pid_file_is_not_the_proxy(self):
        orch = ScriptedOrch([PREFILL, DECODE], proxy_pid="")
        job = new_job(orch)
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "proxy.pid is empty"):
                job.wait_ready()

    def test_the_proxy_runs_unbuffered_so_its_log_has_its_output(self):
        orch = ScriptedOrch([PREFILL, DECODE])
        job = new_job(orch)
        with mock.patch.object(vllm_disagg_job.time, "sleep"):
            job.wait_ready()
        self.assertIn("python3 -u ", commands_for(orch, PREFILL, "base64 -d")[0])

    def test_stop_server_stops_the_proxy_then_both_roles(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.stop_server()
        self.assertIn("proxy.pid", orch.commands[0][0])
        self.assertEqual(orch.commands[0][1], [PREFILL])
        stopped_hosts = {hosts[0] for _, hosts in orch.commands[1:] if hosts}
        self.assertEqual(stopped_hosts, {PREFILL, DECODE})

    def test_client_targets_the_proxy_from_the_head(self):
        orch = FakeOrch(hosts=[PREFILL, DECODE])
        job = new_job(orch)
        job.run_client()
        benches = commands_for(orch, PREFILL, "vllm bench serve")
        self.assertEqual(len(benches), 1)
        self.assertIn("--base-url http://0.0.0.0:8888", benches[0])
        self.assertFalse([cmd for cmd, hosts in orch.commands if hosts == [DECODE]])


if __name__ == "__main__":
    unittest.main()
