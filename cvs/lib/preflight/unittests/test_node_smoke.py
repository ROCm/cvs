"""Unit tests for Primus node_smoke preflight integration."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.node_smoke import (
    _JSON_BEGIN,
    _JSON_END,
    _resolve_dump_path,
    NodeSmokeCheck,
    build_node_smoke_flags,
    build_remote_node_smoke_command,
    missing_socket_ifname_warning,
    parse_node_smoke_output,
    resolve_rdma_gid_index,
    resolve_rdma_interfaces,
    resolve_expected_rdma_nic_count,
)
from cvs.lib.preflight.remote_run import EXIT_MARKER, REMOTE_TIMEOUT_MARKER, RUN_TAG_ENV
from cvs.unittests.support import TMP, skip_unless_shell_tools


def _clean_cleanup(cmd, hosts=None, **kwargs):
    return {host: {"output": "", "exit_code": 0} for host in hosts}


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    orch.config = {"env_vars": {}}
    orch.exec_on_host_isolated.side_effect = _clean_cleanup
    return orch


class TestMissingSocketIfnameWarning(unittest.TestCase):
    def test_names_section_field_and_tier(self):
        warning = missing_socket_ifname_warning("node_smoke_tier1", "Node Smoke Tier 2")
        self.assertIn("node_smoke_tier1.nccl_socket_ifname", warning)
        self.assertIn("Node Smoke Tier 2", warning)
        self.assertIn("more than one IP interface", warning)
        self.assertIn("timeout or low RCCL bandwidth", warning)


class TestBuildNodeSmokeFlags(unittest.TestCase):
    def test_default_flags_include_dump_path(self):
        flags = build_node_smoke_flags(dump_path=f"{TMP}/smoke")
        self.assertIn("--dump-path /tmp/smoke", flags)

    def test_empty_dump_path_uses_default(self):
        flags = build_node_smoke_flags(dump_path="")
        self.assertIn("--dump-path output/preflight", flags)

    def test_resolve_dump_path_from_empty_config_value(self):
        cfg = {
            "reporting": {"artifacts_root_dir": "/home/{user-id}/preflight"},
            "node_smoke": {"dump_path": ""},
        }
        self.assertEqual(_resolve_dump_path(cfg), "/home/{user-id}/preflight/node_smoke")

    def test_resolve_dump_path_without_reporting_section(self):
        cfg = {"node_smoke": {"dump_path": ""}}
        self.assertEqual(_resolve_dump_path(cfg), f"{TMP}/preflight/node_smoke")

    def test_rdma_and_host_limits(self):
        flags = build_node_smoke_flags(
            dump_path="/home/testuser/preflight",
            expected_rdma_nics=8,
            ulimit_l_min_gb=64,
            shm_min_gb=16,
            allow_foreign_procs=True,
        )
        self.assertIn("--expected-rdma-nics 8", flags)
        self.assertIn("--ulimit-l-min-gb 64", flags)
        self.assertIn("--shm-min-gb 16", flags)
        self.assertIn("--allow-foreign-procs", flags)

    def test_extra_args_forwarded(self):
        flags = build_node_smoke_flags(
            dump_path=f"{TMP}/smoke",
            extra_args=["--no-clean-dump-path", "--allow-foreign-procs"],
        )
        self.assertIn("--no-clean-dump-path", flags)
        self.assertIn("--allow-foreign-procs", flags)

    def test_tier2_perf_flags(self):
        flags = build_node_smoke_flags(
            dump_path=f"{TMP}/smoke",
            tier2_perf=True,
            gemm_tflops_min=700,
            hbm_gbs_min=4500,
            rccl_gbs_min=180,
            rccl_size_mb=64,
            rccl_timeout_sec=120,
        )
        self.assertIn("--tier2-perf", flags)
        self.assertIn("--gemm-tflops-min 700", flags)
        self.assertIn("--hbm-gbs-min 4500", flags)
        self.assertIn("--rccl-gbs-min 180", flags)
        self.assertIn("--rccl-size-mb 64", flags)
        self.assertIn("--rccl-timeout-sec 120", flags)

    def test_tier2_perf_off_omits_threshold_flags(self):
        flags = build_node_smoke_flags(
            dump_path=f"{TMP}/smoke",
            tier2_perf=False,
            gemm_tflops_min=700,
        )
        self.assertNotIn("--tier2-perf", flags)
        self.assertNotIn("--gemm-tflops-min", flags)


class TestBuildRemoteCommand(unittest.TestCase):
    def test_includes_distributed_env_and_json_markers(self):
        cmd = build_remote_node_smoke_command(
            primus_dir="/home/testuser/Primus",
            venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
            node_rank=1,
            nnodes=4,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path=f"{TMP}/preflight/node_smoke",
            smoke_flags="--dump-path /tmp/preflight/node_smoke",
            run_id="run123",
            ssh_timeout=300,
            nccl_ib_hca="rdma0,rdma1",
            nccl_ib_gid_index=3,
        )
        self.assertIn("export NODE_RANK=1", cmd)
        self.assertIn("export NNODES=4", cmd)
        self.assertIn("export MASTER_ADDR=node0", cmd)
        self.assertIn("/home/testuser/Primus/runner/primus-cli direct --single -- node_smoke", cmd)
        self.assertIn(_JSON_BEGIN, cmd)
        self.assertIn(_JSON_END, cmd)
        self.assertIn("NCCL_IB_HCA=rdma0,rdma1", cmd)
        self.assertIn("NCCL_IB_GID_INDEX=3", cmd)

    @skip_unless_shell_tools("bash", "timeout", "date", "cat", "hostname")
    def test_reads_this_nodes_json_from_a_shared_dump_path(self):
        """Every node writes smoke/<short host>.json to one shared dir; read only our own."""
        with tempfile.TemporaryDirectory() as root:
            primus = os.path.join(root, "Primus")
            os.makedirs(os.path.join(primus, "runner"))
            cli = os.path.join(primus, "runner", "primus-cli")
            with open(cli, "w") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(cli, 0o700)
            dump = os.path.join(root, "node_smoke")
            os.makedirs(os.path.join(dump, "smoke"))
            me = socket.gethostname().split(".")[0]
            for host in ("0000-sorts-first", me):
                with open(os.path.join(dump, "smoke", f"{host}.json"), "w") as f:
                    json.dump({"host": host, "status": "PASS"}, f)
            cmd = build_remote_node_smoke_command(
                primus_dir=primus,
                venv_activate="/dev/null",
                node_rank=1,
                nnodes=2,
                master_addr="node0",
                master_port=1234,
                gpus_per_node=8,
                dump_path=dump,
                smoke_flags="",
                run_id="run123",
                ssh_timeout=300,
            )
            out = subprocess.run(
                ["bash", "-c", cmd], capture_output=True, text=True, check=True, start_new_session=True
            ).stdout
        self.assertEqual(parse_node_smoke_output(out)["node_payload"]["host"], me)

    def test_tags_and_bounds_the_launch(self):
        cmd = build_remote_node_smoke_command(
            primus_dir="/home/testuser/Primus",
            venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
            node_rank=0,
            nnodes=2,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path=f"{TMP}/preflight/node_smoke",
            smoke_flags="",
            run_id="run123",
            ssh_timeout=300,
        )
        self.assertIn(f"export {RUN_TAG_ENV}=run123 &&", cmd)
        self.assertIn("timeout -k 5 290 /home/testuser/Primus/runner/primus-cli direct --single", cmd)
        self.assertTrue(cmd.endswith("exit $rc"))


class TestParseNodeSmokeOutput(unittest.TestCase):
    def test_remote_timeout_fails_even_with_a_pass_payload(self):
        payload = '{"host": "node0", "status": "PASS"}'
        output = f"{_JSON_BEGIN}\n{payload}\n{_JSON_END}\n{REMOTE_TIMEOUT_MARKER}\n"
        parsed = parse_node_smoke_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))

    def test_ssh_timeout_marker_fails_after_status_line(self):
        output = "wrote /tmp/smoke/host.json status=PASS\nWARNING Timeout()\nABORT: Timeout Error in Host: node0"
        self.assertEqual(parse_node_smoke_output(output)["status"], "FAIL")

    def test_parse_status_from_log_line(self):
        output = "some log\nwrote /tmp/smoke/host.json status=PASS duration=12.3s\n"
        parsed = parse_node_smoke_output(output)
        self.assertEqual(parsed["status"], "PASS")

    def test_parse_embedded_json(self):
        payload = '{"host": "node0", "status": "FAIL", "fail_reasons": ["gpu_processes: pid=99"]}'
        output = f"log line\n{_JSON_BEGIN}\n{payload}\n{_JSON_END}\n"
        parsed = parse_node_smoke_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertEqual(parsed["fail_reasons"], ["gpu_processes: pid=99"])
        self.assertIsNotNone(parsed["node_payload"])

    def test_empty_output_fails(self):
        parsed = parse_node_smoke_output("")
        self.assertEqual(parsed["status"], "FAIL")


class TestResolveRdmaConfig(unittest.TestCase):
    def test_expected_nic_count_parses_or_is_optional(self):
        self.assertIsNone(resolve_expected_rdma_nic_count({}))
        self.assertEqual(
            resolve_expected_rdma_nic_count({'connectivity_check': {'rdma': {'expected_nic_count': '8'}}}), 8
        )
        for value in (0, 'abc'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'positive integer'):
                resolve_expected_rdma_nic_count({'connectivity_check': {'rdma': {'expected_nic_count': value}}})

    def test_node_smoke_uses_explicit_count_then_interface_length(self):
        cfg = {'connectivity_check': {'rdma': {'interfaces': ['rdma0', 'rdma1'], 'expected_nic_count': 8}}}
        self.assertIn('--expected-rdma-nics 8', NodeSmokeCheck(_make_orch(MagicMock()), ['n1'], cfg)._smoke_flags())
        cfg['node_smoke_tier1'] = {'expected_rdma_nics': 6}
        self.assertIn('--expected-rdma-nics 6', NodeSmokeCheck(_make_orch(MagicMock()), ['n1'], cfg)._smoke_flags())
        del cfg['node_smoke_tier1']
        del cfg['connectivity_check']['rdma']['expected_nic_count']
        self.assertIn('--expected-rdma-nics 2', NodeSmokeCheck(_make_orch(MagicMock()), ['n1'], cfg)._smoke_flags())

    def test_interfaces_from_connectivity_check_rdma(self):
        cfg = {
            "connectivity_check": {"rdma": {"interfaces": ["rdma0", "rdma1"], "gid_index": "3"}},
        }
        self.assertEqual(resolve_rdma_interfaces(cfg), ["rdma0", "rdma1"])
        self.assertEqual(resolve_rdma_gid_index(cfg), "3")

    def test_legacy_node_check_fallback(self):
        cfg = {
            "node_check": {"rdma_interfaces": ["legacy0"], "gid_index": "7"},
        }
        self.assertEqual(resolve_rdma_interfaces(cfg), ["legacy0"])
        self.assertEqual(resolve_rdma_gid_index(cfg), "7")


class TestNodeSmokeCheckRun(unittest.TestCase):
    def _config(self):
        return {
            "node_smoke": {
                "connectivity_mode": "run",
                "auto_setup": False,
                "primus_dir": "/home/testuser/Primus",
                "venv_activate": "/home/testuser/envs/preflight/.venv/bin/activate",
            }
        }

    def test_empty_ifname_with_tier2_warns_before_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("exec") or {
            "node0": "wrote /tmp/smoke/a.json status=PASS\n"
        }

        with patch.object(NodeSmokeCheck, "log_warning", side_effect=lambda message: order.append(message)):
            results = NodeSmokeCheck(_make_orch(phdl), ["node0"], self._config()).run()

        warnings = [item for item in order if "nccl_socket_ifname" in item]
        self.assertEqual(results["warnings"], [missing_socket_ifname_warning("node_smoke_tier1", "Node Smoke Tier 2")])
        self.assertEqual(order[-1], "exec")
        self.assertEqual(len(warnings), 1)
        command = phdl.exec_cmd_list.call_args.args[0][0]
        self.assertNotIn("NCCL_SOCKET_IFNAME", command)
        self.assertNotIn("GLOO_SOCKET_IFNAME", command)

    def test_empty_ifname_tier2_off_no_warning(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        cfg = self._config()
        cfg["node_smoke"]["tier2_perf"] = False

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertEqual(results["warnings"], [])
        self.assertFalse(any("nccl_socket_ifname" in call.args[0] for call in log_warning.call_args_list))

    def test_cluster_ifname_suppresses_warning(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        orch = _make_orch(phdl)
        orch.config["env_vars"]["NCCL_SOCKET_IFNAME"] = "if0"

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(results["warnings"], [])
        log_warning.assert_not_called()
        self.assertNotIn("export NCCL_SOCKET_IFNAME=", phdl.exec_cmd_list.call_args.args[0][0])

    def test_empty_cluster_ifname_still_warns(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        orch = _make_orch(phdl)
        orch.config["env_vars"]["NCCL_SOCKET_IFNAME"] = ""

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(len(results["warnings"]), 1)
        self.assertEqual(log_warning.call_count, 1)
        self.assertIn("node_smoke_tier1.nccl_socket_ifname", log_warning.call_args.args[0])

    def test_explicit_ifname_no_warning_and_gloo_follows(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        cfg = self._config()
        cfg["node_smoke"].update({"nccl_socket_ifname": "if0", "gloo_socket_ifname": ""})

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertEqual(results["warnings"], [])
        self.assertFalse(any("nccl_socket_ifname" in call.args[0] for call in log_warning.call_args_list))
        command = phdl.exec_cmd_list.call_args.args[0][0]
        self.assertIn("export NCCL_SOCKET_IFNAME=if0", command)
        self.assertIn("export GLOO_SOCKET_IFNAME=if0", command)

    def test_explicit_gloo_ifname_wins(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        cfg = self._config()
        cfg["node_smoke"].update({"nccl_socket_ifname": "if0", "gloo_socket_ifname": "if1"})

        NodeSmokeCheck(_make_orch(phdl), ["node0"], cfg).run()

        command = phdl.exec_cmd_list.call_args.args[0][0]
        self.assertIn("export NCCL_SOCKET_IFNAME=if0", command)
        self.assertIn("export GLOO_SOCKET_IFNAME=if1", command)

    def test_skipped_run_does_not_warn(self):
        phdl = MagicMock()
        cfg = self._config()
        cfg["node_smoke"]["connectivity_mode"] = "skip"

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertTrue(results["skipped"])
        self.assertNotIn("warnings", results)
        log_warning.assert_not_called()
        phdl.exec_cmd_list.assert_not_called()

    def test_exec_cmd_list_aligns_with_reachable_hosts_subset(self):
        """cmd_list[i] must match reachable_hosts[i]; non-target hosts get 'true'."""
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1", "node2"]
        phdl.exec_cmd_list.return_value = {
            "node0": "wrote /tmp/smoke/a.json status=PASS\n",
            "node1": "skipped",
            "node2": "wrote /tmp/smoke/c.json status=PASS\n",
        }

        checker = NodeSmokeCheck(_make_orch(phdl), ["node0", "node2"], self._config())
        results = checker.run()

        cmd_list = phdl.exec_cmd_list.call_args[0][0]
        self.assertEqual(len(cmd_list), len(phdl.reachable_hosts))
        self.assertEqual(cmd_list[1], "true")
        self.assertIn("primus-cli", cmd_list[0])
        self.assertIn("primus-cli", cmd_list[2])
        self.assertIn("export NODE_RANK=0", cmd_list[0])
        self.assertIn("export NODE_RANK=1", cmd_list[2])
        self.assertEqual(set(results["node_results"]), {"node0", "node2"})
        self.assertEqual(results["node_results"]["node0"]["node_rank"], 0)
        self.assertEqual(results["node_results"]["node2"]["node_rank"], 1)

    def test_tier2_perf_extends_ssh_timeout(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}

        cfg = self._config()
        cfg["node_smoke"]["tier2_perf"] = True
        cfg["node_smoke"]["ssh_timeout"] = 300
        checker = NodeSmokeCheck(_make_orch(phdl), ["node0"], cfg)
        checker.run()

        timeout = phdl.exec_cmd_list.call_args.kwargs.get("timeout") or phdl.exec_cmd_list.call_args[1].get("timeout")
        self.assertEqual(timeout, 600)
        cmd = phdl.exec_cmd_list.call_args[0][0][0]
        self.assertIn("--tier2-perf", cmd)
        self.assertIn("--gemm-tflops-min 600", cmd)
        self.assertIn("--hbm-gbs-min 2000", cmd)
        self.assertIn("--rccl-gbs-min 100", cmd)

    def test_cleanup_runs_on_host_after_launch_with_the_launched_tag(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "wrote /tmp/smoke/a.json status=PASS\n",
            "node1": "wrote /tmp/smoke/b.json status=PASS\n",
        }
        orch = _make_orch(phdl)
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("launch") or phdl.exec_cmd_list.return_value
        orch.exec_on_host_isolated.side_effect = lambda cmd, hosts=None, **k: order.append("cleanup") or _clean_cleanup(
            cmd, hosts
        )

        NodeSmokeCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(order, ["launch", "cleanup"])
        orch.exec.assert_not_called()
        self.assertEqual(orch.exec_on_host_isolated.call_args.kwargs["hosts"], ["node0", "node1"])
        launched = phdl.exec_cmd_list.call_args.args[0]
        run_ids = {re.search(rf"export {RUN_TAG_ENV}=(\w+)", c).group(1) for c in launched}
        self.assertEqual(len(run_ids), 1)
        self.assertIn(f"{RUN_TAG_ENV}={run_ids.pop()}", orch.exec_on_host_isolated.call_args.args[0])

    def test_cleanup_still_targets_a_node_pruned_during_the_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]

        def launch(*args, **kwargs):
            phdl.reachable_hosts = ["node0"]
            return {
                "node0": "wrote /tmp/smoke/a.json status=PASS\n",
                "node1": "ABORT: Host Unreachable Error",
            }

        phdl.exec_cmd_list.side_effect = launch
        orch = _make_orch(phdl)

        NodeSmokeCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(orch.exec_on_host_isolated.call_args.kwargs["hosts"], ["node0", "node1"])
        orch.exec_on_host.assert_not_called()
        self.assertEqual(phdl.reachable_hosts, ["node0"])

    def test_cleanup_that_could_not_reach_a_node_is_warned_about(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "wrote /tmp/smoke/a.json status=PASS\n",
            "node1": "wrote /tmp/smoke/b.json status=PASS\n",
        }
        orch = _make_orch(phdl)
        orch.exec_on_host_isolated.side_effect = lambda cmd, hosts=None, **k: {
            "node0": {"output": "", "exit_code": 0},
            "node1": {"output": "ABORT: Host Unreachable Error", "exit_code": -1},
        }

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        messages = [c.args[0] for c in log_warning.call_args_list if "process cleanup" in c.args[0]]
        self.assertEqual(len(messages), 1)
        self.assertIn("node1", messages[0])
        self.assertIn("Tier 1", messages[0])

    def test_cleanup_runs_when_launch_raises(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.side_effect = RuntimeError("ssh broke")
        orch = _make_orch(phdl)

        with self.assertRaises(RuntimeError):
            NodeSmokeCheck(orch, ["node0"], self._config()).run()

        orch.exec_on_host_isolated.assert_called_once()

    def test_cleanup_failure_is_logged_not_raised(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "wrote /tmp/smoke/a.json status=PASS\n"}
        orch = _make_orch(phdl)
        orch.exec_on_host_isolated.side_effect = RuntimeError("unreachable")

        with patch.object(NodeSmokeCheck, "log_warning") as log_warning:
            results = NodeSmokeCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        self.assertTrue(any("process cleanup failed" in c.args[0] for c in log_warning.call_args_list))

    def test_no_cleanup_when_skipped(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        orch = _make_orch(phdl)
        cfg = self._config()
        cfg["node_smoke"]["connectivity_mode"] = "skip"

        NodeSmokeCheck(orch, ["node0"], cfg).run()

        orch.exec_on_host_isolated.assert_not_called()

    def test_auto_setup_passes_orchestrator_not_handle(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        orch = _make_orch(phdl)
        cfg = self._config()
        cfg["node_smoke"]["auto_setup"] = True

        with patch("cvs.lib.preflight.primus_setup.PrimusSetup") as setup_cls:
            setup_cls.return_value.run.return_value = {
                "status": "FAIL",
                "message": "setup failed",
                "node_results": {},
            }
            NodeSmokeCheck(orch, ["node0"], cfg).run()

        self.assertIs(setup_cls.call_args.args[0], orch)


class TestPreflightNodeSmokeReporting(unittest.TestCase):
    def test_preflight_check_display_names(self):
        from cvs.lib.preflight.report import preflight_check_display_name

        self.assertEqual(preflight_check_display_name("node_smoke_tier1"), "Node Smoke Tier 1")
        self.assertEqual(preflight_check_display_name("node_smoke_tier2"), "Node Smoke Tier 2")
        self.assertEqual(preflight_check_display_name("node_smoke_tier3"), "Node Smoke Tier 3")
        self.assertEqual(preflight_check_display_name("node_smoke"), "Node Smoke Tier 1")
        self.assertEqual(preflight_check_display_name("tier3_info"), "Node Smoke Tier 3")

    def test_node_smoke_tier_summaries_use_tier_labels(self):
        from cvs.lib.preflight.report import PreflightReportGenerator

        tier1_payload = {
            "tier1": {
                "per_gpu": [{"gpu": i, "status": "PASS"} for i in range(8)],
                "gpu_processes": {"ok": True},
                "nics": {"ok": True},
                "host_limits": {"ok": True},
                "gpu_low_level": {"ok": True},
                "xgmi": {"ok": True},
                "tooling": {"ok": True},
                "gpu_visibility": {"ok": True},
            },
            "tier2": {
                "per_gpu": [{"gpu": i, "gemm_tflops": 800, "hbm_gbs": 3000} for i in range(8)],
                "rccl": {"status": "PASS", "gbs": 120},
            },
        }
        tier1_results = {
            "tier2_perf": True,
            "gpus_per_node": 8,
            "tier1_tests_run": 15,
            "tier2_tests_run": 17,
            "node_results": {
                "node0": {"status": "PASS", "node_payload": tier1_payload},
                "node1": {"status": "PASS", "node_payload": tier1_payload},
            },
            "failed_nodes": [],
            "unknown_nodes": [],
            "passing_nodes": ["node0", "node1"],
            "total_nodes": 2,
            "tier2_thresholds": {
                "gemm_tflops_min": 600,
                "hbm_gbs_min": 2000,
                "rccl_gbs_min": 100,
            },
        }
        tier3_results = {
            "skipped": False,
            "node_results": {
                "node0": {"status": "PASS", "checks": ["host,gpu,network"]},
                "node1": {"status": "PASS", "checks": ["host,gpu,network"]},
            },
            "failed_nodes": [],
            "unknown_nodes": [],
            "passing_nodes": ["node0", "node1"],
            "total_nodes": 2,
        }

        generator = PreflightReportGenerator(None, {}, config_dict={})
        tier1_summary = generator._summarize_node_smoke_tier1_results(tier1_results)
        tier2_summary = generator._summarize_node_smoke_tier2_results(tier1_results)
        tier3_summary = generator._summarize_node_smoke_tier3_results(tier3_results)

        self.assertIn(
            "2/2 nodes passed Node Smoke Tier 1; 15 tests run per node",
            tier1_summary["summary"],
        )
        self.assertIn("Node Smoke Tier 2", tier2_summary["summary"])
        self.assertIn("17 tests run per node", tier2_summary["summary"])
        self.assertIn(
            "2/2 nodes passed Node Smoke Tier 3; 3 tests run cluster-wide",
            tier3_summary["summary"],
        )

        report_generator = PreflightReportGenerator(
            None,
            {
                "summary": {
                    "overall_status": "PASS",
                    "checks": {
                        "node_smoke_tier1": tier1_summary,
                        "node_smoke_tier2": tier2_summary,
                        "node_smoke_tier3": tier3_summary,
                    },
                    "recommendations": [],
                },
                "node_smoke_tier1": tier1_results,
                "node_smoke_tier3": tier3_results,
            },
            config_dict={},
        )
        html_out = report_generator._generate_html_content()
        self.assertIn("cvs-node-smoke-results", html_out)
        self.assertIn("?sort=result", html_out)
        self.assertIn("Node Smoke Tier 1", html_out)
        self.assertIn("Node Smoke Tier 2", html_out)
        self.assertIn("Node Smoke Tier 3", html_out)
        self.assertIn("GPU processes", html_out)
        self.assertIn("Large GEMM TFLOPS", html_out)
        # The shared metrics table used to prefix the node onto the check label
        # ("cluster: Host") and now puts the node in its own column ("Host").
        self.assertTrue("cluster: Host" in html_out or ">Host</td>" in html_out)


class TestTier3RankLogsHtml(unittest.TestCase):
    def _html(self, node_results):
        from cvs.lib.preflight.report import PreflightReportGenerator

        results = {"skipped": False, "node_results": node_results, "failed_nodes": ["node1"], "dump_path": "/d"}
        return PreflightReportGenerator(None, {}, config_dict={})._generate_node_smoke_tier3_html(results)

    def test_failed_node_rank_logs_are_in_the_report_and_escaped(self):
        html_out = self._html(
            {
                "node1": {
                    "status": "FAIL",
                    "fail_reasons": ["Primus launcher exited with status 134"],
                    "rank_log_dir": "/d/torchrun_logs/r",
                    "rank_logs": {"/d/torchrun_logs/r/attempt_0/3/stderr.log": "abort <rccl>"},
                }
            }
        )
        self.assertIn("Per-rank torchrun logs on node1", html_out)
        self.assertIn("/d/torchrun_logs/r/attempt_0/3/stderr.log", html_out)
        self.assertIn("abort &lt;rccl&gt;", html_out)

    def test_nodes_without_rank_logs_add_nothing(self):
        html_out = self._html({"node1": {"status": "FAIL", "rank_logs": {}}, "node2": {"status": "PASS"}})
        self.assertNotIn("Per-rank torchrun logs", html_out)


class TestTier3WarnSummary(unittest.TestCase):
    def _summary(self, tier3_results):
        from cvs.lib.preflight.report import PreflightReportGenerator

        generator = PreflightReportGenerator(None, {}, config_dict={})
        return generator._summarize_node_smoke_tier3_results(tier3_results)

    def test_warn_node_counts_as_passing_and_is_listed(self):
        summary = self._summary(
            {
                "skipped": False,
                "node_results": {
                    "node0": {"status": "WARN", "checks": ["host,gpu,network"]},
                    "node1": {"status": "PASS", "checks": ["host,gpu,network"]},
                },
                "failed_nodes": [],
                "unknown_nodes": [],
                "warn_nodes": ["node0"],
                "passing_nodes": ["node0", "node1"],
                "total_nodes": 2,
            }
        )
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["passing_nodes"], 2)
        self.assertEqual(summary["warn_nodes"], ["node0"])
        self.assertIn("2/2 nodes passed Node Smoke Tier 3", summary["summary"])
        self.assertIn("1 with warnings", summary["summary"])

    def test_warn_nodes_derived_from_node_results_when_not_provided(self):
        summary = self._summary(
            {
                "skipped": False,
                "node_results": {"node0": {"status": "WARN"}, "node1": {"status": "PASS"}},
                "failed_nodes": [],
                "unknown_nodes": [],
            }
        )
        self.assertEqual(summary["warn_nodes"], ["node0"])

    def test_clean_run_has_no_warning_suffix(self):
        summary = self._summary(
            {
                "skipped": False,
                "node_results": {"node0": {"status": "PASS"}},
                "failed_nodes": [],
                "unknown_nodes": [],
                "warn_nodes": [],
            }
        )
        self.assertEqual(summary["warn_nodes"], [])
        self.assertNotIn("with warnings", summary["summary"])


class TestLegacyNodeSmokeConfigNormalization(unittest.TestCase):
    def test_legacy_node_smoke_copied_to_tier1(self):
        from cvs.parsers.schemas import normalize_legacy_preflight_node_smoke_sections

        cfg = {"node_smoke": {"connectivity_mode": "run", "primus_dir": "/home/user/Primus"}}
        normalized, warning = normalize_legacy_preflight_node_smoke_sections(cfg)
        self.assertIsNotNone(warning)
        self.assertEqual(normalized["node_smoke_tier1"]["primus_dir"], "/home/user/Primus")
        self.assertEqual(normalized["node_smoke"]["primus_dir"], "/home/user/Primus")

    def test_canonical_tier1_not_overwritten_by_legacy(self):
        from cvs.parsers.schemas import normalize_legacy_preflight_node_smoke_sections

        cfg = {
            "node_smoke_tier1": {"primus_dir": "/tier1/Primus"},
            "node_smoke": {"primus_dir": "/legacy/Primus"},
        }
        normalized, warning = normalize_legacy_preflight_node_smoke_sections(cfg)
        self.assertIsNone(warning)
        self.assertEqual(normalized["node_smoke_tier1"]["primus_dir"], "/tier1/Primus")


class TestLauncherNonzeroExit(unittest.TestCase):
    def test_pass_payload_followed_by_nonzero_exit_fails(self):
        payload = '{"host": "node0", "status": "PASS"}'
        output = "%s\n%s\n%s\n%s=1\n" % (_JSON_BEGIN, payload, _JSON_END, EXIT_MARKER)
        parsed = parse_node_smoke_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("Primus launcher exited with status 1", parsed["fail_reasons"])

    def test_kill_without_timeout_marker_is_not_reported_as_a_timeout(self):
        output = "wrote /tmp/smoke/host.json status=PASS\n%s=137\n" % EXIT_MARKER
        parsed = parse_node_smoke_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertFalse(any("timed out" in reason for reason in parsed["fail_reasons"]))
        self.assertTrue(any("signal 9" in reason for reason in parsed["fail_reasons"]))

    def test_status_line_followed_by_nonzero_exit_fails(self):
        output = "wrote /tmp/smoke/host.json status=PASS\n%s=1\n" % EXIT_MARKER
        self.assertEqual(parse_node_smoke_output(output)["status"], "FAIL")

    def test_zero_exit_keeps_the_payload_status(self):
        payload = '{"host": "node0", "status": "PASS"}'
        output = "%s\n%s\n%s\n" % (_JSON_BEGIN, payload, _JSON_END)
        self.assertEqual(parse_node_smoke_output(output)["status"], "PASS")

    def test_timeout_keeps_its_own_reason(self):
        output = "status=PASS\n%s=124\n%s\n" % (EXIT_MARKER, REMOTE_TIMEOUT_MARKER)
        reasons = parse_node_smoke_output(output)["fail_reasons"]
        self.assertTrue(any("timed out" in reason for reason in reasons))


_SHOW_ENV = (
    'echo "run_tag=$CVS_PREFLIGHT_RUN_ID node_rank=$NODE_RANK nnodes=$NNODES master=$MASTER_ADDR:$MASTER_PORT"\n'
)


@skip_unless_shell_tools("bash", "timeout", "date", "cat", "hostname")
class TestComposedNodeSmokeCommand(unittest.TestCase):
    """Runs the command build_remote_node_smoke_command composes, against a fake primus-cli."""

    def _launch(self, cli_body, payload=None, ssh_timeout=300, node_rank=1):
        with tempfile.TemporaryDirectory() as root:
            primus = os.path.join(root, "Primus")
            os.makedirs(os.path.join(primus, "runner"))
            cli = os.path.join(primus, "runner", "primus-cli")
            with open(cli, "w") as f:
                f.write("#!/bin/sh\n" + cli_body)
            os.chmod(cli, 0o700)
            dump = os.path.join(root, "node_smoke")
            os.makedirs(os.path.join(dump, "smoke"))
            me = socket.gethostname().split(".")[0]
            if payload is not None:
                with open(os.path.join(dump, "smoke", me + ".json"), "w") as f:
                    json.dump(dict(payload, host=me), f)
            cmd = build_remote_node_smoke_command(
                primus_dir=primus,
                venv_activate="/dev/null",
                node_rank=node_rank,
                nnodes=2,
                master_addr="node0",
                master_port=1234,
                gpus_per_node=8,
                dump_path=dump,
                smoke_flags="",
                run_id="run123",
                ssh_timeout=ssh_timeout,
            )
            proc = subprocess.run(
                ["bash", "-c", cmd], capture_output=True, text=True, check=False, start_new_session=True
            )
        return proc, me

    def test_passing_launcher_exits_zero_and_prints_its_payload(self):
        proc, me = self._launch(_SHOW_ENV, payload={"status": "PASS"})
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn(EXIT_MARKER, proc.stdout)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["node_payload"]["host"], me)

    def test_launcher_gets_the_run_tag_and_distributed_environment(self):
        for rank in (0, 1):
            proc, _ = self._launch(_SHOW_ENV, payload={"status": "PASS"}, node_rank=rank)
            self.assertIn("run_tag=run123 node_rank=%d nnodes=2 master=node0:1234" % rank, proc.stdout)

    def test_launcher_that_writes_pass_json_then_exits_nonzero_is_a_fail(self):
        proc, _ = self._launch("exit 4\n", payload={"status": "PASS"})
        self.assertEqual(proc.returncode, 4)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("Primus launcher exited with status 4", parsed["fail_reasons"])

    def test_nonzero_exit_is_reported_when_the_last_output_line_has_no_trailing_newline(self):
        proc, _ = self._launch("printf 'status=PASS'\nexit 4\n", payload={"status": "PASS"})
        self.assertEqual(proc.returncode, 4)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("Primus launcher exited with status 4", parsed["fail_reasons"])

    def test_passing_launcher_without_a_trailing_newline_still_passes(self):
        proc, me = self._launch("printf 'status=PASS'\n", payload={"status": "PASS"})
        self.assertEqual(proc.returncode, 0)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["node_payload"]["host"], me)

    def test_failing_payload_keeps_its_reasons_next_to_the_exit_status(self):
        proc, _ = self._launch("exit 1\n", payload={"status": "FAIL", "fail_reasons": ["gpu_processes: pid=99"]})
        self.assertEqual(proc.returncode, 1)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("gpu_processes: pid=99", parsed["fail_reasons"])
        self.assertIn("Primus launcher exited with status 1", parsed["fail_reasons"])

    def test_hanging_launcher_is_stopped_before_the_ssh_timeout_and_fails_as_a_timeout(self):
        proc, _ = self._launch("echo partial-output\nsleep 60\n", payload={"status": "PASS"}, ssh_timeout=2)
        self.assertEqual(proc.returncode, 124)
        self.assertIn("partial-output", proc.stdout)
        self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)
        self.assertNotIn("ABORT: Timeout Error", proc.stdout)
        parsed = parse_node_smoke_output(proc.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))


if __name__ == "__main__":
    unittest.main()
