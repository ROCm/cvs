"""Unit tests for Primus Tier 3 preflight info integration."""

import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.primus_setup import PrimusSetup
from cvs.lib.preflight.tier3_info import (
    _REPORT_BEGIN,
    _REPORT_END,
    NODE_SMOKE_TIER3_SECTION,
    Tier3InfoCheck,
    _resolve_dump_path,
    build_preflight_info_flags,
    build_remote_preflight_info_command,
    parse_preflight_info_output,
    rank_log_dir,
    resolve_tier3_setting,
)
from cvs.lib.preflight.remote_run import EXIT_MARKER, REMOTE_TIMEOUT_MARKER, RUN_TAG_ENV
from cvs.unittests.support import TMP, skip_unless_shell_tools


def _clean_cleanup(cmd, hosts=None, **kwargs):
    return {host: {"output": "", "exit_code": 0} for host in hosts}


def _node_warn_messages(log_warning):
    """Per-node WARN findings only; the check also logs unrelated configuration warnings."""
    return [call.args[0] for call in log_warning.call_args_list if "Node Smoke Tier 3 WARN:" in call.args[0]]


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    orch.config = {"env_vars": {}}
    orch.exec_on_host_isolated.side_effect = _clean_cleanup
    return orch


class TestBuildPreflightInfoFlags(unittest.TestCase):
    def test_default_flags_include_host_gpu_network(self):
        flags = build_preflight_info_flags(dump_path=f"{TMP}/tier3")
        self.assertIn("--host", flags)
        self.assertIn("--gpu", flags)
        self.assertIn("--network", flags)
        self.assertIn("--dump-path /tmp/tier3", flags)
        self.assertIn("--disable-pdf", flags)

    def test_resolve_dump_path_without_reporting_section(self):
        self.assertEqual(_resolve_dump_path({"tier3_info": {"dump_path": ""}}), f"{TMP}/preflight/node_smoke_tier3")

    def test_master_node_includes_report_markers(self):
        cmd = build_remote_preflight_info_command(
            primus_dir="/home/testuser/Primus",
            venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
            node_rank=0,
            nnodes=4,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path=f"{TMP}/preflight/tier3_info",
            preflight_flags="--host --gpu --network",
            report_file_name="tier3_info",
            run_id="run123",
            ssh_timeout=600,
        )
        self.assertIn("preflight --host", cmd)
        self.assertNotIn("--single", cmd)
        self.assertIn(_REPORT_BEGIN, cmd)

    def _remote_cmd(self, node_rank):
        return build_remote_preflight_info_command(
            primus_dir="/home/testuser/Primus",
            venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
            node_rank=node_rank,
            nnodes=2,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path=f"{TMP}/preflight/tier3_info",
            preflight_flags="--host --gpu --network",
            report_file_name="tier3_info",
            run_id="run123",
            ssh_timeout=600,
        )

    def test_remote_command_exports_run_tag_for_every_rank(self):
        for rank in (0, 1):
            self.assertIn(f"export {RUN_TAG_ENV}=run123 &&", self._remote_cmd(rank))

    def test_remote_command_bounds_primus_below_the_ssh_timeout(self):
        for rank in (0, 1):
            self.assertIn(
                "timeout -k 5 590 /home/testuser/Primus/runner/primus-cli direct -- preflight", self._remote_cmd(rank)
            )


class TestPerRankLogCapture(unittest.TestCase):
    def _cmd(self, node_rank, run_id="run123"):
        return build_remote_preflight_info_command(
            primus_dir="/home/testuser/Primus",
            venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
            node_rank=node_rank,
            nnodes=2,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path="/tmp/tier3 out",
            preflight_flags="--host --gpu --network",
            report_file_name="tier3_info",
            run_id=run_id,
            ssh_timeout=600,
        )

    def test_every_rank_redirects_and_tees_into_a_per_run_log_dir(self):
        for rank in (0, 1):
            cmd = self._cmd(rank)
            self.assertIn(f"export PET_LOG_DIR='/tmp/tier3 out/torchrun_logs/run123/node{rank}' &&", cmd)
            self.assertIn("export PET_REDIRECTS=3 &&", cmd)
            self.assertIn("export PET_TEE=3 &&", cmd)

    def test_rank_log_dir_is_per_run_and_per_node(self):
        self.assertEqual(rank_log_dir("/d/", "abc", 0), "/d/torchrun_logs/abc/node0")
        self.assertEqual(rank_log_dir("/d/", "abc", 3), "/d/torchrun_logs/abc/node3")

    def test_parse_extracts_rank_logs_and_keeps_them_out_of_the_status_parse(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            f"\n{EXIT_MARKER}=134\n"
            "---CVS_TIER3_RANK_LOG_BEGIN /d/torchrun_logs/r/attempt_0/3/stderr.log---\n"
            "[Primus:Preflight] FAIL: copied finding\n"
            "terminate called after throwing an instance\n"
            "\n"
            "---CVS_TIER3_RANK_LOG_END---\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(
            parsed["rank_logs"],
            {
                "/d/torchrun_logs/r/attempt_0/3/stderr.log": (
                    "[Primus:Preflight] FAIL: copied finding\nterminate called after throwing an instance"
                )
            },
        )
        self.assertEqual(parsed["status"], "FAIL")
        self.assertEqual(parsed["host_statuses"], {})
        self.assertNotIn("copied finding", parsed["fail_reasons"])
        self.assertTrue(any("signal 6" in reason for reason in parsed["fail_reasons"]))

    def test_parse_without_rank_logs_returns_empty_dict(self):
        parsed = parse_preflight_info_output("[Primus:Preflight] checks=host host=node0 status=OK\n")
        self.assertEqual(parsed["rank_logs"], {})

    def test_failed_node_reports_its_rank_logs_and_log_dir(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
            "node1": (
                "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n"
                f"\n{EXIT_MARKER}=134\n"
                "---CVS_TIER3_RANK_LOG_BEGIN /d/attempt_0/5/stderr.log---\n"
                "RCCL teardown abort\n\n"
                "---CVS_TIER3_RANK_LOG_END---\n"
            ),
        }
        cfg = {
            "tier3_info": {"connectivity_mode": "run", "auto_setup": False, "dump_path": "/d"},
            "node_smoke": {"primus_dir": "/p", "venv_activate": "/v/bin/activate"},
        }

        with patch.object(Tier3InfoCheck, "log_error") as log_error, patch.object(Tier3InfoCheck, "log_warning"):
            results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], cfg).run()

        failed = results["node_results"]["node1"]
        self.assertEqual(failed["rank_logs"], {"/d/attempt_0/5/stderr.log": "RCCL teardown abort"})
        self.assertTrue(failed["rank_log_dir"].startswith("/d/torchrun_logs/"))
        self.assertTrue(failed["rank_log_dir"].endswith("/node1"))
        self.assertTrue(results["node_results"]["node0"]["rank_log_dir"].endswith("/node0"))
        self.assertEqual(results["node_results"]["node0"]["rank_logs"], {})
        self.assertTrue(any("RCCL teardown abort" in call.args[0] for call in log_error.call_args_list))


class TestParsePreflightInfoOutput(unittest.TestCase):
    def test_parse_status_and_report(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
            f"{_REPORT_BEGIN}\n# Primus Preflight Report\n{_REPORT_END}\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_every_finding_line_is_captured(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=FAIL\n"
            "[Primus:Preflight] FAIL: first failure\n"
            "[Primus:Preflight] WARN: a warning\n"
            "[Primus:Preflight] FAIL: second failure\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["fail_reasons"], ["first failure", "second failure"])
        self.assertEqual(parsed["warn_reasons"], ["a warning"])

    def test_repeated_finding_lines_are_reported_once(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
            "[Primus:Preflight] WARN: Socket IFNAME does not match route-to-master interface\n"
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
            "[Primus:Preflight] WARN: Socket IFNAME does not match route-to-master interface\n"
            "[Primus:Preflight] FAIL: GPU count mismatch\n"
            "[Primus:Preflight] FAIL: GPU count mismatch\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["warn_reasons"], ["Socket IFNAME does not match route-to-master interface"])
        self.assertEqual(parsed["fail_reasons"], ["GPU count mismatch"])

    def test_warn_status_without_a_failing_exit_stays_warn(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
            "[Primus:Preflight] WARN: Socket IFNAME does not match route-to-master interface\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "WARN")
        self.assertEqual(parsed["fail_reasons"], [])

    def test_output_without_status_line_explains_the_likely_cause(self):
        parsed = parse_preflight_info_output("torchrun started\nwaiting for rendezvous\n")
        self.assertEqual(parsed["status"], "FAIL")
        reason = parsed["fail_reasons"][0]
        self.assertIn("no [Primus:Preflight] status line", reason)
        self.assertIn("NCCL_SOCKET_IFNAME", reason)

    def test_primus_warn_and_fail_statuses(self):
        warn = parse_preflight_info_output("[Primus:Preflight] checks=host host=node0 status=WARN\n")
        self.assertEqual(warn["status"], "WARN")
        fail = parse_preflight_info_output(
            "[Primus:Preflight] checks=host host=node0 status=OK\n"
            "[Primus:Preflight] checks=host host=node1 status=FAIL\n"
            "[Primus:Preflight] FAIL: GPU count mismatch\n"
        )
        self.assertEqual(fail["status"], "FAIL")
        self.assertEqual(fail["fail_reasons"], ["GPU count mismatch"])

    def test_parse_primus_ok_status_as_pass(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["host_statuses"], {"node0": "PASS"})

    def test_parse_timeout_fails_even_after_ok_status(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            "WARNING Timeout()\nABORT: Timeout Error in Host: node0"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))

    def test_parse_remote_timeout_fails_even_after_ok_status(self):
        output = f"[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n{REMOTE_TIMEOUT_MARKER}\n"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))

    def test_parse_timeout_keeps_report_markdown(self):
        output = f"{_REPORT_BEGIN}\n# Primus Preflight Report\n{_REPORT_END}\nABORT: Timeout Error in Host: node0"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_parse_ok_does_not_mask_warn_or_fail_on_same_host(self):
        for worse in ("WARN", "FAIL"):
            output = (
                "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
                f"[Primus:Preflight] checks=host,gpu,network host=node0 status={worse}\n"
            )
            self.assertEqual(parse_preflight_info_output(output)["status"], worse)


class TestResolveTier3Setting(unittest.TestCase):
    def test_falls_back_to_node_smoke_for_primus_paths_only(self):
        cfg = {
            "tier3_info": {"connectivity_mode": "run"},
            "node_smoke": {"primus_dir": "/home/user/Primus"},
        }
        self.assertEqual(resolve_tier3_setting(cfg, "primus_dir"), "/home/user/Primus")

    def test_auto_setup_inherits_empty_tier3_primus_paths_from_node_smoke(self):
        cfg = {
            "tier3_info": {
                "connectivity_mode": "run",
                "auto_setup": True,
                "primus_dir": "",
                "venv_activate": "",
            },
            "node_smoke": {
                "primus_dir": "/home/user/INSTALL/Primus",
                "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
            },
        }
        setup = PrimusSetup(
            None,
            ["node0"],
            cfg,
            config_section=NODE_SMOKE_TIER3_SECTION,
            setting_resolver=resolve_tier3_setting,
        )
        self.assertEqual(setup.primus_dir, "/home/user/INSTALL/Primus")
        self.assertEqual(setup.venv_activate, "/home/user/envs/preflight/.venv/bin/activate")
        self.assertIsNone(setup._validate())

    def test_torch_index_inherits_from_node_smoke(self):
        cfg = {
            "tier3_info": {"auto_setup": True, "primus_dir": "", "venv_activate": ""},
            "node_smoke": {
                "primus_dir": "/home/user/INSTALL/Primus",
                "venv_activate": "/home/user/envs/preflight/.venv/bin/activate",
                "torch_pip_index_url": "https://download.pytorch.org/whl/rocm7.2",
                "pip_install_mode": "minimal",
                "venv_python": "python3.12",
            },
        }
        setup = PrimusSetup(
            None,
            ["node0"],
            cfg,
            config_section=NODE_SMOKE_TIER3_SECTION,
            setting_resolver=resolve_tier3_setting,
        )
        self.assertEqual(setup.torch_pip_index_url, "https://download.pytorch.org/whl/rocm7.2")
        self.assertEqual(setup.pip_install_mode, "minimal")
        self.assertEqual(setup.venv_python, "python3.12")

    def test_connectivity_mode_does_not_inherit_node_smoke(self):
        cfg = {
            "node_smoke": {"connectivity_mode": "run", "primus_dir": "/home/user/Primus"},
        }
        self.assertEqual(resolve_tier3_setting(cfg, "connectivity_mode", "skip"), "skip")

    def test_tier3_mode_is_independent_of_node_smoke(self):
        primus_paths = {
            "primus_dir": "/home/user/Primus",
            "venv_activate": "/home/user/.venv/bin/activate",
        }

        # Tier 3 runs on its own default even with Tier 1 switched off.
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        cfg = {
            "node_smoke": dict(primus_paths, connectivity_mode="skip"),
            "tier3_info": {"auto_setup": False},
        }
        self.assertFalse(Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run().get("skipped"))

        # Only Tier 3's own switch turns Tier 3 off.
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        cfg = {
            "node_smoke": dict(primus_paths, connectivity_mode="run"),
            "tier3_info": {"connectivity_mode": "skip"},
        }
        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()
        self.assertTrue(results.get("skipped"))
        self.assertEqual(results.get("mode"), "skip")
        phdl.exec_cmd_list.assert_not_called()

    def test_nccl_env_derived_from_connectivity_check_rdma(self):
        cfg = {
            "tier3_info": {"connectivity_mode": "run", "auto_setup": False},
            "node_smoke": {
                "primus_dir": "/home/user/Primus",
                "venv_activate": "/home/user/.venv/bin/activate",
            },
            "connectivity_check": {
                "rdma": {"interfaces": ["rdma0", "rdma1"], "gid_index": "3"},
            },
        }
        check = Tier3InfoCheck(_make_orch(MagicMock()), ["node0"], cfg)
        self.assertEqual(check.nccl_ib_hca, "rdma0,rdma1")
        self.assertEqual(check.nccl_ib_gid_index, 3)


class TestTier3InfoCheckRun(unittest.TestCase):
    def _config(self):
        return {
            "tier3_info": {"connectivity_mode": "run", "auto_setup": False},
            "node_smoke": {
                "primus_dir": "/home/testuser/Primus",
                "venv_activate": "/home/testuser/envs/preflight/.venv/bin/activate",
            },
        }

    def test_empty_ifname_warns_before_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("exec") or {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }

        with patch.object(Tier3InfoCheck, "log_warning", side_effect=lambda message: order.append(message)):
            results = Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        warnings = [item for item in order if "node_smoke_tier3.nccl_socket_ifname" in item]
        self.assertEqual(len(results["warnings"]), 1)
        self.assertIn("node_smoke_tier3.nccl_socket_ifname", results["warnings"][0])
        self.assertEqual(order[-1], "exec")
        self.assertEqual(len(warnings), 1)

    def test_explicit_ifname_no_warning(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        cfg = self._config()
        cfg["tier3_info"]["nccl_socket_ifname"] = "if0"

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertEqual(results["warnings"], [])
        self.assertFalse(any("nccl_socket_ifname" in call.args[0] for call in log_warning.call_args_list))
        command = phdl.exec_cmd_list.call_args.args[0][0]
        self.assertIn("export NCCL_SOCKET_IFNAME=if0", command)
        self.assertIn("export GLOO_SOCKET_IFNAME=if0", command)

    def test_cluster_ifname_suppresses_warning(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        orch = _make_orch(phdl)
        orch.config["env_vars"]["NCCL_SOCKET_IFNAME"] = "if0"

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(results["warnings"], [])
        log_warning.assert_not_called()
        self.assertNotIn("export NCCL_SOCKET_IFNAME=", phdl.exec_cmd_list.call_args.args[0][0])

    def test_empty_cluster_ifname_still_warns(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        orch = _make_orch(phdl)
        orch.config["env_vars"]["NCCL_SOCKET_IFNAME"] = ""

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(len(results["warnings"]), 1)
        self.assertEqual(log_warning.call_count, 1)
        self.assertIn("node_smoke_tier3.nccl_socket_ifname", log_warning.call_args.args[0])

    def test_tier3_does_not_inherit_tier1_ifname(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        cfg = self._config()
        cfg["node_smoke"]["nccl_socket_ifname"] = "if0"

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertEqual(len(results["warnings"]), 1)
        self.assertEqual(log_warning.call_count, 1)
        self.assertIn("node_smoke_tier3.nccl_socket_ifname", log_warning.call_args.args[0])
        self.assertNotIn("export NCCL_SOCKET_IFNAME=", phdl.exec_cmd_list.call_args.args[0][0])

    def test_parallel_ssh_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=PASS\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()
        self.assertEqual(results["status"], "PASS")
        cmd_list = phdl.exec_cmd_list.call_args[0][0]
        self.assertIn("export NODE_RANK=0", cmd_list[0])
        self.assertIn("export NODE_RANK=1", cmd_list[1])

    def test_warn_nodes_count_as_passing(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n",
        }

        check = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config())
        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["total_nodes"], 2)
        self.assertEqual(sorted(results["passing_nodes"]), ["node0", "node1"])
        self.assertEqual(results["warn_nodes"], ["node0"])
        self.assertEqual(results["failed_nodes"], [])
        self.assertEqual(results["unknown_nodes"], [])
        messages = _node_warn_messages(log_warning)
        self.assertEqual(len(messages), 1)
        self.assertIn("node0", messages[0])

    def test_warn_node_logs_each_finding_and_clean_node_does_not(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": (
                "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
                "[Primus:Preflight] WARN: first finding\n"
                "[Primus:Preflight] WARN: second finding\n"
            ),
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n",
        }

        check = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config())
        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = check.run()

        messages = _node_warn_messages(log_warning)
        self.assertEqual(len(messages), 2)
        self.assertTrue(all("node0" in message for message in messages))
        self.assertIn("first finding", messages[0])
        self.assertIn("second finding", messages[1])
        self.assertEqual(results["node_results"]["node0"]["warn_reasons"], ["first finding", "second finding"])
        self.assertEqual(results["warn_nodes"], ["node0"])
        self.assertEqual(sorted(results["passing_nodes"]), ["node0", "node1"])

    def test_clean_nodes_have_no_warn_nodes(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        self.assertEqual(results["warn_nodes"], [])

    def test_node_with_nonzero_exit_fails_while_clean_node_passes(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n%s=2\n" % EXIT_MARKER,
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], ["node0"])
        self.assertEqual(results["failed_nodes"], ["node1"])

    def test_only_node_with_nonzero_exit_makes_the_cluster_fail(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n%s=2\n" % EXIT_MARKER,
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], [])

    def test_warn_nodes_pass_the_cluster_when_the_launcher_exits_cleanly(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        warn = "[Primus:Preflight] checks=host,gpu,network host={h} status=WARN\n"
        phdl.exec_cmd_list.return_value = {"node0": warn.format(h="node0"), "node1": warn.format(h="node1")}

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(sorted(results["passing_nodes"]), ["node0", "node1"])
        self.assertEqual(results["failed_nodes"], [])

    def test_timeout_after_warn_status_fails_every_node(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        hung = "[Primus:Preflight] checks=host,gpu,network host={h} status=WARN\n\nABORT: Timeout Error in Host: {h}\n"
        phdl.exec_cmd_list.return_value = {"node0": hung.format(h="node0"), "node1": hung.format(h="node1")}

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], [])
        self.assertEqual(sorted(results["failed_nodes"]), ["node0", "node1"])

    def test_timeout_output_fails_every_node(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "\nABORT: Timeout Error in Host: node0\n",
            "node1": "\nABORT: Timeout Error in Host: node1\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], [])
        self.assertEqual(sorted(results["failed_nodes"]), ["node0", "node1"])
        self.assertIn("timed out", results["node_results"]["node0"]["fail_reasons"][0])

    def test_cleanup_runs_on_launched_hosts_after_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        orch = _make_orch(phdl)
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("launch") or {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=PASS\n",
        }
        orch.exec_on_host_isolated.side_effect = lambda cmd, hosts=None, **k: order.append("cleanup") or _clean_cleanup(
            cmd, hosts
        )

        Tier3InfoCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(order, ["launch", "cleanup"])
        self.assertEqual(orch.exec_on_host_isolated.call_args.kwargs["hosts"], ["node0", "node1"])

    def _launched_run_id(self, phdl):
        commands = phdl.exec_cmd_list.call_args.args[0]
        ids = {re.search(rf"export {RUN_TAG_ENV}=(\w+)", command).group(1) for command in commands}
        self.assertEqual(len(ids), 1)
        return ids.pop()

    def test_cleanup_targets_the_tag_the_launch_exported(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n",
        }
        orch = _make_orch(phdl)

        Tier3InfoCheck(orch, ["node0", "node1"], self._config()).run()

        run_id = self._launched_run_id(phdl)
        self.assertIn(f"{RUN_TAG_ENV}={run_id}", orch.exec_on_host_isolated.call_args.args[0])

    def test_each_run_gets_its_own_tag(self):
        run_ids = []
        for _ in range(2):
            phdl = MagicMock()
            phdl.reachable_hosts = ["node0"]
            phdl.exec_cmd_list.return_value = {
                "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            }
            Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()
            run_ids.append(self._launched_run_id(phdl))
        self.assertNotEqual(run_ids[0], run_ids[1])

    def test_cleanup_runs_on_host_not_inside_container(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"}
        orch = _make_orch(phdl)
        orch.exec.side_effect = RuntimeError("No containers running. Call setup_containers() first.")

        results = Tier3InfoCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        orch.exec.assert_not_called()
        orch.exec_on_host_isolated.assert_called_once()

    def test_cleanup_still_targets_a_node_pruned_during_the_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]

        def launch(*args, **kwargs):
            phdl.reachable_hosts = ["node0"]
            return {
                "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
                "node1": "ABORT: Host Unreachable Error",
            }

        phdl.exec_cmd_list.side_effect = launch
        orch = _make_orch(phdl)

        Tier3InfoCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(orch.exec_on_host_isolated.call_args.kwargs["hosts"], ["node0", "node1"])
        orch.exec_on_host.assert_not_called()
        self.assertEqual(phdl.reachable_hosts, ["node0"])

    def test_cleanup_that_could_not_reach_a_node_is_warned_about(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n",
        }
        orch = _make_orch(phdl)
        orch.exec_on_host_isolated.side_effect = lambda cmd, hosts=None, **k: {
            "node0": {"output": "", "exit_code": 0},
            "node1": {"output": "ABORT: Host Unreachable Error", "exit_code": -1},
        }

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        messages = [c.args[0] for c in log_warning.call_args_list if "process cleanup" in c.args[0]]
        self.assertEqual(len(messages), 1)
        self.assertIn("node1", messages[0])
        self.assertIn("Tier 3", messages[0])

    def test_cleanup_runs_when_launch_raises(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.side_effect = RuntimeError("ssh broke")
        orch = _make_orch(phdl)

        with self.assertRaises(RuntimeError):
            Tier3InfoCheck(orch, ["node0"], self._config()).run()

        orch.exec_on_host_isolated.assert_called_once()

    def test_cleanup_failure_does_not_fail_results(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        orch = _make_orch(phdl)
        orch.exec_on_host_isolated.side_effect = RuntimeError("unreachable")

        with patch.object(Tier3InfoCheck, "log_warning") as log_warning:
            results = Tier3InfoCheck(orch, ["node0"], self._config()).run()

        self.assertEqual(results["status"], "PASS")
        self.assertTrue(any("process cleanup failed" in c.args[0] for c in log_warning.call_args_list))

    def test_cleanup_skipped_when_nothing_launched(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        orch = _make_orch(phdl)
        cfg = self._config()
        cfg["tier3_info"]["connectivity_mode"] = "skip"

        Tier3InfoCheck(orch, ["node0"], cfg).run()

        orch.exec_on_host_isolated.assert_not_called()

    def test_auto_setup_passes_orchestrator_not_handle(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        orch = _make_orch(phdl)
        cfg = self._config()
        cfg["tier3_info"]["auto_setup"] = True

        with patch("cvs.lib.preflight.primus_setup.PrimusSetup") as setup_cls:
            setup_cls.return_value.run.return_value = {
                "status": "FAIL",
                "message": "setup failed",
                "node_results": {},
            }
            Tier3InfoCheck(orch, ["node0"], cfg).run()

        self.assertIs(setup_cls.call_args.args[0], orch)


class TestLauncherNonzeroExit(unittest.TestCase):
    def test_ok_status_followed_by_nonzero_exit_fails(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n%s=1\n" % EXIT_MARKER
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("Primus launcher exited with status 1", parsed["fail_reasons"])

    def test_kill_without_timeout_marker_is_not_reported_as_a_timeout(self):
        output = "[Primus:Preflight] host=node0 status=OK\n%s=137\n" % EXIT_MARKER
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertFalse(any("timed out" in reason for reason in parsed["fail_reasons"]))
        self.assertTrue(any("signal 9" in reason for reason in parsed["fail_reasons"]))

    def test_exit_marker_overrides_a_warn_status(self):
        output = "[Primus:Preflight] checks=host host=node0 status=WARN\n%s=2\n" % EXIT_MARKER
        self.assertEqual(parse_preflight_info_output(output)["status"], "FAIL")

    def test_zero_exit_keeps_the_host_status(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
        self.assertEqual(parse_preflight_info_output(output)["status"], "PASS")

    def test_timeout_keeps_its_own_reason(self):
        output = "[Primus:Preflight] host=node0 status=OK\n%s=124\n%s\n" % (EXIT_MARKER, REMOTE_TIMEOUT_MARKER)
        reasons = parse_preflight_info_output(output)["fail_reasons"]
        self.assertTrue(any("timed out" in reason for reason in reasons))


_SHOW_ENV = (
    'echo "run_tag=$CVS_PREFLIGHT_RUN_ID node_rank=$NODE_RANK nnodes=$NNODES master=$MASTER_ADDR:$MASTER_PORT"\n'
)
_STATUS_OK = "echo '[Primus:Preflight] checks=host,gpu,network host=node0 status=OK'\n"
_WRITE_REPORT = "printf '# Primus Preflight Report\\n' > @REPORT@\n"


@skip_unless_shell_tools("bash", "timeout", "date", "cat")
class TestComposedTier3Command(unittest.TestCase):
    """Runs the command build_remote_preflight_info_command composes, against a fake primus-cli."""

    def _launch(self, cli_body, node_rank, ssh_timeout=300, seed=None, shared_dump=None):
        with tempfile.TemporaryDirectory() as root:
            primus = os.path.join(root, "Primus")
            os.makedirs(os.path.join(primus, "runner"))
            dump = shared_dump or os.path.join(root, "out")
            os.makedirs(dump, exist_ok=True)
            if seed:
                seed(os.path.join(dump, "torchrun_logs"))
            report = os.path.join(dump, "tier3_info.md")
            cli = os.path.join(primus, "runner", "primus-cli")
            with open(cli, "w") as f:
                f.write("#!/bin/sh\n" + cli_body.replace("@REPORT@", report))
            os.chmod(cli, 0o700)
            cmd = build_remote_preflight_info_command(
                primus_dir=primus,
                venv_activate="/dev/null",
                node_rank=node_rank,
                nnodes=2,
                master_addr="node0",
                master_port=1234,
                gpus_per_node=8,
                dump_path=dump,
                preflight_flags="--host --gpu --network",
                report_file_name="tier3_info",
                run_id="run123",
                ssh_timeout=ssh_timeout,
            )
            return subprocess.run(
                ["bash", "-c", cmd], capture_output=True, text=True, check=False, start_new_session=True
            )

    def test_passing_launcher_on_rank_0_prints_status_and_report_and_exits_zero(self):
        proc = self._launch(_SHOW_ENV + _STATUS_OK + _WRITE_REPORT, 0)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn(EXIT_MARKER, proc.stdout)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, proc.stdout)
        parsed = parse_preflight_info_output(proc.stdout)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["host_statuses"], {"node0": "PASS"})
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_passing_launcher_on_another_rank_prints_no_report(self):
        proc = self._launch(_SHOW_ENV + _STATUS_OK + _WRITE_REPORT, 1)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn(_REPORT_BEGIN, proc.stdout)
        self.assertIsNone(parse_preflight_info_output(proc.stdout)["report_markdown"])

    _CRASHING_RANK = (
        'mkdir -p "$PET_LOG_DIR/attempt_0/1"\n'
        'printf "line1\\nterminate called\\n" > "$PET_LOG_DIR/attempt_0/1/stderr.log"\n'
        'echo "$PET_REDIRECTS $PET_TEE"\n'
        "exit 134\n"
    )

    def test_failed_launch_dumps_per_rank_logs_and_parses_them(self):
        for rank in (0, 1):
            proc = self._launch(_STATUS_OK + self._CRASHING_RANK, rank)
            self.assertEqual(proc.returncode, 134)
            self.assertIn("3 3", proc.stdout)
            parsed = parse_preflight_info_output(proc.stdout)
            self.assertEqual(parsed["status"], "FAIL")
            self.assertEqual(list(parsed["rank_logs"].values()), ["line1\nterminate called"])
            (path,) = parsed["rank_logs"]
            self.assertTrue(path.endswith(f"/torchrun_logs/run123/node{rank}/attempt_0/1/stderr.log"))

    _NODE_WRITES_OWN_LOGS = (
        'mkdir -p "$PET_LOG_DIR/none_$NODE_RANK/attempt_0/0"\n'
        'echo "output of node $NODE_RANK" > "$PET_LOG_DIR/none_$NODE_RANK/attempt_0/0/stdout.log"\n'
    )

    def test_nodes_sharing_a_dump_path_each_report_only_their_own_rank_logs(self):
        with tempfile.TemporaryDirectory() as shared:
            body = _STATUS_OK + self._NODE_WRITES_OWN_LOGS + "exit 134\n"
            outputs = [self._launch(body, rank, shared_dump=shared).stdout for rank in (0, 1)]
        for rank, output in enumerate(outputs):
            logs = parse_preflight_info_output(output)["rank_logs"]
            self.assertEqual(list(logs.values()), [f"output of node {rank}"])
            (path,) = logs
            self.assertIn(f"/run123/node{rank}/", path)

    def test_failing_node_does_not_report_a_healthy_nodes_rank_logs(self):
        with tempfile.TemporaryDirectory() as shared:
            healthy = self._launch(_STATUS_OK + self._NODE_WRITES_OWN_LOGS, 0, shared_dump=shared)
            failing = self._launch(_STATUS_OK + self._NODE_WRITES_OWN_LOGS + "exit 134\n", 1, shared_dump=shared)
        self.assertEqual(healthy.returncode, 0)
        self.assertEqual(parse_preflight_info_output(healthy.stdout)["rank_logs"], {})
        self.assertNotIn("output of node 0", failing.stdout)
        self.assertEqual(list(parse_preflight_info_output(failing.stdout)["rank_logs"].values()), ["output of node 1"])

    def test_failed_launch_skips_empty_rank_logs(self):
        body = (
            'mkdir -p "$PET_LOG_DIR/attempt_0/0" "$PET_LOG_DIR/attempt_0/1"\n'
            ': > "$PET_LOG_DIR/attempt_0/0/stdout.log"\n'
            'echo boom > "$PET_LOG_DIR/attempt_0/1/stderr.log"\n'
            "exit 134\n"
        )
        parsed = parse_preflight_info_output(self._launch(_STATUS_OK + body, 0).stdout)
        self.assertEqual(list(parsed["rank_logs"].values()), ["boom"])

    def test_launch_removes_only_log_dirs_older_than_the_retention_window(self):
        def seed(root):
            for name, age_days in (("old_run", 30), ("recent_run", 1)):
                os.makedirs(os.path.join(root, name))
                stamp = time.time() - age_days * 86400
                os.utime(os.path.join(root, name), (stamp, stamp))

        proc = self._launch('ls "$(dirname "$(dirname "$PET_LOG_DIR")")"\n', 0, seed=seed)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("recent_run", proc.stdout)
        self.assertNotIn("old_run", proc.stdout)

    def test_launch_with_no_log_root_yet_still_runs(self):
        proc = self._launch(_SHOW_ENV, 0)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("run_tag=run123", proc.stdout)

    def test_passing_launch_does_not_dump_rank_logs(self):
        body = 'mkdir -p "$PET_LOG_DIR/attempt_0/0"\necho ok > "$PET_LOG_DIR/attempt_0/0/stdout.log"\n'
        proc = self._launch(_STATUS_OK + body, 0)
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("CVS_TIER3_RANK_LOG", proc.stdout)

    def test_launcher_gets_the_run_tag_and_distributed_environment(self):
        for rank in (0, 1):
            proc = self._launch(_SHOW_ENV, rank)
            self.assertIn(
                "run_tag=run123 node_rank=%d nnodes=2 master=node0:1234" % rank,
                proc.stdout,
            )

    def test_launcher_that_prints_ok_then_exits_nonzero_fails_and_keeps_the_report(self):
        for rank in (0, 1):
            proc = self._launch(_STATUS_OK + _WRITE_REPORT + "exit 3\n", rank)
            self.assertEqual(proc.returncode, 3)
            self.assertIn("%s=3" % EXIT_MARKER, proc.stdout)
            parsed = parse_preflight_info_output(proc.stdout)
            self.assertEqual(parsed["status"], "FAIL")
            self.assertIn("Primus launcher exited with status 3", parsed["fail_reasons"])
            if rank == 0:
                self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_nonzero_exit_is_reported_when_the_last_output_line_has_no_trailing_newline(self):
        body = "printf '[Primus:Preflight] checks=host,gpu,network host=node0 status=OK'\nexit 3\n"
        for rank in (0, 1):
            proc = self._launch(body, rank)
            self.assertEqual(proc.returncode, 3)
            parsed = parse_preflight_info_output(proc.stdout)
            self.assertEqual(parsed["status"], "FAIL")
            self.assertIn("Primus launcher exited with status 3", parsed["fail_reasons"])

    def test_passing_launcher_without_a_trailing_newline_still_passes_and_keeps_the_report(self):
        body = "printf '[Primus:Preflight] checks=host,gpu,network host=node0 status=OK'\n" + _WRITE_REPORT
        proc = self._launch(body, 0)
        self.assertEqual(proc.returncode, 0)
        parsed = parse_preflight_info_output(proc.stdout)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_launcher_that_prints_ok_then_fails_writing_the_report_is_a_fail(self):
        # @REPORT@ is a file path that does not exist yet, so writing beneath it fails.
        body = _STATUS_OK + "printf 'partial' > @REPORT@/report.md || exit 1\n"
        proc = self._launch(body, 0)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("%s=1" % EXIT_MARKER, proc.stdout)
        parsed = parse_preflight_info_output(proc.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertIn("Primus launcher exited with status 1", parsed["fail_reasons"])
        self.assertIsNone(parsed["report_markdown"])

    def test_hanging_launcher_is_stopped_before_the_ssh_timeout_and_fails_as_a_timeout(self):
        for rank in (0, 1):
            proc = self._launch("echo partial-output\n" + _WRITE_REPORT + "sleep 60\n", rank, ssh_timeout=2)
            self.assertEqual(proc.returncode, 124)
            self.assertIn("partial-output", proc.stdout)
            self.assertIn(REMOTE_TIMEOUT_MARKER, proc.stdout)
            self.assertNotIn("ABORT: Timeout Error", proc.stdout)
            parsed = parse_preflight_info_output(proc.stdout)
            self.assertEqual(parsed["status"], "FAIL")
            self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))
            if rank == 0:
                self.assertIn("# Primus Preflight Report", parsed["report_markdown"])


if __name__ == "__main__":
    unittest.main()
