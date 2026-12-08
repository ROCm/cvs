"""Unit tests for Primus Tier 3 preflight info integration."""

import os
import stat
import subprocess
import sys
import tempfile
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
    resolve_tier3_setting,
)
from cvs.unittests.support import TMP


def _node_warn_messages(log_warning):
    """Per-node WARN findings only; the check also logs unrelated configuration warnings."""
    return [call.args[0] for call in log_warning.call_args_list if "Node Smoke Tier 3 WARN:" in call.args[0]]


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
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
        )
        self.assertIn("preflight --host", cmd)
        self.assertNotIn("--single", cmd)
        self.assertIn(_REPORT_BEGIN, cmd)

    def _run_built_command(self, node_rank, cli_body):
        with tempfile.TemporaryDirectory() as primus_dir:
            runner = os.path.join(primus_dir, "runner")
            os.makedirs(runner)
            cli = os.path.join(runner, "primus-cli")
            with open(cli, "w") as handle:
                handle.write(f"#!/bin/bash\n{cli_body}\n")
            os.chmod(cli, os.stat(cli).st_mode | stat.S_IEXEC)
            cmd = build_remote_preflight_info_command(
                primus_dir=primus_dir,
                venv_activate="/unused/activate",
                node_rank=node_rank,
                nnodes=2,
                master_addr="node0",
                master_port=1234,
                gpus_per_node=8,
                dump_path=os.path.join(primus_dir, "dump"),
                preflight_flags="--host",
                report_file_name="tier3_info",
            )
            return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)

    def test_every_rank_reports_the_exit_code(self):
        for node_rank in (0, 1):
            proc = self._run_built_command(node_rank, "echo ran; exit 2")
            self.assertEqual(proc.returncode, 2)
            self.assertIn("---CVS_TIER3_EXIT_CODE=2---", proc.stdout)
            ok = self._run_built_command(node_rank, "echo ran; exit 0")
            self.assertEqual(ok.returncode, 0)
            self.assertIn("---CVS_TIER3_EXIT_CODE=0---", ok.stdout)

    def test_master_still_prints_report_markers_after_exit_code(self):
        proc = self._run_built_command(0, "exit 1")
        self.assertLess(proc.stdout.index("---CVS_TIER3_EXIT_CODE=1---"), proc.stdout.index(_REPORT_BEGIN))
        self.assertIn(_REPORT_END, proc.stdout)


class TestParsePreflightInfoOutput(unittest.TestCase):
    def test_parse_status_and_report(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
            f"{_REPORT_BEGIN}\n# Primus Preflight Report\n{_REPORT_END}\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_primus_ok_status_parses_as_pass(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["host_statuses"], {"node0": "PASS"})
        self.assertEqual(parsed["checks"], ["host,gpu,network"])

    def test_nonzero_exit_code_fails_despite_ok_status(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            "ChildFailedError\n"
            "---CVS_TIER3_EXIT_CODE=2---\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertEqual(parsed["fail_reasons"], ["Primus preflight exited with code 2"])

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

    def test_warn_status_with_zero_exit_code_stays_warn(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
            "[Primus:Preflight] WARN: Socket IFNAME does not match route-to-master interface\n"
            "---CVS_TIER3_EXIT_CODE=0---\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "WARN")
        self.assertEqual(parsed["fail_reasons"], [])

    def test_warn_status_with_nonzero_exit_code_fails(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n---CVS_TIER3_EXIT_CODE=2---\n"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertEqual(parsed["fail_reasons"], ["Primus preflight exited with code 2"])

    def test_zero_exit_code_keeps_the_status_line_verdict(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n---CVS_TIER3_EXIT_CODE=0---\n"
        self.assertEqual(parse_preflight_info_output(output)["status"], "PASS")

    def test_output_without_status_line_explains_the_likely_cause(self):
        parsed = parse_preflight_info_output("torchrun started\nwaiting for rendezvous\n")
        self.assertEqual(parsed["status"], "FAIL")
        reason = parsed["fail_reasons"][0]
        self.assertIn("no [Primus:Preflight] status line", reason)
        self.assertIn("NCCL_SOCKET_IFNAME", reason)

    def test_timeout_after_status_line_is_a_failure(self):
        for status in ("OK", "WARN"):
            output = (
                f"[Primus:Preflight] checks=host,gpu,network host=node0 status={status}\n"
                "\nABORT: Timeout Error in Host: node0\n"
            )
            parsed = parse_preflight_info_output(output)
            self.assertEqual(parsed["status"], "FAIL", status)
            self.assertIn("timed out", parsed["fail_reasons"][0])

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
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n---CVS_TIER3_EXIT_CODE=0---\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n---CVS_TIER3_EXIT_CODE=2---\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], ["node0"])
        self.assertEqual(results["failed_nodes"], ["node1"])

    def test_only_node_with_nonzero_exit_makes_the_cluster_fail(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n---CVS_TIER3_EXIT_CODE=2---\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["passing_nodes"], [])

    def test_warn_nodes_with_zero_exit_code_pass_the_cluster(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        warn = "[Primus:Preflight] checks=host,gpu,network host={h} status=WARN\n---CVS_TIER3_EXIT_CODE=0---\n"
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


if __name__ == "__main__":
    unittest.main()
