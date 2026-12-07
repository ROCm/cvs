"""Unit tests for Primus Tier 3 preflight info integration."""

import os
import re
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.primus_setup import PrimusSetup
from cvs.lib.preflight.tier3_info import (
    _REPORT_BEGIN,
    _REPORT_END,
    _CLEANUP_PATTERN,
    _REMOTE_EXIT_TRAP,
    NODE_SMOKE_TIER3_SECTION,
    Tier3InfoCheck,
    _resolve_dump_path,
    build_preflight_info_flags,
    build_remote_preflight_info_command,
    build_tier3_cleanup_command,
    parse_preflight_info_output,
    resolve_tier3_setting,
)
from cvs.unittests.support import TMP


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    orch.config = {"env_vars": {}}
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
        )

    def test_remote_command_installs_exit_trap_for_every_rank(self):
        for rank in (0, 1):
            cmd = self._remote_cmd(rank)
            self.assertTrue(cmd.startswith(_REMOTE_EXIT_TRAP + ";"))

    def test_exit_trap_keeps_exit_status_and_kills_process_group(self):
        script = f"{_REMOTE_EXIT_TRAP}; sleep 30 & exit 7"
        proc = subprocess.run(
            ["bash", "-c", script], capture_output=True, timeout=20, check=False, start_new_session=True
        )
        self.assertEqual(proc.returncode, 7)

    def test_exit_trap_lets_children_die_on_term(self):
        script = f"{_REMOTE_EXIT_TRAP}; sleep 30 & pid=$!; kill -TERM $pid; wait $pid; echo $?"
        proc = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=20, check=False, start_new_session=True
        )
        self.assertEqual(proc.stdout.strip(), "143")

    def test_cleanup_command_is_scoped_and_does_not_match_itself(self):
        cmd = build_tier3_cleanup_command()
        self.assertIn("pkill -TERM", cmd)
        self.assertIn("pkill -KILL", cmd)
        self.assertIn('-u "$(id -u)"', cmd)
        pattern = re.compile(_CLEANUP_PATTERN)
        self.assertIsNone(pattern.search(cmd))
        self.assertTrue(pattern.search("torchrun --nproc_per_node 8 primus/cli/main.py preflight --host"))
        self.assertTrue(pattern.search("python -m torch.distributed.run --nnodes 2 main.py preflight"))
        self.assertIsNone(pattern.search("torchrun --nproc_per_node 8 train.py --model llama"))


class TestParsePreflightInfoOutput(unittest.TestCase):
    def test_parse_status_and_report(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
            f"{_REPORT_BEGIN}\n# Primus Preflight Report\n{_REPORT_END}\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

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

    def test_empty_ifname_warns_before_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("exec") or {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }

        with patch.object(Tier3InfoCheck, "log_warning", side_effect=lambda message: order.append(message)):
            Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        warnings = [item for item in order if "node_smoke_tier3.nccl_socket_ifname" in item]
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
            Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()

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
            Tier3InfoCheck(orch, ["node0"], self._config()).run()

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
            Tier3InfoCheck(orch, ["node0"], self._config()).run()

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
            Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()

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

    def test_cleanup_runs_on_launched_hosts_after_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        orch = _make_orch(phdl)
        order = []
        phdl.exec_cmd_list.side_effect = lambda *a, **k: order.append("launch") or {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=PASS\n",
        }
        orch.exec.side_effect = lambda *a, **k: order.append("cleanup")

        Tier3InfoCheck(orch, ["node0", "node1"], self._config()).run()

        self.assertEqual(order, ["launch", "cleanup"])
        self.assertEqual(orch.exec.call_args.kwargs["hosts"], ["node0", "node1"])
        self.assertIn("pkill", orch.exec.call_args.args[0])

    def test_cleanup_runs_when_launch_raises(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.side_effect = RuntimeError("ssh broke")
        orch = _make_orch(phdl)

        with self.assertRaises(RuntimeError):
            Tier3InfoCheck(orch, ["node0"], self._config()).run()

        orch.exec.assert_called_once()

    def test_cleanup_failure_does_not_fail_results(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
        }
        orch = _make_orch(phdl)
        orch.exec.side_effect = RuntimeError("unreachable")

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

        orch.exec.assert_not_called()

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
