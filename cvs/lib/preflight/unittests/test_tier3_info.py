"""Unit tests for Primus Tier 3 preflight info integration."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.primus_cleanup import build_primus_cleanup_command, primus_run_env_export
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
    tier3_remote_timeout,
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


class TestParsePreflightInfoOutput(unittest.TestCase):
    def test_parse_status_and_report(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
            f"{_REPORT_BEGIN}\n# Primus Preflight Report\n{_REPORT_END}\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("# Primus Preflight Report", parsed["report_markdown"])

    def test_primus_ok_status_is_pass(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            "[Primus:Preflight] checks=host,gpu,network host=node1 status=OK\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["host_statuses"], {"node0": "PASS", "node1": "PASS"})

    def test_warn_outranks_ok_and_fail_outranks_warn(self):
        warn = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=OK\n"
            "[Primus:Preflight] checks=host,gpu,network host=node1 status=WARN\n"
        )
        self.assertEqual(parse_preflight_info_output(warn)["status"], "WARN")
        fail = warn + "[Primus:Preflight] checks=host,gpu,network host=node2 status=FAIL\n"
        self.assertEqual(parse_preflight_info_output(fail)["status"], "FAIL")

    def test_timeout_after_status_line_is_failure(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\n"
            "Timeout()\nABORT: Timeout Error in Host: node0\n"
        )
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("timed out" in reason for reason in parsed["fail_reasons"]))

    def test_timeout_after_pass_line_is_failure(self):
        output = (
            "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\n"
            "Timeout()\nABORT: Timeout Error in Host: node0\n"
        )
        self.assertEqual(parse_preflight_info_output(output)["status"], "FAIL")

    def test_unreachable_takes_precedence_over_timeout(self):
        output = "Command timed out\nABORT: Timeout Error in Host: node0\n\nABORT: Host Unreachable Error"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertEqual(parsed["fail_reasons"], ["SSH unreachable"])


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

    def test_timed_out_node_fails_the_tier(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0", "node1"]
        phdl.exec_cmd_list.return_value = {
            "node0": "[Primus:Preflight] checks=host,gpu,network host=node0 status=WARN\nTimeout()\nABORT: Timeout Error in Host: node0\n",
            "node1": "[Primus:Preflight] checks=host,gpu,network host=node1 status=PASS\n",
        }

        results = Tier3InfoCheck(_make_orch(phdl), ["node0", "node1"], self._config()).run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["failed_nodes"], ["node0"])
        self.assertEqual(results["passing_nodes"], ["node1"])

    def test_cleanup_runs_after_launch(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "[Primus:Preflight] checks=host host=node0 status=PASS\n"}

        Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        cleanup_cmd = phdl.exec.call_args[0][0]
        self.assertEqual(cleanup_cmd, build_primus_cleanup_command())

    def test_cleanup_runs_when_launch_raises(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.side_effect = RuntimeError("ssh channel died")

        with self.assertRaises(RuntimeError):
            Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        phdl.exec.assert_called_once()

    def test_cleanup_failure_does_not_mask_results(self):
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "[Primus:Preflight] checks=host host=node0 status=PASS\n"}
        phdl.exec.side_effect = RuntimeError("cleanup ssh failed")

        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], self._config()).run()

        self.assertEqual(results["status"], "PASS")


def _remote_command(rank, remote_timeout_sec=None):
    return build_remote_preflight_info_command(
        primus_dir="/home/testuser/Primus",
        venv_activate="/home/testuser/envs/preflight/.venv/bin/activate",
        node_rank=rank,
        nnodes=2,
        master_addr="node0",
        master_port=1234,
        gpus_per_node=8,
        dump_path=f"{TMP}/preflight/tier3_info",
        preflight_flags="--host --gpu --network",
        report_file_name="tier3_info",
        remote_timeout_sec=remote_timeout_sec,
    )


class TestTier3RemoteTimeout(unittest.TestCase):
    def test_remote_bound_expires_before_ssh_timeout(self):
        remote = tier3_remote_timeout(600)
        self.assertEqual(remote, 580)
        self.assertLess(remote + 5, 600)

    def test_too_short_ssh_timeout_leaves_no_bound(self):
        self.assertIsNone(tier3_remote_timeout(8))
        self.assertIsNone(tier3_remote_timeout(29))

    def test_smallest_bounded_ssh_timeout(self):
        self.assertEqual(tier3_remote_timeout(30), 10)

    def test_command_runs_primus_under_timeout_for_every_rank(self):
        for rank in (0, 1):
            cmd = _remote_command(rank, remote_timeout_sec=580)
            self.assertIn("timeout --foreground -k 5 580 /home/testuser/Primus/runner/primus-cli direct", cmd)
            self.assertIn("CVS_TIER3_REMOTE_TIMEOUT:580", cmd)
            self.assertIn("$rc -eq 124", cmd)
            self.assertIn("$rc -eq 137", cmd)

    def test_command_without_remote_timeout_is_unbounded(self):
        for rank in (0, 1):
            cmd = _remote_command(rank)
            self.assertNotIn("timeout ", cmd)
            self.assertNotIn("CVS_TIER3_REMOTE_TIMEOUT", cmd)

    def test_parse_remote_timeout_marker_is_failure_even_with_status_line(self):
        output = "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS\nCVS_TIER3_REMOTE_TIMEOUT:580\n"
        parsed = parse_preflight_info_output(output)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("580s" in reason for reason in parsed["fail_reasons"]))

    def test_check_applies_remote_timeout_from_ssh_timeout(self):
        cfg = {
            "tier3_info": {"connectivity_mode": "run", "auto_setup": False, "ssh_timeout": 120},
            "node_smoke": {
                "primus_dir": "/home/testuser/Primus",
                "venv_activate": "/home/testuser/envs/preflight/.venv/bin/activate",
            },
        }
        phdl = MagicMock()
        phdl.reachable_hosts = ["node0"]
        phdl.exec_cmd_list.return_value = {"node0": "CVS_TIER3_REMOTE_TIMEOUT:100\n"}

        results = Tier3InfoCheck(_make_orch(phdl), ["node0"], cfg).run()

        self.assertIn("timeout --foreground -k 5 100 ", phdl.exec_cmd_list.call_args[0][0][0])
        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["failed_nodes"], ["node0"])


class TestRemoteTier3Cleanup(unittest.TestCase):
    def test_launch_is_tagged_with_this_runs_id_on_every_rank(self):
        for rank in (0, 1):
            self.assertIn(primus_run_env_export(), _remote_command(rank))


REMOTE_COMMAND_TOOLS = ("bash", "timeout", "seq", "sleep", "env")
NEEDS_REMOTE_COMMAND_TOOLS = unittest.skipUnless(
    all(shutil.which(tool) for tool in REMOTE_COMMAND_TOOLS),
    f"needs {', '.join(REMOTE_COMMAND_TOOLS)} on PATH (coreutils timeout)",
)


class FakePrimusCheckout:
    """A Primus checkout whose ``runner/primus-cli`` is a script of the test's choosing.

    The directory name contains a space so a quoting mistake in the generated command
    fails the run.  The script records its arguments and environment, and a report is
    already in the dump directory, as Primus would have left it.
    """

    REPORT_TEXT = "# Cluster report\nall hosts healthy\n"

    def __init__(self, cli_body):
        self.root = tempfile.mkdtemp(prefix="fake primus ")
        os.makedirs(os.path.join(self.root, "runner"))
        self.dump = os.path.join(self.root, "dump dir")
        os.makedirs(self.dump)
        with open(os.path.join(self.dump, "tier3_info.md"), "w") as handle:
            handle.write(self.REPORT_TEXT)
        self.args_file = os.path.join(self.root, "args.txt")
        self.env_file = os.path.join(self.root, "env.txt")
        self.reaped_file = os.path.join(self.root, "reaped.txt")
        cli = os.path.join(self.root, "runner", "primus-cli")
        with open(cli, "w") as handle:
            handle.write('#!/bin/bash\nprintf \'%s\\n\' "$@" > "$FAKE_ARGS"\nenv > "$FAKE_ENV"\n' + cli_body)
        os.chmod(cli, 0o700)

    def command(self, rank, remote_timeout_sec=None):
        return build_remote_preflight_info_command(
            primus_dir=self.root,
            venv_activate=os.path.join(self.root, "venv", "bin", "activate"),
            node_rank=rank,
            nnodes=2,
            master_addr="node0",
            master_port=1234,
            gpus_per_node=8,
            dump_path=self.dump,
            preflight_flags="--host --gpu --network",
            report_file_name="tier3_info",
            remote_timeout_sec=remote_timeout_sec,
        )

    def run(self, rank, remote_timeout_sec=None):
        """Run the generated command under bash, as the SSH session would.

        It gets its own session because the command's exit trap signals its whole
        process group.
        """
        env = {
            "PATH": os.environ.get("PATH", ""),
            "FAKE_ARGS": self.args_file,
            "FAKE_ENV": self.env_file,
            "FAKE_REAPED": self.reaped_file,
        }
        return subprocess.run(
            ["bash", "-c", self.command(rank, remote_timeout_sec)],
            capture_output=True,
            text=True,
            env=env,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    def recorded_args(self):
        with open(self.args_file) as handle:
            return handle.read().splitlines()

    def recorded_env(self):
        with open(self.env_file) as handle:
            return handle.read().splitlines()

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)


CLI_PASSES = 'echo "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS"\nexit 0\n'
CLI_FAILS = 'echo "[Primus:Preflight] checks=host,gpu,network host=node0 status=FAIL"\nexit 3\n'
# Prints a partial status line, then stays up long past any timeout, as a hung rendezvous does.
CLI_HANGS = 'echo "[Primus:Preflight] checks=host host=node0 status=WARN"\nexec sleep 60\n'
# Leaves a background worker holding the output pipe, like a torchrun child that
# outlives its launcher.  The launcher waits until the worker has installed its
# handler, which records that it was signalled.  Both loops give up after a few
# seconds so a missing signal fails the test instead of hanging it.
CLI_LEAVES_WORKER = (
    'bash -c \'trap "echo reaped > \\"$FAKE_REAPED\\"; exit 0" TERM; touch "$FAKE_REAPED.ready"; '
    "for i in $(seq 1 50); do sleep 0.1; done' &\n"
    'for i in $(seq 1 50); do [ -e "$FAKE_REAPED.ready" ] && break; sleep 0.1; done\n'
    'echo "[Primus:Preflight] checks=host,gpu,network host=node0 status=PASS"\n'
    "exit 0\n"
)
# A launcher that hangs while a worker it started is still running.
CLI_HANGS_WITH_WORKER = CLI_LEAVES_WORKER.replace("exit 0\n", "exec sleep 60\n")


@NEEDS_REMOTE_COMMAND_TOOLS
class TestRemoteCommandUnderBash(unittest.TestCase):
    def _checkout(self, cli_body):
        checkout = FakePrimusCheckout(cli_body)
        self.addCleanup(checkout.cleanup)
        return checkout

    def test_success_exits_zero_and_prints_status_and_report_on_rank_zero(self):
        checkout = self._checkout(CLI_PASSES)

        result = checkout.run(rank=0, remote_timeout_sec=30)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("CVS_TIER3_REMOTE_TIMEOUT", result.stdout)
        parsed = parse_preflight_info_output(result.stdout)
        self.assertEqual(parsed["status"], "PASS")
        self.assertIn("all hosts healthy", parsed["report_markdown"])

    def test_launches_primus_with_flags_and_distributed_environment(self):
        checkout = self._checkout(CLI_PASSES)

        checkout.run(rank=1, remote_timeout_sec=30)

        self.assertEqual(checkout.recorded_args(), ["direct", "--", "preflight", "--host", "--gpu", "--network"])
        env = checkout.recorded_env()
        for expected in ("NNODES=2", "NODE_RANK=1", "MASTER_ADDR=node0", "MASTER_PORT=1234", "GPUS_PER_NODE=8"):
            self.assertIn(expected, env)
        self.assertIn(primus_run_env_export().replace("export ", ""), env)

    def test_failing_primus_exit_status_and_output_are_preserved(self):
        checkout = self._checkout(CLI_FAILS)

        result = checkout.run(rank=0, remote_timeout_sec=30)

        self.assertEqual(result.returncode, 3)
        self.assertNotIn("CVS_TIER3_REMOTE_TIMEOUT", result.stdout)
        self.assertEqual(parse_preflight_info_output(result.stdout)["status"], "FAIL")
        self.assertIn(_REPORT_BEGIN, result.stdout)

    def test_hung_primus_is_stopped_and_marked_with_report_after_the_marker(self):
        checkout = self._checkout(CLI_HANGS)

        result = checkout.run(rank=0, remote_timeout_sec=1)

        self.assertEqual(result.returncode, 124)
        self.assertIn("CVS_TIER3_REMOTE_TIMEOUT:1", result.stdout)
        self.assertLess(result.stdout.index("CVS_TIER3_REMOTE_TIMEOUT"), result.stdout.index(_REPORT_BEGIN))
        self.assertIn(_REPORT_END, result.stdout)
        parsed = parse_preflight_info_output(result.stdout)
        self.assertEqual(parsed["status"], "FAIL")
        self.assertTrue(any("1s" in reason for reason in parsed["fail_reasons"]))

    def test_only_rank_zero_prints_the_report(self):
        for cli_body in (CLI_PASSES, CLI_FAILS):
            checkout = self._checkout(cli_body)

            result = checkout.run(rank=1, remote_timeout_sec=30)

            self.assertNotIn(_REPORT_BEGIN, result.stdout)
            self.assertNotIn("all hosts healthy", result.stdout)

    def test_hung_non_report_rank_still_exits_with_the_timeout_status(self):
        checkout = self._checkout(CLI_HANGS)

        result = checkout.run(rank=1, remote_timeout_sec=1)

        self.assertEqual(result.returncode, 124)
        self.assertIn("CVS_TIER3_REMOTE_TIMEOUT:1", result.stdout)
        self.assertNotIn(_REPORT_BEGIN, result.stdout)

    def test_without_a_remote_timeout_the_exit_status_is_still_preserved(self):
        for cli_body, expected in ((CLI_PASSES, 0), (CLI_FAILS, 3)):
            checkout = self._checkout(cli_body)

            result = checkout.run(rank=0)

            self.assertEqual(result.returncode, expected)
            self.assertNotIn("CVS_TIER3_REMOTE_TIMEOUT", result.stdout)

    def test_worker_of_a_hung_launcher_is_signalled_after_the_timeout(self):
        checkout = self._checkout(CLI_HANGS_WITH_WORKER)

        result = checkout.run(rank=0, remote_timeout_sec=1)

        self.assertEqual(result.returncode, 124)
        self.assertIn("CVS_TIER3_REMOTE_TIMEOUT:1", result.stdout)
        self.assertTrue(os.path.exists(checkout.reaped_file), "worker was not signalled")

    def test_worker_left_running_by_the_launcher_is_signalled_on_exit(self):
        for rank in (0, 1):
            checkout = self._checkout(CLI_LEAVES_WORKER)

            result = checkout.run(rank=rank, remote_timeout_sec=30)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(os.path.exists(checkout.reaped_file), f"rank {rank}: worker was not signalled")


if __name__ == "__main__":
    unittest.main()
