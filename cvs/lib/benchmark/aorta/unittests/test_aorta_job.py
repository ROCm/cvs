"""Aorta execution tests with a mocked orchestrator and real shell wrappers."""

import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from cvs.lib import globals, verify_lib
from cvs.lib.benchmark.aorta.aorta_artifacts import pack_traces
from cvs.lib.benchmark.aorta.aorta_config_loader import AortaVariantConfig
from cvs.lib.benchmark.aorta.aorta_job import (
    AortaJob,
    _GPU_PROBE_MARKER,
    _GPU_VISIBILITY_VARS,
    _expand_aliases,
    _text,
    overlay_training_overrides,
    visible_gpu_counts,
)
from cvs.lib.utils.log_poller import LogPollTimeout
from cvs.lib.benchmark.aorta.unittests.fixtures import variant_dict
from cvs.unittests.support import TMP, run_trusted


class TestOverlayTrainingOverrides(unittest.TestCase):
    BASE = "training:\n  max_steps: 12\n  lr: 1e-4\nprofiling:\n  active: 4\nmodel: x\n"

    def assertNoAnchors(self, text):
        self.assertNotIn("&", text)
        self.assertNotIn("*", text)

    def test_shared_anchor_override_changes_only_training(self):
        base = "defaults: &d {max_steps: 12, lr: 0.1}\ntraining: *d\neval: *d\n"
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(base, {"training.max_steps": 15})
        data = yaml.safe_load(result)
        self.assertEqual(data["training"], {"max_steps": 15, "lr": 0.1})
        self.assertEqual(data["eval"], {"max_steps": 12, "lr": 0.1})
        self.assertEqual(data["defaults"], {"max_steps": 12, "lr": 0.1})
        self.assertEqual(list(data), ["defaults", "training", "eval"])
        mock_log.warning.assert_not_called()
        self.assertNoAnchors(result)

    def test_nested_shared_mapping_override_changes_only_training(self):
        base = "scheduler: &s\n  total_steps: 100\n  warmup: 5\ntraining:\n  max_steps: 12\n  sched: *s\n"
        result = overlay_training_overrides(base, {"training.sched.total_steps": 15})
        data = yaml.safe_load(result)
        self.assertEqual(data["training"], {"max_steps": 12, "sched": {"total_steps": 15, "warmup": 5}})
        self.assertEqual(data["scheduler"], {"total_steps": 100, "warmup": 5})
        self.assertNoAnchors(result)

    def test_merge_key_override_changes_only_training(self):
        base = "defaults: &d\n  max_steps: 12\n  optim:\n    lr: 0.1\ntraining:\n  <<: *d\n"
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(base, {"training.max_steps": 15, "training.optim.lr": 0.2})
        data = yaml.safe_load(result)
        self.assertEqual(data["training"], {"max_steps": 15, "optim": {"lr": 0.2}})
        self.assertEqual(data["defaults"], {"max_steps": 12, "optim": {"lr": 0.1}})
        self.assertNotIn("<<", result)
        self.assertNoAnchors(result)
        mock_log.warning.assert_not_called()

    def test_aliased_lists_are_expanded(self):
        base = "a: &x [1, {k: 1}]\nb: *x\n"
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(base, {"c": 1})
        data = yaml.safe_load(result)
        self.assertEqual(data["a"], [1, {"k": 1}])
        self.assertEqual(data["b"], [1, {"k": 1}])
        self.assertEqual(data["c"], 1)
        self.assertNoAnchors(result)
        mock_log.warning.assert_called_once()

        shared = {"k": [1]}
        out = _expand_aliases({"a": [shared], "b": [shared]})
        self.assertEqual(out, {"a": [{"k": [1]}], "b": [{"k": [1]}]})
        self.assertIsNot(out["a"][0], out["b"][0])
        self.assertIsNot(out["a"][0]["k"], out["b"][0]["k"])
        self.assertIsNot(out["a"][0], shared)

    def test_nested_override_preserves_types_and_siblings(self):
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(self.BASE, {"training.max_steps": 15, "profiling.active": 6})
        data = yaml.safe_load(result)
        self.assertEqual(data["training"]["max_steps"], 15)
        self.assertIsInstance(data["training"]["max_steps"], int)
        self.assertEqual(data["profiling"]["active"], 6)
        self.assertIsInstance(data["profiling"]["active"], int)
        self.assertEqual(data["training"]["lr"], yaml.safe_load(self.BASE)["training"]["lr"])
        self.assertEqual(data["model"], "x")
        self.assertEqual(list(data), ["training", "profiling", "model"])
        mock_log.warning.assert_not_called()

    def test_string_value_with_quotes_round_trips(self):
        result = overlay_training_overrides(self.BASE, {"output_dir": "space and 'quote"})
        self.assertEqual(yaml.safe_load(result)["output_dir"], "space and 'quote")

    def test_typo_key_warns_and_leaves_real_key(self):
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(self.BASE, {"training.max_stepz": 15})
        mock_log.warning.assert_called_once()
        self.assertIn("training.max_stepz", mock_log.warning.call_args.args)
        data = yaml.safe_load(result)
        self.assertEqual(data["training"]["max_steps"], 12)
        self.assertEqual(data["training"]["max_stepz"], 15)

    def test_missing_intermediate_is_created_with_warning(self):
        with patch("cvs.lib.benchmark.aorta.aorta_job.log") as mock_log:
            result = overlay_training_overrides(self.BASE, {"newsec.k": 2})
        self.assertEqual(yaml.safe_load(result)["newsec"], {"k": 2})
        mock_log.warning.assert_called_once()
        self.assertIn("newsec.k", mock_log.warning.call_args.args)

    def test_rejects_invalid_inputs(self):
        cases = (
            ("- a\n- b\n", {"a": 1}),
            ("a: [\n", {"a": 1}),
            (self.BASE, {"model.x": 1}),
            (self.BASE, {"a..b": 1}),
            ("a: &a\n  b: *a\n", {"c": 1}),
        )
        for base, overrides in cases:
            with self.subTest(base=base, overrides=overrides), self.assertRaises(ValueError):
                overlay_training_overrides(base, overrides)

    def test_empty_base_document(self):
        self.assertEqual(yaml.safe_load(overlay_training_overrides("", {"a.b": 1})), {"a": {"b": 1}})


class TestVisibleGpuCounts(unittest.TestCase):
    def test_no_variables(self):
        self.assertEqual(visible_gpu_counts({"OTHER": "1"}), {})

    def test_empty_and_blank_values_are_unset(self):
        self.assertEqual(visible_gpu_counts({"HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": " , "}), {})

    def test_each_variable_alone(self):
        for name in _GPU_VISIBILITY_VARS:
            with self.subTest(name=name):
                self.assertEqual(visible_gpu_counts({name: " 0, 1 ,"}), {name: 2})

    def test_integer_value(self):
        self.assertEqual(visible_gpu_counts({"HIP_VISIBLE_DEVICES": 0}), {"HIP_VISIBLE_DEVICES": 1})

    def test_hip_indexes_into_rocr(self):
        env = {"ROCR_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "0,1,2,3"}
        self.assertEqual(visible_gpu_counts(env), {"ROCR_VISIBLE_DEVICES": 2, "HIP_VISIBLE_DEVICES": 2})

    def test_cuda_indexes_into_rocr(self):
        env = {"ROCR_VISIBLE_DEVICES": "4,5,6,7", "CUDA_VISIBLE_DEVICES": "3"}
        self.assertEqual(visible_gpu_counts(env), {"ROCR_VISIBLE_DEVICES": 4, "CUDA_VISIBLE_DEVICES": 1})

    def test_uuid_entries_not_truncated(self):
        env = {"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "GPU-aa,GPU-bb"}
        self.assertEqual(visible_gpu_counts(env), {"ROCR_VISIBLE_DEVICES": 1, "HIP_VISIBLE_DEVICES": 2})

    def test_all_three_ordered(self):
        env = {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}
        self.assertEqual(list(visible_gpu_counts(env)), list(_GPU_VISIBILITY_VARS))


def probe_output(count, env=None):
    return f"noise\n{_GPU_PROBE_MARKER}{json.dumps({'count': count, 'env': env or {}})}\n"


class TestAortaJob(unittest.TestCase):
    def setUp(self):
        prior_errors = globals.error_list
        globals.error_list = []
        self.addCleanup(setattr, globals, "error_list", prior_errors)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = variant_dict()
        self.raw["output_dir"] = self.tmp.name
        self.orch = MagicMock()
        self.orch.hosts = ["node-a", "node-b"]
        self.orch.exec.return_value = {host: {"exit_code": 0, "output": ""} for host in self.orch.hosts}
        self.orch.exec_cmd_list.return_value = {host: "CVS_AORTA_COMMAND_OK\n" for host in self.orch.hosts}

    def job(self, **kwargs):
        return AortaJob(self.orch, AortaVariantConfig.model_validate(self.raw), **kwargs)

    def written_scripts(self, label):
        scripts = []
        for call in self.orch.exec_cmd_list.call_args_list:
            for wrapped in call.args[0]:
                outer = shlex.split(wrapped)
                if outer[:2] != ["bash", "-c"]:
                    continue
                inner = shlex.split(outer[2])
                if len(inner) >= 5 and inner[:2] == ["printf", "%s"] and inner[-2] == ">":
                    if Path(inner[-1]).name == f"{label}.sh":
                        scripts.append(inner[2])
        return scripts

    def test_modes_and_empty_cluster(self):
        self.assertEqual(self.job().mode, "torchrun")
        self.orch.hosts = ["node-a"]
        self.assertEqual(self.job().mode, "script")
        self.raw["multi_node"] = {"master_launch_mode": "torchrun"}
        self.assertEqual(self.job().mode, "torchrun")
        self.raw["multi_node"] = {"master_launch_mode": "script"}
        self.orch.hosts = ["node-a", "node-b"]
        with self.assertRaisesRegex(ValueError, "requires one node"):
            self.job()
        self.orch.hosts = []
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.job()

    def test_explicit_and_fabric_rendezvous_precedence(self):
        self.raw["multi_node"] = {"master_port": 29500}
        job = self.job(node_vpc_ips={"node-a": "fabric-a"})
        commands = job.build_launch_cmd()
        argv = shlex.split(shlex.split(commands[1])[2])
        self.assertIn("--node_rank=1", argv)
        self.assertIn("--nnodes=2", argv)
        self.assertIn("--nproc_per_node=2", argv)
        self.assertIn("--master_addr=fabric-a", argv)
        self.assertIn("--master_port=29500", argv)
        self.raw["multi_node"]["master_addr"] = "explicit-master"
        self.assertIn("explicit-master", self.job(node_vpc_ips={"node-a": "fabric-a"}).build_launch_cmd()[0])
        self.orch.exec.assert_not_called()

    def test_port_is_selected_on_head_container(self):
        self.orch.exec.return_value = {"node-a": {"exit_code": 0, "output": "34567\n"}}
        job = self.job()
        job.build_launch_cmd()
        self.assertEqual(job.master_addr, "node-a")
        self.assertEqual(job.master_port, 34567)
        self.assertEqual(self.orch.exec.call_args.kwargs["hosts"], ["node-a"])

    def test_overrides_grouped_once_and_quoted(self):
        self.raw["training_overrides"] = {"training.max_steps": 15, "output_dir": "space and 'quote"}
        job = self.job()
        cmd = job._build_experiment_command("/mnt/config/distributed.yaml")
        self.assertEqual(shlex.split(cmd)[2], "/mnt/config/distributed.yaml")
        for command in (
            cmd,
            shlex.split(job._build_torchrun_command(0, "master", 29500))[2],
        ):
            argv = shlex.split(command)
            self.assertEqual(argv.count("--override"), 1)
            self.assertIn("training.max_steps=15", argv)
            self.assertIn("output_dir=space and 'quote", argv)

    def test_script_mode_launches_with_effective_config(self):
        self.orch.hosts = ["node-a"]
        self.raw["multi_node"] = {"master_port": 29500}
        self.raw["base_config"] = "config/profile_overlap_2gpu.yaml"
        self.raw["training_overrides"] = {"training.max_steps": 15, "profiling.active": 6}
        self.orch.exec.return_value = {"node-a": {"exit_code": 0, "output": ""}}
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}

        def fake_download(remote, local, hosts=None):
            Path(local).write_text("training:\n  max_steps: 12\nprofiling:\n  active: 4\n")
            return {"node-a": local}

        self.orch.download_file.side_effect = fake_download
        job = self.job()
        commands = job.build_launch_cmd()
        self.assertEqual(
            self.orch.download_file.call_args.args[0], "/scratch/tester/repo/config/profile_overlap_2gpu.yaml"
        )
        self.assertEqual(self.orch.download_file.call_args.kwargs["hosts"], ["node-a"])
        argv = shlex.split(commands[0])
        self.assertEqual(argv[2], f"/mnt/.cvs-aorta/{job.run_id}/node_0/profile_overlap_2gpu.yaml")
        self.assertEqual(argv.count("--override"), 1)
        write = shlex.split(self.orch.exec.call_args.args[0])
        self.assertEqual(write[:2], ["printf", "%s"])
        self.assertEqual(write[3:], [">", argv[2]])
        data = yaml.safe_load(write[2])
        self.assertEqual(data["training"]["max_steps"], 15)
        self.assertEqual(data["profiling"]["active"], 6)
        self.assertEqual(job.get_artifact("effective_config").read_text(), write[2])

    def test_script_mode_without_overrides_uses_base_config(self):
        self.orch.hosts = ["node-a"]
        self.raw["multi_node"] = {"master_port": 29500}
        job = self.job()
        commands = job.build_launch_cmd()
        self.assertEqual(shlex.split(commands[0])[2], "/mnt/config/distributed.yaml")
        self.orch.download_file.assert_not_called()
        self.orch.exec.assert_not_called()
        self.orch.exec_cmd_list.assert_not_called()

    def test_script_mode_fails_when_base_config_download_missing(self):
        self.orch.hosts = ["node-a"]
        self.raw["multi_node"] = {"master_port": 29500}
        self.raw["training_overrides"] = {"training.max_steps": 15}
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}
        self.orch.download_file.return_value = {}
        job = self.job()
        with self.assertRaisesRegex(RuntimeError, "base config"):
            job.build_launch_cmd()
        self.assertEqual(job.launch_commands, [])

    def test_relative_output_dir_is_anchored_at_working_directory(self):
        self.orch.hosts = ["node-a"]
        self.raw["output_dir"] = os.path.relpath(self.tmp.name)
        self.raw["multi_node"] = {"master_port": 29500}
        self.raw["training_overrides"] = {"training.max_steps": 15}
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}

        def fake_download(remote, local, hosts=None):
            Path(local).write_text("training:\n  max_steps: 12\n")
            return {"node-a": local}

        self.orch.download_file.side_effect = fake_download
        job = self.job()
        job.build_launch_cmd()
        self.assertEqual(os.path.normpath(job.output_dir), str(Path(self.tmp.name) / job.run_id))
        downloaded_path = Path(self.orch.download_file.call_args.args[1])
        self.assertTrue(downloaded_path.is_absolute())
        self.assertTrue(Path(os.path.normpath(downloaded_path)).is_relative_to(Path(os.path.normpath(job.output_dir))))

    def test_output_dir_preserves_configured_symlink(self):
        target = Path(self.tmp.name) / "target"
        target.mkdir()
        link = Path(self.tmp.name) / "output-link"
        link.symlink_to(target, target_is_directory=True)
        self.raw["output_dir"] = str(link)
        job = self.job()
        self.assertEqual(job.output_dir, link / job.run_id)
        job.output_dir.mkdir()
        self.assertTrue((target / job.run_id).is_dir())

    def test_script_mode_rendezvous_uses_fabric_then_explicit_address(self):
        self.orch.hosts = ["node-a"]
        self.raw["multi_node"] = {"master_port": 29500}
        self.assertEqual(self.job(node_vpc_ips={"node-a": "10.0.0.1"}).master_addr, "10.0.0.1")
        self.raw["multi_node"]["master_addr"] = "explicit"
        self.assertEqual(self.job(node_vpc_ips={"node-a": "10.0.0.1"}).master_addr, "explicit")
        del self.raw["multi_node"]["master_addr"]
        self.assertEqual(self.job().master_addr, "node-a")

    def test_script_mode_probes_port_when_unset(self):
        self.orch.hosts = ["node-a"]
        self.orch.exec.return_value = {"node-a": {"exit_code": 0, "output": "34567\n"}}
        job = self.job()
        job.build_launch_cmd()
        self.assertEqual(job.master_port, 34567)
        self.assertEqual(self.orch.exec.call_args.kwargs["hosts"], ["node-a"])
        job.build_launch_cmd()
        self.orch.exec.assert_called_once()

    def test_script_mode_wrapper_exports_rendezvous_and_rank_count(self):
        root = Path(self.tmp.name)
        self.orch.hosts = ["node-a"]
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}
        self.raw["aorta_path"] = str(root)
        self.raw["container_mount_path"] = str(root)
        self.raw["container"]["runtime"]["args"]["volumes"] = [f"{root}:{root}"]
        self.raw["multi_node"] = {"master_port": 29500}
        job = self.job(node_vpc_ips={"node-a": "10.0.0.1"})
        job.build_launch_cmd()
        job._start_phase(['printf "%s %s %s\\n" "$MASTER_ADDR" "$MASTER_PORT" "$NPROC"'], "benchmark", job.launch_env)
        (script,) = self.written_scripts("benchmark")
        result = run_trusted(["bash"], input=script, text=True, capture_output=True, env={"PATH": os.defpath})
        self.assertEqual(result.returncode, 0)
        self.assertIn("10.0.0.1 29500 2", result.stdout)

    def test_ranks_per_node_precedence(self):
        self.raw["multi_node"] = {"master_port": 29500}
        self.assertEqual(self.job().ranks_per_node, 2)
        self.raw["multi_node"]["nproc_per_node"] = 0
        self.assertEqual(self.job().ranks_per_node, 2)
        self.raw["multi_node"]["nproc_per_node"] = 4
        job = self.job()
        self.assertEqual(job.ranks_per_node, 4)
        self.assertIn("--nproc_per_node=4", job.build_launch_cmd()[0])
        self.orch.hosts = ["node-a"]
        job = self.job()
        job.build_launch_cmd()
        self.assertEqual(job.launch_env, {"NPROC": "4"})

    def test_torchrun_mode_has_no_launch_env(self):
        self.raw["multi_node"] = {"master_port": 29500}
        job = self.job()
        job.build_launch_cmd()
        self.assertEqual(job.launch_env, {})

    def test_script_mode_warns_on_conflicting_nproc(self):
        self.orch.hosts = ["node-a"]
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}
        self.raw["multi_node"] = {"master_port": 29500}
        self.raw["container"]["env"]["NPROC"] = "8"
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            job = self.job()
            job.build_launch_cmd()
            with patch.object(job, "_build_base_env", wraps=job._build_base_env) as build_env:
                job._start_phase(job.launch_commands, "benchmark", job.launch_env)
        build_env.assert_called_once()
        self.assertIn("NPROC=8", "\n".join(logs.output))
        self.assertEqual(job.launch_env["NPROC"], "2")

    def test_rejects_insufficient_hip_visible_devices_at_construction(self):
        self.orch.hosts = ["node-a"]
        self.raw["container"]["env"]["HIP_VISIBLE_DEVICES"] = "0"
        with self.assertRaisesRegex(
            ValueError, r"leaves 1 GPU\(s\).*2 configured ranks.*limited by HIP_VISIBLE_DEVICES"
        ):
            self.job()
        self.orch.exec.assert_not_called()
        self.orch.exec_cmd_list.assert_not_called()
        self.orch.download_file.assert_not_called()

    def test_script_mode_rejects_extra_env_visible_device_override(self):
        self.orch.hosts = ["node-a"]
        self.raw["container"]["env"]["HIP_VISIBLE_DEVICES"] = "0,1"
        self.raw["multi_node"] = {"extra_env": {"HIP_VISIBLE_DEVICES": "0"}}
        with self.assertRaisesRegex(
            ValueError, r"leaves 1 GPU\(s\).*2 configured ranks.*limited by HIP_VISIBLE_DEVICES"
        ):
            self.job()
        self.orch.exec.assert_not_called()

    def test_static_check_names_each_variable(self):
        for hosts in (["node-a"], ["node-a", "node-b"]):
            for name in _GPU_VISIBILITY_VARS:
                with self.subTest(hosts=hosts, name=name):
                    self.orch.hosts = hosts
                    self.raw["container"]["env"] = {name: "0"}
                    with self.assertRaisesRegex(ValueError, name):
                        self.job()
                    self.orch.exec.assert_not_called()
                    self.orch.exec_cmd_list.assert_not_called()
                    self.orch.download_file.assert_not_called()

    def test_runtime_args_env_is_checked(self):
        self.raw["container"]["runtime"]["args"]["env"] = {"ROCR_VISIBLE_DEVICES": "0"}
        with self.assertRaisesRegex(ValueError, "ROCR_VISIBLE_DEVICES"):
            self.job()

    def test_container_env_overrides_runtime_args_env(self):
        self.raw["container"]["runtime"]["args"]["env"] = {"HIP_VISIBLE_DEVICES": "0"}
        self.raw["container"]["env"]["HIP_VISIBLE_DEVICES"] = "0,1"
        self.job()

    def test_extra_env_overrides_container_env(self):
        self.raw["container"]["env"]["CUDA_VISIBLE_DEVICES"] = "0"
        self.raw["multi_node"] = {"extra_env": {"CUDA_VISIBLE_DEVICES": "0,1"}}
        self.job()

    def test_combination_reports_limiting_variable_and_counts(self):
        self.raw["container"]["env"].update({"ROCR_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "0"})
        with self.assertRaisesRegex(ValueError, "limited by HIP_VISIBLE_DEVICES") as error:
            self.job()
        self.assertIn("(4)", str(error.exception))
        self.assertIn("(1)", str(error.exception))

    def test_rocr_truncates_hip_below_ranks(self):
        self.raw["container"]["env"].update({"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0,1"})
        with self.assertRaisesRegex(ValueError, "limited by ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES"):
            self.job()

    def test_nproc_per_node_drives_static_check(self):
        self.raw["gpus_per_node"] = 8
        self.raw["multi_node"] = {"nproc_per_node": 2}
        self.raw["container"]["env"]["HIP_VISIBLE_DEVICES"] = "0,1"
        self.job()

    def test_verify_gpu_visibility_passes_and_exports_workload_env(self):
        self.raw["multi_node"] = {"extra_env": {"HIP_VISIBLE_DEVICES": "0,1"}}
        self.orch.exec.return_value = {
            host: {"exit_code": 0, "output": probe_output(2, {"HIP_VISIBLE_DEVICES": "0,1"})}
            for host in self.orch.hosts
        }
        self.assertEqual(self.job().verify_gpu_visibility(), {"node-a": 2, "node-b": 2})
        command = self.orch.exec.call_args.args[0]
        self.assertIn("export HIP_VISIBLE_DEVICES=0,1", command)
        self.assertIn("python3 -c", command)
        self.assertEqual(self.orch.exec.call_args.kwargs["hosts"], ["node-a", "node-b"])
        self.assertTrue(self.orch.exec.call_args.kwargs["detailed"])

    def test_verify_gpu_visibility_fails_short_node(self):
        self.orch.exec.return_value = {
            "node-a": {"exit_code": 0, "output": probe_output(2)},
            "node-b": {"exit_code": 0, "output": probe_output(1, {"ROCR_VISIBLE_DEVICES": "0"})},
        }
        with self.assertRaisesRegex(
            RuntimeError, r"fewer GPUs than the 2 configured.*node-b: 1 GPU\(s\).*ROCR_VISIBLE_DEVICES"
        ) as error:
            self.job().verify_gpu_visibility()
        self.assertNotIn("node-a", str(error.exception))

    def test_verify_gpu_visibility_unverified_logs_and_continues(self):
        self.orch.exec.return_value = {
            "node-a": {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'torch'"}
        }
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            self.assertEqual(self.job().verify_gpu_visibility(), {})
        self.assertIn("Could not verify GPU visibility", "\n".join(logs.output))
        self.assertIn("node-a", "\n".join(logs.output))
        self.assertIn("node-b", "\n".join(logs.output))

    def test_verify_gpu_visibility_bad_marker_is_unverified(self):
        self.orch.hosts = ["node-a"]
        self.orch.exec.return_value = {"node-a": {"exit_code": 0, "output": _GPU_PROBE_MARKER + "bad json"}}
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
            self.assertEqual(self.job().verify_gpu_visibility(), {})

    def test_verify_gpu_visibility_missing_marker_or_invalid_count_is_unverified(self):
        self.orch.exec.return_value = {
            "node-a": {"exit_code": 0, "output": "no marker"},
            "node-b": {"exit_code": 0, "output": probe_output("two")},
        }
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            self.assertEqual(self.job().verify_gpu_visibility(), {})
        self.assertIn("node-a", "\n".join(logs.output))
        self.assertIn("node-b", "\n".join(logs.output))

    def test_verify_gpu_visibility_malformed_probe_payload_is_unverified(self):
        self.orch.hosts = ["node-a"]
        for payload in ({"count": True, "env": {}}, {"count": 2}, [2]):
            with self.subTest(payload=payload):
                self.orch.exec.return_value = {
                    "node-a": {"exit_code": 0, "output": _GPU_PROBE_MARKER + json.dumps(payload)}
                }
                with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
                    self.assertEqual(self.job().verify_gpu_visibility(), {})

    def test_verify_gpu_visibility_runs_real_probe_command(self):
        self.orch.hosts = ["node-a"]
        self.raw["gpus_per_node"] = 1
        self.raw["multi_node"] = {"extra_env": {"HIP_VISIBLE_DEVICES": "0"}}
        stub = Path(self.tmp.name) / "torch"
        stub.mkdir()
        (stub / "__init__.py").write_text(
            "import os\nclass cuda:\n    @staticmethod\n    def device_count():\n"
            '        return len([e for e in os.environ.get("HIP_VISIBLE_DEVICES", "0,1,2").split(",") if e])\n'
        )

        observed = {}

        def run_probe(command, hosts, **_kwargs):
            result = run_trusted(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                env={"PATH": os.defpath, "PYTHONPATH": self.tmp.name},
            )
            observed["output"] = result.stdout
            return {host: {"exit_code": result.returncode, "output": result.stdout} for host in hosts}

        self.orch.exec.side_effect = run_probe
        self.assertEqual(self.job().verify_gpu_visibility(), {"node-a": 1})
        data = json.loads(observed["output"].split(_GPU_PROBE_MARKER)[-1])
        self.assertEqual(data["env"]["HIP_VISIBLE_DEVICES"], "0")

    def test_script_mode_matching_rank_settings_do_not_warn(self):
        self.orch.hosts = ["node-a"]
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK\n"}
        self.raw["multi_node"] = {"master_port": 29500}
        self.raw["container"]["env"]["NPROC"] = "2"
        self.raw["container"]["env"]["HIP_VISIBLE_DEVICES"] = "0,1"
        with self.assertNoLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
            job = self.job()
            job.build_launch_cmd()
            job._start_phase(job.launch_commands, "benchmark", job.launch_env)

    def test_rccl_build_phase_does_not_export_nproc(self):
        job = self.job()
        job._start_phase(["true", "true"], "rccl")
        script = self.written_scripts("rccl")[0]
        self.assertNotIn("export NPROC=", script)
        self.assertNotIn("export MASTER_ADDR=", script)
        self.assertNotIn("export MASTER_PORT=", script)

    def test_warn_on_rank_mismatch_script_mode(self):
        self.orch.hosts = ["node-a"]
        job = self.job()
        with self.assertNoLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
            self.assertIsNone(job.warn_on_rank_mismatch(2))
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            self.assertIsNone(job.warn_on_rank_mismatch(8))
        self.assertIn("parsed 8 ranks", logs.output[0])

    def test_warn_on_rank_mismatch_torchrun_combined(self):
        job = self.job()
        with self.assertNoLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
            self.assertIsNone(job.warn_on_rank_mismatch(4))
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            job.warn_on_rank_mismatch(2)
        self.assertIn("expected 4", "\n".join(logs.output))

    def test_warn_on_rank_mismatch_torchrun_head_only(self):
        self.raw["multi_node"] = {"collect_traces": False}
        job = self.job()
        with self.assertNoLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING"):
            self.assertIsNone(job.warn_on_rank_mismatch(2))
        with self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", "WARNING") as logs:
            job.warn_on_rank_mismatch(4)
        self.assertIn("expected 2", "\n".join(logs.output))

    def test_torchrun_mode_does_not_write_effective_config(self):
        self.raw["training_overrides"] = {"training.max_steps": 15, "profiling.active": 6}
        self.raw["multi_node"] = {"master_port": 29500}
        job = self.job()
        commands = job.build_launch_cmd()
        self.orch.download_file.assert_not_called()
        for command in commands:
            self.assertEqual(shlex.split(shlex.split(command)[2]).count("--override"), 1)
        self.assertIsNone(job.get_artifact("effective_config"))

    def test_environment_computation_and_extra_values(self):
        self.raw["training_overrides"] = {"training.max_steps": 15, "profiling.active": 6}
        self.raw["multi_node"] = {"extra_env": {"NCCL_MAX_NCHANNELS": "64", "CUSTOM": "a b"}}
        env = self.job()._build_base_env()
        self.assertEqual(env["TENSILE_STREAMK_MAX_CUS"], "192")
        self.assertEqual(env["CUSTOM"], "a b")
        self.assertEqual(env["rccl_path"], "/mnt/rccl")
        self.assertEqual(env["AORTA_OVERRIDE_ARGS"], "--override training.max_steps=15 profiling.active=6")

    def test_checked_commands_detect_missing_and_failed_nodes(self):
        job = self.job()
        for results in (
            {},
            {"node-a": {"exit_code": 0, "output": "ok"}},
            {"node-a": {"exit_code": 1, "output": "failure"}},
        ):
            self.orch.exec.return_value = results
            with self.subTest(results=results), self.assertRaises(RuntimeError):
                job._exec("true")
        self.orch.exec_cmd_list.return_value = {"node-a": "CVS_AORTA_COMMAND_OK", "node-b": "connection failed"}
        with self.assertRaisesRegex(RuntimeError, "node-b"):
            job._exec_list(["true", "true"])
        self.assertEqual(_text({"output": "ok"}), "ok")
        self.assertEqual(_text(None), "")

    def test_prepare_hosts_records_numeric_ownership(self):
        self.orch.exec_on_host.return_value = {
            host: {"exit_code": 0, "output": "1001\n1002\n107\n"} for host in self.orch.hosts
        }
        job = self.job()
        job.prepare_hosts()
        self.assertEqual(job.owners, {"node-a": "1001:1002", "node-b": "1001:1002"})
        self.assertEqual(job.render_gids, {"107"})
        self.assertEqual(job.container_groups(), ["video", "107"])
        self.assertIn("mkdir -p", self.orch.exec_on_host.call_args_list[1].args[0])
        self.assertIn("test -f", self.orch.exec_on_host.call_args_list[2].args[0])

    def test_prepare_hosts_supports_per_host_render_gids(self):
        self.orch.exec_on_host.return_value = {
            "node-a": {"exit_code": 0, "output": "1001\n1002\n107\n"},
            "node-b": {"exit_code": 0, "output": "1001\n1002\n44\n"},
        }
        job = self.job()
        job.prepare_hosts()
        self.assertEqual(job.container_groups(), ["video", "107", "44"])

    def test_auto_clone_runs_on_host_and_verify_runs_in_container(self):
        self.raw["skip_rccl_build"] = True
        self.raw["aorta_auto_clone"] = True
        self.raw["aorta_clone_url"] = "https://example.invalid/aorta.git"
        job = self.job()
        self.orch.exec_on_host.return_value = {
            host: {"exit_code": 0, "output": "1001\n1002\n"} for host in self.orch.hosts
        }
        job.prepare_hosts()
        host_command = self.orch.exec_on_host.call_args_list[1].args[0]
        self.assertIn("git clone --", host_command)
        self.assertIn("https://example.invalid/aorta.git", host_command)
        self.assertIn("test -f", self.orch.exec_on_host.call_args_list[2].args[0])
        job.clone_or_verify_aorta_repo()
        command = self.orch.exec.call_args.args[0]
        self.assertIn("train.py", command)
        self.assertNotIn("git clone", command)
        self.assertNotIn("build_rccl.sh", command)
        self.assertNotIn("rccl_exp.sh", command)

    def test_distributed_setup_checks_configured_devices(self):
        self.raw["container"]["runtime"]["args"]["devices"] = ["/dev/infiniband/rdma_cm"]
        self.job().setup_distributed()
        command = self.orch.exec.call_args.args[0]
        self.assertIn("command -v torchrun", command)
        self.assertIn("test -e /dev/infiniband/rdma_cm", command)

    def test_wrappers_preserve_env_and_report_actual_exit_status(self):
        root = Path(self.tmp.name) / "repo with spaces"
        root.mkdir()
        self.raw["aorta_path"] = str(root)
        self.raw["container_mount_path"] = str(root)
        self.raw["container"]["runtime"]["args"]["volumes"] = [f"{root}:{root}"]
        self.raw["container"]["env"]["CUSTOM"] = "literal $(false) and 'quotes'"
        job = self.job()
        job._start_phase(['printf "%s\\n" "$CUSTOM"', "false"], "benchmark")
        scripts = self.written_scripts("benchmark")
        self.assertEqual(len(scripts), len(self.orch.hosts))
        for rank, script in enumerate(scripts):
            result = run_trusted(
                ["bash"],
                input=script,
                text=True,
                capture_output=True,
                env={"PATH": os.defpath, "LD_LIBRARY_PATH": "/existing"},
            )
            self.assertEqual(result.returncode, rank)
            self.assertIn(f"CVS_AORTA_EXIT={rank}", result.stdout)
            if rank == 0:
                self.assertIn("literal $(false) and 'quotes'", result.stdout)
        launches = [
            command
            for call in self.orch.exec_cmd_list.call_args_list
            for command in call.args[0]
            if "nohup setsid bash" in command
        ]
        self.assertEqual(len(launches), len(self.orch.hosts))

    def test_phase_exit_codes_reports_per_host_completion(self):
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        self.orch.exec_cmd_list.return_value = {
            "node-a": "0\nCVS_AORTA_COMMAND_OK",
            "node-b": "\nCVS_AORTA_COMMAND_OK",
        }
        self.assertEqual(job._phase_exit_codes(), {"node-a": 0})
        # A recorded failure (non-zero exit) still counts as "recorded" -- success
        # is judged separately by _poll_phase, not by _phase_exit_codes.
        self.orch.exec_cmd_list.return_value["node-b"] = "3\nCVS_AORTA_COMMAND_OK"
        self.assertEqual(job._phase_exit_codes(), {"node-a": 0, "node-b": 3})
        self.orch.exec_cmd_list.return_value["node-b"] = "connection failed"
        with self.assertRaises(RuntimeError):
            job._phase_exit_codes()

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_benchmark_polling_updates_status_and_duration(self, poller):
        job = self.job()
        job.start_time = 100
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        with patch("cvs.lib.benchmark.aorta.aorta_job.time.time", return_value=110):
            job.poll_for_completion()
        self.assertTrue(job.succeeded)
        self.assertEqual(job.duration_seconds, 10)
        self.assertEqual(poller.call_args.args, (self.orch, job.log_paths))
        self.assertEqual(poller.call_args.kwargs["is_complete"].__name__, "is_complete")
        self.assertNotIn("error_patterns", poller.call_args.kwargs)
        poller.return_value.poll.side_effect = RuntimeError("worker failed")
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            job.poll_for_completion()
        self.assertFalse(job.succeeded)
        self.assertEqual(job.error_message, "worker failed")

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_poll_timeout_is_distinguished_from_a_node_failure(self, poller):
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        poller.return_value.poll.side_effect = LogPollTimeout("Aorta did not complete within 30s")
        with self.assertRaises(TimeoutError):
            job.poll_for_completion()
        self.assertEqual(job.status, "timeout")
        poller.return_value.poll.side_effect = RuntimeError("Aorta did not complete within 30s")
        with self.assertRaises(RuntimeError):
            job.poll_for_completion()
        self.assertEqual(job.status, "failed")

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_poll_phase_logs_newly_failed_hosts_without_ending_the_wait(self, poller):
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        with patch.object(job, "_phase_exit_codes", return_value={"node-a": 0, "node-b": 0}):
            job._poll_phase()
        is_complete = poller.call_args.kwargs["is_complete"]
        codes = [{"node-a": 1}, {"node-a": 1, "node-b": 0}]
        with (
            patch.object(job, "_phase_exit_codes", side_effect=codes),
            self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", level="WARNING") as logs,
        ):
            self.assertFalse(is_complete())
            self.assertTrue(is_complete())
        self.assertEqual(sum("node-a" in message for message in logs.output), 1)

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_is_complete_retries_after_a_transient_scrape_failure(self, poller):
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        with patch.object(job, "_phase_exit_codes", return_value={"node-a": 0, "node-b": 0}):
            job._poll_phase()
        is_complete = poller.call_args.kwargs["is_complete"]
        with (
            patch.object(job, "_phase_exit_codes", side_effect=RuntimeError("connection failed")),
            self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", level="WARNING") as logs,
        ):
            self.assertFalse(is_complete())
        self.assertTrue(any("Transient error" in message for message in logs.output))

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_poll_reports_failed_nodes_only_after_all_nodes_finish(self, poller):
        # poll() only returns once is_complete() has observed every host, so the
        # final failure check must reuse those last-observed codes rather than
        # re-scraping -- simulate the real contract by invoking the captured
        # is_complete closure from poll()'s side effect.
        def fake_poll():
            poller.call_args.kwargs["is_complete"]()

        poller.return_value.poll.side_effect = fake_poll
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        with patch.object(job, "_phase_exit_codes", return_value={"node-a": 0, "node-b": 3}):
            with self.assertRaisesRegex(RuntimeError, "node-b.*3"):
                job._poll_phase()
        poller.return_value.poll.assert_called_once()

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_poll_phase_does_not_rescrape_after_poll_returns(self, poller):
        # A transient error scraping exit codes right after poll() returns must
        # not fail an otherwise-completed run: _poll_phase must reuse the codes
        # is_complete() already observed instead of calling _phase_exit_codes()
        # again (where a second transient failure would have no retry cover).
        def fake_poll():
            poller.call_args.kwargs["is_complete"]()

        poller.return_value.poll.side_effect = fake_poll
        job = self.job()
        job.log_paths = [f"{TMP}/rank0.log", f"{TMP}/rank1.log"]
        codes = MagicMock(return_value={"node-a": 0, "node-b": 0})
        with patch.object(job, "_phase_exit_codes", codes):
            job._poll_phase()
        codes.assert_called_once()

    @patch("cvs.lib.benchmark.aorta.aorta_job.LogPoller")
    def test_rccl_polling_cleanup_and_skip(self, poller):
        job = self.job()
        poller.return_value.poll.side_effect = RuntimeError("build failed")
        with patch.object(job, "stop_processes") as stop:
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                job.build_rccl()
            stop.assert_called_once()
        self.raw["skip_rccl_build"] = True
        poller.reset_mock()
        self.job().build_rccl()
        poller.assert_not_called()

    def test_build_rccl_preserves_poll_failure_when_stop_also_fails(self):
        job = self.job()
        with (
            patch.object(job, "_start_phase"),
            patch.object(job, "_poll_phase", side_effect=RuntimeError("build failed")),
            patch.object(job, "stop_processes", side_effect=RuntimeError("stop failed")) as stop,
            self.assertLogs("cvs.lib.benchmark.aorta.aorta_job", level="WARNING") as logs,
        ):
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                job.build_rccl()
        stop.assert_called_once()
        self.assertTrue(any("stop failed" in message for message in logs.output))

    def test_start_records_each_nodes_clock(self):
        self.orch.exec.return_value = {
            "node-a": {"exit_code": 0, "output": "1000.5"},
            "node-b": {"exit_code": 0, "output": "2000.5"},
        }
        job = self.job()
        job.launch_commands = ["true", "true"]
        job.start_job()
        skew = AortaJob._TRACE_FRESHNESS_SKEW_SECONDS
        self.assertEqual(job.trace_floors, {"node-a": 1000.5 - skew, "node-b": 2000.5 - skew})
        self.assertTrue(job.started)
        self.assertEqual(job.status, "running")
        self.assertEqual(len(self.orch.exec_cmd_list.call_args.args[0]), 2)

    def test_trace_download_uses_host_mount_and_transport(self):
        job = self.job()
        root = Path(self.tmp.name) / "remote"
        (root / "output/torch_profiler").mkdir(parents=True)
        (root / "output/torch_profiler/rank0.json").write_text('{"traceEvents": []}')
        archive = Path(self.tmp.name) / "download.tar.gz"
        pack_traces(root, archive, 0)
        self.orch.download_file.return_value = {"node-a": str(archive)}
        dest = Path(self.tmp.name) / "collected"
        job._download_archive("node-a", 0, "traces.tar.gz", dest)
        self.assertTrue((dest / "output/torch_profiler/rank0.json").exists())
        remote = self.orch.download_file.call_args.args[0]
        self.assertTrue(remote.startswith("/scratch/tester/repo/.cvs-aorta/"))
        self.assertEqual(self.orch.download_file.call_args.kwargs["hosts"], ["node-a"])
        self.assertFalse(archive.exists())
        self.assertIn("rm -f -- /mnt/.cvs-aorta/", self.orch.exec.call_args.args[0])

    def test_invalid_archive_does_not_publish_partial_traces_or_remove_remote_copy(self):
        job = self.job()
        archive = Path(self.tmp.name) / "invalid.tar.gz"
        archive.write_bytes(b"not an archive")
        self.orch.download_file.return_value = {"node-a": str(archive)}
        destination = job.output_dir / "combined_traces/node_0"
        import tarfile

        with self.assertRaises(tarfile.TarError):
            job._download_archive("node-a", 0, "traces.tar.gz", destination)
        self.assertFalse(destination.exists())
        self.orch.exec.assert_not_called()

    def test_partial_collection_keeps_surviving_node_layout(self):
        job = self.job()
        job.started = True
        job.prepared = True
        job.trace_floors = {host: 1500 for host in self.orch.hosts}
        with (
            patch.object(
                job, "_exec", side_effect=[RuntimeError("node down"), {"node-b": json.dumps(["out/torch_profiler"])}]
            ),
            patch.object(job, "_download_archive") as download,
        ):
            traces = job.collect_traces()
        self.assertEqual(traces.name, "combined_traces")
        self.assertEqual(download.call_args.args[3], traces / "node_1")
        self.assertIn("node-a", job.collection_errors)
        self.assertEqual(job.trace_trees, {"node-b": ["out/torch_profiler"]})

    def test_collect_disabled_fetches_latest_head_tree(self):
        self.raw["multi_node"] = {"collect_traces": False}
        job = self.job()
        job.started = job.prepared = True
        job.trace_floors = {"node-a": 1500}
        with (
            patch.object(job, "_exec", return_value={"node-a": '["out/torch_profiler"]'}) as execute,
            patch.object(job, "_download_archive"),
        ):
            traces = job.collect_traces()
        self.assertTrue(str(traces).endswith("traces/out/torch_profiler"))
        self.assertIn("--latest", execute.call_args.args[0])
        self.assertEqual(execute.call_count, 1)

    def test_optional_analysis_failure_is_not_a_benchmark_failure(self):
        self.raw["analysis"]["enable_tracelens"] = True
        job = self.job()
        job.status = "completed"
        job.trace_trees = {"node-a": ["out/torch_profiler"]}
        with patch.object(job, "_exec", side_effect=RuntimeError("TraceLens missing")) as execute:
            job.run_analysis()
        self.assertTrue(job.succeeded)
        self.assertIn("import TraceLens", execute.call_args.args[0])
        self.assertEqual(execute.call_args.kwargs["hosts"], ["node-a"])

    def test_collect_logs_uses_transport_and_preserves_training_artifact(self):
        job = self.job()
        job.phase_logs = {"benchmark": [str(path / "benchmark.log") for path in job.work_dirs]}
        self.orch.download_file.side_effect = [
            {"node-a": str(Path(self.tmp.name) / "node-a.log")},
            OSError("node-b unavailable"),
        ]
        job.collect_logs()
        self.assertEqual(job.get_artifact("training_log"), Path(self.tmp.name) / "node-a.log")
        self.assertEqual(self.orch.download_file.call_count, 2)
        self.assertIsNone(job.get_artifact("benchmark_log_node_1"))

    def test_collect_logs_tolerates_pruned_unreachable_host(self):
        job = self.job()
        job.phase_logs = {"benchmark": [str(path / "benchmark.log") for path in job.work_dirs]}
        self.orch.download_file.side_effect = ValueError("unreachable host")
        job.collect_logs()
        self.assertIsNone(job.get_artifact("training_log"))

    def test_analysis_uses_original_head_tree_and_configured_gemm_script(self):
        self.raw["analysis"] = {
            "enable_tracelens": False,
            "enable_gemm_analysis": True,
            "gemm_script": "custom/gemm.sh",
            "skip_if_exists": True,
        }
        job = self.job()
        job.trace_trees = {"node-a": ["out/torch_profiler"]}
        job.trace_floors = {"node-a": 1500}
        with patch.object(job, "_exec", return_value={"node-a": ""}) as execute, patch.object(job, "_download_archive"):
            job.run_analysis()
        command = execute.call_args_list[0].args[0]
        self.assertIn("test -d /mnt/out/tracelens_analysis", command)
        self.assertIn("bash /mnt/custom/gemm.sh /mnt/out", command)
        self.assertNotIn("combined_traces", command)
        archive_command = execute.call_args_list[1].args[0]
        self.assertIn("--min-mtime 0", archive_command)

    def test_kernel_scan_is_bounded_and_checks_other_nodes_after_failure(self):
        job = self.job()
        start = {host: "Wed Sep 23 12:00:00\n" for host in self.orch.hosts}
        with patch.object(job, "_exec", return_value=start) as execute:
            job.record_kernel_start()
        execute.assert_called_once_with("date +'%a %b %e %H:%M:%S'", on_host=True)
        ends = {
            "node-a": "Wed Sep 23 12:01:00",
            "node-b": "Wed Sep 23 12:02:00",
        }

        def kernel_line(clock, message):
            stamp = verify_lib._parse_cvs_time(clock).isoformat(timespec="microseconds").replace(".", ",", 1)
            return f"kern  :err   : {stamp} {message}\n"

        outputs = {
            "node-a": {
                "exit_code": 0,
                "output": kernel_line("Wed Sep 23 11:59:00", "amdgpu: GPU hang before the workload")
                + kernel_line("Wed Sep 23 12:00:30", "amdgpu: GPU reset begin")
                + kernel_line("Wed Sep 23 12:01:30", "amdgpu: GPU hang after the window"),
            },
            "node-b": {"exit_code": 0, "output": "ordinary kernel event"},
        }
        with patch.object(job, "_exec", return_value=ends) as execute:
            self.orch.exec_on_host.return_value = outputs
            job.check_kernel_errors()
        self.assertEqual(execute.call_args_list[0].args[0], "date +'%a %b %e %H:%M:%S'")
        self.assertEqual(execute.call_args_list[0].kwargs, {"on_host": True})
        self.assertTrue(globals.error_list)
        for error in globals.error_list:
            self.assertIn("node-a", error)
            self.assertIn("GPU reset begin", error)
        command = self.orch.exec_on_host.call_args.args[0]
        self.assertIn("--time-format iso -x", command)
        self.assertNotIn("awk", command)
        self.assertEqual(
            self.orch.exec_on_host.call_args.kwargs,
            {"hosts": self.orch.hosts, "timeout": 120, "detailed": True, "print_console": False},
        )

    def test_kernel_scan_reports_host_command_failures(self):
        job = self.job()
        job.kernel_start = {host: "Wed Sep 23 12:00:00" for host in self.orch.hosts}
        ends = {host: "Wed Sep 23 12:01:00" for host in self.orch.hosts}
        with (
            patch.object(job, "_exec", return_value=ends),
        ):
            self.orch.exec_on_host.side_effect = RuntimeError("node-b unreachable")
            with self.assertRaisesRegex(RuntimeError, "node-b unreachable"):
                job.check_kernel_errors()

    def test_kernel_scan_detects_missing_host_response(self):
        # A host silently absent from the returned dict (e.g. dropped by the
        # transport as unreachable) must fail the scan instead of reading as
        # "no errors found" on that host.
        job = self.job()
        job.kernel_start = {host: "Wed Sep 23 12:00:00" for host in self.orch.hosts}
        ends = {host: "Wed Sep 23 12:01:00" for host in self.orch.hosts}
        with (
            patch.object(job, "_exec", return_value=ends),
        ):
            self.orch.exec_on_host.return_value = {"node-a": {"exit_code": 0, "output": ""}}
            with self.assertRaisesRegex(RuntimeError, "missing hosts.*node-b"):
                job.check_kernel_errors()

    def test_kernel_scan_detects_nonzero_exit_code(self):
        job = self.job()
        job.kernel_start = {host: "Wed Sep 23 12:00:00" for host in self.orch.hosts}
        ends = {host: "Wed Sep 23 12:01:00" for host in self.orch.hosts}
        with (
            patch.object(job, "_exec", return_value=ends),
        ):
            self.orch.exec_on_host.return_value = {
                "node-a": {"exit_code": 0, "output": ""},
                "node-b": {"exit_code": 1, "output": "permission denied"},
            }
            with self.assertRaisesRegex(RuntimeError, "failed hosts.*node-b"):
                job.check_kernel_errors()

    def test_kernel_scan_accepts_quiet_egrep_window(self):
        # egrep exits 1 when the filtered slice is empty. That is a quiet
        # window, not a failed scan; a real failure includes command output.
        job = self.job()
        job.kernel_start = {host: "Wed Sep 23 12:00:00" for host in self.orch.hosts}
        ends = {host: "Wed Sep 23 12:01:00" for host in self.orch.hosts}
        with (
            patch.object(job, "_exec", return_value=ends),
        ):
            self.orch.exec_on_host.return_value = {host: {"exit_code": 1, "output": ""} for host in self.orch.hosts}
            job.check_kernel_errors()
        self.assertEqual(globals.error_list, [])
        self.orch.exec_on_host.return_value = {
            "node-a": {"exit_code": 0, "output": ""},
            "node-b": {"exit_code": 2, "output": ""},
        }
        with (
            patch.object(job, "_exec", return_value=ends),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed hosts.*node-b"):
                job.check_kernel_errors()

    def test_teardown_reports_stop_failure_after_ownership_restore(self):
        job = self.job()
        job.owners = {host: "1000:1000" for host in self.orch.hosts}
        job.pid_paths = [f"{TMP}/aorta0.pid", f"{TMP}/aorta1.pid"]
        with (
            patch.object(job, "_exec_list", side_effect=[RuntimeError("node down"), {}]) as execute,
            patch.object(job, "collect_logs"),
        ):
            with self.assertRaisesRegex(RuntimeError, "node down"):
                job.teardown()
        self.assertEqual(execute.call_count, 2)
        self.assertIn('kill -TERM -- -"$pid"', execute.call_args_list[0].args[0][0])
        self.assertIn("chown -R 1000:1000 /mnt", execute.call_args_list[-1].args[0][0])
        self.orch.teardown_containers.assert_not_called()

    def test_teardown_raises_when_ownership_restore_fails(self):
        job = self.job()
        job.owners = {host: "1000:1000" for host in self.orch.hosts}
        with (
            patch.object(job, "stop_processes"),
            patch.object(job, "collect_logs"),
            patch.object(job, "_exec_list", side_effect=RuntimeError("chown failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "chown failed"):
                job.teardown()

    def test_stop_processes_malformed_pid_still_cleans_up_its_own_host(self):
        # A malformed/empty pid file must not make this host's own cleanup
        # exit before `rm -f` runs -- kill is never invoked for it at all
        # (the `case`/`if` guard filters it out); `|| true` only covers kill
        # failing to signal an already-dead, otherwise-valid pid.
        job = self.job()
        job.pid_paths = [f"{TMP}/aorta0.pid"]
        with patch.object(job, "_exec_list") as execute:
            job.stop_processes()
        command = execute.call_args.args[0][0]
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "aorta0.pid"
            pid_file.write_text("not-a-pid")
            script = command.replace(f"{TMP}/aorta0.pid", str(pid_file))
            result = run_trusted(["bash", "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(pid_file.exists())

    def test_stop_processes_rejects_broadcast_pid_values_without_signaling(self):
        # kill(2) special-cases pid 0 ("every process in the caller's own
        # process group") and, via our "-$pid" argument, pid -1 when pid=1
        # ("every process the caller may signal") -- "0", "1", and "01" (which
        # a naive digit-only check would accept, but which is numerically 1)
        # must never reach kill, not just be trusted to no-op.
        job = self.job()
        job.pid_paths = [f"{TMP}/aorta0.pid"]
        with patch.object(job, "_exec_list") as execute:
            job.stop_processes()
        command = execute.call_args.args[0][0]
        for bad_pid in ("0", "1", "01"):
            with self.subTest(pid=bad_pid):
                with tempfile.TemporaryDirectory() as tmp:
                    pid_file = Path(tmp) / "aorta0.pid"
                    pid_file.write_text(bad_pid)
                    kill_log = Path(tmp) / "kill.log"
                    script = command.replace(f"{TMP}/aorta0.pid", str(pid_file))
                    wrapped = f'kill() {{ printf "%s\\n" "$*" >> {shlex.quote(str(kill_log))}; }}\n{script}'
                    result = run_trusted(["bash", "-c", wrapped], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertFalse(pid_file.exists())
                    self.assertFalse(kill_log.exists())

    def test_stop_processes_signals_a_valid_pid(self):
        job = self.job()
        job.pid_paths = [f"{TMP}/aorta0.pid"]
        with patch.object(job, "_exec_list") as execute:
            job.stop_processes()
        command = execute.call_args.args[0][0]
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "aorta0.pid"
            pid_file.write_text("123")
            kill_log = Path(tmp) / "kill.log"
            script = command.replace(f"{TMP}/aorta0.pid", str(pid_file))
            wrapped = f'kill() {{ printf "%s\\n" "$*" >> {shlex.quote(str(kill_log))}; }}\n{script}'
            result = run_trusted(["bash", "-c", wrapped], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(pid_file.exists())
            self.assertEqual(kill_log.read_text().splitlines(), ["-TERM -- -123", "-KILL -- -123"])
