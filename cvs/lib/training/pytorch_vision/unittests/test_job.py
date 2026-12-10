import json
import shlex
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cvs.lib.training.pytorch_vision import job as job_module
from cvs.lib.training.pytorch_vision import stop_run
from cvs.lib.training.pytorch_vision.job import _BoundedHostHandle, image_ids, PyTorchVisionJob
from cvs.lib.training.pytorch_vision.utils.metrics import ARTIFACT_METRICS


class FakeOrchestrator:
    def __init__(self, response=None):
        self.hosts = ["node0"]
        self.response = response or {"node0": {"exit_code": 0, "output": ""}}
        self.commands = []
        self.all = self

    def exec(self, command, **kwargs):
        self.commands.append((command, kwargs))
        return self.response


def _variant():
    sweep = SimpleNamespace(
        model_id="",
        pretrained=False,
        name="cell-w1",
        label="W1-BF16-R224-B128",
        model="resnet50",
        backend="torchvision",
        precision="BF16",
        batch_size=128,
        image_size=224,
        gradient_accumulation_steps=1,
        training_flops_per_image=24600000000,
        data_mode="synthetic",
        dataset_path="",
        rocal_device="gpu",
        augmentation="standard",
        rocal_num_threads=8,
        loader_warmup_steps=5,
        loader_benchmark_steps=20,
    )
    training = SimpleNamespace(
        enabled=True,
        workload="W1",
        distributed=False,
        master_port=29500,
        phase="performance",
        run_mode="perf",
        gpus_per_node=8,
        warmup_steps=10,
        steps=50,
        max_epochs=None,
        max_duration_seconds=None,
        eval_enabled=False,
        eval_every_epochs=1,
        eval_steps=None,
        eval_sample_count=50000,
        milestone_steps=[100, 500, 1000, 5000],
        num_classes=1000,
        channels_last=True,
        zero_init_residual=False,
        label_smoothing=0.0,
        learning_rate=0.1,
        optimizer="sgd",
        harness="native",
        task="classification",
        task_options={},
        checkpoint_dir=None,
        fsdp_strategy="full_shard",
        momentum=0.9,
        weight_decay=0.0001,
        lr_schedule=SimpleNamespace(
            name="constant",
            warmup_epochs=0,
            milestones_epochs=[],
            gamma=0.1,
        ),
        timeout_s=1800,
        startup_timeout_s=300,
        setup_timeout_s=1800,
        startup_retries=0,
        omp_num_threads=1,
        verify_dmesg=True,
        peak_tflops_per_gpu=1307.4,
        checkpoint_enabled=True,
        checkpoint_keep_file=False,
        loss_curve=SimpleNamespace(sample_every_steps=1, minimum_points=2),
        accuracy=SimpleNamespace(target_top1_pct=None, target_top5_pct=None),
        scaling_baseline=SimpleNamespace(
            images_per_sec_total=0.0, num_nodes=1, accuracy_metric=None, accuracy_value=None
        ),
        convergence=SimpleNamespace(
            target_top1_pct=None,
            target_eval_loss=None,
            target_train_loss=None,
            stop_when_reached=False,
        ),
        codecarbon=SimpleNamespace(
            enabled=False,
            required=False,
            measure_power_secs=5,
            country_iso_code=None,
        ),
        env_vars={"NCCL_DEBUG": "WARN"},
        error_patterns={"Process crash": "SIGSEGV"},
    )
    return SimpleNamespace(
        sweep=lambda _name: sweep,
        scaling_baseline_for=lambda _name: getattr(sweep, "scaling_baseline", None) or training.scaling_baseline,
        training=training,
        paths=SimpleNamespace(log_dir="/tmp/logs"),  # nosec B108 # path on the target host or a fixture string, not a local temp file
        gpu_arch="MI325X",
    )


def _artifact(num_nodes=1):
    artifact = {
        "workload": "W1",
        "model": "resnet50",
        "backend": "torchvision",
        "precision": "BF16",
        "image_size": 224,
        "batch_size_per_gpu": 128,
        "gradient_accumulation_steps": 1,
        "effective_global_batch_size": 1024 * num_nodes,
        "world_size": 8 * num_nodes,
        "phase": "performance",
        "run_mode": "perf",
        "completed_steps": 50,
        "synthetic_data": True,
        "data_mode": "synthetic",
        "rocal_device": "gpu",
        "augmentation": "standard",
        "harness": "native",
        "task": "classification",
        "task_options": {},
        "model_id": "",
        "pretrained": False,
        "lr_schedule": {
            "name": "constant",
            "warmup_epochs": 0,
            "milestones_epochs": [],
            "gamma": 0.1,
        },
        "metrics": {
            name: 1.0 if unit == "bool" else index + 1.0 for index, (name, unit) in enumerate(ARTIFACT_METRICS)
        },
    }
    artifact["metrics"].update(
        {
            "learning_rate_initial": 0.1,
            "learning_rate_final": 0.1,
        }
    )
    return artifact


class TestPyTorchVisionJob(unittest.TestCase):
    def test_require_success_needs_every_expected_host_to_report_exit_zero(self):
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]
        job = PyTorchVisionJob(orch, _variant(), "w1")
        ok = {"exit_code": 0, "output": "ok"}
        job._require_success({"node0": ok, "node1": ok}, "stage")
        cases = {
            "a host that did not answer": ({"node0": ok}, r"missing=\['node1'\]"),
            "a bare string reply": ({"node0": ok, "node1": "ok"}, "failed"),
            "a reply with no exit status": ({"node0": ok, "node1": {"output": "ok"}}, "failed"),
            "an explicit nonzero status": ({"node0": ok, "node1": {"exit_code": 2, "output": ""}}, "failed"),
        }
        for label, (result, message) in cases.items():
            with self.subTest(case=label), self.assertRaisesRegex(RuntimeError, message):
                job._require_success(result, "stage")

    def test_stages_packaged_benchmark(self):
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, _variant(), "w1")
        job.stage_benchmark()
        modules = sorted(path.name for path in (Path(job_module.__file__).parent / "vision_tasks").glob("*.py"))
        self.assertIn("__init__.py", modules)
        command, *module_commands = (call[0] for call in orch.commands)
        self.assertIn("base64 -d", command)
        self.assertIn(f"> {job.benchmark_path}", command)
        self.assertIn(f"mkdir -m 700 {job.stage_dir}", command)
        self.assertIn(f"mkdir {job.stage_dir}/vision_tasks", command)
        self.assertNotIn("mkdir -p " + job.stage_dir, command)
        runtime_command, *module_commands = module_commands
        self.assertTrue(runtime_command.endswith(f"> {job.stage_dir}/training_runtime.py"), runtime_command)
        self.assertEqual(len(module_commands), len(modules))
        for name, module_command in zip(modules, module_commands):
            self.assertTrue(module_command.endswith(f"> {job.stage_dir}/vision_tasks/{name}"), module_command)

    def test_removes_only_the_directory_it_staged(self):
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, _variant(), "w1")
        job.remove_staged_files()
        command = orch.commands[-1][0]
        self.assertIn(f"rm -rf {job.stage_dir}", command)
        self.assertIn(job._stage_token, command)

    def _hosts_orchestrator(self, root, names):
        """Runs each command once per host, with that host's directory standing in for ``root``."""
        import subprocess  # nosec B404 # fixed argv, no untrusted input

        class Hosts(FakeOrchestrator):
            def __init__(self):
                super().__init__()
                self.hosts = list(names)

            def exec(self, command, **kwargs):
                self.commands.append((command, kwargs))
                result = {}
                for name in names:
                    host_command = command.replace(str(root), str(root.parent / name))
                    done = subprocess.run(  # nosec B603
                        ["/bin/sh", "-c", host_command], capture_output=True, text=True
                    )
                    result[name] = {"exit_code": done.returncode, "output": done.stdout + done.stderr}
                return result

        return Hosts()

    def _staged_job(self, names):
        import tempfile
        from pathlib import Path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # The staged script's content is irrelevant here, and its source file belongs to
        # a later change in the stack; every other read passes through.
        real_read_bytes = Path.read_bytes

        def read_bytes(path):
            return b"# benchmark stand-in\n" if path.name == "benchmark.py" else real_read_bytes(path)

        patcher = patch.object(Path, "read_bytes", read_bytes)
        patcher.start()
        self.addCleanup(patcher.stop)
        root = Path(tmp.name) / "shared"
        for name in names:
            (root.parent / name).mkdir()
        job = PyTorchVisionJob(self._hosts_orchestrator(root, names), _variant(), "w1")
        job.stage_dir = str(root / "stage")
        job.benchmark_path = f"{job.stage_dir}/benchmark.py"
        job.tasks_path = f"{job.stage_dir}/benchmark_tasks.py"
        job.output_dir = str(root / "out")
        return job, root

    def test_a_directory_it_was_refused_survives_the_cleanup_after_the_failed_staging(self):
        job, root = self._staged_job(["a"])
        (root.parent / "a" / "stage").mkdir()
        (root.parent / "a" / "stage" / "theirs").write_text("someone else's")
        with self.assertRaisesRegex(RuntimeError, "stage PyTorch Vision benchmark.py"):
            job.stage_benchmark()
        job.remove_staged_files()
        self.assertEqual((root.parent / "a" / "stage" / "theirs").read_text(), "someone else's")

    def test_a_partial_multi_host_staging_removes_only_the_hosts_it_created(self):
        job, root = self._staged_job(["a", "b"])
        (root.parent / "b" / "stage").mkdir()
        (root.parent / "b" / "stage" / "theirs").write_text("someone else's")
        with self.assertRaisesRegex(RuntimeError, "stage PyTorch Vision benchmark.py"):
            job.stage_benchmark()
        self.assertTrue((root.parent / "a" / "stage" / "benchmark.py").is_file())
        job.remove_staged_files()
        self.assertFalse((root.parent / "a" / "stage").exists())
        self.assertEqual((root.parent / "b" / "stage" / "theirs").read_text(), "someone else's")

    def test_a_successful_staging_is_removed_completely(self):
        job, root = self._staged_job(["a", "b"])
        job.stage_benchmark()
        job.remove_staged_files()
        for name in ("a", "b"):
            self.assertFalse((root.parent / name / "stage").exists())

    def test_cleanup_before_any_staging_removes_nothing(self):
        job, root = self._staged_job(["a"])
        job.remove_staged_files()
        self.assertEqual(list((root.parent / "a").iterdir()), [])

    def test_two_jobs_of_one_workload_stage_into_different_directories(self):
        first = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        second = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        self.assertNotEqual(first.stage_dir, second.stage_dir)
        self.assertNotEqual(first.benchmark_path, second.benchmark_path)
        self.assertTrue(first.benchmark_path.startswith(first.stage_dir + "/"))

    def test_never_removes_the_trainer_that_ships_in_the_image(self):
        variant = _variant()
        variant.training.trainer = "image"
        variant.training.image_script = "/opt/vision/benchmark.py"
        orch = FakeOrchestrator()
        PyTorchVisionJob(orch, variant, "w1").remove_staged_files()
        self.assertEqual(orch.commands, [])

    def test_failed_script_removal_is_reported(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 1, "output": "Permission denied"}})
        with self.assertRaisesRegex(RuntimeError, "remove staged PyTorch Vision scripts failed"):
            PyTorchVisionJob(orch, _variant(), "w1").remove_staged_files()

    def test_reads_the_image_id_for_every_host(self):
        orch = FakeOrchestrator(
            {
                "node0": {"exit_code": 0, "output": "sha256:aaa\n"},
                "node1": {"exit_code": 0, "output": "noise\nsha256:bbb\n"},
            }
        )
        orch.sudo_prefix = lambda: "sudo -n "
        self.assertEqual(image_ids(orch, "cvs/img:1"), {"node0": "sha256:aaa", "node1": "sha256:bbb"})
        self.assertEqual(orch.commands[-1][0], "sudo -n docker image inspect --format '{{.Id}}' cvs/img:1")

    def test_a_host_that_cannot_report_an_image_id_gets_an_empty_one(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 1, "output": "No such image"}})
        orch.sudo_prefix = lambda: ""
        self.assertEqual(image_ids(orch, "cvs/img:1"), {"node0": ""})

    def test_a_bare_string_reply_is_not_an_image_id(self):
        orch = FakeOrchestrator({"node0": "sha256:aaa\n"})
        orch.sudo_prefix = lambda: ""
        self.assertEqual(image_ids(orch, "cvs/img:1"), {"node0": ""})

    def test_a_reply_without_an_exit_code_is_not_an_image_id(self):
        orch = FakeOrchestrator({"node0": {"output": "sha256:aaa\n"}})
        orch.sudo_prefix = lambda: ""
        self.assertEqual(image_ids(orch, "cvs/img:1"), {"node0": ""})

    def test_dmesg_fragment_matches_the_shared_scan_command(self):
        from cvs.lib import verify_lib
        from cvs.lib.training.pytorch_vision.job import _DMESG_SCAN

        self.assertIn(_DMESG_SCAN, verify_lib._DMESG_ISO_CMD)

    def test_image_trainer_uses_the_container_script(self):
        variant = _variant()
        variant.training.trainer = "image"
        variant.training.image_script = "/opt/vision/benchmark.py"
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, variant, "w1")
        job.stage_benchmark()
        self.assertEqual(job.benchmark_path, "/opt/vision/benchmark.py")
        self.assertIn("test -f /opt/vision/benchmark.py", orch.commands[-1][0])
        self.assertNotIn("base64 -d", orch.commands[-1][0])
        self.assertTrue(orch.commands[-1][0].startswith(f"mkdir -p {job.output_dir} && "))
        self.assertIn("/opt/vision/benchmark.py", job.build_command())

    def test_verifies_exact_gpu_count(self):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 8,
            "devices": ["AMD Instinct MI325X"] * 8,
            "architectures": ["gfx942"] * 8,
            "missing": [],
        }
        response = {
            "node0": {
                "exit_code": 0,
                "output": "PYTORCH_VISION_ENV " + json.dumps(info),
            }
        }
        summary = PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").verify_environment()
        self.assertIn("gpus=8", summary)

    def _env_marker(self, missing=()):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 8,
            "devices": ["AMD Instinct MI325X"] * 8,
            "architectures": ["gfx942"] * 8,
            "missing": list(missing),
        }
        return "PYTORCH_VISION_ENV " + json.dumps(info)

    def _distributed_verify(self, hca, host_libibverbs=None):
        marker = self._env_marker()
        variant = _variant()
        variant.training.distributed = True
        variant.training.host_libibverbs = host_libibverbs
        variant.training.env_vars = {"NCCL_IB_HCA": hca}
        orch = FakeOrchestrator(
            {"node0": {"exit_code": 0, "output": marker}, "node1": {"exit_code": 0, "output": marker}}
        )
        orch.hosts = ["node0", "node1"]
        PyTorchVisionJob(orch, variant, "w1").verify_environment()
        return orch.commands[0][0]

    def test_distributed_verify_opens_every_named_device_on_any_fabric(self):
        for hca, devices in (
            ("rdma0,rdma1", "rdma0,rdma1"),
            ("mlx5_0:1,mlx5_1:1", "mlx5_0,mlx5_1"),
            ("=bnxt_re0", "bnxt_re0"),
        ):
            with self.subTest(hca=hca):
                prepare = self._distributed_verify(hca)
                self.assertIn(f"CVS_RDMA_DEVICES={devices} ", prepare)
                self.assertIn("ibv_open_device", prepare)
                self.assertNotIn("os.replace", prepare)

    def test_the_host_libibverbs_copy_is_opt_in_and_atomic(self):
        prepare = self._distributed_verify("rdma0", host_libibverbs="/opt/cvs-host/libibverbs.so.1")
        self.assertIn("CVS_HOST_LIBIBVERBS=/opt/cvs-host/libibverbs.so.1", prepare)
        self.assertIn("os.replace(staged, target)", prepare)
        self.assertNotIn("copyfile(src, target)", prepare)
        self.assertIn("needs rdma-core", prepare)

    def test_distributed_verify_rejects_a_device_list_it_cannot_check(self):
        variant = _variant()
        variant.training.distributed = True
        variant.training.host_libibverbs = None
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]
        for hca in ("", "^mlx5_0", "rdma0;rm -rf /"):
            variant.training.env_vars = {"NCCL_IB_HCA": hca}
            with self.subTest(hca=hca), self.assertRaisesRegex(RuntimeError, "NCCL_IB_HCA"):
                PyTorchVisionJob(orch, variant, "w1").verify_environment()
        self.assertEqual(orch.commands, [])

    def test_environment_probe_imports_what_the_harness_needs(self):
        cases = [
            (("native", "classification", "torchvision", "synthetic"), set()),
            (("native", "classification", "torchvision", "rocal"), {"amd.rocal"}),
            (("native", "classification", "mamba", "rocal"), {"amd.rocal", "mamba_ssm", "einops"}),
            (("native", "classification", "transformers", "rocal"), {"amd.rocal", "transformers"}),
            (("hf_trainer", "classification", "transformers", "dataset"), {"transformers", "accelerate"}),
            (("task", "detection", "transformers", "dataset"), {"transformers", "pycocotools", "scipy"}),
            (("task", "vlm_sft", "transformers", "dataset"), {"transformers"}),
        ]
        for (harness, task, backend, data_mode), modules in cases:
            variant = _variant()
            variant.training.harness = harness
            variant.training.task = task
            variant.sweep("w1").backend = backend
            variant.sweep("w1").data_mode = data_mode
            with self.subTest(harness=harness, task=task, backend=backend):
                job = PyTorchVisionJob(FakeOrchestrator(), variant, "w1")
                self.assertEqual(job.required_modules, modules)

    def test_a_module_the_image_lacks_fails_verification_naming_it(self):
        variant = _variant()
        variant.training.harness = "hf_trainer"
        response = {"node0": {"exit_code": 0, "output": self._env_marker(["transformers (ModuleNotFoundError: no)"])}}
        orch = FakeOrchestrator(response)
        with self.assertRaisesRegex(RuntimeError, r"cannot import: \['transformers"):
            PyTorchVisionJob(orch, variant, "w1").verify_environment()
        for module in ("accelerate", "transformers"):
            self.assertIn(module, orch.commands[0][0])

    def test_rejects_wrong_gpu_count(self):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 4,
            "devices": ["AMD Instinct MI325X"] * 4,
            "architectures": ["gfx942"] * 4,
            "missing": [],
        }
        response = {
            "node0": {
                "exit_code": 0,
                "output": "PYTORCH_VISION_ENV " + json.dumps(info),
            }
        }
        with self.assertRaisesRegex(RuntimeError, "requires at least 8"):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").verify_environment()

    def test_rejects_wrong_gpu_model(self):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 8,
            "devices": ["AMD Instinct MI300X"] * 8,
            "architectures": ["gfx942"] * 8,
            "missing": [],
        }
        response = {
            "node0": {
                "exit_code": 0,
                "output": "PYTORCH_VISION_ENV " + json.dumps(info),
            }
        }
        with self.assertRaisesRegex(RuntimeError, "requires MI325X"):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").verify_environment()

    def test_builds_bounded_eight_rank_command(self):
        command = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1").build_command()
        self.assertIn("--nproc-per-node=8", command)
        self.assertIn("--precision BF16", command)
        self.assertIn("--gradient-accumulation-steps 1", command)
        self.assertIn("--checkpoint-path", command)
        self.assertIn("--peak-tflops-per-gpu 1307.4", command)
        self.assertIn("--lr-schedule constant", command)
        self.assertIn("timeout --signal=TERM", command)
        self.assertIn("export NCCL_DEBUG=WARN", command)

    def test_single_node_command_uses_standalone_rendezvous(self):
        command = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1").build_command()
        self.assertIn("--standalone", command)
        self.assertIn("--nnodes=1", command)
        self.assertNotIn("--master-addr", command)
        self.assertIn("export NNODES=1", command)
        self.assertIn("export NODE_RANK=0", command)

    def test_distributed_command_pins_rendezvous_and_per_node_rank(self):
        variant = _variant()
        variant.training.distributed = True
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]
        job = PyTorchVisionJob(orch, variant, "w1")

        rank0 = job.build_command(node_rank=0)
        rank1 = job.build_command(node_rank=1)

        for command in (rank0, rank1):
            self.assertNotIn("--standalone", command)
            self.assertIn("--nnodes=2", command)
            self.assertIn("--master-addr=node0", command)
            self.assertIn("--master-port=29500", command)
            self.assertIn("export NNODES=2", command)
        self.assertIn("--node-rank=0", rank0)
        self.assertIn("export NODE_RANK=0", rank0)
        self.assertIn("--node-rank=1", rank1)
        self.assertIn("export NODE_RANK=1", rank1)

    def _distributed_launch(self, outputs):
        variant = _variant()
        variant.training.distributed = True
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]
        orch.cmd_lists = []

        def exec_cmd_list(cmd_list, **kwargs):
            orch.cmd_lists.append(cmd_list)
            return outputs

        orch.exec_cmd_list = exec_cmd_list
        job = PyTorchVisionJob(orch, variant, "w1")
        return job, job._launch(), orch.cmd_lists[0]

    def test_a_distributed_launch_reports_every_node_exit_status(self):
        job, result, commands = self._distributed_launch(
            {"node0": "rank0 log\nPYTORCH_VISION_EXIT_STATUS=0\n", "node1": "PYTORCH_VISION_EXIT_STATUS=0\n"}
        )
        self.assertEqual(
            result, {"node0": {"output": "rank0 log\n\n", "exit_code": 0}, "node1": {"output": "\n", "exit_code": 0}}
        )
        self.assertTrue(all(command.endswith("); echo PYTORCH_VISION_EXIT_STATUS=$?") for command in commands))
        job._require_success(result, "run")

    def test_a_distributed_node_that_failed_or_never_reported_fails_the_launch(self):
        job, result, _ = self._distributed_launch(
            {"node0": "PYTORCH_VISION_EXIT_STATUS=0\n", "node1": "Traceback\nPYTORCH_VISION_EXIT_STATUS=1\n"}
        )
        with self.assertRaisesRegex(RuntimeError, "node1"):
            job._require_success(result, "run")
        job, result, _ = self._distributed_launch({"node0": "PYTORCH_VISION_EXIT_STATUS=0\n", "node1": "killed"})
        self.assertIsNone(result["node1"]["exit_code"])
        with self.assertRaisesRegex(RuntimeError, "node1"):
            job._require_success(result, "run")

    def test_distributed_rank_overrides_configured_env_vars(self):
        """A single-node NNODES/NODE_RANK left in the config must not leak into
        a multi-node launch and silently collapse it to one rank."""
        variant = _variant()
        variant.training.distributed = True
        variant.training.env_vars = {"NNODES": "1", "NODE_RANK": "0"}
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]

        command = PyTorchVisionJob(orch, variant, "w1").build_command(node_rank=1)

        self.assertIn("export NNODES=2", command)
        self.assertIn("export NODE_RANK=1", command)
        self.assertNotIn("export NNODES=1", command)

    def test_builds_target_accuracy_early_stop_command(self):
        variant = _variant()
        variant.training.run_mode = "train_to_accuracy"
        variant.training.phase = "accuracy"
        variant.training.max_epochs = 90
        variant.training.accuracy = SimpleNamespace(
            target_top1_pct=75.5,
            target_top5_pct=92.5,
        )
        variant.training.convergence = SimpleNamespace(
            target_top1_pct=75.5,
            target_eval_loss=None,
            target_train_loss=None,
            stop_when_reached=True,
        )
        command = PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()
        self.assertIn("--max-epochs 90", command)
        self.assertIn("--convergence-top1 75.5", command)
        self.assertIn("--target-top5 92.5", command)
        self.assertIn("--stop-on-convergence", command)

    def test_parses_namespaced_artifact(self):
        response = {
            "node0": {
                "exit_code": 0,
                "output": json.dumps(_artifact()),
            }
        }
        results = PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").parse_results()
        self.assertEqual(results["node0"]["training.images_per_sec"], 1.0)

    def test_rejects_an_artifact_from_a_different_harness_task_or_model(self):
        cases = {
            "harness": "hf_trainer",
            "task": "detection",
            "task_options": {"input_normalization": "half"},
            "model_id": "google/vit-base-patch16-224",
            "pretrained": True,
        }
        for key, value in cases.items():
            artifact = dict(_artifact(), **{key: value})
            response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, f"result metadata.*'{key}'"):
                PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").parse_results()

    def test_fsdp_strategy_is_checked_only_where_the_harness_reads_it(self):
        variant = _variant()
        response = {"node0": {"exit_code": 0, "output": json.dumps(_artifact())}}
        PyTorchVisionJob(FakeOrchestrator(response), variant, "w1").parse_results()
        variant.training.harness = "hf_trainer"
        artifact = dict(_artifact(), harness="hf_trainer", fsdp_strategy="hybrid_shard")
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        with self.assertRaisesRegex(RuntimeError, "'fsdp_strategy'"):
            PyTorchVisionJob(FakeOrchestrator(response), variant, "w1").parse_results()

    def test_scaling_efficiency_absent_without_a_calibrated_baseline(self):
        """The default baseline is 0.0, so the metric must simply not appear
        rather than show up as a zero that a threshold could gate on."""
        response = {"node0": {"exit_code": 0, "output": json.dumps(_artifact())}}
        results = PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").parse_results()
        self.assertNotIn("training.scaling_efficiency_pct", results["node0"])

    def test_scaling_efficiency_uses_node_count_and_configured_baseline(self):
        variant = _variant()
        # Artifact reports 1.0 images/sec; a 0.5 single-node reference over two
        # nodes gives an ideal of 1.0, so efficiency is 100%.
        variant.training.scaling_baseline = SimpleNamespace(
            images_per_sec_total=0.5, num_nodes=1, accuracy_metric=None, accuracy_value=None
        )
        response = {host: {"exit_code": 0, "output": json.dumps(_artifact(num_nodes=2))} for host in ("node0", "node1")}
        orch = FakeOrchestrator(response)
        orch.hosts = ["node0", "node1"]

        results = PyTorchVisionJob(orch, variant, "w1").parse_results()

        self.assertAlmostEqual(results["node0"]["training.scaling_efficiency_pct"], 100.0)

    def test_scale_parity_is_quality_minus_reference(self):
        variant = _variant()
        variant.training.scaling_baseline = SimpleNamespace(
            images_per_sec_total=0.5, num_nodes=1, accuracy_metric="top1_accuracy_pct", accuracy_value=81.5
        )
        artifact = _artifact(num_nodes=2)
        artifact["metrics"]["top1_accuracy_pct"] = 81.0
        orch = FakeOrchestrator({host: {"exit_code": 0, "output": json.dumps(artifact)} for host in ("node0", "node1")})
        orch.hosts = ["node0", "node1"]

        results = PyTorchVisionJob(orch, variant, "w1").parse_results()

        self.assertAlmostEqual(results["node0"]["training.scale_parity_accuracy_delta"], -0.5)

    def test_fixed_step_artifact_must_report_the_requested_steps(self):
        for completed in (0, -1, True, "50", None):
            with self.subTest(completed=completed):
                artifact = _artifact()
                artifact["completed_steps"] = completed
                orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": json.dumps(artifact)}})
                with self.assertRaisesRegex(RuntimeError, "invalid W1 measured steps"):
                    PyTorchVisionJob(orch, _variant(), "w1").parse_results()
        artifact = _artifact()
        artifact["completed_steps"] = 1
        orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": json.dumps(artifact)}})
        with self.assertRaisesRegex(RuntimeError, "completed 1 of 50 steps with no early stop"):
            PyTorchVisionJob(orch, _variant(), "w1").parse_results()

    def test_a_short_run_needs_a_recorded_early_stop(self):
        def parse(variant, metrics_extra=None):
            artifact = _artifact()
            artifact["completed_steps"] = 20
            artifact["metrics"].update(metrics_extra or {})
            orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": json.dumps(artifact)}})
            return PyTorchVisionJob(orch, variant, "w1").parse_results()

        capped = _variant()
        capped.training.max_duration_seconds = 600
        parse(capped)

        converged = _variant()
        converged.training.convergence.stop_when_reached = True
        with self.assertRaisesRegex(RuntimeError, "no early stop configured"):
            parse(converged)
        parse(converged, {"steps_to_target": 20})

        with self.assertRaisesRegex(RuntimeError, "no early stop configured"):
            parse(_variant())

    def test_energy_efficiency_uses_artifact_processed_image_count(self):
        variant = _variant()
        variant.training.codecarbon.enabled = True
        artifact = _artifact()
        artifact["processed_images"] = 1024
        artifact["codecarbon"] = {
            "version": "3.2.4",
            "tracker": "amdsmi",
            "gpu_count": 8,
            "active": True,
            "emissions_kg_co2eq": 0.1,
            "energy_kwh": 0.5,
            "duration_seconds": 10,
        }
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        results = PyTorchVisionJob(FakeOrchestrator(response), variant, "w1").parse_results()
        self.assertEqual(results["node0"]["training.images_per_kwh"], 2048)

    def _codecarbon_results(self, required, codecarbon):
        variant = _variant()
        variant.training.codecarbon.enabled = True
        variant.training.codecarbon.required = required
        artifact = _artifact()
        artifact["processed_images"] = 1024
        artifact["codecarbon"] = codecarbon
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        return PyTorchVisionJob(FakeOrchestrator(response), variant, "w1").parse_results()

    def test_optional_codecarbon_that_is_inactive_reports_no_energy_instead_of_failing(self):
        results = self._codecarbon_results(False, {"active": False, "reason": "no AMDSMI"})
        for name in ("codecarbon_tracking_active", "energy_kwh", "images_per_kwh"):
            self.assertNotIn(f"training.{name}", results["node0"])

    def test_optional_codecarbon_that_is_active_reports_its_readings(self):
        active = {
            "version": "3.2.4",
            "tracker": "amdsmi",
            "gpu_count": 8,
            "active": True,
            "emissions_kg_co2eq": 0.1,
            "energy_kwh": 0.5,
        }
        results = self._codecarbon_results(False, active)
        self.assertEqual(results["node0"]["training.codecarbon_tracking_active"], 1.0)
        self.assertEqual(results["node0"]["training.energy_kwh"], 0.5)

    def test_required_codecarbon_that_is_inactive_fails_the_run(self):
        with self.assertRaisesRegex(ValueError, "CodeCarbon metrics unavailable"):
            self._codecarbon_results(True, {"active": False, "reason": "no AMDSMI"})

    def test_rejects_mismatched_artifact_metadata(self):
        artifact = _artifact()
        artifact["batch_size_per_gpu"] = 64
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        with self.assertRaisesRegex(RuntimeError, "batch_size_per_gpu"):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").parse_results()

    def test_rejects_wrong_learning_rate_trajectory(self):
        artifact = _artifact()
        artifact["metrics"]["learning_rate_final"] = 0.2
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        with self.assertRaisesRegex(RuntimeError, "learning-rate trajectory"):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").parse_results()

    def test_rejects_invalid_epoch_accounting(self):
        variant = _variant()
        variant.training.max_epochs = 1
        artifact = _artifact()
        artifact.update(
            {
                "completed_epochs": 1,
                "samples_per_rank_per_epoch": 10,
                "batches_per_epoch": 0,
                "steps_per_epoch": 0,
            }
        )
        response = {"node0": {"exit_code": 0, "output": json.dumps(artifact)}}
        with self.assertRaisesRegex(RuntimeError, "epoch accounting"):
            PyTorchVisionJob(FakeOrchestrator(response), variant, "w1").parse_results()

    def test_rejects_nonzero_remote_exit(self):
        response = {"node0": {"exit_code": 7, "output": "torchrun failed"}}
        readings = [{"gpu.used_vram": 16, "gpu.max_used_vram": 2}]
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", return_value=readings),
            self.assertRaisesRegex(RuntimeError, "torchrun failed"),
        ):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").run_benchmark()

    def test_run_opens_marked_dmesg_window(self):
        orch = FakeOrchestrator()
        readings = [{"gpu.used_vram": 16, "gpu.max_used_vram": 2}]
        job = PyTorchVisionJob(orch, _variant(), "w1")
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", return_value=readings),
        ):
            job.run_benchmark()
        self.assertIn("| sudo -n tee /dev/kmsg", orch.commands[0][0])
        self.assertIn("attempt 1", orch.commands[0][0])
        self.assertTrue(job._dmesg_window.use_markers)
        self.assertEqual(job.training_start_time, {"node0": ""})

    def test_poller_covers_every_node_on_distributed_runs(self):
        readings = [{"gpu.used_vram": 16, "gpu.max_used_vram": 2}]
        for distributed, expected in ((False, None), (True, ["node0"])):
            with self.subTest(distributed=distributed):
                variant = _variant()
                variant.training.distributed = distributed
                with (
                    patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller") as start,
                    patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", return_value=readings),
                    patch.object(PyTorchVisionJob, "_launch", return_value={"node0": {"exit_code": 0, "output": ""}}),
                ):
                    PyTorchVisionJob(FakeOrchestrator(), variant, "w1").run_benchmark()
                self.assertEqual(start.call_args.kwargs["nodes"], expected)
                self.assertEqual(start.call_args.kwargs["poll_interval_s"], 5.0)

    def test_each_startup_attempt_gets_its_own_marker(self):
        variant = _variant()
        variant.training.startup_retries = 1
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, variant, "w1")
        launches = [{"node0": {"exit_code": 0, "output": text}} for text in ("segfault", "PYTORCH_VISION_WARMUP_OK")]
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller"),
            patch.object(job, "_set_monitor_metrics"),
            patch.object(job, "_launch", side_effect=launches),
            patch.object(job, "_keep_failed_start"),
        ):
            job.run_benchmark()
        markers = [command for command, _ in orch.commands if "/dev/kmsg" in command]
        self.assertEqual(len(markers), 2)
        self.assertIn("attempt 1", markers[0])
        self.assertIn("attempt 2", markers[1])
        self.assertTrue(job._dmesg_window.start_marker.endswith("attempt 2"))

    def _two_attempts(self, job, readings_by_attempt, launches=None):
        job.variant.training.startup_retries = 1
        launches = launches or [
            {"node0": {"exit_code": 0, "output": text}} for text in ("segfault", "PYTORCH_VISION_WARMUP_OK")
        ]
        calls = []
        pollers = [SimpleNamespace(id=index) for index in range(2)]

        def start(orch, run_id, **kwargs):
            calls.append(("start", run_id))
            return pollers[len([c for c in calls if c[0] == "start"]) - 1]

        def stop(orch, poller):
            calls.append(("stop", poller.id))
            return readings_by_attempt[poller.id]

        return calls, start, stop, launches

    def test_each_attempt_gets_its_own_poller_and_only_the_measured_attempt_is_reported(self):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        failed_start = [{"gpu.used_vram": 99, "gpu.max_used_vram": 90}]
        measured = [{"gpu.used_vram": 16, "gpu.max_used_vram": 4}]
        calls, start, stop, launches = self._two_attempts(job, [failed_start, measured])
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller", side_effect=start),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", side_effect=stop),
            patch.object(job, "_launch", side_effect=launches),
            patch.object(job, "_keep_failed_start"),
        ):
            job.run_benchmark()
        self.assertEqual([call[0] for call in calls], ["start", "stop", "start", "stop"])
        self.assertNotEqual(calls[0][1], calls[2][1])
        self.assertEqual(job.monitor_metrics["training.peak_memory_used_gb"], 4 / 1024.0)

    def test_two_jobs_of_one_sweep_never_share_a_poller_identity(self):
        first = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        second = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        self.assertEqual(first.sweep.label, second.sweep.label)
        ids = {job._poller_id(attempt) for job in (first, second) for attempt in (1, 2, 10)}
        self.assertEqual(len(ids), 6)
        for identity in ids:
            self.assertTrue(identity.endswith("_"))
        # "a1_" must not be a substring of the id for attempt 10.
        self.assertNotIn(first._poller_id(1), first._poller_id(10))

    def test_a_failed_start_is_scanned_before_the_relaunch_and_its_findings_are_kept(self):
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, _variant(), "w1")
        calls, start, stop, launches = self._two_attempts(job, [[{"gpu.used_vram": 8, "gpu.max_used_vram": 2}]] * 2)
        order = []

        def scan(handle, start_marker, end_marker, start_time, end_time):
            order.append(("scan", start_marker.rsplit(" ", 1)[1]))
            return {"node0": ["amdgpu: Fatal error"]}

        real_open = PyTorchVisionJob._open_dmesg_window

        def open_window(self_, attempt):
            order.append(("open", str(attempt)))
            return real_open(self_, attempt)

        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller", side_effect=start),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", side_effect=stop),
            patch.object(job, "_launch", side_effect=launches),
            patch.object(job, "stop_training_processes"),
            patch.object(PyTorchVisionJob, "_open_dmesg_window", open_window),
            patch("cvs.lib.verify_lib.verify_dmesg_during_test", side_effect=scan),
        ):
            job.run_benchmark()
        self.assertEqual(order, [("open", "1"), ("scan", "1"), ("open", "2")])
        self.assertEqual(job.dmesg_findings, {1: {"node0": ["amdgpu: Fatal error"]}})
        # The final attempt is still scanned by the suite, on its own window.
        with patch("cvs.lib.verify_lib.verify_dmesg_during_test", side_effect=scan):
            job.scan_dmesg_for_errors()
        self.assertEqual(order[-1], ("scan", "2"))

    def _run_with_raising_collector(self, launch):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch(
                "cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller",
                side_effect=ValueError("bad sample"),
            ),
            patch.object(job, "_launch", **launch),
        ):
            job.run_benchmark()

    def test_a_raising_collector_fails_a_launch_that_succeeded(self):
        ok = {"return_value": {"node0": {"exit_code": 0, "output": "PYTORCH_VISION_WARMUP_OK"}}}
        with self.assertRaisesRegex(ValueError, "bad sample"):
            self._run_with_raising_collector(ok)

    def test_a_raising_collector_does_not_replace_a_raising_launch(self):
        with self.assertRaisesRegex(RuntimeError, "rank died"):
            self._run_with_raising_collector({"side_effect": RuntimeError("rank died")})

    def test_a_raising_collector_does_not_replace_a_failed_launch(self):
        failed = {"return_value": {"node0": {"exit_code": 1, "output": "torchrun failed"}}}
        with self.assertRaisesRegex(RuntimeError, "torchrun failed"):
            self._run_with_raising_collector(failed)

    def test_monitor_records_maximum_per_device_used_memory(self):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        job._set_monitor_metrics(
            [
                {"gpu.used_vram": 16, "gpu.max_used_vram": 2},
                {"gpu.used_vram": 24, "gpu.max_used_vram": 4},
            ]
        )
        self.assertEqual(job.monitor_metrics["training.peak_memory_used_gb"], 4 / 1024.0)

    def test_every_launch_opens_a_kernel_log_window(self):
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, _variant(), "w1")
        launch = {"node0": {"exit_code": 0, "output": "PYTORCH_VISION_WARMUP_OK"}}
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller"),
            patch.object(job, "_set_monitor_metrics"),
            patch.object(job, "_launch", return_value=launch),
        ):
            job.run_benchmark()
        self.assertTrue(any("/dev/kmsg" in command for command, _ in orch.commands))
        self.assertIsNotNone(job._dmesg_window)

    def _run_with_telemetry_failure(self, launch):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller", return_value=[]),
            patch.object(job, "_launch", **launch),
        ):
            job.run_benchmark()

    def test_missing_telemetry_fails_a_launch_that_succeeded(self):
        ok = {"return_value": {"node0": {"exit_code": 0, "output": "PYTORCH_VISION_WARMUP_OK"}}}
        with self.assertRaisesRegex(RuntimeError, "no valid samples"):
            self._run_with_telemetry_failure(ok)

    def test_a_failed_launch_keeps_its_own_error_over_a_telemetry_one(self):
        failed = {"return_value": {"node0": {"exit_code": 3, "output": "PYTORCH_VISION_WARMUP_OK\nboom"}}}
        with self.assertRaisesRegex(RuntimeError, "run PyTorch Vision sweep w1 failed"):
            self._run_with_telemetry_failure(failed)

    def test_a_raising_launch_keeps_its_own_error_over_a_telemetry_one(self):
        with self.assertRaisesRegex(RuntimeError, "container went away"):
            self._run_with_telemetry_failure({"side_effect": RuntimeError("container went away")})

    def test_telemetry_failure_is_not_hidden_by_an_outer_exception_handler(self):
        ok = {"return_value": {"node0": {"exit_code": 0, "output": "PYTORCH_VISION_WARMUP_OK"}}}
        with self.assertRaisesRegex(RuntimeError, "no valid samples"):
            try:
                raise ValueError("unrelated error already being handled")
            except ValueError:
                self._run_with_telemetry_failure(ok)

    def test_cleanup_command_names_only_the_run_id(self):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        job.stop_training_processes()
        command = job.orch.commands[-1][0]
        source = Path(stop_run.__file__).read_text()
        self.assertEqual(command, f"python3 -c {shlex.quote(source)} CVS_PTV_RUN_ID {shlex.quote(job.run_id)}")
        self.assertNotIn("pkill", command)
        self.assertIn(f"export CVS_PTV_RUN_ID={job.run_id}", job.build_command())

    def test_scans_dmesg_between_attempt_markers(self):
        orch = FakeOrchestrator()
        job = PyTorchVisionJob(orch, _variant(), "w1")
        job._open_dmesg_window(2)
        with patch("cvs.lib.verify_lib.verify_dmesg_during_test") as verify:
            job.scan_dmesg_for_errors()
        args = verify.call_args.args
        self.assertIs(args[0]._handle, orch.all)
        self.assertEqual(args[1], job._dmesg_window.start_marker)
        self.assertEqual(args[2], job._dmesg_window.end_marker)
        self.assertTrue(args[1].endswith("attempt 2"))

    def test_dmesg_scan_requires_an_opened_window(self):
        with self.assertRaisesRegex(RuntimeError, "start marker"):
            PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1").scan_dmesg_for_errors()

    def test_bounded_host_handle_forces_noninteractive_sudo(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 0, "output": "clean"}})
        output = _BoundedHostHandle(orch, orch.hosts).exec(
            "sudo dmesg --time-format iso -x",
            print_console=False,
        )
        self.assertEqual(output, {"node0": "clean"})
        command, kwargs = orch.commands[-1]
        self.assertIn("sudo -n dmesg", command)
        self.assertIn("IPVS: .*no destination available", command)
        # Scheduler-managed runs execute host commands via /bin/sh (dash), which has no
        # `set -o pipefail`: the pipeline must be wrapped in an explicit bash.
        self.assertTrue(command.startswith("bash -c "), command)
        self.assertEqual(kwargs["timeout"], 60)
        self.assertTrue(kwargs["detailed"])
        self.assertFalse(kwargs["print_console"])

    def test_bounded_host_handle_rejects_remote_failure(self):
        orch = FakeOrchestrator({"node0": {"exit_code": 1, "output": "denied"}})
        with self.assertRaisesRegex(RuntimeError, "denied"):
            _BoundedHostHandle(orch, orch.hosts).exec("sudo dmesg")

    def test_rejects_invalid_environment_name(self):
        variant = _variant()
        variant.training.env_vars = {"BAD-NAME": "1"}
        with self.assertRaisesRegex(ValueError, "invalid environment"):
            PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()

    def test_rejects_configured_training_log_error(self):
        response = {"node0": {"exit_code": 0, "output": "worker died with SIGSEGV"}}
        with self.assertRaisesRegex(RuntimeError, "Process crash"):
            PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").verify_training_log()


if __name__ == "__main__":
    unittest.main()


class TestWorkloadIsolation(unittest.TestCase):
    """Two workloads sharing a host must not collide."""

    def test_staged_directory_follows_the_workload(self):
        w1 = _variant()
        w3 = _variant()
        w3.training.workload = "W3"

        job1 = PyTorchVisionJob(FakeOrchestrator(), w1, "w1")
        job3 = PyTorchVisionJob(FakeOrchestrator(), w3, "w1")

        self.assertTrue(job1.stage_dir.startswith("/tmp/cvs_pytorch_vision_w1_"))  # nosec B108 # path on the target host or a fixture string, not a local temp file
        self.assertTrue(job3.stage_dir.startswith("/tmp/cvs_pytorch_vision_w3_"))  # nosec B108 # path on the target host or a fixture string, not a local temp file

    def test_workload_id_is_passed_to_the_launcher(self):
        variant = _variant()
        variant.training.workload = "W3"
        command = PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()
        self.assertIn("--workload W3", command)

    def test_each_node_tees_its_own_log(self):
        job = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1")
        self.assertIn("training.node1.log", job.build_command(node_rank=1))
        self.assertNotIn("training.node0.log", job.build_command(node_rank=1))

    def test_a_launch_that_ends_before_warmup_finished_is_relaunchable(self):
        self.assertTrue(PyTorchVisionJob._failed_before_measuring({"n0": "segfault", "n1": ""}))
        self.assertTrue(PyTorchVisionJob._failed_before_measuring({"n0": {"exit_code": 1, "output": "x"}}))
        self.assertTrue(
            PyTorchVisionJob._failed_before_measuring({"n0": "PYTORCH_VISION_STARTUP_OK\nTraceback", "n1": ""})
        )
        self.assertFalse(
            PyTorchVisionJob._failed_before_measuring({"n0": "PYTORCH_VISION_WARMUP_OK\nTraceback", "n1": ""})
        )
        self.assertFalse(PyTorchVisionJob._failed_before_measuring({"n0": 'PYTORCH_VISION_OK {"x": 1}'}))
        self.assertFalse(PyTorchVisionJob._failed_before_measuring({}))

    def _run_with_launches(self, retries, outputs):
        variant = _variant()
        variant.training.startup_retries = retries
        job = PyTorchVisionJob(FakeOrchestrator(), variant, "w1")
        launches = [{"node0": {"exit_code": 0, "output": text}} for text in outputs]
        with (
            patch("cvs.lib.training.pytorch_vision.job.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_vision.job.stop_and_collect_gpu_poller"),
            patch.object(job, "_set_monitor_metrics"),
            patch.object(job, "_launch", side_effect=launches) as launch,
            patch.object(job, "_keep_failed_start") as keep,
        ):
            job.run_benchmark()
        return job, launch, keep

    def test_failed_start_is_relaunched_and_counted(self):
        job, launch, keep = self._run_with_launches(2, ["segfault", "PYTORCH_VISION_WARMUP_OK"])
        self.assertEqual(launch.call_count, 2)
        keep.assert_called_once_with(1)
        self.assertEqual(job.startup_retries_used, 1)

    def test_failure_during_warmup_is_relaunched(self):
        outputs = ["PYTORCH_VISION_STARTUP_OK\nSignal 11", "PYTORCH_VISION_STARTUP_OK\nPYTORCH_VISION_WARMUP_OK"]
        job, launch, keep = self._run_with_launches(2, outputs)
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(job.startup_retries_used, 1)

    def test_failure_after_warmup_is_not_relaunched(self):
        job, launch, keep = self._run_with_launches(2, ["PYTORCH_VISION_WARMUP_OK\nTraceback"])
        self.assertEqual(launch.call_count, 1)
        keep.assert_not_called()
        self.assertEqual(job.startup_retries_used, 0)

    def test_relaunch_is_opt_in(self):
        job, launch, keep = self._run_with_launches(0, ["segfault"])
        self.assertEqual(launch.call_count, 1)
        keep.assert_not_called()

    def test_zero_init_residual_is_opt_in(self):
        variant = _variant()
        self.assertNotIn("--zero-init-residual", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())
        variant.training.zero_init_residual = True
        self.assertIn("--zero-init-residual", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())

    def test_label_smoothing_is_opt_in(self):
        variant = _variant()
        self.assertNotIn("--label-smoothing", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())
        variant.training.label_smoothing = 0.1
        self.assertIn("--label-smoothing 0.1", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())

    def test_optimizer_choice_is_passed_to_the_launcher(self):
        variant = _variant()
        variant.training.optimizer = "adamw"
        command = PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()
        self.assertIn("--optimizer adamw", command)


class TestDynamicTopology(unittest.TestCase):
    """One config must run on any node count: world size and global batch are
    derived from the cluster, never declared in the config."""

    def _parse_with_nodes(self, num_nodes):
        variant = _variant()
        variant.training.distributed = num_nodes > 1
        hosts = [f"node{i}" for i in range(num_nodes)]
        orch = FakeOrchestrator(
            {host: {"exit_code": 0, "output": json.dumps(_artifact(num_nodes=num_nodes))} for host in hosts}
        )
        orch.hosts = hosts
        return PyTorchVisionJob(orch, variant, "w1").parse_results()

    def test_same_sweep_parses_at_1n_2n_and_4n(self):
        for nodes in (1, 2, 4):
            with self.subTest(nodes=nodes):
                results = self._parse_with_nodes(nodes)
                self.assertIn("training.images_per_sec", results["node0"])

    def test_mismatched_world_size_is_rejected(self):
        """A 4-node cluster running a 2-node artifact must fail loudly rather
        than silently reporting a scaled result."""
        variant = _variant()
        variant.training.distributed = True
        hosts = ["node0", "node1", "node2", "node3"]
        orch = FakeOrchestrator(
            {host: {"exit_code": 0, "output": json.dumps(_artifact(num_nodes=2))} for host in hosts}
        )
        orch.hosts = hosts
        with self.assertRaisesRegex(RuntimeError, "world_size"):
            PyTorchVisionJob(orch, variant, "w1").parse_results()


class TestHFTrainerHarness(unittest.TestCase):
    """The hf_trainer harness hands the training loop to HF Trainer, so checks
    that describe our own loop must not be asserted against it."""

    def test_harness_and_model_id_reach_the_launcher(self):
        variant = _variant()
        variant.training.harness = "hf_trainer"
        variant.sweep("cell-w1").model_id = "google/vit-base-patch16-224"
        command = PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()
        self.assertIn("--harness hf_trainer", command)
        self.assertIn("--model-id google/vit-base-patch16-224", command)

    def test_fsdp_strategy_reaches_the_launcher(self):
        variant = _variant()
        variant.training.harness = "hf_trainer"
        variant.training.fsdp_strategy = "hybrid_shard"
        command = PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command()
        self.assertIn("--fsdp-strategy hybrid_shard", command)

    def test_pretrained_flag_is_opt_in(self):
        variant = _variant()
        self.assertNotIn("--pretrained", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())
        variant.sweep("cell-w1").pretrained = True
        self.assertIn("--pretrained", PyTorchVisionJob(FakeOrchestrator(), variant, "w1").build_command())

    def test_native_harness_is_the_default(self):
        command = PyTorchVisionJob(FakeOrchestrator(), _variant(), "w1").build_command()
        self.assertIn("--harness native", command)
