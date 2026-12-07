import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
        "synthetic_data": True,
        "data_mode": "synthetic",
        "rocal_device": "gpu",
        "augmentation": "standard",
        "lr_schedule": {
            "name": "constant",
            "warmup_epochs": 0,
            "milestones_epochs": [],
            "gamma": 0.1,
        },
        "metrics": {name: index + 1.0 for index, (name, _unit) in enumerate(ARTIFACT_METRICS)},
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

    def test_removes_only_the_script_it_staged(self):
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
        with self.assertRaisesRegex(RuntimeError, "remove staged PyTorch Vision script failed"):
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
        }
        response = {
            "node0": {
                "exit_code": 0,
                "output": "PYTORCH_VISION_ENV " + json.dumps(info),
            }
        }
        summary = PyTorchVisionJob(FakeOrchestrator(response), _variant(), "w1").verify_environment()
        self.assertIn("gpus=8", summary)

    def test_distributed_verify_installs_host_verbs(self):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 8,
            "devices": ["AMD Instinct MI325X"] * 8,
            "architectures": ["gfx942"] * 8,
        }
        marker = "PYTORCH_VISION_ENV " + json.dumps(info)
        response = {
            "node0": {"exit_code": 0, "output": marker},
            "node1": {"exit_code": 0, "output": marker},
        }
        variant = _variant()
        variant.training.distributed = True
        variant.training.env_vars = {"NCCL_IB_HCA": "rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7"}
        orch = FakeOrchestrator(response)
        orch.hosts = ["node0", "node1"]
        PyTorchVisionJob(orch, variant, "w1").verify_environment()
        prepare = orch.commands[0][0]
        self.assertIn("/opt/cvs-host/libibverbs.so.1", prepare)
        self.assertIn("rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7", prepare)
        self.assertIn("ibv_open_device", prepare)

    def test_distributed_verify_rejects_missing_rails(self):
        variant = _variant()
        variant.training.distributed = True
        orch = FakeOrchestrator()
        orch.hosts = ["node0", "node1"]
        with self.assertRaises(RuntimeError):
            PyTorchVisionJob(orch, variant, "w1").verify_environment()
        self.assertEqual(orch.commands, [])

    def test_rejects_wrong_gpu_count(self):
        info = {
            "torch": "2.12",
            "torchvision": "0.27",
            "hip": "7.14",
            "cuda": True,
            "gpus": 4,
            "devices": ["AMD Instinct MI325X"] * 4,
            "architectures": ["gfx942"] * 4,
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

    def _run_with_launches(self, retries, outputs):
        variant = _variant()
        variant.training.startup_retries = retries
        variant.training.verify_dmesg = False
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
