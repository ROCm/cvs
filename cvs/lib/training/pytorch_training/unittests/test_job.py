import base64
import gzip
import json
import os
import shlex
import stat
import subprocess  # nosec B404 # runs the generated lm-eval command against fake binaries in a temp dir
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cvs.lib.training.pytorch_common.host import EXIT_STATUS
from cvs.lib.training.pytorch_training import job as job_module
from cvs.lib.training.pytorch_training.job import PyTorchTrainingJob
from cvs.lib.training.pytorch_training.utils.config_loader import load_training_variant
from cvs.lib.training.pytorch_training.utils.metrics import ARTIFACT_METRICS
from cvs.lib.utils.placeholders import PLACEHOLDER_RE

SAMPLES = Path(__file__).resolve().parents[4] / "input" / "config_file" / "training" / "pytorch_training"
SAMPLE = "mi325x_pytorch_training_llama-3.1-8b-bf16_{mode}_smoke_config.json"
PACKAGE = Path(job_module.__file__).parent


class FakeOrchestrator:
    def __init__(self, hosts=("node0",)):
        self.hosts = list(hosts)
        self.commands = []
        self.cmd_lists = []
        self.exec_hosts = []
        self.silent = set()
        self.output = ""
        self.exit_code = 0
        self.all = self

    def exec(self, command, hosts=None, **kwargs):
        self.commands.append(command)
        self.exec_hosts.append(hosts)
        return {
            host: {"output": self.output, "exit_code": self.exit_code}
            for host in hosts or self.hosts
            if host not in self.silent
        }

    def exec_cmd_list(self, commands, **kwargs):
        self.cmd_lists.append(commands)
        return {host: f"{self.output}\n{EXIT_STATUS}{self.exit_code}" for host in self.hosts}


def _variant(mode="single"):
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    config = SAMPLES / SAMPLE.format(mode=mode)
    raw = json.loads(config.read_text())
    (root / raw["threshold_json"]).write_text((SAMPLES / raw["threshold_json"]).read_text())
    (root / config.name).write_text(PLACEHOLDER_RE.sub("/filled", config.read_text()))
    nodes = 2 if mode == "distributed" else 1
    try:
        return load_training_variant(
            str(root / config.name), {"username": "u", "node_dict": {f"node{i}": {} for i in range(nodes)}}
        )
    finally:
        tmp.cleanup()


def _job(mode="single"):
    variant = _variant(mode)
    orch = FakeOrchestrator(["node0", "node1"] if mode == "distributed" else ["node0"])
    return PyTorchTrainingJob(orch, variant, variant.training.enabled_sweep_list[0]), orch


def _staged_files(commands):
    """``{target: text}`` for each write_file_command in ``commands``."""
    staged = {}
    for command in commands:
        words = shlex.split(command)
        staged[words[-1]] = gzip.decompress(base64.b64decode(words[2])).decode()
    return staged


class TestStaging(unittest.TestCase):
    def test_every_script_and_trainer_module_is_staged_once_into_a_run_scoped_directory(self):
        job, orch = _job()
        job.stage_scripts()
        job.stage_scripts()
        self.assertIn(job.run_id, job.stage_dir)
        self.assertIn(".owner", orch.commands[0])
        self.assertIn(f"{job.stage_dir}/trainer", orch.commands[0])
        sources = {
            job.train_path: PACKAGE / "train.py",
            job.prepare_path: PACKAGE / "prepare_data.py",
            f"{job.stage_dir}/training_runtime.py": PACKAGE.parent / "pytorch_common" / "training_runtime.py",
        }
        for module in (PACKAGE / "trainer").glob("*.py"):
            sources[f"{job.stage_dir}/trainer/{module.name}"] = module
        self.assertEqual(len(orch.commands), 1 + len(sources))
        staged = _staged_files(orch.commands[1:])
        self.assertEqual(staged, {target: source.read_text() for target, source in sources.items()})

    def test_a_refused_claim_stages_nothing_and_is_retried(self):
        job, orch = _job()
        orch.exit_code = 1
        with self.assertRaisesRegex(RuntimeError, "stage directory"):
            job.stage_scripts()
        self.assertEqual(len(orch.commands), 1)
        orch.exit_code = 0
        job.stage_scripts()
        self.assertGreater(len(orch.commands), 2)

    def test_cleanup_removes_only_the_directory_this_job_owns(self):
        job, orch = _job()
        job.remove_staged_files()
        self.assertIn(job.stage_dir, orch.commands[-1])
        self.assertIn(job._stage_token, orch.commands[-1])


class TestBuildCommand(unittest.TestCase):
    def test_the_run_id_and_node_rank_are_exported_after_the_config_environment(self):
        job, _ = _job("distributed")
        job.variant.training.env_vars["NODE_RANK"] = "7"
        job.variant.training.env_vars[job_module._RUN_ENV] = "other"
        command = job.build_command(node_rank=1)
        self.assertIn("export NODE_RANK=1;", command)
        self.assertIn(f"export {job_module._RUN_ENV}={job.run_id};", command)
        self.assertNotIn("NODE_RANK=7", command)
        self.assertNotIn("=other", command)
        self.assertIn("--node-rank=1", command)
        self.assertIn("--master-addr=node0", command)

    def test_an_invalid_environment_name_is_rejected(self):
        job, _ = _job()
        job.variant.training.env_vars["BAD-NAME"] = "1"
        with self.assertRaisesRegex(ValueError, "BAD-NAME"):
            job.build_command()

    def test_required_codecarbon_is_passed_to_the_trainer(self):
        job, _ = _job()
        self.assertIn("--codecarbon-required", job.build_command())
        job.variant.training.codecarbon.required = False
        self.assertNotIn("--codecarbon-required", job.build_command())


class TestLaunch(unittest.TestCase):
    def test_a_distributed_launch_fails_on_a_non_zero_exit_status(self):
        job, orch = _job("distributed")
        orch.output = job_module.WARMUP_OK
        orch.exit_code = 3
        result = job._launch()
        self.assertTrue(all(command.endswith(f"echo {EXIT_STATUS}$?") for command in orch.cmd_lists[0]))
        with self.assertRaisesRegex(RuntimeError, "run failed"):
            job._require_success(result, "run")

    def test_only_a_launch_that_never_warmed_up_is_relaunched(self):
        self.assertTrue(PyTorchTrainingJob._failed_before_measuring({"n": {"output": "boom"}}))
        self.assertFalse(PyTorchTrainingJob._failed_before_measuring({"n": {"output": job_module.WARMUP_OK}}))
        self.assertFalse(PyTorchTrainingJob._failed_before_measuring({}))

    def _run_benchmark(self, exit_code, readings):
        job, orch = _job()
        job.variant.training.verify_dmesg = False
        orch.output = job_module.WARMUP_OK
        orch.exit_code = exit_code
        with (
            patch("cvs.lib.training.pytorch_common.launch.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_common.launch.stop_and_collect_gpu_poller", return_value=readings),
        ):
            job.run_benchmark()
        return job

    def test_a_successful_launch_with_no_gpu_samples_fails_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "no valid samples"):
            self._run_benchmark(0, [])

    def test_a_failed_launch_keeps_its_own_error_when_there_are_no_gpu_samples(self):
        with self.assertRaisesRegex(RuntimeError, "run PyTorch Training sweep .* failed"):
            self._run_benchmark(1, [])

    def test_stop_matches_this_run_only(self):
        job, orch = _job()
        job.stop_training_processes()
        self.assertIn(job.run_id, orch.commands[-1])
        self.assertIn(job_module._RUN_ENV, orch.commands[-1])


class TestCheckpointBenchmarks(unittest.TestCase):
    """The generated lm-eval command, run in a shell against a fake ``lm_eval``."""

    def _run(self, fake_body):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            fake = root / "bin" / "lm_eval"
            fake.write_text("#!/bin/bash\n" + fake_body)
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            job, orch = _job()
            job.variant.training.benchmarks.enabled = True
            job.variant.training.benchmarks.metrics = ["hellaswag_pct"]
            job.variant.training.benchmarks.data_parallel = False
            job.output_dir = str(root / "out")
            orch.exit_code = 1
            with self.assertRaises(RuntimeError):
                job.run_checkpoint_benchmarks()
            env = {**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}"}
            return subprocess.run(  # nosec B603 B607 # bash runs the command this job generated
                ["bash", "-c", orch.commands[-1]],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_a_successful_run_reports_the_newest_results_file(self):
        out = self._run(
            'out="${@: -1}"; mkdir -p "$out"; '
            'echo \'{"results": {"old": 1}}\' > "$out/results_1.json"; sleep 1; '
            'echo \'{"results": {"hellaswag": 2}}\' > "$out/results_2.json"'
        )
        self.assertEqual(out.returncode, 0)
        self.assertIn(job_module.EVAL_OK + '{"hellaswag": 2}', out.stdout)

    def test_a_failed_lm_eval_is_not_reported_even_with_a_partial_results_file(self):
        out = self._run(
            'out="${@: -1}"; mkdir -p "$out"; echo \'{"results": {"hellaswag": 9}}\' > "$out/results_1.json"; exit 3'
        )
        self.assertEqual(out.returncode, 3)
        self.assertNotIn(job_module.EVAL_OK, out.stdout)

    def test_no_results_file_fails_instead_of_reading_the_working_directory(self):
        out = self._run("exit 0")
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn(job_module.EVAL_OK, out.stdout)


class TestHostVerbs(unittest.TestCase):
    def test_the_configured_devices_and_host_library_are_checked(self):
        job, orch = _job("distributed")
        job.variant.training.env_vars["NCCL_IB_HCA"] = "rdma0:1,rdma1"
        job.variant.training.host_libibverbs = "/opt/cvs-host/libibverbs.so.1"
        job.prepare_host_verbs()
        self.assertIn("CVS_RDMA_DEVICES=rdma0,rdma1", orch.commands[-1])
        self.assertIn("CVS_HOST_LIBIBVERBS=/opt/cvs-host/libibverbs.so.1", orch.commands[-1])


class TestPrepareData(unittest.TestCase):
    def _tokenized_job(self):
        job, orch = _job("distributed")
        job.sweep.data_mode = "tokens"
        data = job.variant.training.data
        splits = {
            data.train_split: {"path": "/t/train", "tokens": 5},
            data.eval_split: {"path": "/t/eval", "tokens": 3},
        }
        orch.output = job_module.DATA_OK + json.dumps({"tokenizer_digest": "abc", "splits": splits})
        return job, orch

    def test_the_first_node_tokenizes_alone_and_is_judged_only_on_itself(self):
        job, orch = self._tokenized_job()
        summary = job.prepare_data()
        self.assertEqual(orch.exec_hosts, [["node0"], None])
        self.assertEqual(job.train_tokens, "/t/train")
        self.assertIn("node1: tokenizer abc", summary)

    def test_a_first_node_that_does_not_answer_fails_before_the_rest_start(self):
        job, orch = self._tokenized_job()
        orch.silent = {"node0"}
        with self.assertRaisesRegex(RuntimeError, "on node0 returned no host results"):
            job.prepare_data()
        self.assertEqual(orch.exec_hosts, [["node0"]])

    def test_synthetic_data_needs_no_preparation(self):
        job, orch = _job("distributed")
        job.sweep.data_mode = "synthetic"
        self.assertEqual(job.prepare_data(), "synthetic tokens")
        self.assertEqual(orch.commands, [])


class TestParseResults(unittest.TestCase):
    def _artifact(self, job, **overrides):
        raw = {
            "workload": job.workload,
            "model": job.sweep.model,
            "precision": job.sweep.precision,
            "init": job.sweep.init,
            "seq_len": job.sweep.seq_len,
            "micro_batch_size": job.sweep.micro_batch_size,
            "gradient_accumulation_steps": job.sweep.accumulation_steps(job.world_size),
            "global_batch_size": job.sweep.global_batch(job.world_size),
            "tensor_parallel": job.sweep.tensor_parallel,
            "world_size": job.world_size,
            "num_nodes": job.num_nodes,
            "phase": job.variant.training.phase,
            "run_mode": job.variant.training.run_mode,
            "data_mode": job.sweep.data_mode,
            "completed_steps": job.variant.training.steps,
            "processed_tokens": 1000,
            "metrics": {name: 1.0 for name, _unit in ARTIFACT_METRICS},
            "loss_time_series": [{"step": 1, "loss": 2.0}],
        }
        raw.update(overrides)
        return json.dumps(raw)

    def test_mismatched_metadata_is_rejected(self):
        job, orch = _job()
        orch.output = self._artifact(job, seq_len=1)
        with self.assertRaisesRegex(RuntimeError, "seq_len"):
            job.parse_results()

    def test_optional_inactive_codecarbon_reports_no_energy(self):
        job, orch = _job()
        job.variant.training.codecarbon.required = False
        orch.output = self._artifact(job, codecarbon={"reason": "no amdsmi"})
        with self.assertLogs(job_module.log, level="WARNING"):
            metrics = job.parse_results()["node0"]
        self.assertNotIn("training.energy_kwh", metrics)
        self.assertEqual(job.loss_series, [(1, 2.0)])

    def test_required_codecarbon_without_a_reading_fails(self):
        job, orch = _job()
        orch.output = self._artifact(job, codecarbon={"reason": "no amdsmi"})
        with self.assertRaisesRegex(ValueError, "CodeCarbon metrics unavailable"):
            job.parse_results()


if __name__ == "__main__":
    unittest.main()
