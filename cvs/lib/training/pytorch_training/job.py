"""Container-orchestrated PyTorch Training (LLM) job."""

import json
import os
import re
import shlex
import time
import uuid
from pathlib import Path

from cvs.lib import globals
from cvs.lib.training.pytorch_common.host import (
    claim_dir_command,
    host_verbs_command,
    marker_payload,
    normalized_hardware_name,
    output_text,
    rdma_device_names,
    remove_owned_dir_command,
    reporting_exit_status,
    require_success,
    stop_run_command,
    with_exit_status,
    write_file_command,
)
from cvs.lib.training.pytorch_common.launch import StartupRetryLaunch
from cvs.lib.training.pytorch_common.metrics import (
    codecarbon_tracking_active,
    compute_scaling_efficiency,
    parse_codecarbon_metrics,
)
from cvs.lib.training.pytorch_training.utils.metrics import BENCHMARK_TASKS, benchmark_scores, to_training_metrics


log = globals.log

_RUN_ENV = "CVS_PTT_RUN_ID"
# Staged beside train.py, which imports it from its own directory.
_TRAINER_PACKAGE = "trainer"
# Shared with the PyTorch Vision benchmark; train.py imports it beside itself.
_RUNTIME_SOURCE = Path(__file__).resolve().parent.parent / "pytorch_common" / "training_runtime.py"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
WARMUP_OK = "PYTORCH_TRAINING_WARMUP_OK"
RUN_OK = "PYTORCH_TRAINING_OK "
DATA_OK = "PYTORCH_TRAINING_DATA "
ENV_OK = "PYTORCH_TRAINING_ENV "
EVAL_OK = "PYTORCH_TRAINING_EVAL "


class PyTorchTrainingJob(StartupRetryLaunch):
    """Stage, launch, and collect one LLM training sweep cell."""

    PRODUCT = "PyTorch Training"
    WARMUP_MARKER = WARMUP_OK
    RUN_MARKER = RUN_OK

    def __init__(self, orch, variant, sweep_name):
        self.orch = orch
        self.variant = variant
        self.sweep_name = sweep_name
        self.sweep = variant.sweep(sweep_name)
        run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.run_id = run_id
        self.output_dir = f"{variant.paths.log_dir}/pytorch_training/{self.sweep.label}/{run_id}"
        self.result_path = f"{self.output_dir}/results.json"
        self.loss_series = []
        # Run-scoped: a reused container can hold several jobs of one workload,
        # and each must stage, run and delete only its own copy of the scripts.
        # Only this job knows the owner token, so cleanup after a refused staging
        # leaves the other job's directory alone.
        self._stage_token = uuid.uuid4().hex
        self.stage_dir = f"/tmp/cvs_pytorch_training_{variant.training.workload.lower()}_{run_id}"  # nosec B108 # path on the target host, not a local temp file
        self.train_path = f"{self.stage_dir}/train.py"
        self.prepare_path = f"{self.stage_dir}/prepare_data.py"
        self.log_glob = f"{shlex.quote(self.output_dir)}/training.node*.log"
        self.checkpoint_dir = f"{variant.training.checkpoint.directory}/{self.sweep.label}/{run_id}"
        self.export_dir = f"{self.checkpoint_dir}/hf_export"
        self.startup_retries_used = 0
        self.training_start_time = None
        self._dmesg_window = None
        # Kernel-log findings of failed start attempts that were relaunched, by attempt.
        self.dmesg_findings = {}
        self.monitor_metrics = {}
        self.run_elapsed_seconds = None
        self.train_tokens = ""
        self.eval_tokens = ""
        self._staged = False

    @property
    def workload(self):
        return self.variant.training.workload

    @property
    def num_nodes(self):
        return len(self.orch.hosts)

    @property
    def world_size(self):
        return self.variant.training.gpus_per_node * self.num_nodes

    @property
    def benchmarks_enabled(self):
        return self.variant.training.benchmarks.enabled

    def stage_scripts(self):
        # Data preparation and training both stage; the second call finds the
        # directory this job already owns.
        if self._staged:
            return
        command = (
            f"mkdir -p {shlex.quote(self.output_dir)} && {claim_dir_command(self.stage_dir, self._stage_token)} && "
            f"mkdir {shlex.quote(self.stage_dir + '/' + _TRAINER_PACKAGE)}"
        )
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, "create the PyTorch Training stage directory")
        self._staged = True
        here = Path(__file__).parent
        files = [
            (here / "train.py", self.train_path),
            (here / "prepare_data.py", self.prepare_path),
            (_RUNTIME_SOURCE, f"{self.stage_dir}/training_runtime.py"),
        ]
        files += [
            (module, f"{self.stage_dir}/{_TRAINER_PACKAGE}/{module.name}")
            for module in sorted((here / _TRAINER_PACKAGE).glob("*.py"))
        ]
        # One exec per file: the payloads together exceed the SSH request limit.
        for source, target in files:
            result = self.orch.exec(write_file_command(source, target), timeout=30, detailed=True, print_console=False)
            self._require_success(result, f"stage PyTorch Training {source.name}")

    def remove_staged_files(self):
        # A per-run container is deleted along with these files, but a persistent
        # or pre-existing one would keep them.
        command = remove_owned_dir_command(self.stage_dir, self._stage_token)
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, "remove staged PyTorch Training scripts")

    def verify_environment(self):
        hosts = self.orch.hosts
        if self.variant.training.distributed:
            if len(hosts) < 2:
                raise RuntimeError(f"{self.workload} distributed requires 2+ nodes, received {len(hosts)}")
            self.prepare_host_verbs()
        elif len(hosts) != 1:
            raise RuntimeError(f"{self.workload} single-node requires exactly one node, received {len(hosts)}")
        probe = "python3 -c " + shlex.quote(
            "import json, torch, transformers, torchao; "
            "p=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]; "
            f"print({ENV_OK!r} + json.dumps({{"
            "'torch': torch.__version__, 'transformers': transformers.__version__, "
            "'torchao': torchao.__version__, 'hip': torch.version.hip, 'cuda': torch.cuda.is_available(), "
            "'gpus': torch.cuda.device_count(), 'devices': [x.name for x in p], "
            "'architectures': [getattr(x, 'gcnArchName', '') for x in p]}))"
        )
        result = self.orch.exec(probe, timeout=120, detailed=True, print_console=False)
        self._require_success(result, "verify PyTorch Training environment")
        summaries = []
        for host, host_result in result.items():
            marker = marker_payload(output_text(host_result), ENV_OK)
            if marker is None:
                raise RuntimeError(f"environment probe returned no result marker on {host}")
            info = json.loads(marker)
            if not info["cuda"]:
                raise RuntimeError(f"ROCm GPU support is unavailable in the container on {host}")
            expected = self.variant.training.gpus_per_node
            if int(info["gpus"]) < expected:
                raise RuntimeError(f"{self.workload} requires {expected} visible GPUs on {host}, found {info['gpus']}")
            expected_arch = normalized_hardware_name(self.variant.gpu_arch)
            mismatches = [name for name in info["devices"] if expected_arch not in normalized_hardware_name(name)]
            if mismatches:
                raise RuntimeError(
                    f"{self.workload} config requires {self.variant.gpu_arch} on {host}, found devices {info['devices']}"
                )
            summaries.append(
                f"{host}: torch={info['torch']} transformers={info['transformers']} torchao={info['torchao']} "
                f"hip={info['hip']} gpus={info['gpus']} arch={info['architectures'][0]}"
            )
        return "; ".join(summaries)

    def prepare_host_verbs(self):
        """Open every RDMA device NCCL_IB_HCA names, before any collective starts.

        With ``training.host_libibverbs`` set, the host library mounted there first
        replaces the image's libibverbs: some fabrics' kernel drivers need a newer
        library than the image ships, and loading their provider into the older one
        crashes inside it.
        """
        names = rdma_device_names(self.variant.training.env_vars.get("NCCL_IB_HCA"), "PyTorch Training")
        command = host_verbs_command(names, self.variant.training.host_libibverbs)
        result = self.orch.exec(command, timeout=60, detailed=True, print_console=False)
        self._require_success(result, "open the RDMA devices named by NCCL_IB_HCA")

    def prepare_data(self):
        """Tokenize the corpus with this sweep's tokenizer, or reuse the cached copy."""
        if self.sweep.data_mode != "tokens":
            return "synthetic tokens"
        data = self.variant.training.data
        splits = [data.train_split]
        if self.variant.training.eval_enabled:
            splits.append(data.eval_split)
        command = " ".join(
            shlex.quote(part)
            for part in [
                "python3",
                self.prepare_path,
                "--source",
                data.source,
                "--tokenizer",
                self.sweep.model_path,
                "--cache-dir",
                data.cache_dir,
                "--splits",
                ",".join(splits),
                "--text-column",
                data.text_column,
                *(["--append-eos"] if data.append_eos else []),
            ]
        )
        hosts = list(self.orch.hosts)
        if len(hosts) > 1:
            # The cache is shared: one node tokenizes and the rest reuse it,
            # rather than every node writing its own full temporary copy.
            first = self.orch.exec(
                command, hosts=hosts[:1], timeout=data.prepare_timeout_s, detailed=True, print_console=False
            )
            self._require_success(first, f"prepare token data for {self.sweep_name} on {hosts[0]}", hosts[:1])
        result = self.orch.exec(command, timeout=data.prepare_timeout_s, detailed=True, print_console=False)
        self._require_success(result, f"prepare token data for {self.sweep_name}")
        summaries = []
        for host, host_result in result.items():
            marker = marker_payload(output_text(host_result), DATA_OK)
            if marker is None:
                raise RuntimeError(f"data preparation returned no result marker on {host}")
            info = json.loads(marker)
            self.train_tokens = info["splits"][data.train_split]["path"]
            if self.variant.training.eval_enabled:
                self.eval_tokens = info["splits"][data.eval_split]["path"]
            counts = ", ".join(f"{k}={v['tokens']}" for k, v in info["splits"].items())
            summaries.append(f"{host}: tokenizer {info['tokenizer_digest']} {counts}")
        return "; ".join(summaries)

    def _rendezvous_args(self, node_rank):
        training = self.variant.training
        if not training.distributed:
            return ["--standalone", "--nnodes=1"]
        return [
            f"--nnodes={self.num_nodes}",
            f"--node-rank={node_rank}",
            f"--master-addr={self.orch.hosts[0]}",
            f"--master-port={training.master_port}",
        ]

    def build_command(self, node_rank=0):
        training = self.variant.training
        sweep = self.sweep
        args = [
            "torchrun",
            *self._rendezvous_args(node_rank),
            f"--nproc-per-node={training.gpus_per_node}",
            self.train_path,
            "--workload",
            self.workload,
            "--model",
            sweep.model,
            "--model-path",
            sweep.model_path,
            "--init",
            sweep.init,
            "--precision",
            sweep.precision,
            "--seq-len",
            str(sweep.seq_len),
            "--micro-batch-size",
            str(sweep.micro_batch_size),
            "--gradient-accumulation-steps",
            str(sweep.accumulation_steps(self.world_size)),
            "--activation-checkpointing-every",
            str(sweep.activation_checkpointing_every),
            "--master-weights",
            sweep.master_weights,
            "--attn-implementation",
            sweep.attn_implementation,
            "--loss-chunk-tokens",
            str(sweep.loss_chunk_tokens),
            "--data-mode",
            sweep.data_mode,
            "--warmup-steps",
            str(training.warmup_steps),
            "--steps",
            str(training.steps),
            "--seed",
            str(training.seed),
            "--run-mode",
            training.run_mode,
            "--phase",
            training.phase,
            "--eval-every-steps",
            str(training.eval_every_steps),
            "--eval-batches",
            str(training.eval_batches),
            "--milestone-steps",
            ",".join(str(step) for step in training.milestone_steps),
            "--learning-rate",
            str(training.learning_rate),
            "--min-learning-rate-ratio",
            str(training.min_learning_rate_ratio),
            "--lr-schedule",
            training.lr_schedule,
            "--lr-warmup-steps",
            str(training.lr_warmup_steps),
            "--weight-decay",
            str(training.weight_decay),
            "--adam-beta1",
            str(training.adam_beta1),
            "--adam-beta2",
            str(training.adam_beta2),
            "--grad-clip-norm",
            str(training.grad_clip_norm),
            "--fsdp-strategy",
            training.fsdp_strategy,
            "--tensor-parallel",
            str(sweep.tensor_parallel),
            "--gpus-per-node",
            str(training.gpus_per_node),
            "--peak-tflops-per-gpu",
            str(training.peak_tflops_per_gpu[sweep.precision]),
            "--checkpoint-dir",
            self.checkpoint_dir,
            "--resume-steps",
            str(training.checkpoint.resume_steps),
            "--loss-curve-sample-every",
            str(training.loss_curve.sample_every_steps),
            "--loss-curve-minimum-points",
            str(training.loss_curve.minimum_points),
            "--output",
            self.result_path,
            "--collective-timeout-seconds",
            str(min(600, training.timeout_s)),
            "--startup-timeout-seconds",
            str(training.startup_timeout_s),
            "--setup-timeout-seconds",
            str(training.setup_timeout_s),
        ]
        if sweep.compile:
            args.append("--compile")
        if sweep.data_mode == "tokens":
            args.extend(["--train-tokens", self.train_tokens])
        if training.eval_enabled:
            args.extend(["--eval-enabled", "--eval-tokens", self.eval_tokens])
        if training.max_duration_seconds is not None:
            args.extend(["--max-duration-seconds", str(training.max_duration_seconds)])
        if sweep.training_flops_per_token is not None:
            args.extend(["--training-flops-per-token", str(sweep.training_flops_per_token)])
        if training.convergence.target_train_loss is not None:
            args.extend(["--convergence-train-loss", str(training.convergence.target_train_loss)])
        if training.convergence.target_eval_loss is not None:
            args.extend(["--convergence-eval-loss", str(training.convergence.target_eval_loss)])
        if training.checkpoint.keep:
            args.append("--keep-checkpoint")
        if self.benchmarks_enabled:
            args.extend(["--export-hf-dir", self.export_dir])
        if training.codecarbon.enabled:
            args.extend(
                ["--codecarbon-enabled", "--codecarbon-measure-power-secs", str(training.codecarbon.measure_power_secs)]
            )
            if training.codecarbon.required:
                args.append("--codecarbon-required")
            if training.codecarbon.country_iso_code:
                args.extend(["--codecarbon-country-iso-code", training.codecarbon.country_iso_code])

        exports = {
            "OMP_NUM_THREADS": str(training.omp_num_threads),
            "PYTHONUNBUFFERED": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            **training.env_vars,
            # Written last so a multi-node launch cannot inherit a stale
            # single-node NNODES/NODE_RANK from training.env_vars, and so the
            # run id that stop_training_processes matches cannot be overridden.
            "NNODES": str(self.num_nodes),
            "NODE_RANK": str(node_rank),
            _RUN_ENV: self.run_id,
        }
        export_lines = []
        for name, value in exports.items():
            if not _ENV_NAME.fullmatch(name):
                raise ValueError(f"invalid environment variable name: {name!r}")
            export_lines.append(f"export {name}={shlex.quote(str(value))}")
        launch = " ".join(shlex.quote(str(arg)) for arg in args)
        return (
            "set -o pipefail; "
            + "; ".join(export_lines)
            + f"; rm -f {shlex.quote(self.result_path)}; "
            + f"timeout --signal=TERM --kill-after=30s {training.timeout_s}s {launch} "
            + f"2>&1 | tee {shlex.quote(self.log_path(node_rank))}"
        )

    def log_path(self, node_rank=0):
        return f"{self.output_dir}/training.node{node_rank}.log"

    def verify_training_log(self):
        patterns = self.variant.training.error_patterns
        if not patterns:
            return
        result = self.orch.exec(f"cat {self.log_glob}", timeout=30, detailed=True, print_console=False)
        self._require_success(result, f"read training log for {self.sweep_name}")
        matches = {}
        for host, host_result in result.items():
            text = output_text(host_result)
            found = [name for name, pattern in patterns.items() if re.search(pattern, text, re.IGNORECASE)]
            if found:
                matches[host] = found
        if matches:
            raise RuntimeError(f"training log matched configured failure patterns: {matches}")

    def run_checkpoint_benchmarks(self):
        """Score the exported checkpoint with lm-evaluation-harness on the first node.

        Data parallel across the node's GPUs when one GPU holds the model;
        otherwise one process spreads the model over every GPU.
        """
        if not self.benchmarks_enabled:
            return {}
        config = self.variant.training.benchmarks
        tasks = sorted({BENCHMARK_TASKS[metric][0] for metric in config.metrics})
        out_dir = f"{self.output_dir}/lm_eval"
        model_args = f"pretrained={self.export_dir},dtype=bfloat16"
        if config.data_parallel:
            launcher = ["accelerate", "launch", "--multi_gpu", f"--num_processes={self.variant.training.gpus_per_node}"]
            launcher += ["-m", "lm_eval"]
        else:
            launcher = ["lm_eval"]
            model_args += ",parallelize=True"
        args = [
            *launcher,
            "--model",
            "hf",
            "--model_args",
            model_args,
            "--tasks",
            ",".join(tasks),
            "--batch_size",
            config.batch_size,
            "--output_path",
            out_dir,
        ]
        if config.limit is not None:
            args.extend(["--limit", str(config.limit)])
        exports = " ".join(
            f"{name}={shlex.quote(str(value))}"
            for name, value in self.variant.training.env_vars.items()
            if name.startswith(("HF_", "TRANSFORMERS_"))
        )
        report = f"import json,sys; print({EVAL_OK!r} + json.dumps(json.load(open(sys.argv[1]))['results']))"
        # The report is read only after lm-eval exits 0, and only from a results file it wrote:
        # with no match, ``ls`` of nothing would list the working directory instead.
        command = (
            f"set -euo pipefail; mkdir -p {shlex.quote(out_dir)} && "
            f"env {exports} timeout {config.timeout_s}s {' '.join(shlex.quote(a) for a in args)} "
            f"2>&1 | tee {shlex.quote(self.output_dir)}/lm_eval.log && "
            f"f=$(find {shlex.quote(out_dir)} -name 'results_*.json' -print0 | xargs -0 -r ls -t | sed -n 1p) && "
            f'[ -n "$f" ] && python3 -c {shlex.quote(report)} "$f"'
        )
        first = self.orch.hosts[0]
        timeout = config.timeout_s + 300
        if self.num_nodes > 1:
            # Only rank 0's node holds the export; the others run a no-op.
            commands = [reporting_exit_status(command)] + ["true"] * (self.num_nodes - 1)
            result = self.orch.exec_cmd_list(commands, timeout=timeout)
            result = {first: with_exit_status((result or {}).get(first))}
        else:
            result = self.orch.exec(command, timeout=timeout, detailed=True, print_console=False)
        require_success({first: (result or {}).get(first)}, [first], "lm-eval")
        marker = marker_payload(output_text(result[first]), EVAL_OK)
        if marker is None:
            raise RuntimeError(f"lm-eval returned no results on {first}")
        scores = benchmark_scores(json.loads(marker))
        missing = sorted(set(config.metrics) - set(scores))
        if missing:
            raise RuntimeError(f"lm-eval did not report {missing}")
        return {f"training.{metric}": scores[metric] for metric in config.metrics}

    def parse_results(self):
        result = self.orch.exec(f"cat {shlex.quote(self.result_path)}", timeout=30, detailed=True, print_console=False)
        self._require_success(result, f"read result artifact for {self.sweep_name}")
        parsed = {}
        for host, host_result in result.items():
            text = output_text(host_result).strip()
            if not text:
                raise RuntimeError(f"empty result artifact on {host}: {self.result_path}")
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid result artifact on {host}: {self.result_path}") from exc
            expected = {
                "workload": self.workload,
                "model": self.sweep.model,
                "precision": self.sweep.precision,
                "init": self.sweep.init,
                "seq_len": self.sweep.seq_len,
                "micro_batch_size": self.sweep.micro_batch_size,
                "gradient_accumulation_steps": self.sweep.accumulation_steps(self.world_size),
                "global_batch_size": self.sweep.global_batch(self.world_size),
                "tensor_parallel": self.sweep.tensor_parallel,
                "world_size": self.world_size,
                "num_nodes": self.num_nodes,
                "phase": self.variant.training.phase,
                "run_mode": self.variant.training.run_mode,
                "data_mode": self.sweep.data_mode,
            }
            mismatches = {
                key: {"expected": value, "actual": raw.get(key)}
                for key, value in expected.items()
                if raw.get(key) != value
            }
            if mismatches:
                raise RuntimeError(f"unexpected {self.workload} result metadata on {host}: {mismatches}")
            if self.variant.training.run_mode != "soak" and raw.get("completed_steps") != self.variant.training.steps:
                if self.variant.training.max_duration_seconds is None:
                    raise RuntimeError(
                        f"incomplete {self.workload} run on {host}: completed {raw.get('completed_steps')} of "
                        f"{self.variant.training.steps} steps"
                    )
            metrics = to_training_metrics(raw)
            codecarbon = self.variant.training.codecarbon
            if codecarbon.enabled:
                payload = raw.get("codecarbon") or {}
                gpus = self.variant.training.gpus_per_node
                if codecarbon.required or codecarbon_tracking_active(payload, gpus):
                    # Required tracking fails on missing evidence; active optional
                    # tracking reports what it measured.
                    metrics.update(parse_codecarbon_metrics(payload, gpus))
                else:
                    log.warning(
                        "CodeCarbon tracking was requested but is not active on %s (%s); no energy figure is reported",
                        host,
                        payload.get("reason") or "AMDSMI tracking is not active",
                    )
            metrics.update(self.monitor_metrics)
            energy_kwh = metrics.get("training.energy_kwh")
            processed = int(raw.get("processed_tokens") or 0)
            if energy_kwh is not None and energy_kwh > 0:
                if processed <= 0:
                    raise RuntimeError(f"{self.workload} artifact has no positive processed_tokens count on {host}")
                # CodeCarbon measures rank 0's node only, so tokens are scaled
                # to that node's share to keep tokens/kWh a per-node figure.
                metrics["training.tokens_per_kwh"] = processed / self.num_nodes / energy_kwh
            baseline = self.variant.scaling_baseline_for(self.sweep_name)
            efficiency = compute_scaling_efficiency(
                metrics.get("training.tokens_per_sec"),
                self.num_nodes,
                baseline.tokens_per_sec_total,
                baseline.num_nodes,
            )
            if efficiency is not None:
                metrics["training.scaling_efficiency_pct"] = efficiency
            if baseline.eval_loss is not None and "training.eval_loss" in metrics:
                metrics["training.scale_parity_eval_loss_delta"] = metrics["training.eval_loss"] - baseline.eval_loss
            parsed[host] = metrics
            self.loss_series = [
                (int(p["step"]), float(p["loss"]))
                for p in (raw.get("loss_time_series") or [])
                if p.get("step") is not None and p.get("loss") is not None
            ]
        return parsed

    def cleanup_checkpoints(self):
        if self.variant.training.checkpoint.keep:
            return
        parent = shlex.quote(os.path.dirname(self.checkpoint_dir))
        self.orch.exec(
            f"rm -rf {shlex.quote(self.checkpoint_dir)}; rmdir {parent} 2>/dev/null; true",
            timeout=600,
            detailed=True,
            print_console=False,
        )

    def stop_training_processes(self):
        # Matches this job's run id in each process environment, so another run
        # of the same workload in a shared container keeps its ranks.
        result = self.orch.exec(stop_run_command(_RUN_ENV, self.run_id), timeout=30, detailed=True, print_console=False)
        self._require_success(result, f"stop PyTorch Training processes for {self.sweep_name}")

    def _require_success(self, result, action, hosts=None):
        require_success(result, self.orch.hosts if hosts is None else hosts, action)
