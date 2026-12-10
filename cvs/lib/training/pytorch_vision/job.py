"""Container-orchestrated PyTorch Vision training job."""

import base64
import gzip
import json
import math
import os
import re
import shlex
import time
import uuid
from pathlib import Path

from cvs.lib import globals
from cvs.lib.training.pytorch_vision.utils.metrics import (
    compute_scaling_efficiency,
    codecarbon_tracking_active,
    parse_codecarbon_metrics,
    to_training_metrics,
)
from cvs.lib.utils.gpu import agg_readings, start_gpu_poller, stop_and_collect_gpu_poller


log = globals.log

_RUN_ENV = "CVS_PTV_RUN_ID"
# Staged beside benchmark.py, which imports it from its own directory.
_TASKS_PACKAGE = "vision_tasks"
# Shared with the PyTorch LLM trainer; benchmark.py imports it beside itself.
_RUNTIME_SOURCE = Path(__file__).resolve().parent.parent / "pytorch_common" / "training_runtime.py"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Printed by benchmark once warmup ends, and with the metrics on success.
WARMUP_OK = "PYTORCH_VISION_WARMUP_OK"
# The benchmark prints ``PYTORCH_VISION_OK <json>``; the trailing space is part of
# the marker and separates it from the payload, so keep it.
RUN_OK = "PYTORCH_VISION_OK "
# The per-host launch command path has no structured exit status, so each node's
# command prints its own after it finishes; a node killed or timed out prints none.
_EXIT_STATUS = "PYTORCH_VISION_EXIT_STATUS="
_EXIT_STATUS_LINE = re.compile(rf"^{_EXIT_STATUS}(\d+)$", re.M)
# Fragment of the kernel-log scan command that verify_lib issues (``_DMESG_ISO_CMD``
# in cvs/lib/verify_lib.py). _BoundedHostHandle recognises the scan by it, so a
# change to that command must change this too; test_job checks the two still match.
_DMESG_SCAN = "dmesg --time-format iso -x"


# Replaces the image's libibverbs with the host copy named by CVS_HOST_LIBIBVERBS.
# Each target is written beside itself and renamed over, so a process that has the
# old library loaded keeps its mapping instead of reading a half-written file.
_HOST_VERBS_SCRIPT = r"""
import os, shutil, tempfile
src = os.environ["CVS_HOST_LIBIBVERBS"]
if not os.path.isfile(src) or os.path.getsize(src) == 0:
    raise SystemExit(f"host libibverbs is not mounted at {src}")
links = [p for p in ("/usr/lib/x86_64-linux-gnu/libibverbs.so.1", "/lib/x86_64-linux-gnu/libibverbs.so.1") if os.path.lexists(p)]
if not links:
    raise SystemExit("the image has no libibverbs.so.1; multi-node RDMA needs rdma-core (libibverbs1, ibverbs-providers) in the image")
src_real = os.path.realpath(src)
for target in sorted({os.path.realpath(link) for link in links} - {src_real}):
    fd, staged = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".cvs-libibverbs-")
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as data:
            shutil.copyfileobj(data, out)
        shutil.copymode(target, staged)
        os.replace(staged, target)
    except BaseException:
        os.unlink(staged)
        raise
"""
_OPEN_RDMA_DEVICES_SCRIPT = r"""
import ctypes, os
expected = [name for name in os.environ["CVS_RDMA_DEVICES"].split(",") if name]
try:
    lib = ctypes.CDLL("libibverbs.so.1")
except OSError as exc:
    raise SystemExit(f"cannot load libibverbs.so.1 ({exc}); multi-node RDMA needs rdma-core in the image")
lib.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
lib.ibv_get_device_name.argtypes = [ctypes.c_void_p]
lib.ibv_get_device_name.restype = ctypes.c_char_p
lib.ibv_open_device.argtypes = [ctypes.c_void_p]
lib.ibv_open_device.restype = ctypes.c_void_p
lib.ibv_close_device.argtypes = [ctypes.c_void_p]
count = ctypes.c_int()
devices = lib.ibv_get_device_list(ctypes.byref(count))
if not devices:
    raise SystemExit("ibv_get_device_list returned no devices")
opened = []
for index in range(count.value):
    name = lib.ibv_get_device_name(devices[index]).decode()
    if name not in expected:
        continue
    context = lib.ibv_open_device(devices[index])
    if not context:
        raise SystemExit(f"ibv_open_device failed for {name}")
    lib.ibv_close_device(context)
    opened.append(name)
missing = [name for name in expected if name not in opened]
if missing:
    raise SystemExit(f"RDMA devices named by NCCL_IB_HCA did not open: {missing}; opened {sorted(opened)}")
print("RDMA_DEVICES " + " ".join(sorted(opened)))
"""


def _normalized_hardware_name(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _output_text(result):
    if isinstance(result, dict):
        return result.get("output") or result.get("stdout") or ""
    return str(result or "")


def _with_exit_status(host_output):
    """``{"output", "exit_code"}`` for one node of a per-host launch; ``exit_code`` is
    ``None`` when the command never reported one."""
    text = _output_text(host_output)
    statuses = _EXIT_STATUS_LINE.findall(text)
    return {
        "output": _EXIT_STATUS_LINE.sub("", text),
        "exit_code": int(statuses[-1]) if statuses else None,
    }


def image_ids(orch, image):
    """Map each host to its local ID for ``image``.

    The ID changes only when the image is rebuilt, retagged, or committed, so
    equal IDs before and after a run show the run left the image as it found it.
    An empty string means the host could not report one.
    """
    command = f"{orch.sudo_prefix()}docker image inspect --format '{{{{.Id}}}}' {shlex.quote(image)}"
    result = orch.all.exec(command, timeout=30, detailed=True, print_console=False)
    ids = {}
    for host, host_result in (result or {}).items():
        # Only a structured zero exit shows the host reported an ID; a bare string
        # or a missing exit code is treated as no answer.
        if not isinstance(host_result, dict) or host_result.get("exit_code", 1) != 0:
            ids[host] = ""
            continue
        lines = _output_text(host_result).strip().splitlines()
        ids[host] = lines[-1].strip() if lines else ""
    return ids


class _BoundedHostHandle:
    def __init__(self, handle, expected_hosts):
        self._handle = handle
        self._expected_hosts = set(expected_hosts)

    def exec(self, command, print_console=False):
        # Kernel-log scans must stay out of the run log, so print_console is
        # accepted for the shared verify_lib caller and always forced off.
        del print_console
        if _DMESG_SCAN in command:
            # Scheduler-managed runs execute host commands through /bin/sh (dash on
            # Ubuntu), which has no `set -o pipefail`; SSH mode got bash from the login
            # shell. Run the pipeline under bash explicitly so both modes behave alike.
            # The awk filter drops the same known noise the shared scan drops:
            # ALLOWED|DENIED (verify_lib._DMESG_ISO_CMD) and the IPVS line that
            # verify_lib classifies as a known, harmless message.
            command = "bash -c " + shlex.quote(
                f"set -o pipefail; sudo -n {_DMESG_SCAN} | "
                "awk '$0 !~ /ALLOWED|DENIED|IPVS: .*no destination available/'"
            )
        else:
            command = command.replace("sudo dmesg", "sudo -n dmesg").replace("| sudo tee ", "| sudo -n tee ")
        result = self._handle.exec(
            command,
            timeout=60,
            detailed=True,
            print_console=False,
        )
        missing = self._expected_hosts - set(result or {})
        failures = {
            host: _output_text(host_result)[-1000:]
            for host, host_result in (result or {}).items()
            if not isinstance(host_result, dict) or host_result.get("exit_code") != 0
        }
        if missing or failures:
            raise RuntimeError(f"bounded host command failed: missing={sorted(missing)}, failures={failures}")
        return {host: _output_text(host_result) for host, host_result in result.items()}


class PyTorchVisionJob:
    """Stage, launch, and collect one vision-training sweep cell."""

    def __init__(self, orch, variant, sweep_name):
        self.orch = orch
        self.variant = variant
        self.sweep_name = sweep_name
        self.sweep = variant.sweep(sweep_name)
        run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.run_id = run_id
        self.output_dir = f"{variant.paths.log_dir}/pytorch_vision/{self.sweep.label}/{run_id}"
        self.result_path = f"{self.output_dir}/results.json"
        self.loss_series = []
        self.grad_norm_series = []
        # Run-scoped: a reused container can hold several jobs of one workload,
        # and each must stage, run and delete only its own copy of the script.
        # The directory also holds an owner token that only this job knows: cleanup
        # removes a directory only when its token matches, so one this job was refused
        # (it already existed) survives a cleanup that runs after the failed staging.
        self._stage_token = uuid.uuid4().hex
        self.stage_dir = f"/tmp/cvs_pytorch_vision_{variant.training.workload.lower()}_{run_id}"  # nosec B108 # path on the target host or a fixture string, not a local temp file
        if getattr(variant.training, "trainer", "staged") == "image":
            self.benchmark_path = variant.training.image_script
        else:
            self.benchmark_path = f"{self.stage_dir}/benchmark.py"
        # One log per node: output_dir is usually on the shared filesystem, and
        # nodes teeing into one file truncate and overwrite each other's lines.
        self.log_glob = f"{shlex.quote(self.output_dir)}/training.node*.log"
        self.startup_retries_used = 0
        checkpoint_root = variant.training.checkpoint_dir or self.output_dir
        if variant.training.checkpoint_dir:
            checkpoint_root = f"{checkpoint_root}/{self.sweep.label}/{run_id}"
        self.checkpoint_path = f"{checkpoint_root}/checkpoint.pt"
        self.training_start_time = None
        self._dmesg_window = None
        # Kernel-log findings of failed start attempts that were relaunched, by attempt.
        self.dmesg_findings = {}
        self.monitor_metrics = {}
        self.run_elapsed_seconds = None

    @property
    def _owner_file(self):
        return f"{self.stage_dir}/.owner"

    def stage_benchmark(self):
        if getattr(self.variant.training, "trainer", "staged") == "image":
            # The container is expected to carry the trainer. Fail here, before
            # any GPU work, when that file is not in the image.
            # The launch pipes into a log in output_dir, so it must exist even
            # though no script is staged.
            probe = f"mkdir -p {shlex.quote(self.output_dir)} && test -f {shlex.quote(self.benchmark_path)}"
            result = self.orch.exec(probe, timeout=30, detailed=True, print_console=False)
            self._require_success(result, f"find image trainer {self.benchmark_path}")
            return

        def _write(source, target):
            encoded = base64.b64encode(gzip.compress(source.read_bytes(), compresslevel=9)).decode("ascii")
            return f"printf %s {shlex.quote(encoded)} | base64 -d | gzip -d > {shlex.quote(target)}"

        # mkdir without -p fails when the directory exists, so a second job can
        # never write into one it does not own.
        command = (
            f"mkdir -p {shlex.quote(self.output_dir)} && mkdir -m 700 {shlex.quote(self.stage_dir)} && "
            f"printf %s {shlex.quote(self._stage_token)} > {shlex.quote(self._owner_file)} && "
            f"{_write(Path(__file__).with_name('benchmark.py'), self.benchmark_path)} && "
            f"mkdir {shlex.quote(self.stage_dir + '/' + _TASKS_PACKAGE)}"
        )
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, "stage PyTorch Vision benchmark.py")
        result = self.orch.exec(
            _write(_RUNTIME_SOURCE, f"{self.stage_dir}/training_runtime.py"),
            timeout=30,
            detailed=True,
            print_console=False,
        )
        self._require_success(result, "stage PyTorch Vision training_runtime.py")
        # One exec per module: the payloads together exceed the SSH request limit.
        for module in sorted(Path(__file__).with_name(_TASKS_PACKAGE).glob("*.py")):
            target = f"{self.stage_dir}/{_TASKS_PACKAGE}/{module.name}"
            result = self.orch.exec(_write(module, target), timeout=30, detailed=True, print_console=False)
            self._require_success(result, f"stage PyTorch Vision {_TASKS_PACKAGE}/{module.name}")

    def remove_staged_files(self):
        # A per-run container is deleted along with these files, but a
        # persistent or pre-existing one would keep them. An image trainer
        # belongs to the image, so it is never ours to delete.
        if getattr(self.variant.training, "trainer", "staged") == "image":
            return
        # Cleanup also runs when staging failed on some hosts. Only a directory that
        # carries this job's token was created by it; any other, including one that
        # made `mkdir` refuse, is left alone.
        owner = shlex.quote(self._owner_file)
        command = (
            f'if [ "$(cat {owner} 2>/dev/null)" = {shlex.quote(self._stage_token)} ]; '
            f"then rm -rf {shlex.quote(self.stage_dir)}; fi"
        )
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, "remove staged PyTorch Vision scripts")

    def verify_environment(self):
        hosts = self.orch.hosts
        if self.variant.training.distributed:
            if len(hosts) < 2:
                raise RuntimeError(f"{self.workload} distributed requires 2+ nodes, received {len(hosts)}")
            self.prepare_host_verbs()
        elif len(hosts) != 1:
            raise RuntimeError(f"{self.workload} single-node requires exactly one node, received {len(hosts)}")

        probe = "python3 -c " + shlex.quote(
            "import importlib, json, torch, torchvision; "
            "p=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]; "
            "missing=[]\n"
            f"for name in {sorted(self.required_modules)!r}:\n"
            "    try:\n        importlib.import_module(name)\n"
            "    except Exception as exc:\n        missing.append(f'{name} ({type(exc).__name__}: {exc})')\n"
            "print('PYTORCH_VISION_ENV ' + json.dumps({"
            "'torch': torch.__version__, 'torchvision': torchvision.__version__, "
            "'hip': torch.version.hip, 'cuda': torch.cuda.is_available(), "
            "'gpus': torch.cuda.device_count(), 'devices': [x.name for x in p], "
            "'architectures': [getattr(x, 'gcnArchName', '') for x in p], 'missing': missing}))"
        )
        result = self.orch.exec(probe, timeout=60, detailed=True, print_console=False)
        self._require_success(result, "verify PyTorch Vision environment")

        summaries = []
        for host, host_result in result.items():
            marker = next(
                (
                    line.removeprefix("PYTORCH_VISION_ENV ")
                    for line in _output_text(host_result).splitlines()
                    if line.startswith("PYTORCH_VISION_ENV ")
                ),
                None,
            )
            if marker is None:
                raise RuntimeError(f"environment probe returned no result marker on {host}")
            info = json.loads(marker)
            if info["missing"]:
                raise RuntimeError(
                    f"{self.workload} needs Python modules the image on {host} cannot import: {info['missing']}"
                )
            if not info["cuda"]:
                raise RuntimeError(f"ROCm GPU support is unavailable in the container on {host}")
            # A single-GPU workload (W7) runs one rank on GPU 0 of a full node,
            # so the node needs at least gpus_per_node GPUs, not exactly that many.
            expected = self.variant.training.gpus_per_node
            if int(info["gpus"]) < expected:
                raise RuntimeError(
                    f"{self.workload} requires at least {expected} visible GPUs on {host}, found {info['gpus']}"
                )
            expected_arch = _normalized_hardware_name(self.variant.gpu_arch)
            mismatches = [name for name in info["devices"] if expected_arch not in _normalized_hardware_name(name)]
            if mismatches:
                raise RuntimeError(
                    f"{self.workload} config requires {self.variant.gpu_arch} on {host}, found devices {info['devices']}"
                )
            summaries.append(
                f"{host}: torch={info['torch']} torchvision={info['torchvision']} "
                f"hip={info['hip']} gpus={info['gpus']} arch={info['architectures'][0]}"
            )
        return "; ".join(summaries)

    @property
    def required_modules(self):
        """Modules the configured harness, task and backend import in the container."""
        training = self.variant.training
        modules = set()
        if training.harness != "native" or self.sweep.backend == "transformers":
            modules.add("transformers")
        if training.harness == "hf_trainer":
            modules.add("accelerate")
        if self.sweep.backend == "mamba":
            modules.update({"mamba_ssm", "einops"})
        if training.task == "detection":
            modules.update({"pycocotools", "scipy"})
        if self.sweep.data_mode == "rocal":
            modules.add("amd.rocal")
        return modules

    def prepare_host_verbs(self):
        """Open every RDMA device NCCL_IB_HCA names, before any collective starts.

        With ``training.host_libibverbs`` set, the host library mounted there first
        replaces the image's libibverbs: some fabrics' kernel drivers need a newer
        library than the image ships, and loading their provider into the older one
        crashes inside it.
        """
        hca = str(self.variant.training.env_vars.get("NCCL_IB_HCA", "")).strip()
        # NCCL_IB_HCA entries may carry a port (mlx5_0:1); "^" excludes and "=" matches
        # exactly, so only a plain inclusion list names devices that must open.
        if not hca or hca.startswith("^"):
            raise RuntimeError(
                f"distributed PyTorch Vision requires NCCL_IB_HCA to list the RDMA devices to use; got {hca!r}"
            )
        names = [part.split(":", 1)[0].strip() for part in hca.lstrip("=").split(",") if part.strip()]
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in names):
            raise RuntimeError(f"NCCL_IB_HCA names an invalid RDMA device: {hca!r}")
        host_library = self.variant.training.host_libibverbs
        script = _HOST_VERBS_SCRIPT if host_library else ""
        script += _OPEN_RDMA_DEVICES_SCRIPT
        command = (
            f"export CVS_RDMA_DEVICES={shlex.quote(','.join(names))} "
            f"CVS_HOST_LIBIBVERBS={shlex.quote(host_library or '')}; python3 -c {shlex.quote(script)}"
        )
        result = self.orch.exec(command, timeout=60, detailed=True, print_console=False)
        self._require_success(result, "open the RDMA devices named by NCCL_IB_HCA")

    @property
    def workload(self):
        """Scorecard workload id (W1, W3, ...) from the config."""
        return self.variant.training.workload

    @property
    def num_nodes(self):
        return len(self.orch.hosts)

    def _rendezvous_args(self, node_rank):
        """torchrun topology flags for this node.

        Single-node uses ``--standalone`` so no port is reserved. Multi-node
        pins the first cluster host as the rendezvous endpoint and gives each
        host its own rank, which is why the launch is written per node rather
        than broadcast as one command.
        """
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
            self.benchmark_path,
            "--workload",
            self.workload,
            "--harness",
            training.harness,
            "--task",
            training.task,
            "--task-options",
            json.dumps(training.task_options, sort_keys=True),
            "--fsdp-strategy",
            training.fsdp_strategy,
            "--model-id",
            sweep.model_id,
            *(["--pretrained"] if sweep.pretrained else []),
            "--model",
            sweep.model,
            "--backend",
            sweep.backend,
            "--precision",
            sweep.precision,
            "--batch-size",
            str(sweep.batch_size),
            "--image-size",
            str(sweep.image_size),
            "--num-classes",
            str(training.num_classes),
            "--warmup-steps",
            str(training.warmup_steps),
            "--measure-steps",
            str(training.steps),
            "--run-mode",
            training.run_mode,
            "--phase",
            training.phase,
            "--eval-every-epochs",
            str(training.eval_every_epochs),
            "--eval-sample-count",
            str(training.eval_sample_count),
            "--milestone-steps",
            ",".join(str(step) for step in training.milestone_steps),
            "--learning-rate",
            str(training.learning_rate),
            "--optimizer",
            training.optimizer,
            "--momentum",
            str(training.momentum),
            "--weight-decay",
            str(training.weight_decay),
            "--lr-schedule",
            training.lr_schedule.name,
            "--lr-warmup-epochs",
            str(training.lr_schedule.warmup_epochs),
            "--lr-milestones-epochs",
            ",".join(str(epoch) for epoch in training.lr_schedule.milestones_epochs),
            "--lr-gamma",
            str(training.lr_schedule.gamma),
            "--gradient-accumulation-steps",
            str(sweep.gradient_accumulation_steps),
            "--training-flops-per-image",
            str(sweep.training_flops_per_image),
            "--data-mode",
            sweep.data_mode,
            "--rocal-device",
            sweep.rocal_device,
            "--augmentation",
            sweep.augmentation,
            "--rocal-num-threads",
            str(sweep.rocal_num_threads),
            "--loader-warmup-steps",
            str(sweep.loader_warmup_steps),
            "--loader-benchmark-steps",
            str(sweep.loader_benchmark_steps),
            "--peak-tflops-per-gpu",
            str(training.peak_tflops_per_gpu),
            "--output",
            self.result_path,
            "--loss-curve-sample-every",
            str(training.loss_curve.sample_every_steps),
            "--loss-curve-minimum-points",
            str(training.loss_curve.minimum_points),
            "--collective-timeout-seconds",
            # Capped so a hung collective fails fast; never above the job's own timeout.
            str(min(120, training.timeout_s)),
            "--startup-timeout-seconds",
            str(training.startup_timeout_s),
            "--setup-timeout-seconds",
            str(training.setup_timeout_s),
        ]
        if training.max_epochs is not None:
            args.extend(["--max-epochs", str(training.max_epochs)])
        if training.max_duration_seconds is not None:
            args.extend(["--max-duration-seconds", str(training.max_duration_seconds)])
        if training.eval_enabled:
            args.append("--eval-enabled")
        if training.eval_steps is not None:
            args.extend(["--eval-steps", str(training.eval_steps)])
        if training.convergence.target_top1_pct is not None:
            args.extend(["--convergence-top1", str(training.convergence.target_top1_pct)])
        if training.convergence.target_train_loss is not None:
            args.extend(["--convergence-train-loss", str(training.convergence.target_train_loss)])
        if training.convergence.target_eval_loss is not None:
            args.extend(["--convergence-eval-loss", str(training.convergence.target_eval_loss)])
        if training.accuracy.target_top5_pct is not None:
            args.extend(["--target-top5", str(training.accuracy.target_top5_pct)])
        if training.convergence.stop_when_reached:
            args.append("--stop-on-convergence")
        if training.codecarbon.enabled:
            args.extend(
                [
                    "--codecarbon-enabled",
                    "--codecarbon-measure-power-secs",
                    str(training.codecarbon.measure_power_secs),
                ]
            )
            if training.codecarbon.required:
                args.append("--codecarbon-required")
            if training.codecarbon.country_iso_code:
                args.extend(["--codecarbon-country-iso-code", training.codecarbon.country_iso_code])
        if training.checkpoint_enabled:
            args.extend(["--checkpoint-path", self.checkpoint_path])
            if training.checkpoint_keep_file:
                args.append("--keep-checkpoint")
        if training.channels_last:
            args.append("--channels-last")
        if training.zero_init_residual:
            args.append("--zero-init-residual")
        if training.label_smoothing:
            args.extend(["--label-smoothing", str(training.label_smoothing)])
        if sweep.dataset_path:
            args.extend(["--dataset-path", sweep.dataset_path])

        exports = {
            "OMP_NUM_THREADS": str(training.omp_num_threads),
            "PYTHONUNBUFFERED": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            **training.env_vars,
            # Written last so a multi-node launch cannot inherit a stale
            # single-node NNODES/NODE_RANK from training.env_vars.
            "NNODES": str(self.num_nodes),
            "NODE_RANK": str(node_rank),
            # Every process this launch starts inherits it, whatever its command
            # line; cleanup finds the launch's processes by it.
            _RUN_ENV: self.run_id,
        }
        export_lines = []
        for name, value in exports.items():
            if not _ENV_NAME.fullmatch(name):
                raise ValueError(f"invalid environment variable name: {name!r}")
            export_lines.append(f"export {name}={shlex.quote(str(value))}")

        launch = " ".join(shlex.quote(str(arg)) for arg in args)
        timeout = training.timeout_s
        return (
            "set -o pipefail; "
            + "; ".join(export_lines)
            + f"; rm -f {shlex.quote(self.result_path)}; "
            + f"timeout --signal=TERM --kill-after=30s {timeout}s {launch} "
            + f"2>&1 | tee {shlex.quote(self.log_path(node_rank))}"
        )

    def log_path(self, node_rank=0):
        return f"{self.output_dir}/training.node{node_rank}.log"

    def run_benchmark(self):
        training = self.variant.training
        if not training.enabled:
            raise RuntimeError("this PyTorch Vision profile is disabled")
        retries = training.startup_retries
        started = time.monotonic()
        result = None
        launched = False
        readings = None
        telemetry_error = None
        try:
            for attempt in range(retries + 1):
                # Each attempt is judged on its own kernel log and measured by its own
                # poller, so a failed start's GPU errors and memory samples are neither
                # lost behind a successful relaunch nor pooled into its peak.
                self._open_dmesg_window(attempt + 1)
                # Every node is polled so a distributed run reports the busiest GPU in
                # the cluster. 5 s keeps an 8-hour run to a few thousand amd-smi reads
                # on nodes that are being measured.
                poller = start_gpu_poller(
                    self.orch,
                    self._poller_id(attempt + 1),
                    poll_interval_s=5.0,
                    nodes=list(self.orch.hosts) if self.variant.training.distributed else None,
                    hard_cap_s=self.variant.training.timeout_s + 120,
                )
                started = time.monotonic()
                try:
                    result = self._launch()
                finally:
                    self.run_elapsed_seconds = time.monotonic() - started
                    readings, telemetry_error = self._collect_telemetry(poller)
                if attempt == retries or not self._failed_before_measuring(result):
                    break
                self._keep_failed_start(attempt + 1)
                log.warning(
                    "%s: launch ended before warmup finished on attempt %d; relaunching",
                    self.sweep_name,
                    attempt + 1,
                )
            self.startup_retries_used = attempt
            launched = True
        finally:
            # Decided before telemetry is read: inside the except block below,
            # the active exception would be the telemetry failure itself.
            primary_failed = not launched or self._launch_failure(result) is not None
            try:
                if telemetry_error is not None:
                    raise telemetry_error
                self._set_monitor_metrics(readings)
            except Exception:
                if not primary_failed:
                    raise
                log.warning("AMD-SMI telemetry unusable for %s; preserving the primary error", self.sweep_name)
        self._require_success(result, f"run PyTorch Vision sweep {self.sweep_name}")

    def _poller_id(self, attempt):
        # Unique per job and attempt: the poller's process marker and /tmp files come
        # from this id, so two runs of one sweep in a reused container never share or
        # stop each other's poller. The trailing underscore keeps "a1_" from matching
        # inside "a10_".
        return f"{self.sweep.label}_{self.run_id}_a{attempt}_"

    def _collect_telemetry(self, poller):
        """Stop the poller and return ``(readings, error)``; collection never raises.

        A parsing failure is returned so the caller can decide, once it knows whether
        the launch itself failed, whether the telemetry error or the launch error wins.
        """
        try:
            return stop_and_collect_gpu_poller(self.orch, poller), None
        except Exception as exc:
            return None, exc

    def _launch_failure(self, result):
        try:
            self._require_success(result, f"run PyTorch Vision sweep {self.sweep_name}")
        except RuntimeError as exc:
            return exc
        return None

    def _launch(self):
        timeout = self.variant.training.timeout_s + 60
        if self.variant.training.distributed:
            # cmd_list[i] runs on hosts[i], which is the only way each node
            # can receive its own --node-rank.
            result = self.orch.exec_cmd_list(
                [f"( {self.build_command(node_rank=i)} ); echo {_EXIT_STATUS}$?" for i in range(self.num_nodes)],
                timeout=timeout,
            )
            return {host: _with_exit_status(output) for host, output in (result or {}).items()}
        return self.orch.exec(self.build_command(), timeout=timeout, detailed=True)

    @staticmethod
    def _failed_before_measuring(result):
        """True when the launch ended before the measured window began.

        Warmup is where FSDP and the HF Trainer create their remaining
        communicators, and the libdrm_amdgpu segfault that breaks NCCL starts
        lands there too. Rank 0 prints WARMUP_OK as the measured window opens,
        so a failure inside that window is never relaunched.
        """
        outputs = [_output_text(host_result) for host_result in (result or {}).values()]
        return bool(outputs) and not any(WARMUP_OK in text or RUN_OK in text for text in outputs)

    def _check_measured_steps(self, raw, metrics, host):
        """A fixed-step artifact must report the steps it was asked to run.

        A shorter run is accepted only when it was stopped on purpose: by convergence,
        which must have recorded the step that reached the target, or by the duration cap.
        """
        training = self.variant.training
        completed = raw.get("completed_steps")
        requested = training.steps
        if isinstance(completed, bool) or not isinstance(completed, int) or not 0 < completed <= requested:
            raise RuntimeError(
                f"invalid {self.workload} measured steps on {host}: completed_steps={completed!r}, requested {requested}"
            )
        if completed == requested:
            return
        stopped_on_target = training.convergence.stop_when_reached and "training.steps_to_target" in metrics
        if not (stopped_on_target or training.max_duration_seconds is not None):
            raise RuntimeError(
                f"{self.workload} run on {host} completed {completed} of {requested} steps with no early stop configured"
            )

    def _keep_failed_start(self, attempt):
        """Stop leftover ranks, scan the failed attempt's kernel log and keep its logs for the report."""
        self.stop_training_processes()
        # The next attempt opens a new window; scanning this one now keeps a GPU
        # error from the failed start from disappearing behind a successful relaunch.
        # Errors are recorded through the shared test-failure list, and the findings
        # stay on the job for the report.
        self.dmesg_findings[attempt] = self._dmesg_window.close_and_scan()
        for node_rank in range(self.num_nodes):
            source = self.log_path(node_rank)
            target = f"{self.output_dir}/startup_failure{attempt}.node{node_rank}.log"
            # The move succeeds when the source is gone afterwards, so a host that loses the
            # race to archive a shared file, another host having moved it first, is not a failure.
            result = self.orch.exec(
                f"if [ -f {shlex.quote(source)} ]; then "
                f"mv -f {shlex.quote(source)} {shlex.quote(target)} 2>/dev/null || [ ! -f {shlex.quote(source)} ]; fi",
                timeout=30,
                detailed=True,
                print_console=False,
            )
            # The next attempt reuses this log name, so an unarchived log would be overwritten.
            self._require_success(result, f"archive the log of failed start {attempt}")

    def _set_monitor_metrics(self, readings):
        if not readings:
            raise RuntimeError("AMD-SMI memory tracking produced no valid samples")
        aggregated = agg_readings(readings)
        peak_used = aggregated.get("peak_gpu_memory_per_device_mb")
        if peak_used is None:
            raise RuntimeError("AMD-SMI memory tracking did not report per-device used memory")
        # gpu.py labels VRAM readings MB (taken as MiB here); report GiB, as TorchTitan does.
        self.monitor_metrics = {"training.peak_memory_used_gb": peak_used / 1024.0}

    def _open_dmesg_window(self, attempt):
        from cvs.lib.verify_lib import DmesgWindow

        # Markers rather than `date`: dmesg's ISO clock drifts seconds ahead of
        # wall time with uptime, which put a failed start's crash inside the
        # relaunch's clock window.
        label = f"PyTorch Vision {self.sweep_name} {os.path.basename(self.output_dir)} attempt {attempt}"
        handle = getattr(self.orch, "all", None)
        if handle is None or not hasattr(handle, "exec"):
            raise RuntimeError("container orchestrator does not expose a host execution handle")
        self._dmesg_window = DmesgWindow(_BoundedHostHandle(handle, self.orch.hosts), label, use_markers=True)
        self._dmesg_window.open()
        self.training_start_time = self._dmesg_window.start_time

    def scan_dmesg_for_errors(self):
        if self._dmesg_window is None:
            raise RuntimeError("cannot verify dmesg without a training start marker")
        self._dmesg_window.close_and_scan()

    def verify_training_log(self):
        patterns = self.variant.training.error_patterns
        if not patterns:
            return
        result = self.orch.exec(
            f"cat {self.log_glob}",
            timeout=30,
            detailed=True,
            print_console=False,
        )
        self._require_success(result, f"read training log for {self.sweep_name}")
        matches = {}
        for host, host_result in result.items():
            text = _output_text(host_result)
            found = [name for name, pattern in patterns.items() if re.search(pattern, text, re.IGNORECASE)]
            if found:
                matches[host] = found
        if matches:
            raise RuntimeError(f"training log matched configured failure patterns: {matches}")

    def parse_results(self):
        result = self.orch.exec(
            f"cat {shlex.quote(self.result_path)}",
            timeout=30,
            detailed=True,
            print_console=False,
        )
        self._require_success(result, f"read result artifact for {self.sweep_name}")

        parsed = {}
        for host, host_result in result.items():
            text = _output_text(host_result).strip()
            if not text:
                raise RuntimeError(f"empty result artifact on {host}: {self.result_path}")
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid result artifact on {host}: {self.result_path}") from exc
            expected_metadata = {
                "workload": self.workload,
                "model": self.sweep.model,
                "backend": self.sweep.backend,
                "precision": self.sweep.precision,
                "image_size": self.sweep.image_size,
                "batch_size_per_gpu": self.sweep.batch_size,
                "gradient_accumulation_steps": self.sweep.gradient_accumulation_steps,
                # Both scale with the cluster: one config must be able to run
                # on any node count, so these are derived rather than declared.
                "effective_global_batch_size": (
                    self.sweep.batch_size
                    * self.sweep.gradient_accumulation_steps
                    * self.variant.training.gpus_per_node
                    * self.num_nodes
                ),
                "world_size": self.variant.training.gpus_per_node * self.num_nodes,
                "phase": self.variant.training.phase,
                "run_mode": self.variant.training.run_mode,
                "synthetic_data": self.sweep.data_mode == "synthetic",
                "data_mode": self.sweep.data_mode,
                "rocal_device": self.sweep.rocal_device,
                "augmentation": self.sweep.augmentation,
                "harness": self.variant.training.harness,
                "task": self.variant.training.task,
                "task_options": self.variant.training.task_options,
                "model_id": self.sweep.model_id,
                "pretrained": self.sweep.pretrained,
                **(
                    {"fsdp_strategy": self.variant.training.fsdp_strategy}
                    if self.variant.training.harness != "native"
                    else {}
                ),
                # training.lr_schedule drives the native loop only; HF Trainer
                # owns its own scheduler, so asserting our block against an
                # hf_trainer run would compare against something that never ran.
                **(
                    {
                        "lr_schedule": {
                            "name": self.variant.training.lr_schedule.name,
                            "warmup_epochs": self.variant.training.lr_schedule.warmup_epochs,
                            "milestones_epochs": self.variant.training.lr_schedule.milestones_epochs,
                            "gamma": self.variant.training.lr_schedule.gamma,
                        }
                    }
                    if self.variant.training.harness == "native"
                    else {}
                ),
            }
            mismatches = {
                key: {"expected": expected, "actual": raw.get(key)}
                for key, expected in expected_metadata.items()
                if raw.get(key) != expected
            }
            if mismatches:
                raise RuntimeError(f"unexpected {self.workload} result metadata on {host}: {mismatches}")
            metrics = to_training_metrics(raw)
            if self.variant.training.max_epochs is None:
                self._check_measured_steps(raw, metrics, host)
            expected_epochs = self.variant.training.max_epochs
            completed_epochs_raw = raw.get("completed_epochs")
            if expected_epochs is not None:
                if self.variant.training.run_mode == "train_to_accuracy":
                    if not isinstance(completed_epochs_raw, int) or not 0 < completed_epochs_raw <= expected_epochs:
                        raise RuntimeError(
                            f"invalid target-accuracy {self.workload} run length on {host}: "
                            f"cap {expected_epochs} epochs, completed {completed_epochs_raw}"
                        )
                elif completed_epochs_raw != expected_epochs:
                    raise RuntimeError(
                        f"incomplete epoch-based {self.workload} run on {host}: "
                        f"expected {expected_epochs} epochs, completed {completed_epochs_raw}"
                    )
            if expected_epochs is not None:
                samples_per_rank = int(raw.get("samples_per_rank_per_epoch") or 0)
                batches_per_epoch = int(raw.get("batches_per_epoch") or 0)
                steps_per_epoch = int(raw.get("steps_per_epoch") or 0)
                expected_batches = math.ceil(samples_per_rank / self.sweep.batch_size)
                expected_steps = math.ceil(expected_batches / self.sweep.gradient_accumulation_steps)
                if samples_per_rank <= 0 or batches_per_epoch != expected_batches or steps_per_epoch != expected_steps:
                    raise RuntimeError(
                        f"invalid {self.workload} epoch accounting on {host}: samples_per_rank={samples_per_rank}, "
                        f"batches={batches_per_epoch}/{expected_batches}, "
                        f"steps={steps_per_epoch}/{expected_steps}"
                    )
            # The LR trajectory is derived from training.lr_schedule, which only
            # drives the native loop. HF Trainer runs its own scheduler, so the
            # recorded values are provenance there rather than an assertion.
            schedule = self.variant.training.lr_schedule
            expected_initial_lr = self.variant.training.learning_rate
            if schedule.warmup_epochs:
                steps_per_epoch = int(raw.get("steps_per_epoch") or 0)
                if steps_per_epoch <= 0:
                    raise RuntimeError(f"scheduled {self.workload} artifact has no valid steps_per_epoch on {host}")
                expected_initial_lr /= schedule.warmup_epochs * steps_per_epoch
            completed_epochs = int(raw.get("completed_epochs") or 0)
            expected_final_lr = self.variant.training.learning_rate * schedule.gamma ** sum(
                completed_epochs >= milestone for milestone in schedule.milestones_epochs
            )
            lr_expectations = (
                (
                    ("training.learning_rate_initial", expected_initial_lr),
                    ("training.learning_rate_final", expected_final_lr),
                )
                if self.variant.training.harness == "native"
                else ()
            )
            for metric_name, expected_lr in lr_expectations:
                actual_lr = metrics.get(metric_name)
                if actual_lr is None or not math.isclose(actual_lr, expected_lr, rel_tol=1e-9, abs_tol=1e-12):
                    raise RuntimeError(
                        f"unexpected {self.workload} learning-rate trajectory on {host}: "
                        f"{metric_name} expected {expected_lr}, got {actual_lr}"
                    )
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
            completed_steps = int(raw.get("completed_steps") or 0)
            if energy_kwh is not None and energy_kwh > 0 and completed_steps > 0:
                total_images = int(raw.get("processed_images") or 0)
                if total_images <= 0:
                    raise RuntimeError(f"{self.workload} artifact has no positive processed_images count on {host}")
                # CodeCarbon measures rank 0's node only, while processed_images
                # counts every rank. Scale to that node's share so images/kWh
                # stays a per-node figure and does not read num_nodes times too
                # efficient on a multi-node run.
                metrics["training.images_per_kwh"] = total_images / self.num_nodes / energy_kwh
            baseline = self.variant.scaling_baseline_for(self.sweep_name)
            efficiency = compute_scaling_efficiency(
                metrics.get("training.images_per_sec"),
                self.num_nodes,
                baseline.images_per_sec_total,
                baseline.num_nodes,
            )
            if efficiency is not None:
                metrics["training.scaling_efficiency_pct"] = efficiency
            # Scale parity: the same quality metric measured on the reference
            # topology, so a multi-node run shows what scaling cost in accuracy.
            if baseline.accuracy_metric and baseline.accuracy_value is not None:
                actual_quality = metrics.get(f"training.{baseline.accuracy_metric}")
                if actual_quality is not None:
                    metrics["training.scale_parity_accuracy_delta"] = actual_quality - baseline.accuracy_value
            parsed[host] = metrics
            # Ordered (step, loss) pairs for the loss-curve PNG. Kept off the
            # metric dict because it is an artifact input, not a gated metric.
            self.loss_series = [
                (int(p["step"]), float(p["loss"]))
                for p in (raw.get("loss_time_series") or [])
                if p.get("step") is not None and p.get("loss") is not None
            ]
            self.grad_norm_series = [
                (int(p["step"]), float(p["grad_norm"]))
                for p in (raw.get("loss_time_series") or [])
                if p.get("step") is not None and p.get("grad_norm") is not None
            ]
        return parsed

    def stop_training_processes(self):
        # Ownership is the run id every process of this launch carries in its
        # environment (see build_command), not anything on its command line: a child
        # that never receives ``--output`` is still ours, and an unrelated process that
        # merely reads this run's artifact is not.
        source = Path(__file__).with_name("stop_run.py").read_text()
        command = f"python3 -c {shlex.quote(source)} {shlex.quote(_RUN_ENV)} {shlex.quote(self.run_id)}"
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, f"stop PyTorch Vision processes for {self.sweep_name}")

    def _require_success(self, result, action):
        """Every host of this run must answer with a structured exit status of zero.

        A host that did not answer, a reply with no exit status, and a bare string
        are all failures. Checking only the hosts that answered would let one
        successful reply satisfy a two-node run.
        """
        if not result:
            raise RuntimeError(f"{action} returned no host results")
        missing = sorted(set(self.orch.hosts) - set(result))
        failures = {}
        for host, host_result in result.items():
            exit_code = host_result.get("exit_code") if isinstance(host_result, dict) else None
            if exit_code != 0:
                failures[host] = _output_text(host_result)[-1500:]
        if missing or failures:
            raise RuntimeError(f"{action} failed: missing={missing}, failures={failures}")
