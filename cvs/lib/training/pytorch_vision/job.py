"""Container-orchestrated PyTorch Vision training job."""

import base64
import gzip
import json
import re
import shlex
import time
import uuid
from pathlib import Path

from cvs.lib import globals


log = globals.log

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Printed by benchmark once warmup ends, and with the metrics on success.
WARMUP_OK = "PYTORCH_VISION_WARMUP_OK"
# The benchmark prints ``PYTORCH_VISION_OK <json>``; the trailing space is part of
# the marker and separates it from the payload, so keep it.
RUN_OK = "PYTORCH_VISION_OK "
# Fragment of the kernel-log scan command that verify_lib issues (``_DMESG_ISO_CMD``
# in cvs/lib/verify_lib.py). _BoundedHostHandle recognises the scan by it, so a
# change to that command must change this too; test_job checks the two still match.
_DMESG_SCAN = "dmesg --time-format iso -x"


def _normalized_hardware_name(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def _output_text(result):
    if isinstance(result, dict):
        return result.get("output") or result.get("stdout") or ""
    return str(result or "")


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

        source = Path(__file__).with_name("benchmark.py").read_bytes()
        encoded = base64.b64encode(gzip.compress(source, compresslevel=9)).decode("ascii")
        write = f"printf %s {shlex.quote(encoded)} | base64 -d | gzip -d > {shlex.quote(self.benchmark_path)}"
        # mkdir without -p fails when the directory exists, so a second job can
        # never write into one it does not own.
        command = (
            f"mkdir -p {shlex.quote(self.output_dir)} && mkdir -m 700 {shlex.quote(self.stage_dir)} && "
            f"printf %s {shlex.quote(self._stage_token)} > {shlex.quote(self._owner_file)} && {write}"
        )
        result = self.orch.exec(command, timeout=30, detailed=True, print_console=False)
        self._require_success(result, "stage PyTorch Vision benchmark.py")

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
        self._require_success(result, "remove staged PyTorch Vision script")

    def verify_environment(self):
        hosts = self.orch.hosts
        if self.variant.training.distributed:
            if len(hosts) < 2:
                raise RuntimeError(f"{self.workload} distributed requires 2+ nodes, received {len(hosts)}")
            self.prepare_host_verbs()
        elif len(hosts) != 1:
            raise RuntimeError(f"{self.workload} single-node requires exactly one node, received {len(hosts)}")

        probe = "python3 -c " + shlex.quote(
            "import json, torch, torchvision; "
            "p=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]; "
            "print('PYTORCH_VISION_ENV ' + json.dumps({"
            "'torch': torch.__version__, 'torchvision': torchvision.__version__, "
            "'hip': torch.version.hip, 'cuda': torch.cuda.is_available(), "
            "'gpus': torch.cuda.device_count(), 'devices': [x.name for x in p], "
            "'architectures': [getattr(x, 'gcnArchName', '') for x in p]}))"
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

    def prepare_host_verbs(self):
        """Install the host Thor2 verbs stack and open every configured rail.

        The container's libibverbs is older than the TW kernel. Bind-mounting
        only the Broadcom provider then segfaults inside that library, so the
        host libibverbs (mounted at ``/opt/cvs-host/libibverbs.so.1``) is
        copied over the container copy before any collective starts.
        """
        hca = str(self.variant.training.env_vars.get("NCCL_IB_HCA", "")).strip()
        names = [part.strip() for part in hca.split(",") if part.strip()]
        if not names or any(not re.fullmatch(r"(?:rdma|bnxt_re)\d+", name) for name in names):
            raise RuntimeError(
                "distributed PyTorch Vision requires NCCL_IB_HCA to name the 400G rails "
                f"(rdma0 through rdma7 on TW nodes); got {hca!r}"
            )
        script = r"""
import ctypes, os, shutil
src = "/opt/cvs-host/libibverbs.so.1"
if not os.path.isfile(src) or os.path.getsize(src) == 0:
    raise SystemExit("host libibverbs is not mounted at /opt/cvs-host/libibverbs.so.1")
seen = set()
src_real = os.path.realpath(src)
for link in ("/usr/lib/x86_64-linux-gnu/libibverbs.so.1", "/lib/x86_64-linux-gnu/libibverbs.so.1"):
    if not os.path.lexists(link):
        continue
    target = os.path.realpath(link)
    if target in seen or target == src_real:
        continue
    seen.add(target)
    shutil.copyfile(src, target)
expected = [name for name in os.environ["NCCL_IB_HCA"].split(",") if name]
lib = ctypes.CDLL("libibverbs.so.1")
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
    context = lib.ibv_open_device(devices[index])
    if not context:
        raise SystemExit(f"ibv_open_device failed for {name}")
    lib.ibv_close_device(context)
    opened.append(name)
missing = [name for name in expected if name not in opened]
if missing:
    raise SystemExit(f"400G rails not open: {missing}; opened {sorted(opened)}")
print("RDMA_RAILS " + " ".join(sorted(opened)))
"""
        command = "export NCCL_IB_HCA=" + shlex.quote(",".join(names)) + "; python3 -c " + shlex.quote(script)
        result = self.orch.exec(command, timeout=60, detailed=True, print_console=False)
        self._require_success(result, "prepare host verbs for the 400G rails")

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
