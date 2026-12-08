"""Aorta execution and artifacts through the shared orchestrator.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import logging
import shlex
import shutil
import tarfile
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import yaml

from cvs.lib.benchmark.aorta import aorta_artifacts
from cvs.lib.utils.log_poller import LogPollTimeout, LogPoller
from cvs.lib import verify_lib

log = logging.getLogger(__name__)
_COMMAND_OK = "CVS_AORTA_COMMAND_OK"
_GPU_VISIBILITY_VARS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_GPU_PROBE_MARKER = "CVS_AORTA_GPU_PROBE="


def _text(result):
    """Normalize orchestrator text and detailed results."""
    return result if isinstance(result, str) else (result or {}).get("output", "")


def _device_entries(value):
    """Split a visibility list on commas, dropping blank entries."""
    return [entry.strip() for entry in str(value).split(",") if entry.strip()]


def visible_gpu_counts(env):
    """Count devices left by each set visibility variable, in runtime filter order.

    ROCR filters physical devices first. Numeric HIP and CUDA indices then select
    from that list. Empty and whitespace-only values are treated as unset.
    """
    lists = {name: entries for name in _GPU_VISIBILITY_VARS if name in env and (entries := _device_entries(env[name]))}
    rocr = lists.get("ROCR_VISIBLE_DEVICES")
    counts = {}
    for name, entries in lists.items():
        if name == "ROCR_VISIBLE_DEVICES" or rocr is None:
            counts[name] = len(entries)
        else:
            counts[name] = sum(1 for entry in entries if not (entry.isdigit() and int(entry) >= len(rocr)))
    return counts


def _expand_aliases(value, ancestors=frozenset()):
    """Return value with every dict and list rebuilt, so YAML aliases no longer share objects.

    Raises ValueError for a recursive alias, which has no finite expansion.
    """
    if not isinstance(value, (dict, list)):
        return value
    if id(value) in ancestors:
        raise ValueError("Aorta base config contains a recursive YAML alias")
    ancestors = ancestors | {id(value)}
    if isinstance(value, dict):
        return {key: _expand_aliases(item, ancestors) for key, item in value.items()}
    return [_expand_aliases(item, ancestors) for item in value]


class _ExpandingSafeDumper(yaml.SafeDumper):
    """SafeDumper that writes repeated objects in full instead of as anchors and aliases.

    Only safe for acyclic data; _expand_aliases rejects cycles first.
    """

    def ignore_aliases(self, data):
        return True


def overlay_training_overrides(base_text, overrides):
    """Apply dotted-key overrides to YAML, preserving the JSON value types.

    The result is a PyYAML round-trip: comments are dropped, and anchors, aliases and
    merge keys are expanded into independent copies, so an override changes only its
    own key path. Missing keys are added with a warning. Invalid YAML, recursive
    aliases, non-mapping paths, and empty key segments raise ValueError.
    """
    try:
        data = yaml.safe_load(base_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Cannot parse Aorta base config: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("Aorta base config must be a YAML mapping")

    data = _expand_aliases(data)
    for key, value in overrides.items():
        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError(f"Invalid training override key: {key!r}")
        node = data
        missing = False
        for segment in parts[:-1]:
            if segment not in node:
                node[segment] = {}
                missing = True
            if not isinstance(node[segment], dict):
                raise ValueError(f"Training override {key!r} crosses non-mapping value at {segment!r}")
            node = node[segment]
        if missing or parts[-1] not in node:
            log.warning("Aorta training override %s is not in the base config; adding it", key)
        node[parts[-1]] = value
    return yaml.dump(data, Dumper=_ExpandingSafeDumper, sort_keys=False, default_flow_style=False)


class AortaJob:
    """Run Aorta without owning container or transport lifetimes.

    The artifact accessors also satisfy the existing parsers' input protocol;
    execution does not depend on the legacy runner/result hierarchy. Duration
    is zero until benchmark execution starts.
    """

    _TRACE_FRESHNESS_SKEW_SECONDS = 60

    def __init__(self, orch, variant_config, node_vpc_ips=None):
        self.orch = orch
        self.config = variant_config
        self.hosts = list(orch.hosts)
        if not self.hosts:
            raise ValueError("Aorta requires at least one cluster node")
        self.head_node = self.hosts[0]
        self.node_vpc_ips = node_vpc_ips or {}
        self.mode = self.config.multi_node.master_launch_mode
        if self.mode == "auto":
            self.mode = "script" if len(self.hosts) == 1 else "torchrun"
        if self.mode == "script" and len(self.hosts) > 1:
            raise ValueError("master_launch_mode='script' requires one node; use auto or torchrun")
        multi_node = self.config.multi_node
        self.master_addr = multi_node.master_addr or self.node_vpc_ips.get(self.head_node) or self.head_node
        self.master_port = multi_node.master_port
        self.launch_env = {}
        self.run_id = uuid.uuid4().hex
        self.mount = PurePosixPath(self.config.container_mount_path)
        self.relative_work = PurePosixPath(".cvs-aorta") / self.run_id
        # aorta_path/mount is commonly a shared filesystem (NFS) mounted
        # identically on every host, not independent per-host storage -- a
        # shared relative path here would let one host's writes (scripts,
        # logs, pid files, trace archives) collide with another's.
        self.work_dirs = [self.mount / self.relative_work / f"node_{i}" for i in range(len(self.hosts))]
        self.output_dir = Path(self.config.output_dir).expanduser().absolute() / self.run_id
        self.artifacts = {}
        self.collection_errors = {}
        self.trace_trees = {}
        self.owners = {}
        self.launch_commands = []
        self.log_paths = []
        self.pid_paths = []
        self.phase_logs = {}
        self.prepared = False
        self.started = False
        self.start_time = None
        self.end_time = None
        self.trace_floors = {}
        self.kernel_start = {}
        self.render_gids = set()
        self.status = "pending"
        self.error_message = ""
        self._check_visible_devices()

    @property
    def succeeded(self):
        return self.status == "completed"

    @property
    def duration_seconds(self):
        if self.start_time is None:
            return 0
        return (self.end_time or time.time()) - self.start_time

    @property
    def ranks_per_node(self):
        """Ranks per node: nproc_per_node=0 selects gpus_per_node."""
        return self.config.multi_node.nproc_per_node or self.config.gpus_per_node

    def _workload_env(self):
        """Merge runtime, container and extra environment in workload precedence order."""
        return {
            **self.config.container.runtime.args.get("env", {}),
            **self.config.container.env,
            **self.config.multi_node.extra_env,
        }

    def _check_visible_devices(self):
        """Fail before remote work if configured visibility cannot support the ranks."""
        env = self._workload_env()
        counts = visible_gpu_counts(env)
        if not counts:
            return
        limit = min(counts.values())
        if limit >= self.ranks_per_node:
            return
        limiting = [name for name, count in counts.items() if count == limit]
        summary = ", ".join(f"{name}={str(env[name])!r} ({count})" for name, count in counts.items())
        raise ValueError(
            f"Aorta GPU visibility leaves {limit} GPU(s) per node, fewer than the {self.ranks_per_node} "
            f"configured ranks per node; limited by {', '.join(limiting)}. Set: {summary}"
        )

    def get_artifact(self, name):
        """Return a local parser artifact."""
        return self.artifacts.get(name)

    def _exec(self, command, hosts=None, on_host=False, timeout=60):
        """Run a checked command; blocking operations must override the short timeout."""
        hosts = self.hosts if hosts is None else hosts
        execute = self.orch.exec_on_host if on_host else self.orch.exec
        results = execute(command, hosts=hosts, timeout=timeout, detailed=True, print_console=False)
        failed = [host for host in hosts if (results or {}).get(host, {}).get("exit_code") != 0]
        if failed:
            detail = {host: _text((results or {}).get(host))[-2000:] for host in failed}
            raise RuntimeError(f"Aorta command failed on {failed}: {detail}")
        return {host: _text(results[host]) for host in hosts}

    def _exec_list(self, commands, timeout=60):
        # exec_cmd_list has no detailed-result option. A marker emitted only on
        # success distinguishes empty output from a failed or missing node.
        wrapped = [f"bash -c {shlex.quote(cmd)} && printf '\\n{_COMMAND_OK}\\n'" for cmd in commands]
        results = self.orch.exec_cmd_list(wrapped, timeout=timeout, print_console=False)
        failed = [host for host in self.hosts if not _text((results or {}).get(host)).rstrip().endswith(_COMMAND_OK)]
        if failed:
            detail = {host: _text((results or {}).get(host))[-2000:] for host in failed}
            raise RuntimeError(f"Aorta per-node command failed on {failed}: {detail}")
        return {host: _text(results[host]).rstrip()[: -len(_COMMAND_OK)].strip() for host in self.hosts}

    def prepare_hosts(self):
        """Record host identity, resolve device groups, and prepare the repository."""
        owners = self._exec("id -u && id -g && (getent group render | cut -d: -f3 || true)", on_host=True)
        render_gids = {}
        for host, output in owners.items():
            identity = output.split()
            uid, gid = identity[:2]
            self.owners[host] = f"{int(uid)}:{int(gid)}"
            if len(identity) > 2 and identity[2].isdigit():
                render_gids[host] = identity[2]
        self.render_gids = set(render_gids.values())
        path = PurePosixPath(self.config.aorta_path)
        if self.config.aorta_auto_clone:
            command = (
                f"mkdir -p {shlex.quote(str(path.parent))} && "
                f"if ! test -f {shlex.quote(str(path / self.config.base_config))}; then "
                f"git clone -- {shlex.quote(self.config.aorta_clone_url)} {shlex.quote(str(path))}; fi"
            )
            self._exec(command, on_host=True, timeout=600)
        else:
            self._exec(f"mkdir -p {shlex.quote(str(path))}", on_host=True)
        check = " && ".join(f"test -f {shlex.quote(str(path / entry))}" for entry in self._required_entry_points())
        self._exec(check, on_host=True, timeout=600)

    def container_groups(self):
        """Return configured groups plus host render GIDs for container launch."""
        configured = self.config.container.runtime.args.get("group_add", [])
        return list(dict.fromkeys(["video", *configured, *sorted(self.render_gids)]))

    def _required_entry_points(self):
        required = [self.config.base_config]
        if not self.config.skip_rccl_build:
            required.append(self.config.build_script)
        required.append(self.config.experiment_script if self.mode == "script" else self.config.multi_node.train_script)
        return required

    def clone_or_verify_aorta_repo(self):
        """Verify the selected entry points through the mounted repository."""
        command = " && ".join(
            f"test -f {shlex.quote(str(self.mount / entry))}" for entry in self._required_entry_points()
        )
        self._exec(command, timeout=600)

    def setup_distributed(self):
        """Verify torchrun and the explicitly configured RDMA devices."""
        command = "command -v torchrun"
        devices = self.config.container.runtime.args.get("devices", [])
        for device in devices:
            target = device.split(":")[1] if ":" in device else device
            if target.startswith("/dev/infiniband/"):
                command += f" && test -e {shlex.quote(target)}"
        self._exec(command)

    def _prepare_work_dirs(self):
        if self.prepared:
            return
        source = Path(aorta_artifacts.__file__).read_text()
        self._exec_list(
            [
                f"mkdir -p {shlex.quote(str(path))} && "
                f"printf %s {shlex.quote(source)} > {shlex.quote(str(path / 'artifacts.py'))}"
                for path in self.work_dirs
            ]
        )
        self.prepared = True

    def _build_base_env(self):
        env = dict(self.config.container.env)
        env.setdefault("NCCL_MAX_NCHANNELS", "112")
        env.setdefault("NCCL_MAX_P2P_NCHANNELS", "112")
        env.setdefault("NCCL_DEBUG", "VERSION")
        env.setdefault("TORCH_NCCL_HIGH_PRIORITY", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("RCCL_MSCCL_ENABLE", "0")
        env["rccl_path"] = self.config.rccl.build_path
        env["RCCL_CLONE_URL"] = self.config.rccl.clone_url
        env["RCCL_BRANCH"] = self.config.rccl.branch
        if self.config.training_overrides:
            tokens = " ".join(f"{key}={value}" for key, value in self.config.training_overrides.items())
            env["AORTA_OVERRIDE_ARGS"] = f"--override {tokens}"
        env.update({key: str(value) for key, value in self.config.multi_node.extra_env.items()})
        env.setdefault("TENSILE_STREAMK_MAX_CUS", str(256 - int(env["NCCL_MAX_NCHANNELS"])))
        return env

    def _write_effective_config(self):
        """Write the overridden base config to the head work dir and return its container path."""
        self._prepare_work_dirs()
        remote = PurePosixPath(self.config.aorta_path) / self.config.base_config
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.output_dir) as staging:
            downloaded = self.orch.download_file(
                str(remote), str(Path(staging) / "base_config.yaml"), hosts=[self.head_node]
            )
            if self.head_node not in (downloaded or {}):
                raise RuntimeError(f"Could not download Aorta base config {remote} from {self.head_node}")
            base_text = Path(downloaded[self.head_node]).read_text()
        text = overlay_training_overrides(base_text, self.config.training_overrides)
        target = self.work_dirs[0] / PurePosixPath(self.config.base_config).name
        self._exec(f"printf %s {shlex.quote(text)} > {shlex.quote(str(target))}", hosts=[self.head_node])
        local = self.output_dir / "effective_config.yaml"
        local.write_text(text)
        self.artifacts["effective_config"] = local
        log.info("Aorta script mode uses effective config %s with overrides %s", target, self.config.training_overrides)
        return target

    def _build_experiment_command(self, config_path):
        parts = ["bash", str(self.mount / self.config.experiment_script), str(config_path)]
        if self.config.training_overrides:
            parts += ["--override", *(f"{key}={value}" for key, value in self.config.training_overrides.items())]
        return shlex.join(parts)

    def _build_torchrun_command(self, node_rank, master_addr, master_port):
        mn = self.config.multi_node
        parts = [
            "torchrun",
            f"--nnodes={len(self.hosts)}",
            f"--node_rank={node_rank}",
            f"--nproc_per_node={self.ranks_per_node}",
            f"--master_addr={shlex.quote(master_addr)}",
            f"--master_port={master_port}",
            *mn.extra_torchrun_args,
            shlex.quote(str(self.mount / mn.train_script)),
            "--config",
            shlex.quote(str(self.mount / self.config.base_config)),
        ]
        if self.config.training_overrides:
            parts.append("--override")
            parts.extend(f"{key}={shlex.quote(str(value))}" for key, value in self.config.training_overrides.items())
        parts.extend(mn.extra_train_args)
        return "bash -lc " + shlex.quote(" ".join(parts))

    def _resolve_master_port(self):
        """Probe once on the first node when no port is configured, then reuse it."""
        if not self.master_port:
            snippet = "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
            output = self._exec(f"python3 -c {shlex.quote(snippet)}", hosts=[self.head_node])
            self.master_port = int(output[self.head_node].strip())
            if not 1024 <= self.master_port <= 65535:
                raise ValueError("Invalid rendezvous port returned by head node")
        return self.master_port

    def _launch_env(self):
        """Export script rank count as NPROC; torchrun receives --nproc_per_node."""
        return {"NPROC": str(self.ranks_per_node)} if self.mode == "script" else {}

    def verify_gpu_visibility(self):
        """Count GPUs PyTorch sees in each container, warning when a probe cannot run."""
        script_env = {**self.config.container.env, **self.config.multi_node.extra_env}
        exports = [
            f"export {key}={shlex.quote(str(script_env[key]))}" for key in _GPU_VISIBILITY_VARS if key in script_env
        ]
        snippet = (
            "import json, os, torch; "
            f"print({_GPU_PROBE_MARKER!r} + json.dumps({{'count': torch.cuda.device_count(), "
            f"'env': {{key: os.environ.get(key) for key in {_GPU_VISIBILITY_VARS!r}}}}}))"
        )
        command = " && ".join([*exports, f"python3 -c {shlex.quote(snippet)}"])
        results = self.orch.exec(command, hosts=self.hosts, timeout=300, detailed=True, print_console=False) or {}
        counts = {}
        envs = {}
        unverified = {}
        for host in self.hosts:
            result = results.get(host)
            output = _text(result)
            marker_lines = [
                line[len(_GPU_PROBE_MARKER) :] for line in output.splitlines() if line.startswith(_GPU_PROBE_MARKER)
            ]
            if result is None or (result or {}).get("exit_code") != 0 or not marker_lines:
                unverified[host] = output.strip()[-500:]
                continue
            try:
                data = json.loads(marker_lines[-1])
            except (json.JSONDecodeError, ValueError):
                unverified[host] = output.strip()[-500:]
                continue
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("count"), int)
                or isinstance(data["count"], bool)
                or not isinstance(data.get("env"), dict)
            ):
                unverified[host] = output.strip()[-500:]
                continue
            counts[host] = data["count"]
            envs[host] = {key: value for key, value in data["env"].items() if value is not None}
        if unverified:
            log.warning(
                "Could not verify GPU visibility inside the Aorta container on %s (needs python3 with torch); continuing: %s",
                sorted(unverified),
                unverified,
            )
        short = {host: count for host, count in counts.items() if count < self.ranks_per_node}
        if short:
            detail = "; ".join(
                f"{host}: {count} GPU(s), visibility {envs[host] or 'unset'}" for host, count in short.items()
            )
            raise RuntimeError(
                f"Aorta containers expose fewer GPUs than the {self.ranks_per_node} configured ranks per node: "
                f"{detail}. Check the image environment, container.env, multi_node.extra_env and container device flags"
            )
        if counts:
            log.info(
                "Aorta containers expose %s GPU(s) per node; %s ranks per node configured", counts, self.ranks_per_node
            )
        return counts

    def build_launch_cmd(self):
        """Resolve rendezvous on the first cluster node for either mode and build every rank's command."""
        self.launch_env = self._launch_env()
        self._resolve_master_port()
        log.info(
            "Aorta %s mode rendezvous %s:%s with %s ranks per node",
            self.mode,
            self.master_addr,
            self.master_port,
            self.ranks_per_node,
        )
        if self.mode == "script":
            config_path = self.mount / self.config.base_config
            # Launchers such as Aorta's launch_rocm.sh read only the YAML path and drop --override.
            if self.config.training_overrides:
                config_path = self._write_effective_config()
            self.launch_commands = [self._build_experiment_command(config_path)]
            return self.launch_commands
        self.launch_commands = [
            self._build_torchrun_command(rank, self.master_addr, self.master_port) for rank in range(len(self.hosts))
        ]
        return self.launch_commands

    def _start_phase(self, commands, label, launch_env=None):
        self._prepare_work_dirs()
        env = self._build_base_env()
        if launch_env and "NPROC" in launch_env:
            ranks = self.ranks_per_node
            if "NPROC" in env and str(env["NPROC"]) != str(ranks):
                log.warning(
                    "Aorta config sets NPROC=%s but %s ranks per node are configured; launching %s",
                    env["NPROC"],
                    ranks,
                    ranks,
                )
        env.update(launch_env or {})
        exports = [f"export {key}={shlex.quote(str(value))}" for key, value in env.items()]
        if "LD_LIBRARY_PATH" not in env:
            prefix = (
                f"{self.config.rccl.build_path}/build/release/:/opt/rocm/lib:/opt/rocm/lib64:"
                "/opt/openmpi/lib:/opt/rccl-tests/build:"
            )
            exports.append(f"export LD_LIBRARY_PATH={shlex.quote(prefix)}\"${{LD_LIBRARY_PATH:-}}\"")
        scripts = []
        self.log_paths = [str(path / f"{label}.log") for path in self.work_dirs]
        self.phase_logs[label] = list(self.log_paths)
        self.pid_paths = [str(path / f"{label}.pid") for path in self.work_dirs]
        rendezvous_exports = []
        if label == "benchmark":
            rendezvous_exports = [
                f"export MASTER_ADDR={shlex.quote(self.master_addr)}",
                f"export MASTER_PORT={self.master_port}",
            ]
        for rank, (path, command) in enumerate(zip(self.work_dirs, commands)):
            script = "\n".join(
                [
                    "#!/bin/bash",
                    "trap 'rc=$?; printf \"\\nCVS_AORTA_EXIT=%s\\n\" \"$rc\"' EXIT",
                    "set -e",
                    f"cd {shlex.quote(str(self.mount))}",
                    *exports,
                    f"export NODE_RANK={rank}",
                    *rendezvous_exports,
                    command,
                ]
            )
            scripts.append(f"printf %s {shlex.quote(script)} > {shlex.quote(str(path / (label + '.sh')))}")
        self._exec_list(scripts)
        self._exec_list(
            [
                f"nohup setsid bash {shlex.quote(str(path / (label + '.sh')))} "
                f"> {shlex.quote(self.log_paths[rank])} 2>&1 < /dev/null & "
                f"printf '%s\\n' \"$!\" > {shlex.quote(self.pid_paths[rank])}"
                for rank, path in enumerate(self.work_dirs)
            ]
        )

    def _phase_exit_codes(self):
        results = self._exec_list(
            [
                f"awk -F= '/^CVS_AORTA_EXIT=[0-9]+$/ {{code=$2}} END {{if (code != \"\") print code}}' "
                f"{shlex.quote(path)} 2>/dev/null"
                for path in self.log_paths
            ]
        )
        return {host: int(value) for host, value in results.items() if value.isdigit()}

    def _poll_phase(self):
        warned = set()
        last_codes = {}

        def is_complete():
            nonlocal last_codes
            try:
                codes = self._phase_exit_codes()
            except RuntimeError as exc:
                log.warning("Transient error scraping Aorta exit codes, will retry: %s", exc)
                return False
            last_codes = codes
            failed_now = {host for host, code in codes.items() if code != 0} - warned
            for host in failed_now:
                log.warning("Aorta command failed early on %s; waiting for remaining hosts", host)
            warned.update(failed_now)
            return len(codes) == len(self.hosts)

        try:
            LogPoller(
                self.orch,
                self.log_paths,
                is_complete=is_complete,
                timeout_s=self.config.timeout_seconds,
                error_label="Aorta",
                label="Aorta in progress",
                log=log,
            ).poll()
        except LogPollTimeout as exc:
            raise TimeoutError(str(exc)) from exc
        # is_complete() only returns True once every host has a recorded exit
        # code, so the codes it last observed are still the authoritative,
        # final result -- reuse them instead of re-scraping (which could hit
        # the same transient error this method has no retry policy for here).
        failed = {host: code for host, code in last_codes.items() if code != 0}
        if failed:
            raise RuntimeError(f"Aorta command failed on nodes: {failed}")

    def build_rccl(self):
        """Run the configured RCCL build script with bounded shared log polling."""
        if self.config.skip_rccl_build:
            return
        command = f"bash {shlex.quote(str(self.mount / self.config.build_script))}"
        try:
            self._start_phase([command] * len(self.hosts), "rccl")
            self._poll_phase()
        finally:
            try:
                self.stop_processes()
            except RuntimeError as exc:
                log.warning("Failed to stop RCCL build process groups: %s", exc)

    def start_job(self):
        """Launch all rank groups concurrently, recording node-local freshness floors."""
        if not self.launch_commands:
            raise RuntimeError("Call build_launch_cmd before start_job")
        # Each node's clock is read fresh, but the filesystem serving traces (e.g. NFS)
        # may lag behind it; subtract a bounded tolerance so a trace written moments
        # after this floor isn't rejected as stale, while still excluding prior runs.
        self.trace_floors = {
            host: float(value.strip()) - self._TRACE_FRESHNESS_SKEW_SECONDS
            for host, value in self._exec("date +%s.%N").items()
        }
        self.start_time = time.time()
        self.status = "running"
        self.started = True
        try:
            self._start_phase(self.launch_commands, "benchmark", launch_env=self.launch_env)
        except Exception as exc:
            self.status = "failed"
            self.error_message = str(exc)
            self.end_time = time.time()
            raise

    def poll_for_completion(self):
        """Wait for every rank group to exit successfully."""
        try:
            self._poll_phase()
            self.status = "completed"
        except TimeoutError as exc:
            self.status = "timeout"
            self.error_message = str(exc)
            raise
        except Exception as exc:
            self.status = "failed"
            self.error_message = str(exc)
            raise
        finally:
            self.end_time = time.time()

    def warn_on_rank_mismatch(self, parsed_ranks):
        """Warn when parsed ranks differ from the launch, making per-GPU metrics unreliable."""
        combined = self.mode == "torchrun" and self.config.multi_node.collect_traces
        expected = self.ranks_per_node * (len(self.hosts) if combined else 1)
        if parsed_ranks != expected:
            log.warning(
                "Aorta parsed %s ranks but expected %s (%s per node); per-GPU metrics are unreliable",
                parsed_ranks,
                expected,
                self.ranks_per_node,
            )

    def record_kernel_start(self):
        """Record each host's own clock before the GPU workload."""
        self.kernel_start = self._exec("date +'%a %b %e %H:%M:%S'", on_host=True)

    def _dmesg_exec(self, cmd, print_console=False):
        """Run a dmesg scan command, requiring every host to respond.

        A host silently absent from a non-detailed result (e.g. dropped from
        the transport's reachable set) would otherwise scan as "no errors
        found" instead of "scan failed" -- request detailed results and check
        the full expected host set before handing text to the verifier.
        print_console is accepted because verify_lib's kernel-log scanners pass it.
        """
        results = self.orch.exec_on_host(cmd, hosts=self.hosts, timeout=120, detailed=True, print_console=print_console)
        results = results or {}
        missing = [host for host in self.hosts if host not in results]
        failed = []
        for host in self.hosts:
            if host in missing:
                continue
            exit_code = results[host].get("exit_code")
            output = _text(results[host]).strip()
            # The verifier's command ends in egrep, which exits 1 when it
            # selects no lines. A quiet window is empty; a dmesg or sudo
            # failure includes stderr in the captured output.
            if exit_code == 0 or (exit_code == 1 and not output):
                continue
            failed.append(host)
        if missing or failed:
            raise RuntimeError(f"Dmesg scan incomplete: missing hosts {missing}, failed hosts {failed}")
        return {host: _text(results[host]) for host in self.hosts}

    def check_kernel_errors(self):
        """Scan the workload's kernel window through the shared verifier."""
        ends = self._exec("date +'%a %b %e %H:%M:%S'", on_host=True)
        handle = SimpleNamespace(exec=self._dmesg_exec)
        verify_lib.verify_dmesg_for_errors(handle, self.kernel_start, ends, till_end_flag=False)

    def _download_archive(self, host, rank, filename, destination):
        archive = self.work_dirs[rank] / filename
        remote = PurePosixPath(self.config.aorta_path) / archive.relative_to(self.mount)
        owner = self.owners.get(host)
        if owner:
            self._exec(f"chown {owner} {shlex.quote(str(archive))}", hosts=[host])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        downloaded = self.orch.download_file(str(remote), str(self.output_dir / f"{rank}-{filename}"), hosts=[host])
        if host not in downloaded:
            raise OSError(f"No artifact download returned for {host}")
        local_archive = Path(downloaded[host])
        try:
            # A corrupt transfer must not leave a partial node tree in the
            # combined directory that the parser would treat as usable data.
            with tempfile.TemporaryDirectory(dir=self.output_dir) as staging:
                staged = Path(staging) / "artifacts"
                aorta_artifacts.extract_artifacts(local_archive, staged)
                if staged.exists():
                    destination = Path(destination)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        shutil.rmtree(destination)
                    staged.replace(destination)
            self._exec(f"rm -f -- {shlex.quote(str(archive))}", hosts=[host])
        finally:
            local_archive.unlink(missing_ok=True)

    def collect_traces(self):
        """Download fresh per-node profiler trees, retaining surviving nodes on failure."""
        if not self.started:
            raise RuntimeError("Benchmark has not started")
        self._prepare_work_dirs()
        combined = self.mode == "torchrun" and self.config.multi_node.collect_traces
        root = self.output_dir / ("combined_traces" if combined else "traces")
        self.collection_errors = {}
        for rank, host in enumerate(self.hosts if combined else self.hosts[:1]):
            work = self.work_dirs[rank]
            destination = root / f"node_{rank}" if combined else root
            command = (
                f"python3 {shlex.quote(str(work / 'artifacts.py'))} traces {shlex.quote(str(self.mount))} "
                f"{shlex.quote(str(work / 'traces.tar.gz'))} --min-mtime {self.trace_floors[host]}"
                + ("" if combined else " --latest")
            )
            try:
                output = self._exec(command, hosts=[host], timeout=self.config.timeout_seconds)
                trees = json.loads(output[host])
                if not trees:
                    raise RuntimeError("No fresh torch_profiler files found")
                self._download_archive(host, rank, "traces.tar.gz", destination)
                self.trace_trees[host] = trees
                self.artifacts["torch_traces"] = root if combined else destination / trees[0]
            except (RuntimeError, OSError, ValueError, tarfile.TarError) as exc:
                self.collection_errors[host] = str(exc)
                log.warning("Trace collection failed on %s: %s", host, exc)
        return self.artifacts.get("torch_traces")

    def collect_logs(self):
        """Download each launched phase's logs through the shared transport."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for phase, paths in self.phase_logs.items():
            for rank, (host, path) in enumerate(zip(self.hosts, paths)):
                key = f"{phase}_log_node_{rank}"
                if key in self.artifacts:
                    continue
                remote = PurePosixPath(self.config.aorta_path) / PurePosixPath(path).relative_to(self.mount)
                try:
                    downloaded = self.orch.download_file(
                        str(remote), str(self.output_dir / f"{phase}-node-{rank}.log"), hosts=[host]
                    )
                    if host not in downloaded:
                        raise OSError(f"No log download returned for {host}")
                    self.artifacts[key] = Path(downloaded[host])
                    if phase == "benchmark":
                        self.artifacts.setdefault("training_log", self.artifacts[key])
                except (OSError, ValueError) as exc:
                    log.warning("Could not collect %s log from %s: %s", phase, host, exc)

    def run_analysis(self):
        """Run optional analysis on the head's original trace tree and download reports."""
        trees = self.trace_trees.get(self.head_node)
        if not trees:
            log.warning("No head-node traces available for optional analysis")
            return
        relative_output = PurePosixPath(trees[0]).parent
        output = self.mount / relative_output
        reports = output / "tracelens_analysis"
        work = self.work_dirs[0]
        analysis = self.config.analysis
        for enabled, script, artifact in (
            (analysis.enable_tracelens, analysis.tracelens_script, "tracelens_analysis"),
            (analysis.enable_gemm_analysis, analysis.gemm_script, "gemm_analysis"),
        ):
            if not enabled:
                continue
            try:
                command = f"cd {shlex.quote(str(self.mount))} && "
                if artifact == "tracelens_analysis":
                    command += "python3 -c 'import TraceLens' && "
                command += f"bash {shlex.quote(str(self.mount / script))} {shlex.quote(str(output))}"
                if analysis.skip_if_exists:
                    command = f"test -d {shlex.quote(str(reports))} || ( {command} )"
                self._exec(command, hosts=[self.head_node], timeout=self.config.timeout_seconds)
                archive = work / "reports.tar.gz"
                report_min_mtime = 0 if analysis.skip_if_exists else self.trace_floors[self.head_node]
                self._exec(
                    f"test -d {shlex.quote(str(reports))} && "
                    f"python3 {shlex.quote(str(work / 'artifacts.py'))} reports "
                    f"{shlex.quote(str(reports))} {shlex.quote(str(archive))} "
                    f"--min-mtime {report_min_mtime}",
                    hosts=[self.head_node],
                    timeout=self.config.timeout_seconds,
                )
                local_reports = self.output_dir / "analysis" / artifact
                self._download_archive(self.head_node, 0, "reports.tar.gz", local_reports)
                if local_reports.is_dir():
                    self.artifacts[artifact] = local_reports
            except (RuntimeError, OSError, ValueError, tarfile.TarError) as exc:
                log.warning("Optional %s failed; raw traces remain available: %s", artifact, exc)

    def stop_processes(self):
        """Stop only process groups launched by this job, including on polling failure."""
        if not self.pid_paths:
            return
        commands = []
        for path in self.pid_paths:
            commands.append(
                f"if test -f {shlex.quote(path)}; then pid=$(cat {shlex.quote(path)}); "
                # A malformed/empty pid must not skip this host's own cleanup, so
                # validation happens inline instead of an early `exit`: kill(2)
                # special-cases pid 0 ("every process in the caller's own process
                # group") and pid -1, i.e. our "-$pid" with pid=1, ("every process
                # the caller may signal") -- both values must be rejected before
                # kill ever sees them, not just trusted to no-op.
                'case "$pid" in ""|*[!0-9]*) pid="";; esac; '
                'if [ -n "$pid" ] && [ "$pid" -gt 1 ] 2>/dev/null; then '
                'kill -TERM -- -"$pid" 2>/dev/null || true; '
                'kill -KILL -- -"$pid" 2>/dev/null || true; '
                "fi; "
                f"rm -f {shlex.quote(path)}; fi"
            )
        self._exec_list(commands)
        self.pid_paths = []

    def teardown(self):
        """Restore repository ownership; container teardown belongs to the fixture."""
        errors = []
        try:
            self.stop_processes()
        except RuntimeError as exc:
            errors.append(str(exc))
        try:
            self.collect_logs()
        except (OSError, ValueError) as exc:
            errors.append(f"Log collection failed: {exc}")
        if self.owners:
            commands = [
                (f"chown -R {self.owners[host]} {shlex.quote(str(self.mount))}" if host in self.owners else "true")
                for host in self.hosts
            ]
            try:
                self._exec_list(commands, timeout=120)
            except RuntimeError as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("; ".join(errors))
