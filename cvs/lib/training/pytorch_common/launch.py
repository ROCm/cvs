"""Launch, startup retry and telemetry shared by the PyTorch training jobs.

A job class mixes in ``StartupRetryLaunch`` and supplies ``build_command``, ``num_nodes``,
``log_path``, ``stop_training_processes`` and ``_require_success``, plus the marker and
name constants below. Both PyTorch jobs relaunch a start that fails before warmup ends,
so the retry loop, its per-attempt GPU poller and kernel-log scan live in one place.
"""

import shlex
import time

from cvs.lib import globals
from cvs.lib.training.pytorch_common.host import (
    BoundedHostHandle,
    output_text,
    reporting_exit_status,
    with_exit_status,
)
from cvs.lib.utils.gpu import agg_readings, start_gpu_poller, stop_and_collect_gpu_poller


log = globals.log


class StartupRetryLaunch:
    """Launch a sweep cell, relaunching a start that fails before the measured window."""

    # Name used in log and error text, such as "PyTorch Vision".
    PRODUCT = ""
    # Printed by rank 0 as the measured window opens, and with the result on success.
    WARMUP_MARKER = ""
    RUN_MARKER = ""

    def run_benchmark(self):
        training = self.variant.training
        if not training.enabled:
            raise RuntimeError(f"this {self.PRODUCT} profile is disabled")
        retries = training.startup_retries
        scan_dmesg = getattr(training, "verify_dmesg", True)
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
                if scan_dmesg:
                    self._open_dmesg_window(attempt + 1)
                # Every node is polled so a distributed run reports the busiest GPU in
                # the cluster. 5 s keeps an 8-hour run to a few thousand amd-smi reads
                # on nodes that are being measured.
                poller = start_gpu_poller(
                    self.orch,
                    self._poller_id(attempt + 1),
                    poll_interval_s=5.0,
                    nodes=list(self.orch.hosts) if training.distributed else None,
                    hard_cap_s=training.timeout_s + 120,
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
        self._require_success(result, f"run {self.PRODUCT} sweep {self.sweep_name}")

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
            self._require_success(result, f"run {self.PRODUCT} sweep {self.sweep_name}")
        except RuntimeError as exc:
            return exc
        return None

    def _launch(self):
        timeout = self.variant.training.timeout_s + 60
        if self.variant.training.distributed:
            # cmd_list[i] runs on hosts[i], which is the only way each node
            # can receive its own --node-rank.
            result = self.orch.exec_cmd_list(
                [reporting_exit_status(self.build_command(node_rank=i)) for i in range(self.num_nodes)],
                timeout=timeout,
            )
            return {host: with_exit_status(output) for host, output in (result or {}).items()}
        return self.orch.exec(self.build_command(), timeout=timeout, detailed=True)

    @classmethod
    def _failed_before_measuring(cls, result):
        """True when the launch ended before the measured window began.

        Warmup is where FSDP and the HF Trainer create their remaining
        communicators, and the libdrm_amdgpu segfault that breaks NCCL starts
        lands there too. Rank 0 prints the warmup marker as the measured window opens,
        so a failure inside that window is never relaunched.
        """
        outputs = [output_text(host_result) for host_result in (result or {}).values()]
        return bool(outputs) and not any(cls.WARMUP_MARKER in text or cls.RUN_MARKER in text for text in outputs)

    def _keep_failed_start(self, attempt):
        """Stop leftover ranks, scan the failed attempt's kernel log and keep its logs for the report."""
        self.stop_training_processes()
        # The next attempt opens a new window; scanning this one now keeps a GPU
        # error from the failed start from disappearing behind a successful relaunch.
        # Errors are recorded through the shared test-failure list, and the findings
        # stay on the job for the report.
        if self._dmesg_window is not None:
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
        label = f"{self.PRODUCT} {self.sweep_name} {self.run_id} attempt {attempt}"
        handle = getattr(self.orch, "all", None)
        if handle is None or not hasattr(handle, "exec"):
            raise RuntimeError("container orchestrator does not expose a host execution handle")
        self._dmesg_window = DmesgWindow(BoundedHostHandle(handle, self.orch.hosts), label, use_markers=True)
        self._dmesg_window.open()
        self.training_start_time = self._dmesg_window.start_time

    def scan_dmesg_for_errors(self):
        if not getattr(self.variant.training, "verify_dmesg", True):
            return
        if self._dmesg_window is None:
            raise RuntimeError("cannot verify dmesg without a training start marker")
        self._dmesg_window.close_and_scan()
