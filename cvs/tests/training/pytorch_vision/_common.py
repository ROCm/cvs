"""Shared stage implementations for the PyTorch Vision training suites.

Both ``pytorch_vision_single`` and ``pytorch_vision_distributed`` are thin
skeletons that declare the report rows and delegate here, so single-node and
multi-node runs execute identical logic and differ only in topology. This
module is a helper, not a runnable suite.
"""

import copy
from collections import defaultdict

import random
import statistics
import time

import pytest

from cvs.lib import globals
from cvs.lib.support_matrix.support_matrix_lib import run_support_matrix_gate
from cvs.lib.training.pytorch_vision import staging as staging_lib
from cvs.lib.training.pytorch_vision.job import image_ids, PyTorchVisionJob
from cvs.lib.training.pytorch_vision.utils.metrics import (
    METRIC_UNITS,
    gradient_accumulation_overhead_pct,
    required_metrics_for_run,
    series_relative_delta_pct,
    throughput_overhead_pct,
)


log = globals.log


def run_scoped_container(container, run_id):
    """Container spec whose per-run name carries this run's id.

    The Docker runtime force-removes a container that already has the
    configured name, so two overlapping runs of one config would otherwise
    terminate each other. A persistent container keeps its configured name, which
    is how later runs find it.
    """
    if container.get("lifetime", "per_run") != "per_run":
        return container
    scoped = copy.deepcopy(container)
    scoped["name"] = f"{scoped.get('name') or 'cvs_pytorch_vision'}-{run_id}"
    return scoped


def _mode(variant_config):
    """ "distributed" or "single" - used in report titles and artifact names."""
    return "distributed" if variant_config.training.distributed else "single"


def _ga_group(sweep, gpus_per_node):
    return (
        sweep.model,
        sweep.backend,
        sweep.precision,
        sweep.image_size,
        sweep.batch_size * sweep.gradient_accumulation_steps * gpus_per_node,
        sweep.data_mode,
        sweep.rocal_device,
        sweep.augmentation,
    )


def _comparisons_for(variant_config, sweep_name):
    """Baseline-dependent metrics this sweep must produce because its baseline is enabled."""
    training = variant_config.training
    group = _ga_group(variant_config.sweep(sweep_name), training.gpus_per_node)
    has_baseline = any(
        other.gradient_accumulation_steps == 1 and _ga_group(other, training.gpus_per_node) == group
        for other in training.enabled_sweeps()
    )
    return {"gradient_accumulation_overhead_pct"} if has_baseline else set()


def _refresh_ga_overhead(variant_config, training_results):
    sweeps = variant_config.training.enabled_sweeps()
    baselines = {
        _ga_group(sweep, variant_config.training.gpus_per_node): sweep
        for sweep in sweeps
        if sweep.gradient_accumulation_steps == 1 and sweep.name in training_results
    }
    for sweep in sweeps:
        if sweep.name not in training_results:
            continue
        baseline = baselines.get(_ga_group(sweep, variant_config.training.gpus_per_node))
        if baseline is None:
            continue
        for host, actuals in training_results[sweep.name].items():
            baseline_actuals = training_results[baseline.name].get(host)
            if baseline_actuals is None:
                continue
            actuals["training.gradient_accumulation_overhead_pct"] = gradient_accumulation_overhead_pct(
                baseline_actuals["training.step_time_mean_ms"],
                actuals["training.step_time_mean_ms"],
            )


def _precision_group(sweep):
    return (
        sweep.model,
        sweep.backend,
        sweep.image_size,
        sweep.batch_size,
        sweep.gradient_accumulation_steps,
        sweep.data_mode,
        sweep.rocal_device,
        sweep.augmentation,
    )


def _refresh_precision_parity(variant_config, training_results, loss_series, grad_norm_series):
    """Compare each reduced-precision sweep's per-step loss and gradient norm
    against the FP32 sweep that saw the same data from the same weights."""
    sweeps = variant_config.training.enabled_sweeps()
    references = {
        _precision_group(sweep): sweep
        for sweep in sweeps
        if sweep.precision == "FP32" and sweep.name in training_results
    }
    for sweep in sweeps:
        if sweep.precision == "FP32" or sweep.name not in training_results:
            continue
        reference = references.get(_precision_group(sweep))
        if reference is None:
            continue
        pairs = (
            ("training.precision_parity_loss_delta_pct", loss_series),
            ("training.precision_parity_grad_norm_delta_pct", grad_norm_series),
        )
        for actuals in training_results[sweep.name].values():
            for name, series in pairs:
                if series.get(sweep.name) and series.get(reference.name):
                    actuals[name] = series_relative_delta_pct(series[reference.name], series[sweep.name])


def _pipeline_group(sweep):
    return (
        sweep.model,
        sweep.backend,
        sweep.precision,
        sweep.image_size,
        sweep.batch_size,
        sweep.gradient_accumulation_steps,
    )


def _refresh_pipeline_overheads(variant_config, training_results):
    sweeps = variant_config.training.enabled_sweeps()
    baselines = {
        _pipeline_group(sweep): sweep
        for sweep in sweeps
        if sweep.data_mode == "rocal"
        and sweep.rocal_device == "gpu"
        and sweep.augmentation == "standard"
        and sweep.name in training_results
    }
    for sweep in sweeps:
        if sweep.name not in training_results or sweep.data_mode != "rocal":
            continue
        baseline = baselines.get(_pipeline_group(sweep))
        if baseline is None:
            continue
        for host, actuals in training_results[sweep.name].items():
            baseline_actuals = training_results[baseline.name].get(host)
            if baseline_actuals is None:
                continue
            baseline_ips = baseline_actuals.get("training.data_loader_images_per_sec")
            candidate_ips = actuals.get("training.data_loader_images_per_sec")
            # A missing reading is that sweep's own failure, recorded where it ran;
            # a peer that has the reading is still judged.
            if baseline_ips is None or candidate_ips is None:
                continue
            if sweep.rocal_device == "gpu" and sweep.augmentation in {"standard", "heavy"}:
                actuals["training.augmentation_overhead_pct"] = throughput_overhead_pct(
                    baseline_ips,
                    candidate_ips,
                )
            if sweep.augmentation == "standard" and sweep.rocal_device in {"gpu", "cpu"}:
                actuals["training.rocal_cpu_overhead_pct"] = throughput_overhead_pct(
                    baseline_ips,
                    candidate_ips,
                )


def stage_dataset(orch, variant_config, lifecycle, request):
    staging = variant_config.training.dataset_staging
    if not staging.enabled:
        pytest.skip("training.dataset_staging is not enabled")
    start = time.monotonic()
    try:
        summaries = staging_lib.stage_dataset(orch.all, orch.hosts, staging)
    except Exception:
        lifecycle.failed = True
        raise
    lifecycle.record(request.node.nodeid, "dataset_staging", time.monotonic() - start)
    for host, summary in sorted(summaries.items()):
        log.info("%s: %s", host, summary)


def launch_container(orch, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    start = time.monotonic()
    if not orch.setup_containers():
        lifecycle.failed = True
        pytest.fail(f"failed to launch container {name}")
    lifecycle.record(request.node.nodeid, "container_launch", time.monotonic() - start)
    if not orch.verify_containers_running(name):
        lifecycle.failed = True
        pytest.fail(f"container {name} is not running after launch")
    # Read after launch so an image pulled by the launch is already local.
    lifecycle.image_ids = image_ids(orch, orch.container_config["image"])


def support_matrix_gate(orch, variant_config, lifecycle, request):
    """Stop early when an enabled sweep's model or precision is unsupported on the
    detected GPU arch or ROCm version. Runs right after container launch so ROCm is
    read inside the container. Enforcement is controlled by CVS_SUPPORT_MATRIX_GATE
    (see cvs/lib/support_matrix/README.md)."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    start = time.monotonic()
    precisions_by_model = {}
    for sweep in variant_config.training.enabled_sweeps():
        precisions_by_model.setdefault(sweep.model, set()).add(str(sweep.precision).lower())
    violations = []
    for model, precisions in sorted(precisions_by_model.items()):
        result = run_support_matrix_gate("training", "pytorch_vision", model, {"precision": sorted(precisions)}, orch)
        if not result.passed:
            violations.extend(f"{model}: {violation}" for violation in result.violations)
    lifecycle.record(request.node.nodeid, "support_matrix_gate", time.monotonic() - start)
    if violations:
        lifecycle.failed = True
        pytest.fail("support matrix gate blocked this run: " + "; ".join(violations))


def verify_environment(orch, variant_config, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    sweep_name = variant_config.training.enabled_sweeps()[0].name
    job = PyTorchVisionJob(orch, variant_config, sweep_name)
    start = time.monotonic()
    try:
        summary = job.verify_environment()
    except Exception:
        lifecycle.failed = True
        raise
    lifecycle.record(request.node.nodeid, "environment_verification", time.monotonic() - start)
    log.info("PyTorch Vision environment: %s", summary)


def _run_sweep_once(orch, variant_config, sweep_name):
    """Run one sweep end to end and return the job, its per-host metrics, and
    any dmesg errors seen during the run."""
    job = PyTorchVisionJob(orch, variant_config, sweep_name)
    globals.error_list = []
    try:
        job.stage_benchmark()
        job.run_benchmark()
        job.verify_training_log()
        host_results = job.parse_results()
    finally:
        try:
            if job.training_start_time:
                job.scan_dmesg_for_errors()
        finally:
            try:
                job.stop_training_processes()
            finally:
                # The script lives in a directory only this job owns, so a
                # reused container is left as this job found it. A failed
                # removal is logged so it cannot hide the run's own error.
                try:
                    job.remove_staged_files()
                except RuntimeError as exc:
                    log.warning("staged script was not removed: %s", exc)
    return job, host_results, list(globals.error_list)


# A repeat that fails a check must fail the sweep, and peak memory is the
# largest any repeat needed; only throughput and timing take the median.
_WORST_CASE_MAX = {
    "peak_memory_allocated_gb",
    "peak_memory_reserved_gb",
    "peak_memory_used_gb",
    "checkpoint_loss_delta",
    "checkpoint_resume_model_max_abs_delta",
    "checkpoint_resume_optimizer_max_abs_delta",
}


def _aggregate_metric(metric, values):
    name = metric.removeprefix("training.")
    if METRIC_UNITS.get(name) == "bool":
        return min(values)
    if name in _WORST_CASE_MAX:
        return max(values)
    return statistics.median(values)


# Evidence that only counts if every repeat produced it: one repeat reaching the target
# says nothing about one that did not, so a median or a stray copy must not stand in.
_EVERY_REPEAT = ("training.steps_to_target", "training.time_to_target_seconds")


def _missing_convergence_evidence(host_results):
    """Whether a repeat's first host lacks the evidence the convergence stage requires."""
    actuals = next(iter(host_results.values()), None) or {}
    return any(key not in actuals for key in _EVERY_REPEAT)


def _is_record_only(spec):
    return isinstance(spec, dict) and spec.get("kind") == "info"


# Readings computed from several sweeps after they have run (an overhead against a baseline
# sweep, a parity delta against the FP32 sweep). A single run cannot report them, so the
# per-run check leaves them out; the metric stage fails a gated one that was never produced.
_DERIVED_READINGS = frozenset(
    {
        "training.gradient_accumulation_overhead_pct",
        "training.augmentation_overhead_pct",
        "training.rocal_cpu_overhead_pct",
        "training.precision_parity_loss_delta_pct",
        "training.precision_parity_grad_norm_delta_pct",
    }
)


def _reported_readings(host_results):
    reported = set()
    for actuals in host_results.values():
        reported.update(actuals or {})
    return reported


def _gated_readings(variant_config, sweep_name):
    """The cell's non-``info`` threshold specs, minus the readings derived from other sweeps."""
    return {
        name
        for name, spec in (variant_config.thresholds.get(sweep_name) or {}).items()
        if not _is_record_only(spec) and name not in _DERIVED_READINGS
    }


def _missing_gated_readings(variant_config, sweep_name, host_results):
    """Explicitly gated readings that no host reported in this run.

    A host that does not report a reading (rank zero alone measures energy, for example)
    is not a failure; only a reading that no host reported is.
    """
    return sorted(_gated_readings(variant_config, sweep_name) - _reported_readings(host_results))


def _missing_required_readings(variant_config, sweep_name, host_results):
    """Readings a single repeat must report: the explicitly gated ones and the raw metrics
    ``required_metrics_for_run`` demands of this sweep (loader throughput, evaluation,
    quality, energy). The cross-sweep derived readings stay out; they only exist once
    every sweep has run, and the metric stage fails a gated one that was never produced.
    """
    training = variant_config.training
    required = {
        f"training.{name}"
        for name in required_metrics_for_run(
            training.run_mode,
            variant_config.sweep(sweep_name).data_mode,
            training.codecarbon.required,
            _comparisons_for(variant_config, sweep_name),
        )
    }
    needed = (required | _gated_readings(variant_config, sweep_name)) - _DERIVED_READINGS
    return sorted(needed - _reported_readings(host_results))


def _aggregate_repeats(repeats):
    """Combine each metric per host across repeats of the same sweep.

    Sweeps read the same shards back to back, so a sweep's position in the run
    decides how much of its input is already in the page cache. Repeating the
    sweeps in a reshuffled order each round and taking the median throughput
    keeps that from being attributed to the configuration under test.
    """
    hosts = set()
    for run in repeats:
        hosts.update(run)
    merged = {}
    for host in hosts:
        values = defaultdict(list)
        for run in repeats:
            for metric, value in (run.get(host) or {}).items():
                # bool is a subclass of int, so it is tested first: a verdict flag keeps
                # its value (the last repeat's) instead of being averaged as 0.0 or 1.0.
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    values[metric].append(value)
                else:
                    values[metric].append(float(value))
        host_metrics = {}
        reporting = sum(1 for run in repeats if run.get(host))
        for metric, collected in values.items():
            if metric in _EVERY_REPEAT and len(collected) < reporting:
                continue
            numeric = [v for v in collected if isinstance(v, float)]
            host_metrics[metric] = _aggregate_metric(metric, numeric) if numeric else collected[-1]
        merged[host] = host_metrics
    return merged


def _execute_sweeps_with_repeats(orch, variant_config, training_results, loss_series, lifecycle):
    """Run every enabled sweep ``sweep_repeats`` times, reshuffling each round.

    A sweep whose run raises is recorded in ``failures`` and dropped from later
    rounds, and the other sweeps carry on, so one broken sweep neither stops
    the schedule nor gets blamed on another sweep's row.
    """
    training = variant_config.training
    failures = lifecycle.sweep_failures
    names = [sweep.name for sweep in training.enabled_sweeps()]
    rng = random.Random(training.sweep_order_seed)  # nosec B311 # sampling and shuffling, not security
    collected = {name: [] for name in names}
    last_loss = {}
    last_grad_norm = {}
    stopped = set()
    startup_retries = 0
    for round_index in range(training.sweep_repeats):
        order = list(names)
        rng.shuffle(order)
        for name in order:
            if name in stopped:
                continue
            try:
                job, host_results, errors = _run_sweep_once(orch, variant_config, name)
            except Exception as exc:
                log.exception("%s failed in round %d", name, round_index + 1)
                failures[name] = f"round {round_index + 1}: {type(exc).__name__}: {exc}"
                stopped.add(name)
                continue
            collected[name].append(host_results)
            if training.convergence.enabled and _missing_convergence_evidence(host_results):
                failures.setdefault(name, f"round {round_index + 1}: configured convergence target was not reached")
            last_loss[name] = job.loss_series
            last_grad_norm[name] = job.grad_norm_series
            startup_retries += job.startup_retries_used
            if errors:
                failures.setdefault(
                    name, f"round {round_index + 1}: dmesg verification found errors: " + "; ".join(errors)
                )
            # Checked per repeat, before aggregation: a median over the repeats that happened
            # to report a required or gated reading would otherwise pass as if every repeat had.
            missing = _missing_required_readings(variant_config, name, host_results)
            if missing:
                failures.setdefault(name, f"round {round_index + 1}: missing required readings {missing}")
                stopped.add(name)
    for name in names:
        if name in stopped:
            # real_data_smoke may have published this sweep's numbers already.
            # A failed repeat must not leave them looking like its measurement.
            training_results.pop(name, None)
            loss_series.pop(name, None)
            lifecycle.grad_norm_series.pop(name, None)
            continue
        if not collected[name]:
            continue
        training_results[name] = _aggregate_repeats(collected[name])
        loss_series[name] = last_loss[name]
        lifecycle.grad_norm_series[name] = last_grad_norm[name]
    _refresh_ga_overhead(variant_config, training_results)
    _refresh_pipeline_overheads(variant_config, training_results)
    _refresh_precision_parity(variant_config, training_results, loss_series, lifecycle.grad_norm_series)
    return startup_retries


def _execute_sweep(orch, variant_config, sweep_name, training_results, loss_series, lifecycle):
    job, host_results, errors = _run_sweep_once(orch, variant_config, sweep_name)
    training_results[sweep_name] = host_results
    loss_series[sweep_name] = job.loss_series
    lifecycle.grad_norm_series[sweep_name] = job.grad_norm_series
    _refresh_ga_overhead(variant_config, training_results)
    _refresh_pipeline_overheads(variant_config, training_results)
    _refresh_precision_parity(variant_config, training_results, loss_series, lifecycle.grad_norm_series)
    missing = _missing_gated_readings(variant_config, sweep_name, host_results)
    if missing:
        pytest.fail(f"{sweep_name} is missing gated readings: {missing}")
    if errors:
        pytest.fail("dmesg verification found errors: " + "; ".join(errors))
    return job


def real_data_smoke(
    orch,
    variant_config,
    sweep_name,
    training_results,
    loss_series,
    lifecycle,
    request,
):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    sweep = variant_config.sweep(sweep_name)
    if variant_config.training.run_mode != "smoke" or sweep.data_mode != "rocal":
        pytest.skip("real-data smoke stage applies to rocAL smoke profiles")
    start = time.monotonic()
    job = _execute_sweep(orch, variant_config, sweep_name, training_results, loss_series, lifecycle)
    lifecycle.record(request.node.nodeid, "real_data_smoke", time.monotonic() - start)
    _record_startup_retries(lifecycle, request, job.startup_retries_used)


def _record_startup_retries(lifecycle, request, count):
    """Relaunches after a failed NCCL start stay visible in the report."""
    if count:
        lifecycle.record(request.node.nodeid, "startup_retries", count, unit="launches")


def training(  # noqa: PLR0913
    orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request
):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    start = time.monotonic()
    startup_retries = 0
    if variant_config.training.sweep_repeats > 1:
        # Repeats are scheduled across all sweeps rather than per sweep, so
        # every sweep takes a turn in each cache state. The schedule runs once;
        # later sweep rows read its results and failures.
        if not lifecycle.repeat_schedule_done:
            lifecycle.repeat_schedule_done = True
            startup_retries = _execute_sweeps_with_repeats(
                orch, variant_config, training_results, loss_series, lifecycle
            )
    elif sweep_name not in training_results:
        job = _execute_sweep(orch, variant_config, sweep_name, training_results, loss_series, lifecycle)
        startup_retries = job.startup_retries_used
    lifecycle.record(request.node.nodeid, "training", time.monotonic() - start)
    _record_startup_retries(lifecycle, request, startup_retries)
    if sweep_name in lifecycle.sweep_failures:
        pytest.fail(f"{sweep_name} failed: {lifecycle.sweep_failures[sweep_name]}")


def rocal_overhead_comparisons(variant_config, training_results):
    sweeps = variant_config.training.enabled_sweeps()
    _refresh_pipeline_overheads(variant_config, training_results)
    for sweep in sweeps:
        if sweep.name not in training_results or sweep.data_mode != "rocal":
            continue
        _host, actuals = next(iter(training_results[sweep.name].items()))
        if sweep.rocal_device == "gpu" and sweep.augmentation == "heavy":
            if "training.augmentation_overhead_pct" not in actuals:
                pytest.fail(f"{sweep.name} has no matching GPU-standard augmentation baseline")
        if sweep.rocal_device == "cpu" and sweep.augmentation == "standard":
            if "training.rocal_cpu_overhead_pct" not in actuals:
                pytest.fail(f"{sweep.name} has no matching GPU-standard rocAL baseline")


_STATUS_COLORS = {"PASS": "#137333", "FAIL": "#c5221f", "RECORD": "#5f6368"}  # nosec B105 # path or label, not a credential
