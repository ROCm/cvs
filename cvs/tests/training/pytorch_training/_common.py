"""Shared stage implementations for the PyTorch Training (LLM) suites.

Both ``pytorch_training_single`` and ``pytorch_training_distributed`` are thin
skeletons that declare the report rows and delegate here, so single-node and
multi-node runs execute identical logic and differ only in topology. This
module is a helper, not a runnable suite.
"""

import time

import pytest

from cvs.lib import globals
from cvs.lib.training.pytorch_common import suite
from cvs.lib.training.pytorch_common.metrics import throughput_overhead_pct
from cvs.lib.training.pytorch_training.job import PyTorchTrainingJob
from cvs.lib.training.pytorch_training.utils.metrics import GATED_METRICS, METRICS, required_metrics_for_run
from cvs.lib.training.pytorch_training.utils.rundeck_adapter import flat_train_res_from_training


log = globals.log


LIFECYCLE_ORDER = {
    "test_launch_container": 0,
    "test_support_matrix_gate": 1,
    "test_verify_environment": 2,
    "test_prepare_data": 3,
    "test_training": 4,
    "test_ga_overhead_pairs": 5,
    "test_metric": 6,
    "test_loss_curve": 7,
    "test_convergence": 8,
    "test_print_results_table": 9,
    "test_teardown": 10,
}


def _ga_group(sweep):
    return (
        sweep.model,
        sweep.init,
        sweep.precision,
        sweep.seq_len,
        sweep.micro_batch_size,
        sweep.activation_checkpointing_every,
        sweep.master_weights,
        sweep.attn_implementation,
        sweep.compile,
        sweep.tensor_parallel,
        sweep.data_mode,
    )


def _world_size(variant_config, training_results, sweep_name):
    hosts = training_results.get(sweep_name) or {}
    nodes = len(hosts) if variant_config.training.distributed else 1
    return variant_config.training.gpus_per_node * max(1, nodes)


def _refresh_ga_overhead(variant_config, training_results):
    """Pair each GA>1 sweep with the GA=1 sweep of the same micro batch."""
    sweeps = [s for s in variant_config.training.enabled_sweeps() if s.name in training_results]
    baselines = {}
    for sweep in sweeps:
        if sweep.accumulation_steps(_world_size(variant_config, training_results, sweep.name)) == 1:
            baselines[_ga_group(sweep)] = sweep
    for sweep in sweeps:
        if sweep.accumulation_steps(_world_size(variant_config, training_results, sweep.name)) == 1:
            continue
        baseline = baselines.get(_ga_group(sweep))
        if baseline is None:
            continue
        for host, actuals in training_results[sweep.name].items():
            reference = training_results[baseline.name].get(host)
            if reference is None:
                continue
            actuals["training.gradient_accumulation_overhead_pct"] = throughput_overhead_pct(
                reference["training.tokens_per_sec_per_gpu"], actuals["training.tokens_per_sec_per_gpu"]
            )


def launch_container(orch, lifecycle, request):
    suite.launch_container(orch, lifecycle, request)


def support_matrix_gate(orch, variant_config, lifecycle, request):
    precisions_by_model = {}
    for sweep in variant_config.training.enabled_sweeps():
        precisions_by_model.setdefault(sweep.model_path, set()).add(str(sweep.precision).lower())
    suite.support_matrix_gate(orch, lifecycle, request, "pytorch_training", precisions_by_model)


def verify_environment(orch, variant_config, lifecycle, request):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    job = PyTorchTrainingJob(orch, variant_config, variant_config.training.enabled_sweeps()[0].name)
    start = time.monotonic()
    try:
        summary = job.verify_environment()
    except Exception:
        lifecycle.failed = True
        raise
    lifecycle.record(request.node.nodeid, "environment_verification", time.monotonic() - start)
    log.info("PyTorch Training environment: %s", summary)


def prepare_data(orch, variant_config, sweep_name, lifecycle, request):
    """Tokenize ahead of training so its time stays out of the training row."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if variant_config.sweep(sweep_name).data_mode != "tokens":
        pytest.skip("synthetic sweeps read no token data")
    job = PyTorchTrainingJob(orch, variant_config, sweep_name)
    start = time.monotonic()
    try:
        job.stage_scripts()
        summary = job.prepare_data()
    finally:
        job.remove_staged_files()
    lifecycle.record(request.node.nodeid, "data_preparation", time.monotonic() - start)
    log.info("%s token data: %s", sweep_name, summary)


def _record_startup_retries(lifecycle, request, count):
    """Relaunches after a failed NCCL start stay visible in the report."""
    if count:
        lifecycle.record(request.node.nodeid, "startup_retries", count, unit="launches")


def training(  # noqa: PLR0913
    orch, variant_config, sweep_name, training_results, loss_series, lifecycle, request
):
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    job = PyTorchTrainingJob(orch, variant_config, sweep_name)
    globals.error_list = []
    start = time.monotonic()
    try:
        try:
            job.stage_scripts()
            job.prepare_data()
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
                    job.remove_staged_files()
        lifecycle.record(request.node.nodeid, "training", time.monotonic() - start)
        if job.benchmarks_enabled:
            bench_start = time.monotonic()
            scores = job.run_checkpoint_benchmarks()
            for actuals in host_results.values():
                actuals.update(scores)
            lifecycle.record(request.node.nodeid, "checkpoint_benchmarks", time.monotonic() - bench_start)
    finally:
        job.cleanup_checkpoints()
    training_results[sweep_name] = host_results
    loss_series[sweep_name] = job.loss_series
    _refresh_ga_overhead(variant_config, training_results)
    _record_startup_retries(lifecycle, request, job.startup_retries_used)
    if globals.error_list:
        pytest.fail("dmesg verification found errors: " + "; ".join(globals.error_list))


def ga_overhead_pairs(variant_config, training_results):
    """Fail if a GA>1 sweep has no GA=1 sweep at the same micro batch to compare with."""
    _refresh_ga_overhead(variant_config, training_results)
    for sweep in variant_config.training.enabled_sweeps():
        if sweep.name not in training_results:
            continue
        if sweep.gradient_accumulation_steps is None or sweep.gradient_accumulation_steps == 1:
            continue
        _host, actuals = next(iter(training_results[sweep.name].items()))
        if "training.gradient_accumulation_overhead_pct" not in actuals:
            pytest.fail(f"{sweep.name} has no enabled GA=1 sweep at the same micro batch")


def metric(  # noqa: PLR0913
    sweep_name, variant_config, training_results, metric_rows, lifecycle, request
):
    """One test (row) per sweep. Every registered metric is evaluated and recorded
    as its own pass/fail/skip verdict, so the pytest report renders them as a
    collapsible per-metric panel under ``test_metric`` (the jaxmaxtext layout).

    A metric the run did not produce is skipped, unless the threshold file
    declares it or the run mode requires it, which fails. A produced metric is
    recorded without gating when thresholds are not enforced or it has no spec;
    a gated metric with no spec fails. Every metric is checked even when one
    fails; the test fails once, listing every failure.
    """
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    if sweep_name not in training_results:
        pytest.skip(f"no results recorded for {sweep_name}")

    host, actuals = next(iter(training_results[sweep_name].items()))
    cell = variant_config.cell_key(sweep_name)
    benchmarks = variant_config.training.benchmarks
    required = required_metrics_for_run(
        variant_config.training.run_mode,
        variant_config.training.codecarbon.required,
        benchmarks.metrics if benchmarks.enabled else (),
    )
    lifecycle.record(request.node.nodeid, "metric_evaluation", 0.0)
    log.info("%s metrics from %s", sweep_name, host)
    suite.evaluate_metrics(
        actuals,
        cell,
        variant_config.sweep(sweep_name).label,
        metrics=METRICS,
        thresholds=variant_config.thresholds.get(cell) or {},
        enforce=variant_config.enforce_thresholds,
        required=required,
        gated=GATED_METRICS,
        metric_rows=metric_rows,
        request=request,
    )


def loss_curve(  # noqa: PLR0913
    sweep_name, variant_config, training_results, loss_series, lifecycle, request
):
    run_mode = variant_config.training.run_mode
    if run_mode == "perf" or (run_mode == "smoke" and not variant_config.training.loss_curve.enabled):
        pytest.skip("loss-curve checks do not apply to performance-only phases")
    if sweep_name not in training_results:
        pytest.skip(f"no results recorded for {sweep_name}")
    _host, actuals = next(iter(training_results[sweep_name].items()))
    points = actuals.get("training.loss_curve_points")
    decreased = actuals.get("training.loss_decreased")
    if points is None or decreased is None:
        pytest.fail("training artifact is missing loss-curve evidence")
    suite.attach_loss_curve_png(
        loss_series.get(sweep_name) or [], variant_config, variant_config.sweep(sweep_name).label, lifecycle, request
    )
    if points < variant_config.training.loss_curve.minimum_points:
        pytest.fail(f"loss curve has only {points} points")
    if variant_config.training.loss_curve.require_decrease and decreased != 1.0:
        pytest.fail("training loss curve did not decrease")


def convergence(sweep_name, variant_config, training_results):
    if not variant_config.training.convergence.enabled:
        pytest.skip("convergence target is not configured")
    if sweep_name not in training_results:
        pytest.skip(f"no results recorded for {sweep_name}")
    _host, actuals = next(iter(training_results[sweep_name].items()))
    if "training.steps_to_target" not in actuals or "training.time_to_target_seconds" not in actuals:
        pytest.fail("configured convergence target was not reached")


def print_results_table(variant_config, training_results, metric_rows, train_res_dict, loss_series, request):
    suite.write_metric_results_html(
        metric_rows,
        f"PyTorch Training Metric Results ({variant_config.gpu_arch} / {suite.sweep_mode(variant_config)})",
        request,
    )
    train_res_dict.clear()
    train_res_dict.update(flat_train_res_from_training(training_results, loss_series))
    if not training_results:
        log.info("No PyTorch Training results to print")
        return
    suite.log_results_table(variant_config, training_results, METRICS)


def teardown(orch, variant_config, lifecycle, request):  # noqa: ARG001 - the suites pass the same arguments to every stage
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    start = time.monotonic()
    if not lifecycle.container_removed:
        if not orch.teardown_containers():
            pytest.fail(f"failed to tear down container {name}")
        lifecycle.record(request.node.nodeid, "teardown", time.monotonic() - start)
        if orch.container_config.get("lifetime", "per_run") == "per_run":
            problem = suite.container_absence_problem(orch, name)
            if problem:
                pytest.fail(f"container teardown verification failed: {problem}")
        lifecycle.container_removed = True
    suite.verify_image_unchanged(orch, lifecycle)


def release_leaked_container(orch, lifecycle):
    """Finalizer for a run that ended before teardown removed the container."""
    if lifecycle.container_removed:
        return
    log.info("PyTorch Training leak guard: tearing down container")
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    try:
        problem = "" if orch.teardown_containers() else "teardown_containers reported a failure"
        if not problem and orch.container_config.get("lifetime", "per_run") == "per_run":
            problem = suite.container_absence_problem(orch, name)
    except Exception as exc:
        problem = f"{type(exc).__name__}: {exc}"
    if problem:
        log.warning("PyTorch Training leak guard: container %s may still be running (%s)", name, problem)
        return
    lifecycle.container_removed = True
