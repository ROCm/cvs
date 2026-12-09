"""Shared stage implementations for the PyTorch Training (LLM) suites.

Both ``pytorch_training_single`` and ``pytorch_training_distributed`` are thin
skeletons that declare the report rows and delegate here, so single-node and
multi-node runs execute identical logic and differ only in topology. This
module is a helper, not a runnable suite.
"""

import html as _html
import time
import uuid as _uuid
from pathlib import Path as _Path

import pytest
from tabulate import tabulate

from cvs.lib import globals
from cvs.lib.report.benchmark_metric_registry import record_benchmark_metric_rows
from cvs.lib.support_matrix.support_matrix_lib import run_support_matrix_gate
from cvs.lib.utils.loss_curve import render_loss_curve_png
from cvs.lib.training.pytorch_training.job import PyTorchTrainingJob
from cvs.lib.training.pytorch_training.utils.metrics import (
    GATED_METRICS,
    METRICS,
    METRIC_UNITS,
    gradient_accumulation_overhead_pct,
    required_metrics_for_run,
)
from cvs.lib.training.pytorch_training.utils.rundeck_adapter import flat_train_res_from_training
from cvs.lib.utils.verdict import evaluate_all


log = globals.log


def _mode(variant_config):
    """ "distributed" or "single" - used in report titles and artifact names."""
    return "distributed" if variant_config.training.distributed else "single"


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
            actuals["training.gradient_accumulation_overhead_pct"] = gradient_accumulation_overhead_pct(
                reference["training.tokens_per_sec_per_gpu"], actuals["training.tokens_per_sec_per_gpu"]
            )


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
        precisions_by_model.setdefault(sweep.model_path, set()).add(str(sweep.precision).lower())
    violations = []
    for model, precisions in sorted(precisions_by_model.items()):
        result = run_support_matrix_gate("training", "pytorch_training", model, {"precision": sorted(precisions)}, orch)
        if not result.passed:
            violations.extend(f"{model}: {violation}" for violation in result.violations)
    lifecycle.record(request.node.nodeid, "support_matrix_gate", time.monotonic() - start)
    if violations:
        lifecycle.failed = True
        pytest.fail("support matrix gate blocked this run: " + "; ".join(violations))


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
    job.stage_scripts()
    summary = job.prepare_data()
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
                job.stop_training_processes()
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
    label = variant_config.sweep(sweep_name).label
    cell = variant_config.cell_key(sweep_name)
    cell_thresholds = variant_config.thresholds.get(cell) or {}
    enforce = variant_config.enforce_thresholds
    benchmarks = variant_config.training.benchmarks
    required = required_metrics_for_run(
        variant_config.training.run_mode,
        variant_config.training.codecarbon.enabled,
        benchmarks.metrics if benchmarks.enabled else (),
    )
    lifecycle.record(request.node.nodeid, "metric_evaluation", 0.0)

    panel = []
    failures = []
    for metric_name, _unit in METRICS:
        name = f"training.{metric_name}"
        unit = METRIC_UNITS.get(metric_name, "-")
        spec = cell_thresholds.get(name)
        info_only = isinstance(spec, dict) and spec.get("kind") == "info"
        if name not in actuals:
            if spec is not None and not info_only:
                reason = f"declared metric was not produced for {cell}: {name}"
            elif metric_name in required:
                reason = f"required metric was not produced: {name}"
            else:
                panel.append(_panel_row(metric_name, None, unit, None, "skip", "not applicable to this sweep", False))
                continue
            failures.append(reason)
            panel.append(_panel_row(metric_name, None, unit, spec, "fail", reason, True))
            continue

        value = actuals[name]
        log.info("%s %s=%s %s", host, name, value, unit)
        if not enforce or spec is None or info_only:
            _record_metric_row(metric_rows, label, name, spec, value, unit, "RECORD")
            if enforce and spec is None and metric_name in GATED_METRICS:
                reason = f"threshold is missing for {cell}: {name}"
                failures.append(reason)
                panel.append(_panel_row(metric_name, value, unit, spec, "fail", reason, True))
            else:
                panel.append(_panel_row(metric_name, value, unit, spec, "pass", "", False))
            continue

        try:
            evaluate_all(actuals, {name: spec})
        except Exception as exc:  # noqa: BLE001 - every metric is checked; the test fails once at the end
            _record_metric_row(metric_rows, label, name, spec, value, unit, "FAIL")
            failures.append(f"[{label}] {exc}")
            panel.append(_panel_row(metric_name, value, unit, spec, "fail", str(exc), True))
            continue
        _record_metric_row(metric_rows, label, name, spec, value, unit, "PASS")
        panel.append(_panel_row(metric_name, value, unit, spec, "pass", "", True))

    record_benchmark_metric_rows(request.node, panel)
    if failures:
        pytest.fail("; ".join(failures))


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
    decreased = actuals.get("training.loss_curve_decreased")
    if points is None or decreased is None:
        pytest.fail("training artifact is missing loss-curve evidence")
    _attach_loss_curve_png(sweep_name, variant_config, loss_series, lifecycle, request)
    if points < variant_config.training.loss_curve.minimum_points:
        pytest.fail(f"loss curve has only {points} points")
    if variant_config.training.loss_curve.require_decrease and decreased != 1.0:
        pytest.fail("training loss curve did not decrease")


def _attach_loss_curve_png(sweep_name, variant_config, loss_series, lifecycle, request):
    """Render the per-sweep loss curve and link it from this test's report row.

    Rendering is best-effort: the verdict above is computed from the
    artifact, so a missing plot never changes the result.
    """
    points = loss_series.get(sweep_name) or []
    mgr = getattr(request.config, "_html_report_manager", None)
    if not points or mgr is None or not getattr(mgr, "is_enabled", False):
        return
    label = variant_config.sweep(sweep_name).label
    try:
        out_dir = mgr.log_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"loss_curve_{_mode(variant_config)}_{label}_{_uuid.uuid4().hex[:12]}.png"
        abs_path = out_dir / fname
        title = f"Training Loss - {variant_config.gpu_arch} / {_mode(variant_config)} / {label}"
        if render_loss_curve_png(points, abs_path, title=title) is None:
            return
        rel_path = str(_Path(abs_path).relative_to(mgr.htmlpath.parent))
        lifecycle.add_artifact(
            request.node.nodeid, f"Loss Curve [{_mode(variant_config)}/{label}]", rel_path, str(abs_path)
        )
    except Exception as exc:  # noqa: BLE001 - reporting must never break the run
        log.warning("could not attach loss curve PNG for %s: %s", label, exc)


def convergence(sweep_name, variant_config, training_results):
    if not variant_config.training.convergence.enabled:
        pytest.skip("convergence target is not configured")
    if sweep_name not in training_results:
        pytest.skip(f"no results recorded for {sweep_name}")
    _host, actuals = next(iter(training_results[sweep_name].items()))
    if "training.convergence_step" not in actuals or "training.convergence_time_seconds" not in actuals:
        pytest.fail("configured convergence target was not reached")


_STATUS_COLORS = {"PASS": "#137333", "FAIL": "#c5221f", "RECORD": "#5f6368"}  # nosec B105 # status label, not a credential


def _format_expected(spec):
    """Render a threshold spec the way the metric-results page shows it."""
    if not spec:
        return "record-only"
    kind = spec.get("kind")
    value = spec.get("value")
    if kind == "info" or value is None:
        return "record-only"
    symbol = {"min": ">=", "max": "<=", "max_ms": "<= (ms)"}.get(kind, kind)
    return f"{symbol} {value}"


def _record_metric_row(metric_rows, sweep_label, name, spec, value, unit, status):
    metric_rows.append(
        {
            "sweep": sweep_label,
            "metric": name,
            "expected": _format_expected(spec),
            "actual": f"{value:.4f}" if isinstance(value, float) else str(value),
            "unit": unit,
            "status": status,
        }
    )


def _panel_row(metric_name, value, unit, spec, status, reason, enforced):
    """One verdict in the collapsible per-metric panel under ``test_metric``."""
    return {
        "node": "",
        "metric": metric_name,
        "label": metric_name,
        "status": status,
        "actual": value,
        "unit": unit,
        "spec": spec,
        "reason": reason,
        "enforced": enforced,
    }


def _write_metric_results_html(metric_rows, variant_config, request):
    """Write every metric verdict to ONE HTML page in the report bundle dir."""
    mgr = getattr(request.config, "_html_report_manager", None)
    if not metric_rows or mgr is None or not getattr(mgr, "is_enabled", False):
        return
    try:
        out_dir = mgr.log_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        body = ""
        for row in metric_rows:
            color = _STATUS_COLORS.get(row["status"], "#000000")
            cells = "".join(
                f"<td>{_html.escape(str(row[key]))}</td>" for key in ("sweep", "metric", "expected", "actual", "unit")
            )
            body += f"<tr>{cells}<td style=\"color:{color};font-weight:bold;\">{_html.escape(row['status'])}</td></tr>"
        title = f"PyTorch Training Metric Results ({variant_config.gpu_arch} / {_mode(variant_config)})"
        doc = (
            f"<html><head><meta charset='utf-8'><title>{_html.escape(title)}</title></head>"
            f"<body><h2>{_html.escape(title)}</h2>"
            "<table border='1' cellpadding='6' cellspacing='0'>"
            "<tr><th>Sweep</th><th>Metric</th><th>Expected</th>"
            "<th>Actual</th><th>Unit</th><th>Status</th></tr>"
            f"{body}</table></body></html>"
        )
        (out_dir / "metric_results.html").write_text(doc, encoding="utf-8")
        log.info("wrote metric results HTML: %s", out_dir / "metric_results.html")
    except Exception as exc:  # noqa: BLE001 - reporting must never break the run
        log.warning("could not write metric results HTML: %s", exc)


def print_results_table(variant_config, training_results, metric_rows, train_res_dict, loss_series, request):
    _write_metric_results_html(metric_rows, variant_config, request)
    train_res_dict.clear()
    train_res_dict.update(flat_train_res_from_training(training_results, loss_series))
    if not training_results:
        log.info("No PyTorch Training results to print")
        return
    headers = ["Cell", "Host", *[name for name, _unit in METRICS]]
    rows = []
    for sweep_name, host_results in training_results.items():
        for host, actuals in host_results.items():
            rows.append(
                [
                    variant_config.cell_key(sweep_name),
                    host,
                    *[actuals.get(f"training.{name}", "-") for name, _unit in METRICS],
                ]
            )
    log.info("\n%s", tabulate(rows, headers=headers, tablefmt="github", floatfmt=".3f"))


def teardown(orch, variant_config, lifecycle, request):
    name = orch.get_container_name(orch.container_config, orch.container_config["image"])
    start = time.monotonic()
    if not orch.teardown_containers():
        pytest.fail(f"failed to tear down container {name}")
    lifecycle.record(request.node.nodeid, "teardown", time.monotonic() - start)
    status = orch.runtime.is_running(name)
    running = [host for host, info in status.items() if info.get("running")]
    probe_failures = [host for host, info in status.items() if info.get("exit_code") != 0]
    if running or probe_failures:
        pytest.fail(f"container teardown verification failed: running={running}, probe_failures={probe_failures}")
    lifecycle.torn_down = True
