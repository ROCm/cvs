"""Lifecycle and report stages shared by the PyTorch training pytest suites."""

import copy
import html
import time
import uuid
from pathlib import Path

import pytest
from tabulate import tabulate

from cvs.lib import globals
from cvs.lib.report.benchmark_metric_registry import record_benchmark_metric_rows
from cvs.lib.support_matrix.support_matrix_lib import run_support_matrix_gate
from cvs.lib.training.pytorch_common.config import METRIC_PREFIX
from cvs.lib.training.pytorch_common.host import image_ids
from cvs.lib.utils.loss_curve import render_loss_curve_png
from cvs.lib.utils.verdict import evaluate_all

log = globals.log

# One id per pytest process. A per-run container and a removable dataset copy carry
# it, so two overlapping runs of one config cannot remove each other's.
RUN_ID = uuid.uuid4().hex[:8]
_STATUS_COLORS = dict(zip(("PASS", "FAIL", "RECORD"), ("#137333", "#c5221f", "#5f6368")))


def sweep_mode(variant_config):
    """ "distributed" or "single" - used in report titles and artifact names."""
    return "distributed" if variant_config.training.distributed else "single"


def run_scoped_container(container, run_id, default_name):
    """Container spec whose per-run name carries this run's id.

    The Docker runtime force-removes a container that already has the
    configured name, so two overlapping runs of one config would otherwise
    terminate each other. A persistent container keeps its configured name, which
    is how later runs find it.
    """
    if container.get("lifetime", "per_run") != "per_run":
        return container
    scoped = copy.deepcopy(container)
    scoped["name"] = f"{scoped.get('name') or default_name}-{run_id}"
    return scoped


def order_suite_items(items, suite_dir, order):
    """Put this suite's tests in ``order`` and leave every other test where it is.

    pytest hands a conftest hook the whole session's items, so sorting all of them
    would move another module's launch and teardown around its own setup.
    """
    suite_dir = Path(suite_dir).resolve()
    slots = [index for index, item in enumerate(items) if Path(str(item.path)).resolve().parent == suite_dir]
    ordered = sorted(
        (items[index] for index in slots),
        key=lambda item: order.get(item.originalname or item.name.split("[")[0], 99),
    )
    for slot, item in zip(slots, ordered):
        items[slot] = item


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


def support_matrix_gate(orch, lifecycle, request, framework, precisions_by_model):
    """Stop early when a model or precision is unsupported on the detected GPU arch or
    ROCm version. Runs right after container launch so ROCm is read inside the
    container. Enforcement is controlled by CVS_SUPPORT_MATRIX_GATE (see
    cvs/lib/support_matrix/README.md)."""
    if lifecycle.failed:
        pytest.skip("a prior lifecycle stage failed")
    start = time.monotonic()
    violations = []
    for model, precisions in sorted(precisions_by_model.items()):
        result = run_support_matrix_gate("training", framework, model, {"precision": sorted(precisions)}, orch)
        if not result.passed:
            violations.extend(f"{model}: {violation}" for violation in result.violations)
    lifecycle.record(request.node.nodeid, "support_matrix_gate", time.monotonic() - start)
    if violations:
        lifecycle.failed = True
        pytest.fail("support matrix gate blocked this run: " + "; ".join(violations))


def container_absence_problem(orch, name):
    """Describe where the named container is still running, or return "" when it is gone.

    Checked by container name on every host, because the orchestrator forgets its container
    id when a removal fails, which would let a later call report success without touching
    the leftover container.
    """
    status = orch.runtime.is_running(name)
    running = [host for host, info in status.items() if info.get("running")]
    # A host that did not answer, or answered with a failed probe, has not shown the container
    # gone. Every expected host must report a successful absence, not just the ones that replied.
    unverified = [host for host in orch.hosts if (status.get(host) or {}).get("exit_code") != 0]
    if running or unverified:
        return f"running={running}, unverified={unverified}"
    return ""


def verify_image_unchanged(orch, lifecycle):
    before = {host: image_id for host, image_id in lifecycle.image_ids.items() if image_id}
    if not before:
        log.info("No image ID was recorded at launch; skipping the image check")
        return
    after = image_ids(orch, orch.container_config["image"])
    changed = {host: (before[host], after.get(host, "")) for host in before if after.get(host, "") != before[host]}
    if changed:
        pytest.fail(f"container image changed during the run (host: (before, after)): {changed}")
    log.info("Image %s is unchanged on %d host(s)", orch.container_config["image"], len(before))


def format_expected(spec):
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
            "expected": format_expected(spec),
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


def evaluate_metrics(actuals, cell, label, *, metrics, thresholds, enforce, required, gated, metric_rows, request):
    """Evaluate every metric of one sweep and fail once, listing every failure.

    A metric the run did not produce is skipped, unless the threshold file
    declares it or the run mode requires it, which fails. A produced metric is
    recorded without gating when thresholds are not enforced or it has no spec;
    a gated metric with no spec fails. Each verdict goes both to the pytest
    per-metric panel and to the exported metric-results page.
    """
    panel = []
    failures = []
    for metric_name, unit in metrics:
        name = METRIC_PREFIX + metric_name
        spec = thresholds.get(name)
        info_only = isinstance(spec, dict) and spec.get("kind") == "info"
        if name not in actuals:
            if spec is not None and not info_only:
                reason = f"declared metric was not produced for {cell}: {name}"
            elif metric_name in required:
                reason = f"required metric was not produced: {name}"
            else:
                panel.append(_panel_row(metric_name, None, unit, None, "skip", "not applicable to this sweep", False))
                continue
            _record_metric_row(metric_rows, label, name, spec, "not produced", unit, "FAIL")
            failures.append(reason)
            panel.append(_panel_row(metric_name, None, unit, spec, "fail", reason, True))
            continue

        value = actuals[name]
        log.info("%s %s=%s %s", cell, name, value, unit)
        if not enforce or spec is None or info_only:
            if enforce and spec is None and metric_name in gated:
                reason = f"threshold is missing for {cell}: {name}"
                _record_metric_row(metric_rows, label, name, spec, value, unit, "FAIL")
                failures.append(reason)
                panel.append(_panel_row(metric_name, value, unit, spec, "fail", reason, True))
            else:
                _record_metric_row(metric_rows, label, name, spec, value, unit, "RECORD")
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


def attach_loss_curve_png(points, variant_config, label, lifecycle, request):
    """Render one sweep's loss curve and link it from this test's report row.

    Rendering is best-effort: the loss-curve verdict is computed from the
    artifact, so a missing plot never changes the result.
    """
    mgr = getattr(request.config, "_html_report_manager", None)
    if not points or mgr is None or not getattr(mgr, "is_enabled", False):
        return
    mode = sweep_mode(variant_config)
    try:
        out_dir = mgr.log_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        abs_path = out_dir / f"loss_curve_{mode}_{label}_{uuid.uuid4().hex[:12]}.png"
        title = f"Training Loss - {variant_config.gpu_arch} / {mode} / {label}"
        if render_loss_curve_png(points, abs_path, title=title) is None:
            return
        rel_path = str(Path(abs_path).relative_to(mgr.htmlpath.parent))
        lifecycle.add_artifact(request.node.nodeid, f"Loss Curve [{mode}/{label}]", rel_path, str(abs_path))
    except Exception as exc:  # noqa: BLE001 - reporting must never break the run
        log.warning("could not attach loss curve PNG for %s: %s", label, exc)


def write_metric_results_html(metric_rows, title, request):
    """Write every metric verdict to ONE HTML page in the report bundle dir."""
    mgr = getattr(request.config, "_html_report_manager", None)
    if not metric_rows or mgr is None or not getattr(mgr, "is_enabled", False):
        return
    try:
        out_dir = mgr.log_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        table_rows = []
        for row in metric_rows:
            color = _STATUS_COLORS.get(row["status"], "#000000")
            cells = "".join(
                f"<td>{html.escape(str(row[key]))}</td>" for key in ("sweep", "metric", "expected", "actual", "unit")
            )
            table_rows.append(
                f"<tr>{cells}<td style=\"color:{color};font-weight:bold;\">{html.escape(row['status'])}</td></tr>"
            )
        doc = (
            f"<html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
            f"<body><h2>{html.escape(title)}</h2>"
            "<table border='1' cellpadding='6' cellspacing='0'>"
            "<tr><th>Sweep</th><th>Metric</th><th>Expected</th>"
            "<th>Actual</th><th>Unit</th><th>Status</th></tr>"
            f"{''.join(table_rows)}</table></body></html>"
        )
        (out_dir / "metric_results.html").write_text(doc, encoding="utf-8")
        log.info("wrote metric results HTML: %s", out_dir / "metric_results.html")
    except Exception as exc:  # noqa: BLE001 - reporting must never break the run
        log.warning("could not write metric results HTML: %s", exc)


def log_results_table(variant_config, training_results, metrics):
    """Log every sweep's per-host metrics as one table."""
    headers = ["Cell", "Host", *[name for name, _unit in metrics]]
    rows = [
        [
            variant_config.cell_key(sweep_name),
            host,
            *[actuals.get(METRIC_PREFIX + name, "-") for name, _unit in metrics],
        ]
        for sweep_name, host_results in training_results.items()
        for host, actuals in host_results.items()
    ]
    log.info("\n%s", tabulate(rows, headers=headers, tablefmt="github", floatfmt=".3f"))
