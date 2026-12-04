'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Per-suite inference report presets. **Reference:** ``atom.py``.
Import from suite ``conftest.py`` only when overriding auto-discovery; otherwise add
``presets/<cvs_run_stem>.py`` and root ``cvs/conftest.py`` loads it automatically.
'''

from __future__ import annotations

from typing import Any, List, Tuple

from cvs.lib.inference.atom.atom_config_loader import resolved_atom_image_pin
from cvs.lib.inference.utils.inference_suite_results_table import ATOM_RESULTS_COLUMNS
from cvs.lib.inference.atom.atom_parsing import (
    CLIENT_METRIC_UNITS,
    METRIC_TIER_ORDER,
    SCALING_METRIC_UNITS,
    tier_metric_specs,
)
from cvs.lib.report.chart_presets import DEFAULT_PERF_CHART_SERIES
from cvs.lib.report.presets.builder import (
    make_inference_report_config,
    provenance_link_rows,
    thresholds_run_card_row,
)
from cvs.lib.report.types import ReportChartSeries

# Stages recorded by atom lifecycle tests (shared helpers + atom.py).
ATOM_SESSION_LIFECYCLE_LABELS = (
    "container_launch",
    "sshd_setup",
    "topology_discovery",
    "model_fetch",
    "openai_smoke",
    "server_health",
    "server_ready",
    "server.time_to_ready_s",
    "client_complete",
    "server.client_wall_s",
    "accuracy_eval",
    "long_context_accuracy",
    "mtp_quality",
    "dmesg_scan",
    "teardown",
)

_ATOM_CHART_SERIES = (
    *DEFAULT_PERF_CHART_SERIES,
    ReportChartSeries("scaling_efficiency_pct", "Scaling efficiency", "%"),
)


def _atom_run_card_display(variant: Any, provenance: dict) -> List[Tuple[str, str, bool]]:
    rc = variant.run_card
    image = resolved_atom_image_pin(variant) or "\u2014"
    rows: List[Tuple[str, str, bool]] = [
        ("Model", variant.model.id, False),
        ("GPU", variant.gpu_arch, False),
        ("Driver", variant.atom.driver, False),
        ("Image pin", image, False),
        ("TP", str(variant.server_params.tp), False),
        thresholds_run_card_row(variant),
    ]
    if rc.upstream_run_url:
        rows.append(("Upstream", rc.upstream_run_url, True))
    rows.extend(provenance_link_rows(provenance))
    return rows


ATOM_REPORT_CONFIG = make_inference_report_config(
    suite_id="atom",
    report_basename="atom_run_deck",
    title="ATOM Run Deck",
    subtitle="ATOM \u00b7 lab performance summary",
    footer="CVS atom \u00b7 render-only \u00b7 does not affect gates",
    link_name="ATOM Run Deck",
    results_columns=ATOM_RESULTS_COLUMNS,
    metric_tier_order=METRIC_TIER_ORDER,
    tier_metric_specs=tier_metric_specs,
    metric_units={**CLIENT_METRIC_UNITS, **SCALING_METRIC_UNITS},
    metric_prefix="",
    threshold_metric_prefix="",
    sweep_throughput_metric="output_throughput",
    sweep_ttft_metric="mean_ttft_ms",
    headline_metric="output_throughput",
    cell_highlights=(
        ("output_throughput", "Output tok/s"),
        ("mean_ttft_ms", "Mean TTFT (ms)"),
        ("mean_tpot_ms", "Mean TPOT (ms)"),
        ("p99_ttft_ms", "P99 TTFT (ms)"),
        ("p95_tpot_ms", "P95 TPOT (ms)"),
        ("scaling_efficiency_pct", "Scaling eff. (%)"),
    ),
    chart_series=_ATOM_CHART_SERIES,
    inference_test_substring="test_atom_inference",
    row_card_extras=False,
    row_card_test_names=("test_cell_metrics",),
    viewer_cell_threshold=16,
    run_card_display_builder=_atom_run_card_display,
    session_lifecycle_labels=ATOM_SESSION_LIFECYCLE_LABELS,
)
