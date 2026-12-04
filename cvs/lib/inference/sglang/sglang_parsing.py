'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Pure parsers and metric vocabulary for SGLang benchmark reports.

SGLang bench artifacts (log regex parsing in ``sglang_single_lib`` / ``sglang_disagg_lib``)
use bare metric keys (``mean_ttft_ms``, ``output_throughput``) — not the
``client.*`` namespace vLLM uses. Report presets set ``metric_prefix=""`` accordingly.
'''

from __future__ import annotations

from cvs.lib.report.types import ReportChartSeries

# The metrics the Run Deck shows for SGLang, with their units.
SGLANG_METRIC_UNITS: dict[str, str] = {
    "request_throughput": "req/s",
    "output_throughput": "tok/s",
    "output_throughput_per_gpu": "tok/s/GPU",
    "mean_ttft_ms": "ms",
    "median_ttft_ms": "ms",
    "p99_ttft_ms": "ms",
    "mean_tpot_ms": "ms",
    "median_tpot_ms": "ms",
    "p99_tpot_ms": "ms",
    "mean_itl_ms": "ms",
    "median_itl_ms": "ms",
    "p99_itl_ms": "ms",
    "mean_e2el_ms": "ms",
    "median_e2el_ms": "ms",
    "p90_e2el_ms": "ms",
    "p95_e2el_ms": "ms",
    "p99_e2el_ms": "ms",
    "success_rate": "ratio",
    "mfu": "ratio",
}

# Only disaggregated mode parses ITL and the extra E2E percentiles, and computes
# per-GPU output throughput.
DISAGGREGATED_ONLY_METRICS = frozenset(
    {"output_throughput_per_gpu", "mean_itl_ms", "median_itl_ms", "p99_itl_ms", "p90_e2el_ms", "p95_e2el_ms"}
)
# Request and token counts the client prints; a threshold may gate them, but the Run Deck doesn't show them.
COUNT_METRICS = frozenset(
    {"successful_requests", "total_requests", "benchmark_duration", "total_input_tokens", "total_generated_tokens"}
)


def reported_metrics(mode):
    """The metric names SGLang reports in ``mode``."""
    reported = frozenset(SGLANG_METRIC_UNITS) | COUNT_METRICS
    if mode == "disaggregated":
        return reported
    return reported - DISAGGREGATED_ONLY_METRICS


SGLANG_RESULTS_COLUMNS = (
    ("Model", None),
    ("GPU", None),
    ("ISL", None),
    ("OSL", None),
    ("Policy", None),
    ("Conc", None),
    ("Host", None),
    ("Req/s", "request_throughput"),
    ("Output tok/s", "output_throughput"),
    ("Mean TTFT (ms)", "mean_ttft_ms"),
    ("Mean TPOT (ms)", "mean_tpot_ms"),
    ("P99 ITL (ms)", "p99_itl_ms"),
    ("Mean E2E latency (ms)", "mean_e2el_ms"),
    ("Success rate", "success_rate"),
    ("MFU (estimated)", "mfu"),
)

METRIC_TIERS: dict[str, tuple[str, ...]] = {
    "throughput": (
        "output_throughput",
        "request_throughput",
        "output_throughput_per_gpu",
    ),
    "latency": (
        "mean_ttft_ms",
        "mean_tpot_ms",
        "p99_ttft_ms",
        "p99_tpot_ms",
        "p99_itl_ms",
        "mean_e2el_ms",
    ),
    "health": (
        "success_rate",
        "mfu",
    ),
}

METRIC_TIER_ORDER: tuple[str, ...] = tuple(METRIC_TIERS.keys()) + ("record",)

_tiered = {m for names in METRIC_TIERS.values() for m in names}
RECORD_METRICS: tuple[str, ...] = tuple(short for short in SGLANG_METRIC_UNITS if short not in _tiered)

SGLANG_CHART_SERIES: tuple[ReportChartSeries, ...] = (
    ReportChartSeries("output_throughput", "Output tok/s", "tok/s"),
    ReportChartSeries("request_throughput", "Req/s", "req/s"),
    ReportChartSeries("mean_ttft_ms", "Mean TTFT", "ms", invert=True),
    ReportChartSeries("mean_tpot_ms", "Mean TPOT", "ms", invert=True),
    ReportChartSeries("p99_ttft_ms", "P99 TTFT", "ms", invert=True),
    ReportChartSeries("p99_tpot_ms", "P99 TPOT", "ms", invert=True),
)


def tier_metric_specs(thresholds_cell: dict, tier: str) -> dict[str, dict]:
    """Return threshold specs for one tier in a sweep cell (bare metric keys)."""
    names = RECORD_METRICS if tier == "record" else METRIC_TIERS.get(tier, ())
    specs: dict[str, dict] = {}
    for name in names:
        spec = thresholds_cell.get(name)
        if spec is not None:
            specs[name] = spec
    return specs
