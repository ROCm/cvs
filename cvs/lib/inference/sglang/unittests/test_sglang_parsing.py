'''Unit tests for cvs/lib/inference/sglang/sglang_parsing.py.'''

import json
import unittest

from cvs.lib.inference.sglang.sglang_parsing import (
    METRIC_TIERS,
    SGLANG_METRIC_UNITS,
    SGLANG_RESULTS_COLUMNS,
    reported_metrics,
)
from cvs.lib.report.profile import profile_json_path

COUNTS = {"successful_requests", "total_requests", "benchmark_duration", "total_input_tokens", "total_generated_tokens"}
EVERY_MODE = COUNTS | {
    "request_throughput",
    "output_throughput",
    "success_rate",
    "mfu",
    *(f"{stat}_{name}_ms" for name in ("ttft", "tpot", "e2el") for stat in ("mean", "median", "p99")),
}
DISAGGREGATED_ONLY = {
    "output_throughput_per_gpu",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "p90_e2el_ms",
    "p95_e2el_ms",
}


class TestReportedMetrics(unittest.TestCase):
    def test_reported_metrics_by_mode(self):
        self.assertEqual(reported_metrics("single"), EVERY_MODE)
        self.assertEqual(reported_metrics("distributed"), EVERY_MODE)
        self.assertEqual(reported_metrics("disaggregated"), EVERY_MODE | DISAGGREGATED_ONLY)


class TestSglangProfileNames(unittest.TestCase):
    def test_profile_uses_shared_names(self):
        profile = json.loads(profile_json_path("sglang").read_text(encoding="utf-8"))
        sweep = profile["sweep"]
        named = {sweep["throughput_metric"], sweep["ttft_metric"], sweep["headline_metric"]}
        named |= {metric for _label, metric in sweep["results_table_columns"] if metric}
        named |= {metric for metric, _label in sweep["cell_highlights"]}
        named |= {series["metric_suffix"] for series in sweep["chart_series"]}
        named |= {metric for key, metric in profile["viewer"]["interactivity"].items() if key.endswith("_metric")}
        self.assertEqual(named - set(SGLANG_METRIC_UNITS), set())
        self.assertEqual([tuple(column) for column in sweep["results_table_columns"]], list(SGLANG_RESULTS_COLUMNS))
        tiered = {metric for names in METRIC_TIERS.values() for metric in names}
        self.assertEqual(tiered - set(SGLANG_METRIC_UNITS), set())


if __name__ == "__main__":
    unittest.main()
