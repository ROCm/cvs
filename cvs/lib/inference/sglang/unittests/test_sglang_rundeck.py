import json
import unittest
from types import SimpleNamespace

from cvs.lib.inference.sglang.sglang_parsing import (
    METRIC_TIERS,
    SGLANG_CHART_SERIES,
    SGLANG_METRIC_UNITS,
    SGLANG_RESULTS_COLUMNS,
)
from cvs.lib.report.profile import profile_json_path
from cvs.lib.report.profiles.hooks.sglang_run_card import sglang_run_card_display


class TestSglangRunCard(unittest.TestCase):
    def test_single_lists_first_host_as_benchmark_node(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(model="meta-llama/Llama-3.1-70B-Instruct"),
            gpu_arch="mi325",
            topology="single",
            inference={
                "nnodes": "1",
                "_execution_hosts": ["node-a"],
                "benchmark_serv_node": "node-a",
            },
            bp_dict={"tensor_parallelism": "8", "pipeline_parallelism": "1"},
            enforce_thresholds=False,
        )
        rows = {label: value for label, value, _ in sglang_run_card_display(variant, {})}
        self.assertEqual(rows["Benchmark node"], "node-a")
        self.assertNotIn("Server nodes", rows)

    def test_distributed_uses_first_host_as_benchmark_node(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(model="meta-llama/Llama-3.1-70B-Instruct"),
            gpu_arch="mi325",
            topology="distributed",
            inference={
                "nnodes": "2",
                "_execution_hosts": ["node-a", "node-b"],
                "benchmark_serv_node": "node-a",
            },
            bp_dict={"tensor_parallelism": "8", "pipeline_parallelism": "2"},
            enforce_thresholds=False,
        )
        rows = {label: value for label, value, _ in sglang_run_card_display(variant, {})}
        self.assertEqual(rows["Server nodes"], "node-a, node-b")
        self.assertEqual(rows["nnodes"], "2")
        self.assertEqual(rows["Benchmark node"], "node-a")

    def test_disagg_lists_prefill_decode_and_first_host_roles(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(model="meta-llama/Llama-3.1-70B-Instruct"),
            gpu_arch="mi325",
            topology="disaggregated",
            inference={
                "nnodes": "4",
                "prefill_node_list": ["n0", "n2"],
                "decode_node_list": ["n1", "n3"],
                "proxy_router_node": "n0",
                "benchmark_serv_node": "n0",
            },
            bp_dict={"tensor_parallelism": "8", "pipeline_parallelism": "1"},
            enforce_thresholds=False,
        )
        rows = {label: value for label, value, _ in sglang_run_card_display(variant, {})}
        self.assertEqual(rows["Prefill nodes"], "n0, n2")
        self.assertEqual(rows["Decode nodes"], "n1, n3")
        self.assertEqual(rows["Proxy router"], "n0")
        self.assertEqual(rows["Benchmark node"], "n0")

    def test_wide_ep_shows_ep_in_place_of_pp(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash"),
            gpu_arch="mi325",
            topology="distributed",
            inference={
                "nnodes": "2",
                "enable_wideEP": True,
                "_execution_hosts": ["node-a", "node-b"],
                "benchmark_serv_node": "node-a",
            },
            bp_dict={
                "tensor_parallelism": "16",
                "pipeline_parallelism": "1",
                "expert_parallelism": "16",
                "attn_data_parallelism": "16",
            },
            enforce_thresholds=False,
        )
        rows = {label: value for label, value, _ in sglang_run_card_display(variant, {})}
        self.assertEqual(rows["TP"], "16")
        self.assertEqual(rows["EP"], "16")
        self.assertNotIn("PP", rows)

    def test_plain_distributed_keeps_pp_and_has_no_ep(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(model="deepseek-ai/DeepSeek-V4.1-Flash"),
            gpu_arch="mi325",
            topology="distributed",
            inference={
                "nnodes": "2",
                "enable_wideEP": "false",
                "_execution_hosts": ["node-a", "node-b"],
                "benchmark_serv_node": "node-a",
            },
            bp_dict={"tensor_parallelism": "8", "pipeline_parallelism": "2"},
            enforce_thresholds=False,
        )
        rows = {label: value for label, value, _ in sglang_run_card_display(variant, {})}
        self.assertEqual(rows["PP"], "2")
        self.assertNotIn("EP", rows)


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
        self.assertEqual({series.metric_suffix for series in SGLANG_CHART_SERIES} - set(SGLANG_METRIC_UNITS), set())


if __name__ == "__main__":
    unittest.main()
