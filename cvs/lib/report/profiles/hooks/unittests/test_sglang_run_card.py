'''Unit tests for the SGLang Run Deck run card.'''

import unittest

from cvs.lib.inference.sglang.unittests._sglang_configs import sglang_config
from cvs.lib.report.profiles.hooks.sglang_run_card import sglang_run_card_display


def _rows(config):
    config.bind_gpu_type("mi325")
    return {label: value for label, value, _ in sglang_run_card_display(config, {})}


class TestSglangRunCard(unittest.TestCase):
    def test_single_lists_first_host_as_benchmark_node(self):
        rows = _rows(sglang_config("single", server={"nnodes": 1}, hosts=["node-a", "node-b"]))
        self.assertEqual(rows["Model"], "/root/models/m")
        self.assertEqual(rows["GPU"], "mi325")
        self.assertEqual(rows["Benchmark node"], "node-a")
        self.assertNotIn("Server nodes", rows)

    def test_distributed_uses_first_host_as_benchmark_node(self):
        rows = _rows(sglang_config("distributed", server={"pp": 2}, hosts=["node-a", "node-b", "node-c"]))
        self.assertEqual(rows["Server nodes"], "node-a, node-b")
        self.assertEqual(rows["nnodes"], "2")
        self.assertEqual(rows["Benchmark node"], "node-a")
        self.assertEqual(rows["PP"], "2")
        self.assertNotIn("EP", rows)

    def test_disagg_lists_prefill_decode_and_first_host_roles(self):
        rows = _rows(sglang_config("disaggregated", server={"nnodes": 4}, hosts=["n0", "n1", "n2", "n3"]))
        self.assertEqual(rows["Prefill nodes"], "n0, n2")
        self.assertEqual(rows["Decode nodes"], "n1, n3")
        self.assertEqual(rows["Proxy router"], "n0")
        self.assertEqual(rows["Benchmark node"], "n0")

    def test_wide_ep_shows_ep_in_place_of_pp(self):
        server = {"tp": 16, "ep": True, "dp": 16}
        rows = _rows(sglang_config("distributed", server=server, hosts=["node-a", "node-b"]))
        self.assertEqual(rows["TP"], "16")
        self.assertEqual(rows["EP"], "16")
        self.assertNotIn("PP", rows)


if __name__ == "__main__":
    unittest.main()
