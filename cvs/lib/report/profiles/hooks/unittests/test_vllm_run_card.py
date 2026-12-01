'''Unit tests for the vLLM Run Deck run card.'''

import unittest
from types import SimpleNamespace

from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.profiles.hooks.vllm_run_card import vllm_run_card_display


def _variant(tp=16, pp=1, dp=1, enable_expert_parallel=False):
    return SimpleNamespace(
        server_params=SimpleNamespace(
            model="deepseek-ai/DeepSeek-V4-Flash",
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=enable_expert_parallel,
        ),
        gpu_arch="MI325X",
        enforce_thresholds=False,
    )


def _display(variant, provenance=None):
    return {label: value for label, value, _is_link in vllm_run_card_display(variant, provenance or {})}


class TestVllmRunCard(unittest.TestCase):
    def test_wide_ep_shows_tp_and_ep_without_pp(self):
        display = _display(_variant(tp=16, dp=16, enable_expert_parallel=True))
        self.assertEqual(display["TP"], "16")
        self.assertEqual(display["EP"], "16")
        self.assertNotIn("PP", display)

    def test_plain_distributed_shows_tp_and_pp_without_ep(self):
        display = _display(_variant(tp=8, pp=2))
        self.assertEqual(display["TP"], "8")
        self.assertEqual(display["PP"], "2")
        self.assertNotIn("EP", display)

    def test_expert_parallel_on_one_dp_rank_is_not_wide_ep(self):
        display = _display(_variant(tp=8, dp=1, enable_expert_parallel=True))
        self.assertEqual(display["PP"], "1")
        self.assertNotIn("EP", display)

    def test_keeps_model_gpu_thresholds_and_report_links(self):
        display = _display(_variant(), {"pytest_html_href": "vllm.html"})
        self.assertEqual(display["Model"], "deepseek-ai/DeepSeek-V4-Flash")
        self.assertEqual(display["GPU"], "MI325X")
        self.assertEqual(display["Thresholds"], "record-only")
        self.assertEqual(display["Pytest report"], "vllm.html")

    def test_vllm_profile_uses_this_hook(self):
        hooks = load_json_profile("vllm")["hooks"]
        self.assertEqual(
            hooks["run_card_display"],
            "cvs.lib.report.profiles.hooks.vllm_run_card:vllm_run_card_display",
        )


if __name__ == "__main__":
    unittest.main()
