'''Unit tests for the SGLang Run Deck metric contract in cvs/lib/report/profiles/sglang.json.'''

import json
import tempfile
import unittest
from pathlib import Path

from cvs.lib.inference.sglang.unittests._fixtures import sglang_config
from cvs.lib.report.panels.prev_run import build_prev_run_panel
from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.config_adapter import build_inference_config_from_profile
from cvs.lib.report.rundeck.payload import build_rundeck_payload

CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=64"
CONTRACT = {"id": "sglang-shared", "version": 1}


class TestSglangBaselineContract(unittest.TestCase):
    def _panel(self, baseline):
        config = build_inference_config_from_profile(load_json_profile("sglang"))
        cells = [{"cell_id": CELL, "host": "n0", "actuals": {"output_throughput": 90.0}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sglang_run_deck.json"
            path.write_text(json.dumps(baseline))
            return build_prev_run_panel(
                cells,
                path,
                headline_metric=config.headline_metric,
                expected_suite_id=config.suite_id,
                expected_metric_contract=config.metric_contract,
            )

    def test_report_before_shared_names_is_refused_with_reason(self):
        old = {
            "schema_version": 1,
            "suite_id": "sglang",
            "cells": [{"cell_id": CELL, "host": "n0", "actuals": {"output_throughput_per_sec": 100.0}}],
        }
        panel = self._panel(old)
        self.assertFalse(panel["compatible"])
        self.assertEqual(panel["rows"], [])
        self.assertIn("metric_contract", panel["incompatibility"])
        self.assertIn("sglang-shared", panel["incompatibility"])

    def test_report_with_shared_names_is_compared(self):
        current = {
            "schema_version": 1,
            "suite_id": "sglang",
            "metric_contract": CONTRACT,
            "cells": [{"cell_id": CELL, "host": "n0", "actuals": {"output_throughput": 100.0}}],
        }
        panel = self._panel(current)
        self.assertTrue(panel["compatible"])
        self.assertEqual(len(panel["rows"]), 1)

    def test_fresh_deck_writes_the_contract(self):
        key = ("m", "mi325", "1024", "256", "bench_serv_random", "32")
        payload = build_rundeck_payload(
            profile=load_json_profile("sglang"),
            store={
                "inf_res_dict": {key: {"n0": {"output_throughput": 2.0}}},
                "variant_config": sglang_config("single"),
                "lifecycle_report": {},
            },
        )
        self.assertEqual(payload["metric_contract"], CONTRACT)
        self.assertEqual(payload["viewer_config"]["metric_contract"], CONTRACT)


if __name__ == "__main__":
    unittest.main()
