'''Unit tests for framework parity panel.'''

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from cvs.lib.report.compare import build_framework_parity_row
from cvs.lib.report.panels.framework_parity import build_framework_parity_panel
from cvs.lib.report.panels.panel_builder import ComparisonPanelBuilder
from cvs.lib.report.testing.fixtures import generic_inference_report_config


class TestFrameworkParity(unittest.TestCase):
    def test_framework_parity_row_ratio(self):
        cell = {
            "cell_id": "ISL=128,OSL=32,TP=8,CONC=1",
            "host": "10.0.0.1",
            "concurrency": 1,
            "actuals": {"client.output_throughput": 2000.0, "client.mean_ttft_ms": 100.0},
        }
        ref = {
            "cell_id": "ISL=128,OSL=32,TP=8,CONC=1",
            "host": "10.0.0.1",
            "concurrency": 1,
            "actuals": {"client.output_throughput": 1000.0, "client.mean_ttft_ms": 50.0},
        }
        row = build_framework_parity_row(
            cell,
            ref,
            headline_metric="client.output_throughput",
            ratio_metric_key="compare.vllm.output_throughput_ratio",
            ttft_metric_key="compare.vllm.mean_ttft_ms_ratio",
        )
        self.assertEqual(row["compare.vllm.output_throughput_ratio"], 2.0)
        self.assertEqual(row["compare.vllm.mean_ttft_ms_ratio"], 2.0)

    def test_framework_parity_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.json"
            ref.write_text(
                json.dumps(
                    {
                        "cells": [
                            {
                                "cell_id": "ISL=128,OSL=32,TP=8,CONC=1",
                                "host": "10.0.0.1",
                                "concurrency": 1,
                                "actuals": {"client.output_throughput": 1000.0},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            current = [
                {
                    "cell_id": "ISL=128,OSL=32,TP=8,CONC=1",
                    "host": "10.0.0.1",
                    "concurrency": 1,
                    "actuals": {"client.output_throughput": 900.0},
                }
            ]
            panel = build_framework_parity_panel(current, ref, driver="vllm_atom")
            self.assertIsNotNone(panel)
            self.assertEqual(panel["rows"][0]["compare.vllm.output_throughput_ratio"], 0.9)

    def test_the_report_compares_under_the_atom_driver_of_the_run(self):
        cell = {"cell_id": "ISL=128,OSL=32,TP=8,CONC=1", "host": "10.0.0.1", "concurrency": 1}
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.json"
            ref.write_text(json.dumps({"cells": [{**cell, "actuals": {"client.output_throughput": 1000.0}}]}))
            config = replace(generic_inference_report_config(), framework_parity_ref_json=str(ref))
            current = [{**cell, "actuals": {"client.output_throughput": 900.0}}]
            cases = (
                (SimpleNamespace(atom=SimpleNamespace(driver="sglang")), "compare.sglang"),
                (None, "compare.framework"),
            )
            for variant, prefix in cases:
                with self.subTest(prefix=prefix):
                    panels = ComparisonPanelBuilder(config).build(current, variant_config=variant)
                    self.assertEqual(panels["framework_parity"]["rows"][0][f"{prefix}.output_throughput_ratio"], 0.9)


if __name__ == "__main__":
    unittest.main()
