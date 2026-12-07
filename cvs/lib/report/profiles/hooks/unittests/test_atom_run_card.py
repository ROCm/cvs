'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for the ATOM run-card hook.
'''

import unittest

from cvs.lib.inference.atom.unittests.atom_variants import make_variant
from cvs.lib.report.profiles.hooks.atom_run_card import atom_run_card_display

DASH = "\u2014"


def _rows(variant, provenance):
    return {label: (value, is_link) for label, value, is_link in atom_run_card_display(variant, provenance)}


class TestAtomRunCardDisplay(unittest.TestCase):
    def test_rows_read_the_shared_config_fields(self):
        variant = make_variant(driver="vllm_atom", tp=4, model="org/model", enforce_thresholds=True)
        rows = _rows(variant, {"config_file": "/c/mi355x_atom_vllm_model_single.json"})
        self.assertEqual(rows["Model"], ("org/model", False))
        self.assertEqual(rows["GPU"], ("mi355x", False))
        self.assertEqual(rows["Driver"], ("vllm_atom", False))
        self.assertEqual(rows["Image pin"], ("rocm/atom:latest", False))
        self.assertEqual(rows["TP"], ("4", False))
        self.assertEqual(rows["Thresholds"], ("enforced", False))

    def test_the_gpu_row_is_a_dash_when_the_file_name_does_not_name_a_gpu(self):
        variant = make_variant()
        self.assertEqual(_rows(variant, {"config_file": "/c/custom.json"})["GPU"], (DASH, False))
        self.assertEqual(_rows(variant, {})["GPU"], (DASH, False))

    def test_the_report_links_follow_the_run_card_rows(self):
        rows = _rows(make_variant(), {"pytest_html_href": "report.html", "log_file_href": "run.log"})
        self.assertEqual(rows["Pytest report"], ("report.html", True))
        self.assertEqual(rows["Run log"], ("run.log", True))


if __name__ == "__main__":
    unittest.main()
