"""Unit tests for rocblas_thresholds."""

import unittest

from cvs.lib.benchmark.rocblas.rocblas_thresholds import (
    evaluate_benchmark_results,
    threshold_for_benchmark,
)


class TestRocblasThresholds(unittest.TestCase):
    def test_threshold_for_benchmark(self):
        thresholds = {"fp32": {"min_gflops": 94100}, "bf16": 130600, "ungated": {"min_gflops": None}}
        self.assertEqual(threshold_for_benchmark(thresholds, "fp32"), 94100.0)
        self.assertEqual(threshold_for_benchmark(thresholds, "bf16"), 130600.0)
        self.assertIsNone(threshold_for_benchmark(thresholds, "ungated"))
        self.assertIsNone(threshold_for_benchmark(thresholds, "missing"))

    def test_evaluate_pass_and_fail(self):
        thresholds = {"fp32": {"min_gflops": 94100}}
        node_gpu_gflops = {"node1": {0: 98401.6, 1: 90000.0}}
        verdicts, failures = evaluate_benchmark_results("fp32", node_gpu_gflops, thresholds, enforce=True)
        self.assertEqual(len(verdicts), 2)
        self.assertEqual(verdicts[0]["status"], "pass")
        self.assertEqual(verdicts[1]["status"], "fail")
        self.assertEqual(len(failures), 1)
        self.assertIn("node1 GPU 1", failures[0])

    def test_evaluate_report_only_when_threshold_missing(self):
        verdicts, failures = evaluate_benchmark_results("fp32", {"node1": {0: 50000.0}}, {}, enforce=True)
        self.assertEqual(failures, [])
        self.assertEqual(verdicts[0]["status"], "report_only")

    def test_evaluate_missing_measurement_fails_even_without_threshold(self):
        verdicts, failures = evaluate_benchmark_results("fp32", {"node1": {0: None}}, {}, enforce=True)
        self.assertEqual(verdicts[0]["status"], "fail")
        self.assertEqual(len(failures), 1)


if __name__ == "__main__":
    unittest.main()
