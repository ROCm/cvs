"""Unit tests for rocblas_config."""

import json
import os
import tempfile
import unittest

from cvs.lib.benchmark.rocblas.rocblas_config import load_rocblas_config, load_rocblas_thresholds


class TestRocblasConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _write(self, name, data):
        path = os.path.join(self._tmp.name, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return path

    def test_load_config_and_sibling_thresholds(self):
        self._write(
            "mi325x_threshold.json",
            {"expected_results": {"fp32_gemm_4000": {"min_gflops": 94100}}},
        )
        cfg_path = self._write(
            "mi325x.json",
            {
                "rocblas": {
                    "threshold_json": "mi325x_threshold.json",
                    "rocm_path": "<changeme>",
                    "benchmarks": {"fp32_gemm_4000": {"args": ["-f", "gemm"]}},
                }
            },
        )
        cfg = load_rocblas_config(cfg_path)
        self.assertIn("fp32_gemm_4000", cfg["benchmarks"])
        thresholds = load_rocblas_thresholds(cfg)
        self.assertEqual(thresholds["fp32_gemm_4000"]["min_gflops"], 94100)

    def test_rejects_unresolved_non_autodetect_placeholder(self):
        cfg_path = self._write(
            "bad.json",
            {
                "rocblas": {
                    "build_root": "/<changeme>/rocblas",
                    "benchmarks": {"fp32": {"args": ["-f", "gemm"]}},
                }
            },
        )
        with self.assertRaises(ValueError):
            load_rocblas_config(cfg_path)

    def test_rejects_empty_benchmarks(self):
        cfg_path = self._write("empty.json", {"rocblas": {"benchmarks": {}}})
        with self.assertRaises(ValueError):
            load_rocblas_config(cfg_path)

    def test_rejects_benchmark_without_args_or_yaml(self):
        cfg_path = self._write("no_args.json", {"rocblas": {"benchmarks": {"fp32": {}}}})
        with self.assertRaises(ValueError):
            load_rocblas_config(cfg_path)

    def test_missing_threshold_file_raises(self):
        cfg_path = self._write(
            "missing_thresh.json",
            {
                "rocblas": {
                    "threshold_json": "does_not_exist.json",
                    "benchmarks": {"fp32": {"yaml_file": "gemm_problems.yaml"}},
                }
            },
        )
        cfg = load_rocblas_config(cfg_path)
        with self.assertRaises(FileNotFoundError):
            load_rocblas_thresholds(cfg)

    def test_no_threshold_json_returns_empty(self):
        cfg_path = self._write(
            "no_thresh.json",
            {"rocblas": {"benchmarks": {"fp32": {"args": ["-f", "gemm"]}}}},
        )
        cfg = load_rocblas_config(cfg_path)
        self.assertEqual(load_rocblas_thresholds(cfg), {})


if __name__ == "__main__":
    unittest.main()
