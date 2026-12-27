"""Unit tests for rocblas_parser."""

import unittest

from cvs.lib.benchmark.rocblas.rocblas_parser import (
    best_gflops,
    build_rocblas_command,
    parse_rocblas_output,
)


class TestRocblasParser(unittest.TestCase):
    def test_parse_gemm_output(self):
        sample = (
            "rocBLAS info: Time taken is 100 ms.\n"
            "transA,transB,M,N,K,alpha,lda,beta,ldb,ldc,cold_iters,hot_iters,rocblas-Gflops,us\n"
            "N,T,4000,4000,4000,1,4000,0,4000,4000, 2, 10, 98401.6, 1300.79\n"
        )
        rows = parse_rocblas_output(sample)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["gflops"], 98401.6)
        self.assertAlmostEqual(rows[0]["us"], 1300.79)
        self.assertNotIn("gb_s", rows[0])

    def test_parse_output_with_gb_s_and_multiple_rows(self):
        sample = (
            "a_type,N,cold_iters,hot_iters,rocblas-Gflops,rocblas-GB/s,us\n"
            "f32_r,4096, 2, 10, 2.53, 15.22, 3.22\n"
            "a_type,N,cold_iters,hot_iters,rocblas-Gflops,rocblas-GB/s,us\n"
            "f32_r,8192, 2, 10, 5.10, 30.44, 6.10\n"
        )
        rows = parse_rocblas_output(sample)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["gb_s"], 15.22)
        self.assertAlmostEqual(best_gflops([rows]), 5.10)

    def test_parse_empty_or_malformed_output(self):
        self.assertEqual(parse_rocblas_output("no csv here\n"), [])
        self.assertIsNone(best_gflops([[]]))

    def test_build_command_cli_args(self):
        cmd = build_rocblas_command(
            "/opt/rocm/bin/rocblas-bench",
            {"args": ["-f", "gemm", "-r", "s"]},
            gpu_id=2,
            hot_iters=10,
            cold_iters=2,
            env_vars={"OMP_WAIT_POLICY": "PASSIVE"},
        )
        self.assertIn("ROCR_VISIBLE_DEVICES=2", cmd)
        self.assertIn("OMP_WAIT_POLICY=PASSIVE", cmd)
        self.assertIn("/opt/rocm/bin/rocblas-bench -f gemm -r s -i 10 -j 2", cmd)

    def test_build_command_yaml_mode(self):
        cmd = build_rocblas_command(
            "/opt/rocm/bin/rocblas-bench",
            {"yaml_file": "/tmp/gemm_problems.yaml"},
            gpu_id=0,
        )
        self.assertIn("--yaml /tmp/gemm_problems.yaml --log_datatype", cmd)


if __name__ == "__main__":
    unittest.main()
