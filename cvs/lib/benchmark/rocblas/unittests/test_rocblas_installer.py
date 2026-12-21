"""Unit tests for rocblas_installer."""

import unittest
from unittest.mock import MagicMock

from cvs.lib.benchmark.rocblas.rocblas_installer import (
    build_install_command,
    detect_rocblas_bench,
    detect_rocm_path,
    is_autodetect,
)


class TestRocblasInstaller(unittest.TestCase):
    def test_is_autodetect(self):
        self.assertTrue(is_autodetect(""))
        self.assertTrue(is_autodetect("<changeme>"))
        self.assertFalse(is_autodetect("/opt/rocm"))

    def test_detect_rocm_path_configured_and_auto(self):
        orch = MagicMock()
        self.assertEqual(detect_rocm_path(orch, "/opt/rocm-6.4"), "/opt/rocm-6.4")
        orch.exec.assert_not_called()

        orch.exec.return_value = {"node1": "/opt/rocm/core-7.14\n"}
        self.assertEqual(detect_rocm_path(orch, ""), "/opt/rocm/core-7.14")

        orch.exec.return_value = {"node1": ""}
        self.assertEqual(detect_rocm_path(orch, ""), "/opt/rocm")

    def test_detect_rocblas_bench(self):
        orch = MagicMock()
        orch.exec.return_value = {"node1": "/tmp/cvs_rocblas_bench/build/staging/rocblas-bench\n", "node2": ""}
        paths = detect_rocblas_bench(orch, rocm_path="/opt/rocm/core-7.14")
        self.assertEqual(paths["node1"], "/tmp/cvs_rocblas_bench/build/staging/rocblas-bench")
        self.assertIsNone(paths["node2"])

    def test_build_install_command_uses_sparse_checkout_and_clients_only(self):
        cmd = build_install_command(rocm_path="/opt/rocm/core-7.14", git_ref="rocm-7.2.4")
        self.assertIn("--filter=blob:none", cmd)
        self.assertIn("sparse-checkout set --no-cone", cmd)
        self.assertIn("!/projects/rocblas/library/src/blas3/Tensile/", cmd)
        self.assertIn("-DBUILD_CLIENTS_BENCHMARKS=ON", cmd)
        self.assertIn("-DBUILD_FORTRAN_CLIENTS=OFF", cmd)
        self.assertIn("--target rocblas-bench", cmd)


if __name__ == "__main__":
    unittest.main()
