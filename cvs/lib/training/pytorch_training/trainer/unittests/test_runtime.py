import importlib.metadata
import unittest
from unittest import mock

try:
    import torch

    from cvs.lib.training.pytorch_training.trainer.runtime import versions
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestVersions(unittest.TestCase):
    def test_versions_name_torch(self):
        self.assertEqual(versions()["torch"], torch.__version__)

    def test_a_package_that_is_not_installed_is_left_out(self):
        with mock.patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError):
            report = versions()
        self.assertEqual(set(report), {"torch", "hip"})


if __name__ == "__main__":
    unittest.main()
