import io
import os
import unittest

try:
    import torch

    from cvs.lib.training.pytorch_training.trainer.runtime import _read_worker_line, versions
except ModuleNotFoundError:
    torch = None


class _Worker:
    def __init__(self, text):
        read_fd, write_fd = os.pipe()
        with os.fdopen(write_fd, "w") as writer:
            writer.write(text)
        self.stdout = io.TextIOWrapper(io.FileIO(read_fd, "r"))
        self.killed = False

    def kill(self):
        self.killed = True

    def wait(self):
        return -9


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestCodeCarbonWorker(unittest.TestCase):
    def test_a_result_line_is_parsed(self):
        worker = _Worker('{"energy_kwh": 0.5}\n')
        self.assertEqual(_read_worker_line(worker, 1), {"energy_kwh": 0.5})
        self.assertFalse(worker.killed)

    def test_a_worker_that_closes_without_a_line_is_killed_and_reported(self):
        worker = _Worker("")
        with self.assertRaisesRegex(RuntimeError, "gave no result"):
            _read_worker_line(worker, 1)
        self.assertTrue(worker.killed)

    def test_versions_name_torch(self):
        self.assertEqual(versions()["torch"], torch.__version__)


if __name__ == "__main__":
    unittest.main()
