import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch

    from cvs.lib.training.pytorch_training.trainer.data import (
        SyntheticTokens,
        TokenWindows,
        data_parallel,
        micro_batch_indices,
    )
except ModuleNotFoundError:
    torch = None


def _args(tensor_parallel, micro_batch_size=2, ga=2):
    return SimpleNamespace(
        tensor_parallel=tensor_parallel, micro_batch_size=micro_batch_size, gradient_accumulation_steps=ga
    )


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestDataParallelBatches(unittest.TestCase):
    def test_tp_group_reads_one_batch(self):
        args = _args(4)
        self.assertEqual(data_parallel(5, 8, args), (1, 2))
        self.assertEqual(micro_batch_indices(3, 1, args, 0, 8), micro_batch_indices(3, 1, args, 3, 8))
        self.assertNotEqual(micro_batch_indices(3, 1, args, 0, 8), micro_batch_indices(3, 1, args, 4, 8))

    def test_data_ranks_cover_each_step_once(self):
        for tp in (1, 2, 4, 8):
            args = _args(tp)
            seen = sorted(
                index
                for rank in range(0, 8, tp)
                for micro in range(args.gradient_accumulation_steps)
                for index in micro_batch_indices(5, micro, args, rank, 8)
            )
            per_step = args.micro_batch_size * args.gradient_accumulation_steps * (8 // tp)
            self.assertEqual(seen, list(range(5 * per_step, 6 * per_step)), tp)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestTokenSources(unittest.TestCase):
    def test_token_windows_are_a_pure_function_of_the_sample_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.bin"
            np.arange(100, dtype=np.uint32).tofile(path)
            windows = TokenWindows(str(path), 8)
            self.assertEqual(windows.count, 12)
            inputs, labels = windows.batch([3, 4], "cpu")
            again, _ = windows.batch([3, 4], "cpu")
            torch.testing.assert_close(inputs, again)
            torch.testing.assert_close(inputs[:, 1:], labels[:, :-1])
            self.assertEqual(windows.window(2, shuffle=False).tolist(), list(range(16, 25)))

    def test_a_file_shorter_than_one_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.bin"
            np.arange(5, dtype=np.uint32).tofile(path)
            with self.assertRaisesRegex(ValueError, "fewer than one 8-token window"):
                TokenWindows(str(path), 8)

    def test_synthetic_tokens_repeat_for_the_same_samples(self):
        source = SyntheticTokens(vocab_size=50, seq_len=6, seed=1)
        first, _ = source.batch([10, 11], "cpu")
        second, _ = source.batch([10, 11], "cpu")
        torch.testing.assert_close(first, second)
        self.assertEqual(tuple(first.shape), (2, 6))
        self.assertLess(int(first.max()), 50)


if __name__ == "__main__":
    unittest.main()
