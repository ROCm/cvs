import unittest

try:
    import torch

    from cvs.lib.training.pytorch_training.trainer.step import _cross_entropy, evaluation_windows
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestEvaluationWindows(unittest.TestCase):
    def test_windows_are_split_across_data_ranks(self):
        self.assertEqual(evaluation_windows(64, 8, 16), 4)
        self.assertEqual(evaluation_windows(64, 8, 16 // 4), 8)
        self.assertEqual(evaluation_windows(3, 8, 16), 1)

    def test_no_held_out_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no full windows"):
            evaluation_windows(0, 8, 1)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestChunkedCrossEntropy(unittest.TestCase):
    def test_chunked_loss_and_gradient_match_the_full_loss(self):
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(2, 7, 11, generator=generator, dtype=torch.bfloat16)
        labels = torch.randint(0, 11, (2, 7), generator=generator)
        labels[0, 0] = -100
        results = []
        for chunk in (0, 3):
            leaf = logits.clone().requires_grad_()
            loss = _cross_entropy(leaf, labels, chunk)
            loss.backward()
            results.append((loss.detach(), leaf.grad.float()))
        torch.testing.assert_close(results[1][0], results[0][0])
        torch.testing.assert_close(results[1][1], results[0][1], rtol=1e-2, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
