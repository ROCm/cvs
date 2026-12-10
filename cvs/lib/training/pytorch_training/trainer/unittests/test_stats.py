import math
import unittest

from cvs.lib.training.pytorch_training.trainer.stats import (
    loss_decreased,
    milestone_losses,
    percentile,
    perplexity,
    target_point,
)

SERIES = [{"step": step, "loss": 10.0 - step, "time_seconds": float(step)} for step in range(1, 9)]


class TestStats(unittest.TestCase):
    def test_percentile_interpolates_like_numpy(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(percentile(range(1, 101), 95), 95.05)
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_loss_decreased_needs_enough_finite_points_and_a_negative_slope(self):
        self.assertTrue(loss_decreased([3.0, 2.5, 2.6, 2.0], 2))
        self.assertFalse(loss_decreased([2.0, 2.5], 2))
        self.assertFalse(loss_decreased([3.0, 2.0], 3))
        self.assertFalse(loss_decreased([3.0, math.nan, 2.0], 2))

    def test_perplexity_stays_finite_for_a_diverged_run(self):
        self.assertAlmostEqual(perplexity(math.log(20.0)), 20.0)
        self.assertTrue(math.isfinite(perplexity(5000.0)))

    def test_milestone_losses_report_only_reached_steps(self):
        self.assertEqual(milestone_losses(SERIES, [2, 100]), {"loss_step_2": 8.0})


class TestTargetPoint(unittest.TestCase):
    def test_no_target_and_unreached_targets_yield_none(self):
        self.assertIsNone(target_point(SERIES, []))
        self.assertIsNone(target_point(SERIES, [], train_loss=0.5))
        self.assertIsNone(target_point(SERIES, [], train_loss=7.0, eval_loss=3.0))

    def test_the_later_of_two_targets_counts(self):
        evaluations = [{"step": 6, "eval_loss": 3.0, "time_seconds": 6.5}]
        self.assertEqual(target_point(SERIES, evaluations, train_loss=7.0)["step"], 3)
        self.assertEqual(target_point(SERIES, evaluations, train_loss=7.0, eval_loss=3.5)["step"], 6)


if __name__ == "__main__":
    unittest.main()
