import unittest
from types import SimpleNamespace

from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.config_adapter import resolve_report_config
from cvs.lib.report.training_cells import build_training_cells
from cvs.lib.training.pytorch_training.utils.rundeck_adapter import (
    flat_train_res_from_training,
    training_cell_dimensions,
)

SWEEP = "W2-LLAMA-3.1-8B-BF16-SL8192-MBS4-GBS128"


def _variant(global_batch_size=128, gradient_accumulation_steps=None):
    sweep = SimpleNamespace(
        model="llama-3.1-8b",
        precision="BF16",
        seq_len=8192,
        micro_batch_size=4,
        global_batch_size=global_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    def lookup(name):
        if name != SWEEP:
            raise KeyError(name)
        return sweep

    return SimpleNamespace(sweep=lookup, gpu_name="MI325X", enforce_thresholds=False, thresholds={})


def _results():
    return {
        SWEEP: {
            "node0": {
                "training.tokens_per_sec_per_gpu": 9799.0,
                "training.final_loss": 7.1,
                "training.peak_memory_used_gb": None,
            }
        }
    }


class TestCellDimensions(unittest.TestCase):
    def test_dimensions_come_from_the_sweep_record(self):
        self.assertEqual(
            training_cell_dimensions(_variant(), SWEEP),
            {"model": "llama-3.1-8b", "precision": "BF16", "seq": "8192", "mbs": "4", "gbs": "128"},
        )

    def test_a_sweep_set_by_accumulation_shows_its_ga(self):
        dims = training_cell_dimensions(_variant(None, 4), SWEEP)
        self.assertEqual(dims["gbs"], "GA4")

    def test_an_unknown_sweep_has_empty_dimensions(self):
        self.assertEqual(set(training_cell_dimensions(_variant(), "other").values()), {""})


class TestFlatTrainRes(unittest.TestCase):
    def test_finite_metrics_and_the_loss_curve_are_kept(self):
        combo = flat_train_res_from_training(_results(), {SWEEP: [(1, 9.0), (2, float("nan")), (3, 8.0)]})[SWEEP]
        self.assertEqual(combo["tokens_per_sec_per_gpu"], ["9799.0"])
        self.assertEqual(combo["final_loss"], ["7.1"])
        self.assertNotIn("peak_memory_used_gb", combo)
        self.assertEqual(combo["_loss_curve"], [[1, 9.0], [3, 8.0]])

    def test_cells_use_the_llm_dimensions(self):
        config = resolve_report_config(load_json_profile("pytorch_training_single"))
        cells = build_training_cells(config, _variant(), flat_train_res_from_training(_results()), {})
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["model"], "llama-3.1-8b")
        self.assertEqual(cells[0]["gbs"], "128")
        self.assertIn("training.tokens_per_sec_per_gpu", cells[0]["actuals"])


if __name__ == "__main__":
    unittest.main()
