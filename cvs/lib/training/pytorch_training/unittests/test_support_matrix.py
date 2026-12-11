import json
import unittest
from pathlib import Path

from cvs.lib.support_matrix.support_matrix_lib import evaluate, find_model_entry, load_matrix


SAMPLES = Path(__file__).resolve().parents[4] / "input" / "config_file" / "training" / "pytorch_training"
FRAMEWORK = "pytorch_training"


def _sweeps():
    configs = sorted(SAMPLES.glob("*_config.json"))
    if not configs:
        raise AssertionError(f"no shipped sample configs under {SAMPLES}")
    for path in configs:
        for sweep in json.loads(path.read_text())["training"]["sweeps"]:
            yield path.name, sweep


class TestPyTorchTrainingSupportMatrix(unittest.TestCase):
    def setUp(self):
        self.matrix = load_matrix("training")

    def test_every_shipped_sweep_model_has_an_entry(self):
        missing = {
            (name, sweep["model_path"])
            for name, sweep in _sweeps()
            if find_model_entry(self.matrix, FRAMEWORK, sweep["model_path"]) is None
        }
        self.assertEqual(missing, set())

    def test_shipped_sweeps_are_allowed_on_mi325x(self):
        blocked = []
        for name, sweep in _sweeps():
            entry = find_model_entry(self.matrix, FRAMEWORK, sweep["model_path"])
            platform = {"node0": {"arch": "mi325x", "rocm": "7.2.0"}}
            violations, _ = evaluate(entry, {"precision": [sweep["precision"].lower()]}, platform)
            if violations:
                blocked.append((name, sweep["name"], violations))
        self.assertEqual(blocked, [])

    def test_mx_precisions_are_blocked_below_mi355x(self):
        entry = find_model_entry(self.matrix, FRAMEWORK, "/models/Llama-3.1-8B")
        for arch in ("mi300x", "mi325x"):
            platform = {"node0": {"arch": arch, "rocm": "7.2.0"}}
            for precision in ("mxfp8", "mxfp4"):
                violations, _ = evaluate(entry, {"precision": [precision]}, platform)
                self.assertTrue(violations, f"{precision} should be blocked on {arch}")
        platform = {"node0": {"arch": "mi355x", "rocm": "7.2.0"}}
        self.assertEqual(evaluate(entry, {"precision": ["mxfp4"]}, platform)[0], [])


if __name__ == "__main__":
    unittest.main()
