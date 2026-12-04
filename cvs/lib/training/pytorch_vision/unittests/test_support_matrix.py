import json
import unittest
from pathlib import Path

from cvs.lib.support_matrix.support_matrix_lib import evaluate, find_model_entry, load_matrix


SAMPLES = Path(__file__).resolve().parents[4] / "input" / "config_file" / "training" / "pytorch_vision"
FRAMEWORK = "pytorch_vision"


def _sweeps():
    for path in sorted(SAMPLES.glob("*_config.json")):
        for sweep in json.loads(path.read_text())["training"]["sweeps"]:
            yield path.name, sweep


class TestPyTorchVisionSupportMatrix(unittest.TestCase):
    def setUp(self):
        self.matrix = load_matrix("training")

    def test_every_shipped_sweep_model_has_an_entry(self):
        missing = {
            (name, sweep["model"])
            for name, sweep in _sweeps()
            if find_model_entry(self.matrix, FRAMEWORK, sweep["model"]) is None
        }
        self.assertEqual(missing, set())

    def test_shipped_sweeps_are_allowed_on_mi325x(self):
        platform = {"node0": {"arch": "mi325x", "rocm": "7.2.0"}}
        blocked = []
        for name, sweep in _sweeps():
            entry = find_model_entry(self.matrix, FRAMEWORK, sweep["model"])
            violations, _ = evaluate(entry, {"precision": [sweep["precision"].lower()]}, platform)
            if violations:
                blocked.append((name, sweep["name"], violations))
        self.assertEqual(blocked, [])

    def test_a_model_the_matrix_lacks_is_not_blocked_as_unsupported(self):
        self.assertIsNone(find_model_entry(self.matrix, FRAMEWORK, "not-a-vision-model"))


if __name__ == "__main__":
    unittest.main()
