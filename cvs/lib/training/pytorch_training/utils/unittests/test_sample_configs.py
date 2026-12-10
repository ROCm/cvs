import json
import tempfile
import unittest
import warnings
from pathlib import Path

from cvs.lib.training.pytorch_training.utils.config_loader import load_training_variant
from cvs.lib.utils.placeholders import PLACEHOLDER_RE

SAMPLES = Path(__file__).resolve().parents[5] / "input" / "config_file" / "training" / "pytorch_training"
HOST_LIBIBVERBS = "/usr/lib/x86_64-linux-gnu/libibverbs.so.1"
HOST_BNXT_PROVIDER = "/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so"


def _configs():
    configs = sorted(SAMPLES.glob("*_config.json"))
    if not configs:
        raise AssertionError(f"no shipped sample configs under {SAMPLES}")
    return configs


class TestSampleConfigs(unittest.TestCase):
    def test_shipped_samples_load_once_placeholders_are_filled(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for path in SAMPLES.glob("*_threshold.json"):
            (root / path.name).write_text(path.read_text())
        for path in _configs():
            raw = path.read_text()
            filled = root / path.name
            filled.write_text(PLACEHOLDER_RE.sub("/filled", raw))
            nodes = 2 if json.loads(raw)["training"]["distributed"] else 1
            cluster = {"username": "tester", "node_dict": {f"node{i}": {} for i in range(nodes)}}
            with self.subTest(config=path.name):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    load_training_variant(str(filled), cluster)

    def test_every_config_has_its_threshold_file_and_the_reverse(self):
        configs = {path.name.removesuffix("_config.json") for path in _configs()}
        thresholds = {path.name.removesuffix("_threshold.json") for path in SAMPLES.glob("*_threshold.json")}
        self.assertEqual(configs, thresholds)

    def test_shipped_containers_are_unprivileged_with_read_only_inputs(self):
        for path in _configs():
            with self.subTest(config=path.name):
                args = json.loads(path.read_text())["container"]["runtime"]["args"]
                self.assertIs(args["privileged"], False)
                self.assertIs(args["mount_host_ssh"], False)
                self.assertNotIn("devices", args)
                targets = {volume.split(":")[1]: volume.endswith(":ro") for volume in args["volumes"]}
                expected = {
                    "{paths.log_dir}": False,
                    "/models": True,
                    "/data": True,
                    "/tokens": False,
                    "/scratch": False,
                }
                if "_distributed_" in path.name:
                    expected.update({HOST_BNXT_PROVIDER: True, HOST_LIBIBVERBS: True})
                self.assertEqual(targets, expected)

    def test_only_distributed_samples_swap_in_the_host_libibverbs(self):
        for path in _configs():
            with self.subTest(config=path.name):
                training = json.loads(path.read_text())["training"]
                if "_distributed_" in path.name:
                    self.assertEqual(training["host_libibverbs"], HOST_LIBIBVERBS)
                else:
                    self.assertNotIn("host_libibverbs", training)

    def test_an_unfilled_sample_is_rejected_by_path_without_echoing_the_marker(self):
        with self.assertRaisesRegex(ValueError, r"config has unfilled placeholders in: \S") as caught:
            load_training_variant(str(_configs()[0]), {"username": "u"})
        self.assertNotIn("<changeme", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
