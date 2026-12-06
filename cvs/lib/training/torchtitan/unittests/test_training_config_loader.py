'''Unit tests for TorchTitan gpus_per_node config.'''

import copy
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from cvs.lib.training.torchtitan.utils import training_config_loader
from cvs.lib.training.torchtitan.utils.training_config_loader import TorchTitanVariantConfig
from cvs.unittests.support import TMP


def _config(**overrides):
    data = {
        "gpu_name": "MI355X",
        "enforce_thresholds": False,
        "paths": {
            "hf_token_file": f"{TMP}/token",
            "log_dir": f"{TMP}/logs",
            "scripts_dir": f"{TMP}/scripts",
            "data_cache_dir": f"{TMP}/cache",
        },
        "container": {
            "name": "torchtitan",
            "image": "rocm/torchtitan:test",
            "runtime": {"name": "docker"},
        },
        "train_params": {
            "model_name": "llama3_1_8b",
            "micro_batch_size": "1",
            "global_batch_size": "8",
            "precision": "BF16",
        },
        "sweep": {
            "combinations": {"default": {"name": "default"}},
            "runs": ["default"],
        },
        "thresholds": {"MBS=1,GBS=16,PRECISION=BF16": {}},
    }
    data.update(overrides)
    return TorchTitanVariantConfig.model_validate(data)


class TestGpusPerNode(unittest.TestCase):
    def test_defaults_to_eight(self):
        self.assertEqual(_config().gpus_per_node, 8)

    def test_reads_config_value(self):
        self.assertEqual(_config(gpus_per_node=4).gpus_per_node, 4)

    def test_rejects_non_positive(self):
        with self.assertRaises(ValidationError):
            _config(gpus_per_node=0)


class TestLoadTrainingVariantPlaceholders(unittest.TestCase):
    """load_training_variant names every unfilled field, after exempting unused checkpoint fields."""

    def setUp(self):
        valid = _config()
        self.thresholds = valid.thresholds
        self.raw = copy.deepcopy(
            {k: v for k, v in valid.model_dump(mode="json", exclude_unset=True).items() if k != "thresholds"}
        )

    def _load(self):
        with patch.object(training_config_loader, "substitute_config", return_value=(self.raw, self.thresholds)):
            return training_config_loader.load_training_variant("variant.json", {})

    def test_a_filled_config_loads(self):
        self.assertEqual(self._load().container.image, "rocm/torchtitan:test")

    def test_every_unfilled_field_is_named(self):
        self.raw["paths"]["log_dir"] = "<detect>"
        self.raw["container"]["image"] = "<changeme>"
        with self.assertRaisesRegex(
            ValueError, r"^config has unfilled placeholders in: paths\.log_dir, container\.image$"
        ):
            self._load()

    def test_unused_checkpoint_mount_is_exempt(self):
        self.raw["checkpoint"] = {"enforce": False, "checkpoint_dir": "<changeme>"}
        self.raw["container"]["runtime"]["args"] = {"volumes": ["<changeme>:<changeme>", "/data:/data"]}
        self.assertEqual(self._load().container.runtime.args["volumes"], ["/data:/data"])

    def test_other_unfilled_volume_is_rejected_with_checkpoint_off(self):
        self.raw["checkpoint"] = {"enforce": False, "checkpoint_dir": "<changeme>"}
        self.raw["container"]["runtime"]["args"] = {
            "volumes": ["<changeme>:<changeme>", "<changeme-models-mount>:/models"]
        }
        with self.assertRaisesRegex(ValueError, r"unfilled placeholders in: container\.runtime\.args\.volumes\[0\]$"):
            self._load()

    def test_checkpoint_mount_is_checked_with_checkpoint_on(self):
        self.raw["checkpoint"] = {"enforce": True, "checkpoint_dir": "/ckpt"}
        self.raw["container"]["runtime"]["args"] = {"volumes": ["<changeme>:/ckpt"]}
        with self.assertRaisesRegex(ValueError, "container\\.runtime\\.args\\.volumes\\[0\\]"):
            self._load()


if __name__ == "__main__":
    unittest.main()
