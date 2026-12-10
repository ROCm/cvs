'''Unit tests for the PyTorch Vision and PyTorch Training Run Deck run-card hooks.'''

import unittest
from types import SimpleNamespace

from cvs.lib.report.profiles.hooks.pytorch_run_card import (
    pytorch_training_run_card_display,
    pytorch_vision_run_card_display,
)

_DASH = "\u2014"


def _by_label(rows):
    return {label: (value, is_link) for label, value, is_link in rows}


class TestPyTorchVisionRunCard(unittest.TestCase):
    def test_single_node_run_lists_workload_model_gpu_image_and_thresholds(self):
        variant = SimpleNamespace(
            gpu_arch="MI325X",
            enforce_thresholds=True,
            model=SimpleNamespace(id="resnet50"),
            training=SimpleNamespace(workload="classification", distributed=False),
            container=SimpleNamespace(image="rocm/pytorch-vision:rocal"),
        )
        rows = _by_label(pytorch_vision_run_card_display(variant, {}))
        self.assertEqual(rows["Workload"][0], "classification")
        self.assertEqual(rows["Model"][0], "resnet50")
        self.assertEqual(rows["GPU"][0], "MI325X")
        self.assertEqual(rows["Framework"][0], "PyTorch Vision")
        self.assertEqual(rows["Mode"][0], "single-node")
        self.assertEqual(rows["Image"][0], "rocm/pytorch-vision:rocal")
        self.assertEqual(rows["Thresholds"][0], "enforced")

    def test_distributed_run_is_labelled_distributed(self):
        variant = SimpleNamespace(training=SimpleNamespace(distributed=True))
        rows = _by_label(pytorch_vision_run_card_display(variant, {}))
        self.assertEqual(rows["Mode"][0], "distributed")

    def test_container_given_as_a_mapping_supplies_the_image(self):
        variant = SimpleNamespace(container={"image": "registry/vision:1"})
        rows = _by_label(pytorch_vision_run_card_display(variant, {}))
        self.assertEqual(rows["Image"][0], "registry/vision:1")

    def test_gpu_name_is_used_when_the_architecture_is_missing(self):
        variant = SimpleNamespace(gpu_name="MI300X")
        rows = _by_label(pytorch_vision_run_card_display(variant, {}))
        self.assertEqual(rows["GPU"][0], "MI300X")

    def test_a_variant_without_details_shows_dashes_and_record_only_thresholds(self):
        rows = _by_label(pytorch_vision_run_card_display(SimpleNamespace(), None))
        for label in ("Workload", "Model", "GPU", "Image"):
            self.assertEqual(rows[label][0], _DASH, label)
        self.assertEqual(rows["Mode"][0], "single-node")
        self.assertEqual(rows["Thresholds"][0], "record-only")
        self.assertNotIn("Pytest report", rows)
        self.assertNotIn("Run log", rows)

    def test_report_and_log_links_come_from_the_provenance(self):
        provenance = {"pytest_html_href": "report.html", "log_file_href": "run.log"}
        rows = _by_label(pytorch_vision_run_card_display(SimpleNamespace(), provenance))
        self.assertEqual(rows["Pytest report"], ("report.html", True))
        self.assertEqual(rows["Run log"], ("run.log", True))


class TestPyTorchTrainingRunCard(unittest.TestCase):
    def test_models_come_from_the_enabled_sweeps_when_the_variant_names_none(self):
        sweeps = [
            SimpleNamespace(model="llama-3.1-8b"),
            SimpleNamespace(model="llama-3.1-8b"),
            SimpleNamespace(model="qwen"),
        ]
        variant = SimpleNamespace(
            training=SimpleNamespace(workload="W2", distributed=True, enabled_sweeps=lambda: sweeps)
        )
        rows = _by_label(pytorch_training_run_card_display(variant, {}))
        self.assertEqual(rows["Framework"][0], "PyTorch Training")
        self.assertEqual(rows["Model"][0], "llama-3.1-8b, qwen")
        self.assertEqual(rows["Mode"][0], "distributed")


if __name__ == "__main__":
    unittest.main()
