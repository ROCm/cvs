"""The per-task modules: evaluation sets that are never silently shortened, and no silent zeros."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cvs.lib.training.pytorch_vision.unittests.test_benchmark import import_vision_module_without_torch

try:
    import torch
except ModuleNotFoundError:
    torch = None


def _module(name):
    """The real task module where torch is installed, otherwise one built on torch stand-ins."""
    if torch is not None:
        return importlib.import_module(f"cvs.lib.training.pytorch_vision.vision_tasks.{name}")
    return import_vision_module_without_torch(name)


_MEAN_STD = ((0.5,) * 3, (0.5,) * 3)


class TestEvaluationSetsAreNeverTruncatedSilently(unittest.TestCase):
    """A requested eval_sample_count beyond the split used to score a shorter set and still pass."""

    def test_detection_names_the_split_that_is_too_short(self):
        detection = _module("detection")
        coco = SimpleNamespace(getImgIds=lambda: list(range(5000)), getAnnIds=lambda **_: [1])
        modules = {"pycocotools": mock.MagicMock(), "pycocotools.coco": SimpleNamespace(COCO=lambda _path: coco)}
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "COCO val2017 has 5000 samples, fewer than the 50000 requested"):
                detection._CocoDetection("/data", "val2017", None, limit=50000)
            self.assertEqual(len(detection._CocoDetection("/data", "val2017", None, limit=10)), 10)
            self.assertEqual(len(detection._CocoDetection("/data", "train2017", None, train=True)), 5000)

    def test_segmentation_names_the_split_that_is_too_short(self):
        segmentation = _module("segmentation")
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "images" / "validation"
            folder.mkdir(parents=True)
            for index in range(3):
                (folder / f"{index}.jpg").touch()
            with self.assertRaisesRegex(ValueError, "ADE20K validation has 3 samples, fewer than the 5 requested"):
                segmentation._Ade20k(root, "val", 8, False, *_MEAN_STD, limit=5)
            self.assertEqual(len(segmentation._Ade20k(root, "val", 8, False, *_MEAN_STD, limit=2)), 2)
            self.assertEqual(len(segmentation._Ade20k(root, "val", 8, False, *_MEAN_STD)), 3)

    def test_chartqa_names_the_split_that_is_too_short(self):
        vlm = _module("vlm")
        rows = [{"image": {"bytes": b""}, "query": f"q{i}", "label": ["a"]} for i in range(4)]
        parquet = SimpleNamespace(read_table=lambda _file, columns: SimpleNamespace(to_pylist=lambda: rows))
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "test-00000.parquet").touch()
            with mock.patch.dict(
                sys.modules, {"pyarrow": SimpleNamespace(parquet=parquet), "pyarrow.parquet": parquet}
            ):
                with self.assertRaisesRegex(ValueError, "ChartQA test has 4 samples, fewer than the 6 requested"):
                    vlm._chartqa_rows(root, "test", 6)
                self.assertEqual(len(vlm._chartqa_rows(root, "test", 3)), 3)
                self.assertEqual(len(vlm._chartqa_rows(root, "test")), 4)
                with self.assertRaisesRegex(FileNotFoundError, "no ChartQA val parquet"):
                    vlm._chartqa_rows(root, "val")


class TestVlmEvaluationShares(unittest.TestCase):
    def test_every_sample_is_scored_once_at_any_world_size(self):
        eval_share = _module("vlm")._eval_share
        for count, world_size, batch in ((128, 40, 4), (128, 16, 4), (64, 8, 4), (7, 8, 2), (1, 5, 1)):
            with self.subTest(count=count, world_size=world_size):
                shares = [eval_share(count, rank, world_size, batch) for rank in range(world_size)]
                scored = sorted(i for share, _ in shares for i in share)
                self.assertEqual(scored, list(range(count)))
                rounds = {rounds for _, rounds in shares}
                self.assertEqual(len(rounds), 1)
                self.assertGreaterEqual(rounds.pop() * batch, max(len(share) for share, _ in shares))


class TestRelaxedMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.match = staticmethod(_module("vlm")._relaxed_match)

    def test_numbers_match_within_five_percent(self):
        self.assertTrue(self.match("104", ["100"]))
        self.assertFalse(self.match("106", ["100"]))
        self.assertTrue(self.match("1,050", ["1000"]))
        self.assertTrue(self.match("50%", ["52"]))

    def test_zero_only_matches_zero(self):
        self.assertTrue(self.match("0", ["0"]))
        self.assertFalse(self.match("0.1", ["0"]))

    def test_text_is_an_exact_match_ignoring_case_and_a_trailing_period(self):
        self.assertTrue(self.match("Blue.", ["blue"]))
        self.assertFalse(self.match("blue-ish", ["blue"]))

    def test_any_reference_answer_may_match(self):
        self.assertTrue(self.match("7", ["3", "7"]))


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestNoSilentZeros(unittest.TestCase):
    def test_a_segmentation_eval_with_no_labelled_pixel_is_an_error_not_zero_miou(self):
        segmentation = _module("segmentation")
        with self.assertRaisesRegex(RuntimeError, "no labelled pixels"):
            segmentation._scores(torch.zeros(3, 3, dtype=torch.int64))

    def test_segmentation_scores_come_from_the_confusion_matrix(self):
        segmentation = _module("segmentation")
        miou, accuracy = segmentation._scores(torch.tensor([[2, 0], [1, 1]]))
        self.assertAlmostEqual(miou, (2 / 3 + 1 / 2) / 2 * 100.0)
        self.assertAlmostEqual(accuracy, 75.0)

    def test_a_classes_absent_from_both_truth_and_prediction_do_not_dilute_miou(self):
        segmentation = _module("segmentation")
        miou, _ = segmentation._scores(torch.tensor([[4, 0, 0], [0, 0, 0], [0, 0, 0]]))
        self.assertAlmostEqual(miou, 100.0)

    def test_detr_with_no_detection_is_an_error_not_zero_map(self):
        detection = _module("detection")
        args = SimpleNamespace(task_options={})
        task = detection.DetectionTask(SimpleNamespace(), args, 0, 1, torch.device("cpu"), 0)
        task._detections = lambda _model: ([], 2.0, 4)
        with (
            mock.patch.object(detection.dist, "all_reduce"),
            mock.patch.object(detection.base, "gather_objects", return_value=[[]]),
        ):
            with self.assertRaisesRegex(RuntimeError, "DETR produced no detections on 4 eval images"):
                task.evaluate(object())


class TestVisionMamba(unittest.TestCase):
    def test_an_unknown_size_is_named(self):
        vim = _module("vim")
        with self.assertRaisesRegex(ValueError, "unknown Vision Mamba model 'vim_huge'"):
            vim.build_vim("vim_huge", 1000, 224)

    def test_a_missing_cuda_scan_fails_loudly_instead_of_falling_back(self):
        vim = _module("vim")
        with mock.patch.dict(sys.modules, {"mamba_ssm": None}):
            with self.assertRaises(ImportError):
                vim.build_vim("vim_tiny", 1000, 224)

    @unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
    def test_every_block_scans_with_the_one_imported_kernel(self):
        vim = _module("vim")
        scan = mock.Mock(name="selective_scan_fn")
        modules = {
            "mamba_ssm": mock.MagicMock(),
            "mamba_ssm.ops": mock.MagicMock(),
            "mamba_ssm.ops.selective_scan_interface": SimpleNamespace(selective_scan_fn=scan),
        }
        with mock.patch.dict(sys.modules, modules):
            model = vim.build_vim("vim_tiny", 10, 32)
        self.assertEqual(len(model.layers), 24)
        self.assertTrue(all(layer.mixer.scan is scan for layer in model.layers))

    @unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
    def test_a_checkpoint_without_a_head_is_named_not_a_key_error(self):
        vim = _module("vim")
        model = vim.VisionMamba(8, 1, scan=None, num_classes=3, image_size=32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vim.pth"
            torch.save({"model": {"cls_token": torch.zeros(1, 1, 8)}}, path)
            with self.assertRaisesRegex(RuntimeError, "has no head.weight"):
                vim._load_pretrained(model, path, 3)


if __name__ == "__main__":
    unittest.main()
