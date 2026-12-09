"""The HF Trainer harness: honest step counts, no invented readings, exact evaluation."""

import contextlib
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cvs.lib.training.pytorch_vision.unittests.test_benchmark import (
    _load_benchmark_without_torch,
    import_vision_module_without_torch,
)

try:
    import torch

    from cvs.lib.training.pytorch_vision import benchmark
    from cvs.lib.training.pytorch_vision.vision_tasks import hf_trainer as real_hf
except ModuleNotFoundError:
    torch = None
    benchmark = None
    real_hf = None


def _module(name):
    """The real task module where torch is installed, otherwise one built on torch stand-ins."""
    if torch is not None:
        return importlib.import_module(f"cvs.lib.training.pytorch_vision.vision_tasks.{name}")
    return import_vision_module_without_torch(name)


def _args(**overrides):
    values = dict(
        workload="W6",
        model="vit_base",
        backend="transformers",
        precision="BF16",
        image_size=8,
        batch_size=2,
        gradient_accumulation_steps=2,
        warmup_steps=2,
        measure_steps=50,
        max_duration_seconds=None,
        phase="smoke",
        run_mode="smoke",
        data_mode="dataset",
        rocal_device="gpu",
        augmentation="standard",
        dataset_path="/data",
        pretrained=False,
        task="classification",
        model_id="google/vit-base-patch16-224",
        fsdp_strategy="full_shard",
        training_flops_per_image=1e9,
        peak_tflops_per_gpu=100.0,
        loss_curve_sample_every=1,
        loss_curve_minimum_points=2,
        loader_warmup_steps=5,
        loader_benchmark_steps=20,
        milestone_steps="2,3",
        setup_timeout_seconds=30,
        keep_checkpoint=False,
        checkpoint_path=None,
        eval_sample_count=5,
        num_classes=4,
        task_options={"input_normalization": "imagenet"},
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _timer(hf, warmup, total, step_seconds=0.01, startup_seconds=0.05, milestones=()):
    now = [0.0]
    timer = hf._HFStepTimer(warmup_steps=warmup, milestones=set(milestones))
    with mock.patch.object(hf.time, "perf_counter", side_effect=lambda: now[0]):
        now[0] += startup_seconds  # stands in for Trainer/dataloader startup
        for step in range(1, total + 1):
            timer.on_step_begin()
            now[0] += step_seconds
            timer.on_step_end(step)
    return timer


class TestStepTimerWindow(unittest.TestCase):
    """The measured window must cover the same steps as step_times_ms.

    Timing the whole trainer.train() call instead folds Trainer startup and the
    warmup steps into the denominator while the numerator counts neither, which
    understates throughput and hides real differences between sweeps.
    """

    @classmethod
    def setUpClass(cls):
        cls.hf = _module("hf_trainer")

    def test_window_excludes_startup_and_warmup(self):
        timer = _timer(self.hf, warmup=3, total=8)
        self.assertEqual(len(timer.step_times_ms), 5)
        self.assertAlmostEqual(timer.measured_window_s(), 5 * 0.01)

    def test_window_is_the_sum_of_the_step_times_it_reports(self):
        timer = _timer(self.hf, warmup=2, total=7)
        self.assertAlmostEqual(timer.measured_window_s() * 1000.0, sum(timer.step_times_ms))

    def test_window_is_zero_when_every_step_is_warmup(self):
        timer = _timer(self.hf, warmup=5, total=5)
        self.assertEqual(timer.step_times_ms, [])
        self.assertEqual(timer.measured_window_s(), 0.0)


class TestStepTimerLossSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = _module("hf_trainer")

    def _logged(self, warmup, milestones, losses):
        timer = self.hf._HFStepTimer(warmup_steps=warmup, milestones=milestones)
        for step, loss in enumerate(losses, start=1):
            timer.on_log(step, loss, learning_rate=0.1 / step)
        return timer

    def test_warmup_steps_are_not_part_of_the_series_and_the_first_measured_step_is_one(self):
        timer = self._logged(2, set(), [9.0, 8.0, 7.0, 6.0, 5.0])
        self.assertEqual([(p["step"], p["loss"]) for p in timer.loss_series], [(1, 7.0), (2, 6.0), (3, 5.0)])

    def test_milestones_are_measured_steps(self):
        timer = self._logged(2, {1, 3}, [9.0, 8.0, 7.0, 6.0, 5.0])
        self.assertEqual(timer.milestone_losses, {"1": 7.0, "3": 5.0})

    def test_a_milestone_beyond_the_logged_steps_records_nothing(self):
        timer = self._logged(3, {2}, [9.0, 8.0, 7.0, 6.0])
        self.assertEqual(timer.milestone_losses, {})

    def test_no_milestones_configured_records_nothing(self):
        self.assertEqual(self._logged(0, set(), [9.0, 8.0]).milestone_losses, {})

    def test_a_log_without_a_loss_is_skipped_but_keeps_the_learning_rate(self):
        timer = self.hf._HFStepTimer(warmup_steps=0, milestones=set())
        timer.on_log(1, None, learning_rate=0.5)
        self.assertEqual((timer.loss_series, timer.learning_rates), ([], [0.5]))


class TestMeasuredWindowWithoutTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = _module("hf_trainer")
        cls.bench = _load_benchmark_without_torch()

    def _summary(self, timer):
        with (
            mock.patch.object(self.bench, "_reduce_max", side_effect=lambda value, device: value),
            mock.patch.object(self.bench, "_gather_step_times", side_effect=lambda times, *_: times),
            mock.patch.object(self.bench, "_peak_memory_gib", return_value=(3.0, 5.0)),
        ):
            return self.hf._train_window_summary(self.bench, _args(), timer, 0, 1, "cpu")

    def _device_facts(self):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(self.hf.torch.cuda, "get_device_name", return_value="cpu"))
        stack.enter_context(mock.patch.object(self.hf.torch, "__version__", "test", create=True))
        return stack

    def test_zero_measured_steps_is_a_named_error_not_an_invented_throughput(self):
        with self.assertRaisesRegex(RuntimeError, "no measured step completed \\(target 50 steps"):
            self._summary(_timer(self.hf, warmup=5, total=5))

    def test_the_summary_is_the_measured_steps_only(self):
        seconds, critical, allocated, reserved = self._summary(_timer(self.hf, warmup=2, total=6))
        self.assertAlmostEqual(seconds, 0.04)
        self.assertEqual(len(critical), 4)
        self.assertEqual((allocated, reserved), (3.0, 5.0))

    def test_completed_steps_is_the_count_that_ran_not_the_count_requested(self):
        timer = _timer(self.hf, warmup=2, total=5)  # three measured steps against measure_steps=50
        training_args = SimpleNamespace(lr_scheduler_type="linear", get_warmup_steps=lambda _max: 0, max_steps=52)
        with self._device_facts():
            artifact = self.hf._artifact(_args(), 4, "cpu", timer, training_args, 0.03, [1.0], {}, {}, {})
        self.assertEqual(artifact["completed_steps"], 3)
        self.assertEqual(artifact["processed_images"], 2 * 2 * 4 * 3)
        self.assertEqual(artifact["evaluations"], [])
        self.assertEqual(artifact["effective_global_batch_size"], 16)
        for key in ("harness", "task", "task_options", "model_id", "pretrained", "fsdp_strategy"):
            self.assertIn(key, artifact)

    def test_the_evaluation_is_recorded_at_the_step_it_followed(self):
        timer = _timer(self.hf, warmup=2, total=5)
        training_args = SimpleNamespace(lr_scheduler_type="linear", get_warmup_steps=lambda _max: 0, max_steps=52)
        with self._device_facts():
            artifact = self.hf._artifact(
                _args(), 1, "cpu", timer, training_args, 0.03, [1.0], {"top1_accuracy_pct": 1.0}, {}, {}
            )
        self.assertEqual(artifact["evaluations"][0]["step"], 3)

    def test_no_logged_loss_is_a_named_error_not_missing_first_loss(self):
        timer = self.hf._HFStepTimer(warmup_steps=0, milestones=set())
        with self.assertRaisesRegex(RuntimeError, "logged no loss in the 0 measured steps"):
            self.hf._loss_metrics(self.bench, _args(), timer)

    def test_loss_metrics_use_the_shared_slope_and_the_measured_series(self):
        timer = self.hf._HFStepTimer(warmup_steps=1, milestones={2})
        for step, loss in enumerate([9.0, 4.0, 3.0, 2.0], start=1):
            timer.on_log(step, loss, learning_rate=0.1)
        metrics = self.hf._loss_metrics(self.bench, _args(), timer)
        self.assertEqual(metrics["first_loss"], 4.0)
        self.assertEqual(metrics["final_loss"], 2.0)
        self.assertEqual(metrics["loss_curve_points"], 3.0)
        self.assertEqual(metrics["loss_decreased"], 1.0)
        self.assertNotIn("loss_step_2", metrics)  # only the scorecard milestones become metrics

    def test_a_flat_curve_is_not_a_decrease(self):
        timer = self.hf._HFStepTimer(warmup_steps=0, milestones=set())
        for step in (1, 2, 3):
            timer.on_log(step, 2.0)
        self.assertEqual(self.hf._loss_metrics(self.bench, _args(), timer)["loss_decreased"], 0.0)

    def test_a_loader_shorter_than_the_benchmark_fails_loudly_instead_of_returning_nothing(self):
        class ShortLoader:
            num_workers = 2
            prefetch_factor = 2

            def __len__(self):
                return 5

            def __iter__(self):
                raise AssertionError("no batch may be fetched from a loader that cannot cover the benchmark")

        trainer = SimpleNamespace(get_train_dataloader=ShortLoader)
        with self.assertRaisesRegex(RuntimeError, "data loader benchmark needs .* but the loader yields 5"):
            self.hf._measure_hf_loader(self.bench, trainer, _args(), "cpu", 0, 1)

    def test_the_loader_window_covers_at_least_four_prefetch_queues(self):
        class Loader:
            num_workers = 8
            prefetch_factor = 4

            def __len__(self):
                return 10_000

        trainer = SimpleNamespace(get_train_dataloader=Loader)
        with mock.patch.object(self.hf.base, "measure_loader", return_value=123.0) as measure:
            rate = self.hf._measure_hf_loader(self.bench, trainer, _args(), "cpu", 0, 4)
        self.assertEqual(rate, 123.0)
        warmup, timed, accumulation, images_per_step = measure.call_args.args[2:6]
        self.assertEqual((warmup, timed, accumulation, images_per_step), (32, 64, 2, 2 * 2 * 4))


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestHFEvaluate(unittest.TestCase):
    """Every sample is scored exactly once: no padded duplicates, the requested count, one count."""

    class _Images(torch.utils.data.Dataset if torch is not None else object):
        def __init__(self, count):
            self.count = count

        def __len__(self):
            return self.count

        def __getitem__(self, index):
            return torch.full((3, 4, 4), float(index)), index % 4

    class _Model:
        """Predicts class 0; remembers which sample ids each forward saw."""

        training = False

        def __init__(self):
            self.seen = []

        def eval(self):
            pass

        def train(self):
            pass

        def __call__(self, pixel_values):
            self.seen.append(pixel_values[:, 0, 0, 0].tolist())
            logits = torch.zeros(pixel_values.shape[0], 4)
            logits[:, 0] = 1.0
            return SimpleNamespace(logits=logits)

    def _evaluate(self, rank, world_size, count, limit, peers=None):
        model = self._Model()
        args = _args(eval_sample_count=limit, precision="FP32")

        def fake_all_reduce(tensor, op=None):
            if peers is not None:
                tensor += peers.get(tensor.dtype, 0)

        with (
            mock.patch.object(real_hf.dist, "all_reduce", side_effect=fake_all_reduce),
            mock.patch.object(benchmark, "_LOADER_WORKERS", 0),
        ):
            result = real_hf._hf_evaluate(
                benchmark, model, self._Images(count), args, torch.device("cpu"), rank, world_size
            )
        return model, result

    def test_one_rank_scores_each_sample_once_up_to_the_requested_count(self):
        model, result = self._evaluate(0, 1, count=9, limit=5)
        self.assertEqual(result["eval_sample_count"], 5)
        self.assertEqual(sorted(sum(model.seen, [])), [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_a_request_larger_than_the_split_is_a_named_error(self):
        with self.assertRaisesRegex(ValueError, "validation split has 4 samples, fewer than the 5 requested"):
            self._evaluate(0, 1, count=4, limit=5)

    def test_shards_are_strided_and_unpadded_and_a_short_rank_joins_every_round(self):
        # Five samples over two ranks, batch 2: rank 0 holds ids 0, 2, 4 and rank 1 holds 1, 3.
        # Rank 1 makes the same number of forward calls (an FSDP forward is collective), the
        # last on an idle image that is not scored.
        first, _ = self._evaluate(0, 2, count=5, limit=5, peers={torch.float64: torch.tensor([0, 0, 0, 2.0])})
        self.assertEqual(first.seen, [[0.0, 2.0], [4.0]])
        peers = {torch.float64: torch.tensor([0, 0, 0, 3.0]), torch.int64: torch.zeros(4, dtype=torch.int64)}
        second, result = self._evaluate(1, 2, count=5, limit=5, peers=peers)
        self.assertEqual(second.seen, [[1.0, 3.0], [0.0]])
        self.assertEqual(result["eval_sample_count"], 5)

    def test_a_global_count_that_is_not_the_requested_one_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "HF evaluation scored 2 samples, expected exactly 5"):
            self._evaluate(
                1,
                2,
                count=5,
                limit=5,
                peers={torch.float64: torch.zeros(4), torch.int64: torch.zeros(4, dtype=torch.int64)},
            )


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestHFCheckpointRoundTrip(unittest.TestCase):
    """The reload goes through load_state_dict(strict=True) into a freshly built model."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "ckpt.pt"
        torch.manual_seed(0)
        self.trained = torch.nn.Linear(4, 2)

    def _roundtrip(self, fresh_model, **overrides):
        args = _args(checkpoint_path=str(self.path), **overrides)
        with (
            mock.patch.object(torch.cuda, "synchronize"),
            mock.patch.object(torch.distributed, "broadcast_object_list"),
            mock.patch.object(benchmark, "_wait_for_rank0"),
        ):
            return real_hf._hf_checkpoint_roundtrip(
                benchmark, SimpleNamespace(model=self.trained), fresh_model, args, torch.device("cpu"), 0
            )

    def test_a_faithful_reload_into_a_new_model_matches(self):
        built = []

        def fresh():
            built.append(torch.nn.Linear(4, 2))
            return built[-1]

        result = self._roundtrip(fresh)
        self.assertEqual(len(built), 1)
        self.assertIsNot(built[0], self.trained)
        self.assertEqual(result["checkpoint_state_match"], 1.0)
        self.assertEqual(result["checkpoint_resume_model_max_abs_delta"], 0.0)
        self.assertNotIn("checkpoint_loss_delta", result)
        self.assertNotIn("checkpoint_resume_optimizer_max_abs_delta", result)
        self.assertFalse(self.path.exists())

    def test_a_model_the_checkpoint_cannot_be_loaded_into_is_a_rank_zero_failure(self):
        with self.assertRaisesRegex(
            RuntimeError, "checkpoint round trip failed on rank 0: RuntimeError: (?s:.*)size mismatch"
        ):
            self._roundtrip(lambda: torch.nn.Linear(4, 3))
        self.assertFalse(self.path.exists())

    def test_a_model_with_other_parameters_fails_the_strict_load(self):
        with self.assertRaisesRegex(RuntimeError, "failed on rank 0: RuntimeError: (?s:.*)Unexpected key"):
            self._roundtrip(lambda: torch.nn.Sequential(torch.nn.Linear(4, 2)))

    def test_the_weights_the_new_model_holds_are_what_is_compared(self):
        class Drifting(torch.nn.Linear):
            def load_state_dict(self, state, strict=True):
                result = super().load_state_dict(state, strict=strict)
                with torch.no_grad():
                    self.weight += 0.5
                return result

        result = self._roundtrip(lambda: Drifting(4, 2))
        self.assertEqual(result["checkpoint_state_match"], 0.0)
        self.assertAlmostEqual(result["checkpoint_resume_model_max_abs_delta"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
