"""HF Trainer harness: a ViT image classifier under FSDP through ``transformers.Trainer``.

HF Trainer owns the training loop, so instead of driving steps ourselves we attach callbacks and
reconstruct the artifact the native path emits. That keeps these scorecard rows directly
comparable with the native workloads rather than introducing a second set of definitions.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import base

# FSDP wraps one ViT encoder block per unit, so this harness is ViT-only.
_FSDP_LAYER_CLASS = "ViTLayer"


def _hf_image_transforms(bench, image_size, train, normalization, heavy=False):
    """Resize and normalize for the checkpoint's input range; ``heavy`` adds RandAugment and random erasing."""
    from torchvision import transforms

    mean, std = bench._input_normalization(normalization)
    normalize = transforms.Normalize(mean=list(mean), std=list(std))
    if train:
        steps = [transforms.RandomResizedCrop(image_size), transforms.RandomHorizontalFlip()]
        if heavy:
            steps.append(transforms.RandAugment(num_ops=2, magnitude=9))
        steps += [transforms.ToTensor(), normalize]
        if heavy:
            steps.append(transforms.RandomErasing(p=0.25))
        return transforms.Compose(steps)
    return transforms.Compose(
        [
            transforms.Resize(bench._eval_resize_shorter(image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


class _HFStepTimer:
    """Collects per-step wall time and loss from the Trainer loop.

    Steps are counted as the Trainer counts them; the measured steps are those after warmup, and
    the loss series numbers them from 1, as the native loop does.
    """

    def __init__(self, warmup_steps, milestones):
        self.warmup_steps = warmup_steps
        self.milestones = milestones
        self.step_times_ms = []
        self.loss_series = []
        self.milestone_losses = {}
        self.learning_rates = []
        self._last = None
        # The measured window is bounded by the first and last post-warmup step
        # so it covers the same work as step_times_ms. Timing the whole
        # trainer.train() call instead would fold Trainer startup and the warmup
        # steps into the denominator while the numerator counted neither.
        self._window_start = None
        self._window_end = None

    def on_step_begin(self):
        self._last = time.perf_counter()

    def on_step_end(self, step):
        if self._last is None:
            return
        now = time.perf_counter()
        if step > self.warmup_steps:
            if self._window_start is None:
                self._window_start = self._last
            self._window_end = now
            self.step_times_ms.append((now - self._last) * 1000.0)

    def on_log(self, step, loss, learning_rate=None):
        if learning_rate is not None:
            self.learning_rates.append(float(learning_rate))
        measured = step - self.warmup_steps
        if loss is None or measured < 1:
            return
        self.loss_series.append({"step": measured, "loss": float(loss), "time_seconds": self.elapsed()})
        if measured in self.milestones:
            self.milestone_losses[str(measured)] = float(loss)

    def elapsed(self):
        return 0.0 if self._window_start is None else time.perf_counter() - self._window_start

    def measured_window_s(self):
        if self._window_start is None or self._window_end is None:
            return 0.0
        return self._window_end - self._window_start


def _hf_evaluate(bench, model, dataset, args, device, rank, world_size):
    """Distributed top-1/top-5/loss plus the label histogram, matching the native path's contract.

    The split is sharded without padding and limited to ``eval_sample_count``, so every sample is
    scored exactly once.
    """
    from torch.utils.data import DataLoader, Subset

    indices = list(base.take_first(range(len(dataset)), args.eval_sample_count, "validation split"))
    expected = len(indices)
    loader = DataLoader(
        Subset(dataset, indices[rank::world_size]),
        batch_size=args.batch_size,
        num_workers=bench._LOADER_WORKERS,
        pin_memory=True,
    )
    # An FSDP forward is a collective, so a rank with a shorter shard still joins each round
    # on a batch it does not score.
    rounds = math.ceil(math.ceil(expected / world_size) / args.batch_size)
    idle_images = torch.zeros(1, 3, args.image_size, args.image_size, device=device)

    totals = torch.zeros(4, dtype=torch.float64, device=device)
    label_hist = torch.zeros(args.num_classes, dtype=torch.int64, device=device)
    loss_fn = torch.nn.CrossEntropyLoss()
    batches = iter(loader)
    model.eval()
    with torch.no_grad():
        for _ in range(rounds):
            batch = next(batches, None)
            if batch is None:
                with bench._autocast(args.precision):
                    model(pixel_values=idle_images)
                continue
            images = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True).long().reshape(-1)
            with bench._autocast(args.precision):
                output = model(pixel_values=images).logits
                loss = loss_fn(output, labels)
            count = labels.numel()
            if int(labels.min().item()) < 0 or int(labels.max().item()) >= args.num_classes:
                raise RuntimeError(f"evaluation labels outside [0, {args.num_classes})")
            label_hist += torch.bincount(labels, minlength=args.num_classes)
            predictions = output.topk(min(5, output.shape[1]), dim=1).indices
            correct = predictions.eq(labels.view(-1, 1))
            totals[0] += correct[:, :1].any(dim=1).sum()
            totals[1] += correct.any(dim=1).sum()
            totals[2] += loss.detach().double() * count
            totals[3] += count
    model.train()
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    dist.all_reduce(label_hist, op=dist.ReduceOp.SUM)
    samples = int(totals[3].item())
    if samples != expected:
        raise RuntimeError(f"HF evaluation scored {samples} samples, expected exactly {expected}")
    top1, top5 = bench._accuracy_from_totals(int(totals[0].item()), int(totals[1].item()), samples)
    observed = int((label_hist > 0).sum().item())
    present = label_hist[label_hist > 0]
    return {
        "top1_accuracy_pct": top1,
        "top5_accuracy_pct": top5,
        "eval_loss": totals[2].item() / samples,
        "eval_sample_count": samples,
        "eval_completed": 1.0,
        "eval_label_classes_observed": float(observed),
        "eval_label_min_per_class": float(present.min().item()) if observed else 0.0,
        "eval_label_max_per_class": float(present.max().item()) if observed else 0.0,
    }


def _measure_hf_loader(bench, trainer, args, device, rank, world_size):
    """Data-loader-only throughput for the HF path.

    The native path measures rocAL; this harness feeds HF Trainer from a torch DataLoader, so the
    same row is filled by timing that loader in isolation with no model work in the loop.
    """
    loader = trainer.get_train_dataloader()
    accumulation = args.gradient_accumulation_steps
    # The DataLoader prefetches prefetch_factor batches per worker, so a short
    # window only reads batches that were decoded during warmup. Timing at
    # least four full prefetch queues measures the decode rate instead.
    prefetched = max(1, loader.num_workers) * (loader.prefetch_factor or 2)
    return base.measure_loader(
        bench,
        loader,
        max(args.loader_warmup_steps, prefetched),
        max(args.loader_benchmark_steps, 4 * prefetched // accumulation),
        accumulation,
        args.batch_size * accumulation * world_size,
        device,
        rank,
        world_size,
    )


def _hf_checkpoint_roundtrip(bench, trainer, fresh_model, args, device, rank):
    """Save the trained weights, load them into a freshly built model and compare.

    FSDP shards parameters across ranks, so the reference is a gathered FULL_STATE_DICT rather
    than each rank's local shard. Only rank 0 holds it, and rank 0 does the file work.
    """
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

    model = trainer.model
    if base.is_fsdp(model):
        with FSDP.state_dict_type(
            model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        ):
            original = bench._to_cpu(model.state_dict())
    else:
        original = bench._to_cpu(model.state_dict())

    def restore(loaded):
        fresh = fresh_model()
        fresh.load_state_dict(loaded, strict=True)
        return bench._to_cpu(fresh.state_dict())

    return base.roundtrip_on_rank0(bench, args, device, rank, original, restore)


def _build_model(args, device):
    from transformers import ViTConfig, ViTForImageClassification

    # Pretrained weights give a real accuracy reading from the first step, but
    # they also mean the loss curve starts converged, so the loss-milestone rows
    # only carry information on a from-scratch run.
    if args.pretrained:
        model = ViTForImageClassification.from_pretrained(  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
            args.model_id,
            num_labels=args.num_classes,
            ignore_mismatched_sizes=True,
        )
    else:
        config = ViTConfig.from_pretrained(args.model_id, num_labels=args.num_classes)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
        model = ViTForImageClassification(config)
    return model.to(device)


def _datasets(bench, args):
    from torchvision.datasets import ImageFolder

    normalization = args.task_options["input_normalization"]
    train = ImageFolder(
        str(Path(args.dataset_path) / "train"),
        transform=_hf_image_transforms(bench, args.image_size, True, normalization, heavy=args.augmentation == "heavy"),
    )
    evaluation = None
    if args.eval_enabled:
        evaluation = ImageFolder(
            str(Path(args.dataset_path) / "val"),
            transform=_hf_image_transforms(bench, args.image_size, False, normalization),
        )
    return train, evaluation


def _training_arguments(bench, args):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(Path(args.output).parent / "hf_trainer"),
        max_steps=args.measure_steps + args.warmup_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        bf16=args.precision == "BF16",
        logging_steps=max(1, args.loss_curve_sample_every),
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
        # tqdm renders progress bars with carriage returns and non-UTF8 bytes
        # that the log transport cannot decode; the loss curve comes from the
        # callback, so the bars carry no information we need.
        disable_tqdm=True,
        dataloader_num_workers=bench._LOADER_WORKERS,
        dataloader_prefetch_factor=bench._PREFETCH_FACTOR,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        # FSDP shards parameters across every rank rather than replicating them
        # the way the native DDP path does. full_shard spreads the model over
        # every rank, so on more than one node the cross-node all-gathers can
        # cost more than the added compute; hybrid_shard shards within a node
        # and replicates across nodes.
        fsdp=f"{args.fsdp_strategy} auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap": [_FSDP_LAYER_CLASS]},
        seed=bench._SEED_BASE,
    )


def _collate(batch):
    return {
        "pixel_values": torch.stack([item[0] for item in batch]),
        "labels": torch.tensor([item[1] for item in batch], dtype=torch.long),
    }


def _step_callback(bench, args, timer, energy, rank, device):
    from transformers import TrainerCallback

    class _Callback(TrainerCallback):
        def on_step_begin(self, _a, _s, _c, **_kw):
            timer.on_step_begin()

        def on_step_end(self, _a, state, _c, **_kw):
            timer.on_step_end(int(state.global_step))
            # RCCL and CodeCarbon's polling thread both use AMDSMI, and FSDP
            # creates its communicators during the first steps, so the tracker
            # starts after warmup. That also scopes energy and peak memory to
            # the measured window, as on the native path.
            if not energy and state.global_step >= max(1, args.warmup_steps):
                bench._mark_warmup_done(rank)
                torch.cuda.reset_peak_memory_stats(device)
                energy["tracker"], energy["payload"] = bench._start_codecarbon(args, rank, torch.cuda.device_count())

        def on_log(self, _a, state, _c, logs=None, **_kw):
            if logs:
                timer.on_log(int(state.global_step), logs.get("loss"), logs.get("learning_rate"))

    return _Callback()


def _train_window_summary(bench, args, timer, rank, world_size, device):
    """Window length, per-step critical times (rank 0) and peak memory of the measured steps."""
    bench._require_measured_steps(timer.step_times_ms, args.measure_steps, args)
    seconds = bench._reduce_max(timer.measured_window_s(), device)
    if seconds <= 0:
        raise RuntimeError("the measured window of the HF Trainer run has no duration")
    critical = bench._gather_step_times(timer.step_times_ms, rank, world_size, device)
    allocated_gib, reserved_gib = bench._peak_memory_gib(device)
    return seconds, critical, allocated_gib, reserved_gib


def _loss_metrics(bench, args, timer):
    if not timer.loss_series:
        raise RuntimeError(
            f"HF Trainer logged no loss in the {len(timer.step_times_ms)} measured steps; "
            f"loss_curve.sample_every_steps is {args.loss_curve_sample_every}"
        )
    losses = [point["loss"] for point in timer.loss_series]
    metrics = {
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "loss_curve_points": float(len(losses)),
        "loss_decreased": float(bench._loss_decreased(losses, args.loss_curve_minimum_points)),
        **bench._scorecard_milestone_metrics(timer.milestone_losses),
    }
    if timer.learning_rates:
        metrics["learning_rate_initial"] = timer.learning_rates[0]
        metrics["learning_rate_final"] = timer.learning_rates[-1]
    return metrics


def _artifact(args, world_size, device, timer, training_args, seconds, critical, evaluation, metrics, codecarbon):
    completed = len(timer.step_times_ms)
    images_per_step = args.batch_size * args.gradient_accumulation_steps * world_size
    return {
        "schema_version": 1,
        "workload": args.workload,
        "model": args.model,
        "backend": args.backend,
        "precision": args.precision,
        "image_size": args.image_size,
        "batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_global_batch_size": images_per_step,
        "world_size": world_size,
        "phase": args.phase,
        "run_mode": args.run_mode,
        "synthetic_data": False,
        "data_mode": args.data_mode,
        "rocal_device": args.rocal_device,
        "augmentation": args.augmentation,
        "dataset_path": args.dataset_path,
        "harness": "hf_trainer",
        "task": args.task,
        "task_options": args.task_options,
        "model_id": args.model_id,
        "pretrained": bool(args.pretrained),
        "fsdp_strategy": args.fsdp_strategy,
        # Recorded for provenance: HF Trainer's own scheduler, not our
        # training.lr_schedule block.
        "hf_lr_scheduler_type": str(training_args.lr_scheduler_type),
        "hf_warmup_steps": int(training_args.get_warmup_steps(training_args.max_steps)),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "device": torch.cuda.get_device_name(device),
        "measurement_window_s": seconds,
        "completed_steps": completed,
        "processed_images": images_per_step * completed,
        "loss_time_series": timer.loss_series,
        "milestone_losses": timer.milestone_losses,
        "evaluations": [dict(evaluation, step=completed, time_seconds=timer.elapsed())] if evaluation else [],
        "step_times_ms": critical,
        "training_flops_per_image": args.training_flops_per_image,
        "peak_tflops_per_gpu": args.peak_tflops_per_gpu,
        "codecarbon": codecarbon,
        "metrics": metrics,
    }


def run_hf_trainer(bench, args, rank, world_size, device):
    """Train through HF Trainer; rank 0 returns the result artifact, every other rank None."""
    base.check_bench(bench)
    from transformers import Trainer

    model = _build_model(args, device)
    model_config = model.config
    train_dataset, eval_dataset = _datasets(bench, args)
    if rank == 0:
        print(
            f"PYTORCH_VISION_HF_DATA train={len(train_dataset)} val={len(eval_dataset) if eval_dataset else 0}",
            flush=True,
        )
    bench._wait_for_all_ranks("hf_datasets", args.setup_timeout_seconds)

    timer = _HFStepTimer(args.warmup_steps, bench._parse_milestones(args.milestone_steps))
    energy = {}
    training_args = _training_arguments(bench, args)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=_collate,
        callbacks=[_step_callback(bench, args, timer, energy, rank, device)],
    )
    loader_rate = _measure_hf_loader(bench, trainer, args, device, rank, world_size)
    trainer.train()

    seconds, critical, allocated_gib, reserved_gib = _train_window_summary(bench, args, timer, rank, world_size, device)
    codecarbon = bench._stop_codecarbon(energy["tracker"], energy["payload"], rank)
    if args.codecarbon_required and not codecarbon.get("active"):
        raise RuntimeError(f"required CodeCarbon tracking failed: {codecarbon.get('reason')}")
    checkpoint = {}
    if args.checkpoint_path:
        checkpoint = _hf_checkpoint_roundtrip(bench, trainer, lambda: type(model)(model_config), args, device, rank)
    evaluation = {}
    if eval_dataset is not None:
        evaluation = _hf_evaluate(bench, trainer.model, eval_dataset, args, device, rank, world_size)
    loss_metrics = _loss_metrics(bench, args, timer)
    if rank != 0:
        return None

    images_per_step = args.batch_size * args.gradient_accumulation_steps * world_size
    images_per_sec = images_per_step * len(timer.step_times_ms) / seconds
    per_gpu = images_per_sec / world_size
    tflops = per_gpu * args.training_flops_per_image / 1e12
    metrics = {
        "images_per_sec": images_per_sec,
        "images_per_sec_per_gpu": per_gpu,
        "tflops_per_sec_per_gpu": tflops,
        "mfu_pct": tflops / args.peak_tflops_per_gpu * 100.0,
        **bench._step_time_metrics(critical),
        "peak_memory_allocated_gb": allocated_gib,
        "peak_memory_reserved_gb": reserved_gib,
        "data_loader_images_per_sec": loader_rate,
        **loss_metrics,
        **checkpoint,
        **evaluation,
    }
    return _artifact(args, world_size, device, timer, training_args, seconds, critical, evaluation, metrics, codecarbon)
