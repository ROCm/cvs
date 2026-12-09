"""Container-side ResNet training benchmark launched with torchrun."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import functools
import importlib
import importlib.metadata
import itertools
import json
import math
import os
import select
import statistics
import subprocess  # nosec B404 # fixed argv, no untrusted input
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def _parse_task_options(text):
    """The ``--task-options`` JSON object, parsed once; the config loader fills in every key."""
    options = json.loads(text)
    if not isinstance(options, dict):
        raise argparse.ArgumentTypeError(f"--task-options must be a JSON object, got {text!r}")
    return options


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=["torchvision", "transformers", "mamba"], default="torchvision")
    parser.add_argument("--precision", choices=["BF16", "FP16", "FP32"], default="BF16")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=50)
    parser.add_argument(
        "--run-mode",
        choices=["smoke", "perf", "train_5k", "finetune", "train_to_accuracy"],
        default="perf",
    )
    parser.add_argument("--phase", choices=["smoke", "performance", "accuracy"], default="performance")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-duration-seconds", type=int)
    parser.add_argument("--eval-enabled", action="store_true")
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--eval-sample-count", type=int, default=50000)
    parser.add_argument("--milestone-steps", default="100,500,1000,5000")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--zero-init-residual", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--harness", choices=["native", "hf_trainer", "task"], default="native")
    parser.add_argument(
        "--task", choices=["classification", "detection", "segmentation", "vlm_sft"], default="classification"
    )
    parser.add_argument(
        "--task-options",
        type=_parse_task_options,
        default="{}",
        help="JSON object with every option of the harness and task, defaults included",
    )
    parser.add_argument(
        "--model-id", default="", help="HuggingFace model id (hf_trainer, task, or a native HF backbone)"
    )
    parser.add_argument(
        "--fsdp-strategy",
        choices=["full_shard", "hybrid_shard"],
        default="full_shard",
        help="FSDP sharding strategy for the hf_trainer harness",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="load pretrained weights; omit to train the same architecture from scratch",
    )
    parser.add_argument("--workload", default="W1", help="scorecard workload id recorded in the artifact")
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--lr-schedule", choices=["constant", "multistep"], default="constant")
    parser.add_argument("--lr-warmup-epochs", type=int, default=0)
    parser.add_argument("--lr-milestones-epochs", default="")
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--training-flops-per-image", type=float, required=True)
    parser.add_argument("--peak-tflops-per-gpu", type=float, required=True)
    parser.add_argument("--data-mode", choices=["synthetic", "rocal", "dataset"], default="synthetic")
    parser.add_argument("--dataset-path", default="")
    parser.add_argument("--rocal-device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--augmentation", choices=["standard", "heavy"], default="standard")
    parser.add_argument("--rocal-num-threads", type=int, default=8)
    parser.add_argument("--loader-warmup-steps", type=int, default=5)
    parser.add_argument("--loader-benchmark-steps", type=int, default=20)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--keep-checkpoint", action="store_true")
    parser.add_argument("--loss-curve-sample-every", type=int, default=1)
    parser.add_argument("--loss-curve-minimum-points", type=int, default=2)
    parser.add_argument("--convergence-top1", type=float)
    parser.add_argument("--convergence-eval-loss", type=float)
    parser.add_argument("--convergence-train-loss", type=float)
    parser.add_argument("--target-top5", type=float)
    parser.add_argument("--stop-on-convergence", action="store_true")
    parser.add_argument("--codecarbon-enabled", action="store_true")
    parser.add_argument("--codecarbon-required", action="store_true")
    parser.add_argument("--codecarbon-measure-power-secs", type=int, default=5)
    parser.add_argument("--codecarbon-country-iso-code")
    parser.add_argument("--collective-timeout-seconds", type=int, default=120)
    parser.add_argument("--startup-timeout-seconds", type=int, default=300)
    parser.add_argument("--setup-timeout-seconds", type=int, default=1800)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _autocast(precision):
    dtypes = {"BF16": torch.bfloat16, "FP16": torch.float16}
    if precision == "FP32":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtypes[precision])


# Arbitrary fixed base so runs are repeatable; each rank adds its own rank.
_SEED_BASE = 2026

# Sizing of every torch DataLoader the HF Trainer and task harnesses build.
_LOADER_WORKERS = 8
_PREFETCH_FACTOR = 4

# Per-channel mean and std of inputs scaled to [0, 1]. "half" maps them to [-1, 1], the range the
# HF ViT checkpoints were trained on.
_INPUT_NORMALIZATION = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}

# The data modes each harness can read; "dataset" is torchvision's ImageFolder or the task's own loader.
_HARNESS_DATA_MODES = {
    "native": ("synthetic", "rocal"),
    "hf_trainer": ("dataset",),
    "task": ("dataset",),
}


def _input_normalization(mode):
    if mode not in _INPUT_NORMALIZATION:
        raise ValueError(f"input_normalization must be one of {sorted(_INPUT_NORMALIZATION)}, got {mode!r}")
    return _INPUT_NORMALIZATION[mode]


def _eval_resize_shorter(image_size):
    """256 for a 224 crop; small-image sets such as CIFAR keep the same 0.875 crop ratio."""
    return round(image_size * 256 / 224)


def _expected_backend(args):
    if args.harness != "native":
        return "transformers"
    return "mamba" if args.model.startswith("vim_") else "transformers" if args.model_id else "torchvision"


def _parse_milestones(spec):
    return {int(value) for value in spec.split(",") if value.strip()}


def _percentile(values, percentile):
    """Nearest-rank percentile; sorts a copy, so the input order does not matter."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil((percentile / 100.0) * len(ordered)) - 1)
    return ordered[max(index, 0)]


def _step_time_metrics(critical_times_ms):
    ordered = sorted(critical_times_ms)
    return {
        "step_time_mean_ms": statistics.fmean(ordered),
        "step_time_p50_ms": _percentile(ordered, 50),
        "step_time_p95_ms": _percentile(ordered, 95),
    }


def _loss_decreased(losses, minimum_points):
    """Whether the least-squares slope of ``losses`` is negative over at least ``minimum_points``.

    The same definition as ``utils.metrics.loss_decreased``; this file is staged alone and cannot import it.
    """
    if len(losses) < minimum_points or not all(math.isfinite(value) for value in losses):
        return False
    x_mean = (len(losses) - 1) / 2.0
    y_mean = sum(losses) / len(losses)
    denominator = sum((index - x_mean) ** 2 for index in range(len(losses)))
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(losses))
    return denominator > 0 and numerator / denominator < 0


def _train_step(model, optimizer, loss_fn, image_batches, label_batches, precision, grad_norms=None):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    accumulation_steps = len(image_batches)
    for index, (images, labels) in enumerate(zip(image_batches, label_batches)):
        sync_context = (
            model.no_sync()
            if index < accumulation_steps - 1 and hasattr(model, "no_sync")
            else contextlib.nullcontext()
        )
        with sync_context:
            with _autocast(precision):
                output = model(images)
                loss = loss_fn(output, labels)
            (loss / accumulation_steps).backward()
        losses.append(loss.detach())
    if grad_norms is not None:
        # DDP has already all-reduced the gradients, so every rank sees the
        # same norm. An infinite limit measures without clipping.
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))))
    optimizer.step()
    return torch.stack(losses).mean()


def _gather_step_times(local_times, rank, world_size, device):
    local = torch.tensor(local_times, dtype=torch.float64, device=device)
    gathered = [torch.empty_like(local) for _ in range(world_size)] if rank == 0 else None
    dist.gather(local, gather_list=gathered, dst=0)
    if rank != 0:
        return None
    return torch.stack(gathered).amax(dim=0).cpu().tolist()


def _reduce_mean(value, world_size, device):
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item() / world_size


def _reduce_max(value, device):
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def _reduce_min(value, device):
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return tensor.item()


def _duration_cap_reached(args, window_start, device, clock=time.perf_counter):
    """Whether the measured window must end, decided identically on every rank.

    Each rank's clock reads slightly differently at the cutoff. Reducing the
    flag at the step boundary keeps a rank from leaving for evaluation while a
    peer enters the next collective.
    """
    if args.max_duration_seconds is None:
        return False
    expired = clock() - window_start >= args.max_duration_seconds
    return _reduce_max(float(expired), device) > 0


def _require_measured_steps(losses, target_steps, args):
    if not losses:
        raise RuntimeError(
            f"no measured step completed (target {target_steps} steps, max_duration_seconds={args.max_duration_seconds})"
        )


def _peak_memory_gib(device):
    """Peak allocated and reserved GiB, the maximum over every rank."""
    return (
        _reduce_max(torch.cuda.max_memory_allocated(device) / 2**30, device),
        _reduce_max(torch.cuda.max_memory_reserved(device) / 2**30, device),
    )


def _data_loader_images_per_sec(fetch_times_ms, images_per_step, rank, world_size, device):
    """Global batch over the slowest rank's mean fetch time; rank 0 gets the rate, the others None."""
    # Every rank takes the same branch: a rank that raised alone would leave its peers in the gather.
    timed = bool(fetch_times_ms) and min(fetch_times_ms) > 0
    if _reduce_min(float(timed), device) <= 0:
        raise RuntimeError("data loader benchmark: some rank timed no fetch, or a fetch of no measurable duration")
    critical_times_ms = _gather_step_times(fetch_times_ms, rank, world_size, device)
    if rank != 0:
        return None
    return images_per_step * 1000.0 / statistics.fmean(critical_times_ms)


@functools.lru_cache(maxsize=None)
def _vision_task_module(name):
    """Import ``vision_tasks.<name>`` from the package beside this script."""
    if __package__:
        return importlib.import_module(f"{__package__}.vision_tasks.{name}")
    # torchrun runs this file by path, which leaves its directory off sys.path.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(f"vision_tasks.{name}")


class _LogitsOnly(torch.nn.Module):
    """Present an HF image classifier as ``images -> logits`` for the native loop."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, images):
        return self.inner(pixel_values=images).logits


def _build_model(args, device):
    if args.model.startswith("vim_"):
        vim = _vision_task_module("vim")
        pretrained_file = args.task_options["pretrained_file"]
        checkpoint = vim.resolve_hf_file(args.model_id, pretrained_file) if args.pretrained and pretrained_file else ""
        model = vim.build_vim(args.model, args.num_classes, args.image_size, checkpoint)
    elif args.model_id:
        from transformers import AutoConfig, AutoModelForImageClassification

        if args.pretrained:
            inner = AutoModelForImageClassification.from_pretrained(  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
                args.model_id, num_labels=args.num_classes, ignore_mismatched_sizes=True
            )
        else:
            inner = AutoModelForImageClassification.from_config(
                AutoConfig.from_pretrained(args.model_id, num_labels=args.num_classes)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
            )
        model = _LogitsOnly(inner)
    else:
        from torchvision.models import get_model

        extra = {"zero_init_residual": True} if args.zero_init_residual else {}
        model = get_model(args.model, weights=None, num_classes=args.num_classes, **extra)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model.to(device)


def _build_optimizer(model, args):
    if args.optimizer == "adamw":
        # Transformer backbones (ViT and friends) do not train usefully under
        # SGD at these learning rates; momentum is unused in this branch.
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def _build_lr_scheduler(optimizer, args, steps_per_epoch):
    if args.lr_schedule == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    if steps_per_epoch is None:
        raise ValueError("multistep learning-rate schedule requires epoch-based training")
    warmup_steps = args.lr_warmup_epochs * steps_per_epoch
    milestone_steps = [int(epoch) * steps_per_epoch for epoch in args.lr_milestones_epochs.split(",") if epoch.strip()]
    if not milestone_steps:
        raise ValueError("multistep learning-rate schedule requires milestones")

    def multiplier(step):
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        decays = sum(step >= milestone for milestone in milestone_steps)
        return args.lr_gamma**decays

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _nested_equal(left, right):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_nested_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right))
    return left == right


def _nested_max_abs_delta(left, right):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        if left.shape != right.shape:
            return float("inf")
        if left.numel() == 0:
            return 0.0
        return float((left.detach().double().cpu() - right.detach().double().cpu()).abs().max())
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return float("inf")
        return max((_nested_max_abs_delta(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return float("inf")
        return max((_nested_max_abs_delta(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    return 0.0 if left == right else float("inf")


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _exact_eval_batch_size(shard_samples, preferred):
    """Largest divisor of ``shard_samples`` that is <= ``preferred``.

    With no partial batch there is nothing for rocAL's LAST_BATCH_FILL to pad,
    so evaluation consumes each image exactly once regardless of how the
    training batch size happens to divide the shard. Evaluation throughput is
    not a reported metric, so trading batch size for exactness costs nothing.
    """
    if shard_samples <= 0:
        return max(1, preferred)
    for size in range(min(preferred, shard_samples), 0, -1):
        if shard_samples % size == 0:
            return size
    return 1


def _build_rocal_loader(args, rank, world_size, split="train", batch_size=None):
    import amd.rocal.fn as fn
    import amd.rocal.types as types
    from amd.rocal.pipeline import Pipeline
    from amd.rocal.plugin.pytorch import ROCALClassificationIterator

    data_path = str(Path(args.dataset_path) / split)
    cpu = args.rocal_device == "cpu"
    batch_size = args.batch_size if batch_size is None else batch_size
    unit_mean, unit_std = _input_normalization(args.task_options["input_normalization"])
    mean = [value * 255 for value in unit_mean]
    std = [value * 255 for value in unit_std]
    pipe = Pipeline(
        batch_size=batch_size,
        num_threads=args.rocal_num_threads,
        device_id=int(os.environ["LOCAL_RANK"]),
        seed=_SEED_BASE + rank,
        rocal_cpu=cpu,
        tensor_dtype=types.FLOAT,
        tensor_layout=types.NCHW,
        prefetch_queue_depth=6,
        mean=mean,
        std=std,
        output_memory_type=types.HOST_MEMORY if cpu else types.DEVICE_MEMORY,
    )
    with pipe:
        jpegs, _labels = fn.readers.file(
            file_root=data_path,
            pad_last_batch=split == "train",
        )
        if split == "train":
            # image_slice draws a random window and the old path then stretched
            # that window to 224. A 90-epoch ResNet-50 run on that pipeline
            # finished at 13% Top-1. Decode the full frame and apply the
            # torchvision RandomResizedCrop defaults instead.
            #
            # rocAL shards are contiguous runs of the class-sorted file list and
            # it shuffles only within a shard, so sharded training gives every
            # rank a fixed eighth of the classes. BatchNorm batch statistics
            # then encode the shard: a 5,000-step ResNet-50 run reached train
            # loss 2.6 at 5.8% validation Top-1. Each rank instead reads the
            # whole set in its own seeded order, reshuffled on every pass.
            decoded = fn.decoders.image(
                jpegs,
                output_type=types.RGB,
                file_root=data_path,
                shard_id=0,
                num_shards=1,
                random_shuffle=True,
                stick_to_shard=True,
            )
            resized = fn.random_resized_crop(
                decoded,
                resize_width=args.image_size,
                resize_height=args.image_size,
                crop_area_factor=[0.08, 1.0],
                crop_aspect_ratio=[0.75, 1.333333],
                interpolation_type=types.LINEAR_INTERPOLATION,
                output_layout=types.NHWC,
                output_dtype=types.UINT8,
            )
        else:
            # Evaluation must consume each image exactly once.
            #
            # Measured on the 50,000-image validation set over 8 shards at
            # batch 128 (ideal 6,250/shard, 50 per class):
            #   FILL    50,176 total, 1000 classes, 50..72 per class
            #   PARTIAL 48,976 total,  984 classes,  0..50 per class
            #   DROP    48,128 total,  968 classes,  0..50 per class
            #
            # Only FILL omits nothing; its surplus is padding appended to each
            # shard's final batch, which the caller's local-target cap trims off.
            # PARTIAL and DROP silently lose whole classes, which accuracy alone
            # would never reveal.
            #
            # stick_to_shard must be explicit: without it a shard bleeds into
            # its neighbour, which both duplicates and omits images and is what
            # produced a 32..72 per-class spread before this was pinned down.
            decoded = fn.decoders.image(
                jpegs,
                output_type=types.RGB,
                file_root=data_path,
                shard_id=rank,
                num_shards=world_size,
                random_shuffle=False,
                stick_to_shard=True,
                pad_last_batch=True,
                last_batch_policy=types.LAST_BATCH_FILL,
            )
            resized = fn.resize(
                decoded,
                resize_shorter=_eval_resize_shorter(args.image_size),
                scaling_mode=types.SCALING_MODE_NOT_SMALLER,
                output_layout=types.NHWC,
                output_dtype=types.UINT8,
                interpolation_type=types.TRIANGULAR_INTERPOLATION,
            )
        flip = fn.random.coin_flip(probability=0.5 if split == "train" else 0.0)
        # The ImageNet mean/std are applied here, once. The same values are also given
        # to Pipeline above; on rocAL 2.5.0 they leave the loader output unchanged
        # (per-channel statistics match with and without them), so this call is
        # what normalizes the batch.
        normalized = fn.crop_mirror_normalize(
            resized,
            output_layout=types.NCHW,
            output_dtype=types.FLOAT,
            crop=(args.image_size, args.image_size),
            mirror=flip,
            mean=mean,
            std=std,
        )
        pipe.set_outputs(normalized)
    pipe.build()
    return ROCALClassificationIterator(
        pipe,
        device="cpu" if cpu else "cuda",
        device_id=int(os.environ["LOCAL_RANK"]),
    )


def _prepare_rocal_batch(images, labels, device, channels_last, heavy=False):
    if images.device != device:
        if images.device.type == "cpu" and not images.is_pinned():
            images = images.pin_memory()
        images = images.to(device, non_blocking=True)
    if labels.device != device:
        if labels.device.type == "cpu" and not labels.is_pinned():
            labels = labels.pin_memory()
        labels = labels.to(device, non_blocking=True)
    if heavy:
        mask = torch.rand(images.shape[0], device=device) < 0.25
        if mask.any():
            width = max(1, images.shape[-1] // 8)
            images[mask, :, :width, :width] = 0
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images, labels.long().reshape(-1)


def _next_rocal_batches(loader, accumulation_steps, channels_last, device, heavy=False, reset_on_end=True):
    image_batches = []
    label_batches = []
    for _ in range(accumulation_steps):
        try:
            [images], labels = next(loader)
        except StopIteration:
            if not reset_on_end:
                if image_batches:
                    break
                raise
            loader.reset()
            [images], labels = next(loader)
        images, labels = _prepare_rocal_batch(images, labels, device, channels_last, heavy)
        if accumulation_steps > 1:
            # rocAL reuses the same output tensors on every __next__ call.
            # Gradient accumulation must own each microbatch until the optimizer
            # step has consumed all of them.
            images = images.clone(memory_format=torch.preserve_format)
            labels = labels.clone()
        image_batches.append(images)
        label_batches.append(labels)
    return image_batches, label_batches


def _rocal_samples_per_rank(loader, world_size=1):
    # The training loader holds the whole set on every rank, so one epoch is
    # each rank's share of it rather than a full pass of its iterator.
    return math.ceil(int(loader.iterator_length) / world_size)


def _rocal_batches_per_epoch(loader, world_size=1):
    sample_count = _rocal_samples_per_rank(loader, world_size)
    batch_size = int(loader.batch_size)
    if sample_count <= 0 or batch_size <= 0:
        raise ValueError(f"invalid rocAL iterator dimensions: samples={sample_count}, batch_size={batch_size}")
    return math.ceil(sample_count / batch_size)


def _iterator_failure(kind, error):
    """The exception for a rocAL iterator failure that was agreed across ranks.

    The rank that failed has the cause in ``error``; every other rank only learns
    that a peer failed, and says so instead of reporting an empty local error.
    """
    if error is not None:
        return RuntimeError(f"rocAL {kind} iterator failed on this rank: {error}")
    return RuntimeError(f"rocAL {kind} iterator failed on another rank; see that rank's log for the cause")


def _distributed_next_rocal_batches(
    loader,
    accumulation_steps,
    channels_last,
    device,
    heavy=False,
    reset_on_end=True,
):
    batches = None
    error = None
    status = 1
    try:
        batches = _next_rocal_batches(
            loader,
            accumulation_steps,
            channels_last,
            device,
            heavy,
            reset_on_end,
        )
    except StopIteration:
        status = 0
    except Exception as exc:
        status = -1
        error = f"{type(exc).__name__}: {exc}"
    status_tensor = torch.tensor(status, dtype=torch.int32, device=device)
    dist.all_reduce(status_tensor, op=dist.ReduceOp.MIN)
    global_status = int(status_tensor.item())
    if global_status < 0:
        raise _iterator_failure("training", error)
    if global_status == 0:
        return None
    return batches


def _measure_rocal_loader(loader, args, device, rank, world_size):
    for _ in range(args.loader_warmup_steps):
        _distributed_next_rocal_batches(
            loader,
            args.gradient_accumulation_steps,
            args.channels_last,
            device,
            args.augmentation == "heavy",
        )
    critical_times_ms = []
    for _ in range(args.loader_benchmark_steps):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        _distributed_next_rocal_batches(
            loader,
            args.gradient_accumulation_steps,
            args.channels_last,
            device,
            args.augmentation == "heavy",
        )
        torch.cuda.synchronize(device)
        critical_times_ms.append((time.perf_counter() - start) * 1000.0)
    images_per_step = args.batch_size * args.gradient_accumulation_steps * world_size
    rate = _data_loader_images_per_sec(critical_times_ms, images_per_step, rank, world_size, device)
    return None if rate is None else {"data_loader_images_per_sec": rate}


def _accuracy_from_totals(top1_correct, top5_correct, sample_count):
    if sample_count <= 0:
        raise ValueError("evaluation produced no samples")
    if not 0 <= top1_correct <= top5_correct <= sample_count:
        raise ValueError("invalid distributed accuracy totals")
    return 100.0 * top1_correct / sample_count, 100.0 * top5_correct / sample_count


def _evaluation_meets_convergence_target(evaluation, args):
    return (args.convergence_top1 is None or evaluation["top1_accuracy_pct"] >= args.convergence_top1) and (
        args.convergence_eval_loss is None or evaluation["eval_loss"] <= args.convergence_eval_loss
    )


def _train_loss_target_reached(loss_time_series, args):
    return args.convergence_train_loss is None or any(
        point["loss"] <= args.convergence_train_loss for point in loss_time_series
    )


def _evaluation_meets_eval_targets(evaluation, args):
    return _evaluation_meets_convergence_target(evaluation, args) and (
        args.target_top5 is None or evaluation["top5_accuracy_pct"] >= args.target_top5
    )


def _stop_needs_evaluation(args):
    return any(target is not None for target in (args.convergence_top1, args.convergence_eval_loss, args.target_top5))


def _require_reachable_stop_target(args):
    """Refuse, before any expensive work, a stop request that could never fire.

    Evaluation targets need a validation split, which only the rocAL data path builds.
    Synthetic data has none, so such a target would never be met.
    """
    if (
        args.stop_on_convergence
        and _stop_needs_evaluation(args)
        and (not args.eval_enabled or args.data_mode != "rocal")
    ):
        raise ValueError(
            "--stop-on-convergence with a Top-1, Top-5 or eval-loss target needs --eval-enabled and "
            "--data-mode rocal; without evaluation only --convergence-train-loss can stop the run"
        )


class ConvergenceTracker:
    """The convergence points every rank agrees on, and the early-stop decision.

    Training-loss history is rank-local in perf mode, so each target is judged by a
    reduction across ranks: a point counts only once every rank has reached it. The
    first agreed point of each kind is kept. The artifact reports the later of the two
    (the jaxmaxtext rule), and the optional early stop acts on the same agreed votes.

    Every vote is a collective, so each rank must make the same calls in the same order.
    The call sites depend only on the step, the configuration and agreed state, so they do.
    """

    def __init__(self, args, device, reduce_min=None):
        self.args = args
        self.device = device
        self._reduce_min = reduce_min or _reduce_min
        self.train_point = None
        self.eval_point = None

    def _agreed(self, local):
        return self._reduce_min(float(local), self.device) > 0

    def observe_sample(self, step, time_seconds, loss_time_series):
        """Judge the training-loss target at a sampled step. True means stop here."""
        if self.args.convergence_train_loss is not None and self.train_point is None:
            if self._agreed(_train_loss_target_reached(loss_time_series, self.args)):
                self.train_point = {"step": step, "time_seconds": time_seconds}
        # A training-loss target can end the run alone; evaluation targets cannot, as
        # they are only decided at an evaluation boundary.
        return bool(
            self.args.stop_on_convergence and self.train_point is not None and not _stop_needs_evaluation(self.args)
        )

    def observe_evaluation(self, step, time_seconds, evaluation):
        """Judge the evaluation targets at an evaluation boundary. True means stop here."""
        if not _stop_needs_evaluation(self.args):
            return False
        if self.eval_point is not None and not self.args.stop_on_convergence:
            return False
        met = self._agreed(_evaluation_meets_eval_targets(evaluation, self.args))
        if met and self.eval_point is None:
            self.eval_point = {"step": step, "time_seconds": time_seconds}
        train_reached = self.args.convergence_train_loss is None or self.train_point is not None
        return bool(met and self.args.stop_on_convergence and train_reached)

    def point(self):
        """The artifact's convergence point: None until every configured target has one."""
        needs_eval = _stop_needs_evaluation(self.args)
        needs_train = self.args.convergence_train_loss is not None
        if (needs_eval and self.eval_point is None) or (needs_train and self.train_point is None):
            return None
        reached = [p for p in (self.eval_point, self.train_point) if p is not None]
        return max(reached, key=lambda p: p["step"]) if reached else None


def _scorecard_milestone_metrics(milestone_losses):
    return {
        f"loss_step_{milestone}": milestone_losses[str(milestone)]
        for milestone in (100, 500, 1000, 5000)
        if str(milestone) in milestone_losses
    }


class _EvalLoader:
    """Hands ``_evaluate`` a rocAL validation iterator positioned at its shard start.

    ``reset()`` is only safe when every shard is the same size. With unequal
    shards rocAL fills the short final batch from the next shard, and a reset
    then restarts the stream off its boundary: on Food-101 (25,250 images over
    8 ranks) a reset pass saw 238-261 images per class instead of 250. Those
    sets get a freshly built pipeline per pass instead.

    Retired pipelines stay referenced until exit: destroying a rocAL pipeline
    mid-run while its prefetch workers are live corrupted the heap
    (``malloc(): unsorted double linked list corrupted``) on a W8 fine-tune.
    Each one keeps its GPU buffers, so full evaluation avoids rebuilding by
    running on ``ranks`` that divide the set evenly; see ``_eval_ranks``.
    Ranks outside that group have no pipeline and evaluate nothing.
    """

    def __init__(self, build, rebuild_each_pass, ranks):
        self.ranks = ranks
        self._build = build
        self._rebuild = rebuild_each_pass
        self._loader = build() if build is not None else None
        self._retired = []
        self._fresh = True

    def next_pass(self):
        if self._loader is None:
            return None
        if not self._fresh:
            if self._rebuild:
                self._retired.append(self._loader)
                self._loader = self._build()
            else:
                self._loader.reset()
        self._fresh = False
        return self._loader


def _eval_ranks(sample_count, world_size):
    """Largest rank count up to ``world_size`` that splits the eval set evenly.

    Unequal shards force a fresh pipeline on every pass (see ``_EvalLoader``),
    and the retired ones exhaust GPU memory over a long run: ImageNet's 50,000
    validation images over 32 ranks failed a ``hipMalloc`` partway through a
    four-node target-accuracy run. 25 of those ranks take 2,000 images each.
    """
    if not sample_count:
        return world_size
    return max(count for count in range(1, world_size + 1) if sample_count % count == 0)


def _evaluate(model, eval_loader, loss_fn, args, device):
    model.eval()
    # The first DDP forward after a training step broadcasts the buffers, which
    # is a collective, and ranks outside the eval group never make that call:
    # a four-node run hung on it at the first evaluation. Every rank takes
    # rank zero's BatchNorm statistics here, as that broadcast would, and the
    # forward runs on the unwrapped module.
    network = getattr(model, "module", model)
    for buffer in network.buffers():
        dist.broadcast(buffer, src=0)
    loader = eval_loader.next_pass()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    # Per-class label histogram. A correct label mapping over a full ImageNet
    # validation set covers every class; a scrambled or truncated label space
    # shows up here as missing classes or a lopsided distribution, neither of
    # which accuracy alone would reveal.
    label_hist = torch.zeros(args.num_classes, dtype=torch.int64, device=device)
    steps = 0
    rank = int(os.environ["RANK"])
    eval_ranks = eval_loader.ranks
    # rocAL starts shard i at floor(i * N / shards) and pads a short final
    # batch by reading on into the next shard, so each rank keeps exactly the
    # images between its own boundaries.
    if rank >= eval_ranks:
        local_target = 0
    elif args.eval_steps is None:
        local_target = (rank + 1) * args.eval_sample_count // eval_ranks - rank * args.eval_sample_count // eval_ranks
    else:
        local_target = None
    local_samples = 0
    try:
        while True:
            # Shards differ by one image when the eval set does not divide by
            # world size, so a rank can finish a batch early. It keeps joining
            # the collective without fetching until no rank needs more.
            need = local_samples < local_target if local_target is not None else steps < args.eval_steps
            batches, status, error = None, 1, None
            if need:
                try:
                    batches = _next_rocal_batches(loader, 1, args.channels_last, device, False, False)
                except StopIteration:
                    status = 0
                except Exception as exc:
                    status, error = -1, f"{type(exc).__name__}: {exc}"
            flags = torch.tensor([int(need), -status], dtype=torch.int32, device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            if int(flags[1].item()) > 0:
                raise _iterator_failure("eval", error)
            # flags[0] is the MAX of "this rank still needs data"; flags[1] is the MAX
            # of -status, which is 0 once any rank's iterator has ended (status 0) and
            # no rank has failed. Stop when no rank needs data or the iterator ended.
            if not int(flags[0].item()) or int(flags[1].item()) == 0:
                break
            if not need:
                continue
            images, labels = batches
            if local_target is not None:
                remaining = local_target - local_samples
                images[0] = images[0][:remaining]
                labels[0] = labels[0][:remaining]
            with torch.no_grad(), _autocast(args.precision):
                output = network(images[0])
                loss = loss_fn(output, labels[0])
            count = labels[0].numel()
            flat = labels[0].reshape(-1)
            if count and (int(flat.min().item()) < 0 or int(flat.max().item()) >= args.num_classes):
                raise RuntimeError(
                    f"evaluation labels outside [0, {args.num_classes}): "
                    f"min={int(flat.min().item())} max={int(flat.max().item())}"
                )
            label_hist += torch.bincount(flat, minlength=args.num_classes)
            predictions = output.topk(min(5, output.shape[1]), dim=1).indices
            correct = predictions.eq(labels[0].view(-1, 1))
            totals[0] += correct[:, :1].any(dim=1).sum()
            totals[1] += correct.any(dim=1).sum()
            totals[2] += loss.detach().double() * count
            totals[3] += count
            local_samples += count
            steps += 1
    finally:
        model.train()
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    dist.all_reduce(label_hist, op=dist.ReduceOp.SUM)
    samples = int(totals[3].item())
    if args.eval_steps is None and samples != args.eval_sample_count:
        raise RuntimeError(f"evaluation consumed {samples} samples, expected exactly {args.eval_sample_count}")
    top1, top5 = _accuracy_from_totals(int(totals[0].item()), int(totals[1].item()), samples)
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


# The tracker polls AMDSMI from a background thread. In the PyTorch LLM trainer
# that thread corrupted rank 0's heap alongside RCCL's own AMDSMI use, so it
# runs in its own process and only exchanges JSON lines with the trainer.
_CODECARBON_WORKER = """
import json, os, sys
result = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
import amdsmi
from codecarbon import EmissionsTracker
amdsmi.amdsmi_init()
count = len(amdsmi.amdsmi_get_processor_handles())
tracker = EmissionsTracker(**json.loads(sys.argv[1]))
tracker.start()
print(json.dumps({"gpu_count": count}), file=result, flush=True)
sys.stdin.read()
emissions = tracker.stop()
final = getattr(tracker, "final_emissions_data", None)
print(json.dumps({
    "emissions": emissions,
    "energy": getattr(final, "energy_consumed", None),
    "duration": getattr(final, "duration", None),
}), file=result, flush=True)
"""
# CodeCarbon's first reading waits on a hardware probe and its last on the final
# power sample, each a few seconds; this bounds both against a wedged worker.
CODECARBON_WORKER_TIMEOUT_S = 120


def _read_worker_line(proc, timeout_s):
    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
    line = proc.stdout.readline() if ready else ""
    if not line:
        proc.kill()
        raise RuntimeError(f"CodeCarbon worker gave no result (exit code {proc.wait()})")
    return json.loads(line)


def _start_codecarbon(args, rank, local_gpu_count):
    payload = {
        "version": None,
        "tracker": "amdsmi",
        "gpu_count": 0,
        "active": False,
        "reason": "disabled",
    }
    tracker = None
    if rank == 0 and args.codecarbon_enabled:
        try:
            version = importlib.metadata.version("codecarbon")
            if version != "3.2.4":
                raise RuntimeError(f"CodeCarbon 3.2.4 required, found {version}")
            kwargs = {
                "measure_power_secs": args.codecarbon_measure_power_secs,
                "tracking_mode": "machine",
                "gpu_ids": list(range(local_gpu_count)),
                "log_level": "error",
                "save_to_file": False,
            }
            if args.codecarbon_country_iso_code:
                kwargs["country_iso_code"] = args.codecarbon_country_iso_code
            tracker = subprocess.Popen(  # nosec B603 # fixed argv, no untrusted input
                [sys.executable, "-c", _CODECARBON_WORKER, json.dumps(kwargs)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            gpu_count = _read_worker_line(tracker, CODECARBON_WORKER_TIMEOUT_S)["gpu_count"]
            if gpu_count < local_gpu_count:
                raise RuntimeError(f"AMDSMI found {gpu_count} GPUs, expected {local_gpu_count}")
            payload.update(
                {
                    "version": version,
                    "gpu_count": gpu_count,
                    "active": True,
                    "reason": "",
                }
            )
        except Exception as exc:
            if tracker is not None:
                tracker.kill()
                tracker = None
            payload["reason"] = f"{type(exc).__name__}: {exc}"
    state = [payload]
    dist.broadcast_object_list(state, src=0)
    if args.codecarbon_enabled and args.codecarbon_required and not state[0]["active"]:
        raise RuntimeError(f"required CodeCarbon tracking unavailable: {state[0]['reason']}")
    return tracker, state[0]


def _stop_codecarbon(tracker, payload, rank):
    if rank == 0 and tracker is not None:
        try:
            tracker.stdin.close()
            result = _read_worker_line(tracker, CODECARBON_WORKER_TIMEOUT_S)
            tracker.wait(timeout=CODECARBON_WORKER_TIMEOUT_S)
            emissions = result["emissions"]
            if emissions is None or not math.isfinite(float(emissions)):
                raise RuntimeError(f"invalid emissions result: {emissions!r}")
            payload["emissions_kg_co2eq"] = float(emissions)
            energy_kwh = result["energy"]
            if energy_kwh is not None and math.isfinite(float(energy_kwh)) and float(energy_kwh) > 0:
                payload["energy_kwh"] = float(energy_kwh)
            duration_seconds = result["duration"]
            if duration_seconds is not None and math.isfinite(float(duration_seconds)) and float(duration_seconds) > 0:
                payload["duration_seconds"] = float(duration_seconds)
        except Exception as exc:
            tracker.kill()
            payload.update({"active": False, "reason": f"{type(exc).__name__}: {exc}"})
    state = [payload]
    dist.broadcast_object_list(state, src=0)
    return state[0]


def _checkpoint_roundtrip(model, optimizer, scheduler, loss_fn, image_batches, label_batches, args, device, rank):
    metrics = {
        "checkpoint_save_seconds": 0.0,
        "checkpoint_load_seconds": 0.0,
        "checkpoint_state_match": 1.0,
        "checkpoint_loss_delta": 0.0,
        "checkpoint_resume_model_max_abs_delta": 0.0,
        "checkpoint_resume_optimizer_max_abs_delta": 0.0,
    }
    if not args.checkpoint_path:
        raise ValueError("--checkpoint-path is required for checkpoint validation")

    dist.barrier()
    error = ""
    if rank == 0:
        checkpoint_path = Path(args.checkpoint_path)
        try:
            raw_model = model.module
            optimizer_step = args.warmup_steps + getattr(args, "completed_steps", args.measure_steps)

            save_start = time.perf_counter()
            model_state = _to_cpu(raw_model.state_dict())
            optimizer_state = _to_cpu(optimizer.state_dict())
            scheduler_state = _to_cpu(scheduler.state_dict())
            checkpoint = {
                "model": model_state,
                "optimizer": optimizer_state,
                "scheduler": scheduler_state,
                "optimizer_step": optimizer_step,
                "cpu_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device).cpu(),
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("wb") as stream:
                torch.save(checkpoint, stream)
                stream.flush()
                os.fsync(stream.fileno())
            metrics["checkpoint_save_seconds"] = time.perf_counter() - save_start

            restored_model = _build_model(args, device)
            restored_optimizer = _build_optimizer(restored_model, args)
            restored_scheduler = _build_lr_scheduler(restored_optimizer, args, args.steps_per_epoch)
            load_start = time.perf_counter()
            loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            restored_model.load_state_dict(loaded["model"], strict=True)
            restored_optimizer.load_state_dict(loaded["optimizer"])
            restored_scheduler.load_state_dict(loaded["scheduler"])
            torch.cuda.synchronize(device)
            metrics["checkpoint_load_seconds"] = time.perf_counter() - load_start

            initial_model_match = _nested_equal(model_state, restored_model.state_dict())
            initial_optimizer_match = _nested_equal(optimizer_state, restored_optimizer.state_dict())
            initial_scheduler_match = _nested_equal(scheduler_state, restored_scheduler.state_dict())
            step_match = loaded["optimizer_step"] == optimizer_step

            torch.set_rng_state(loaded["cpu_rng_state"])
            torch.cuda.set_rng_state(loaded["cuda_rng_state"], device)
            raw_model.train()
            reference_loss = float(
                _train_step(
                    raw_model,
                    optimizer,
                    loss_fn,
                    image_batches,
                    label_batches,
                    args.precision,
                )
            )
            scheduler.step()
            reference_model_state = _to_cpu(raw_model.state_dict())
            reference_optimizer_state = _to_cpu(optimizer.state_dict())
            reference_scheduler_state = _to_cpu(scheduler.state_dict())

            torch.set_rng_state(loaded["cpu_rng_state"])
            torch.cuda.set_rng_state(loaded["cuda_rng_state"], device)
            restored_model.train()
            resumed_loss = float(
                _train_step(
                    restored_model,
                    restored_optimizer,
                    loss_fn,
                    image_batches,
                    label_batches,
                    args.precision,
                )
            )
            restored_scheduler.step()
            torch.cuda.synchronize(device)

            metrics["checkpoint_loss_delta"] = abs(reference_loss - resumed_loss)
            resumed_model_match = _nested_equal(
                reference_model_state,
                restored_model.state_dict(),
            )
            resumed_optimizer_match = _nested_equal(
                reference_optimizer_state,
                restored_optimizer.state_dict(),
            )
            resumed_scheduler_match = _nested_equal(
                reference_scheduler_state,
                restored_scheduler.state_dict(),
            )
            resumed_model_delta = _nested_max_abs_delta(
                reference_model_state,
                restored_model.state_dict(),
            )
            resumed_optimizer_delta = _nested_max_abs_delta(
                reference_optimizer_state,
                restored_optimizer.state_dict(),
            )
            metrics["checkpoint_state_match"] = float(
                initial_model_match
                and initial_optimizer_match
                and initial_scheduler_match
                and step_match
                and resumed_scheduler_match
            )
            metrics["checkpoint_resume_model_max_abs_delta"] = resumed_model_delta
            metrics["checkpoint_resume_optimizer_max_abs_delta"] = resumed_optimizer_delta
            print(
                "CHECKPOINT_PARITY "
                f"initial_model={initial_model_match} "
                f"initial_optimizer={initial_optimizer_match} "
                f"initial_scheduler={initial_scheduler_match} "
                f"step={step_match} "
                f"resumed_model={resumed_model_match} "
                f"resumed_optimizer={resumed_optimizer_match} "
                f"resumed_scheduler={resumed_scheduler_match} "
                f"resumed_model_max_abs_delta={resumed_model_delta} "
                f"resumed_optimizer_max_abs_delta={resumed_optimizer_delta} "
                f"loss_delta={metrics['checkpoint_loss_delta']}",
                flush=True,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if not args.keep_checkpoint and checkpoint_path.exists():
                try:
                    checkpoint_path.unlink()
                except OSError as exc:
                    error = error or f"{type(exc).__name__}: {exc}"

    _wait_for_rank0("checkpoint_roundtrip", args.setup_timeout_seconds)
    error_payload = [error]
    dist.broadcast_object_list(error_payload, src=0)
    if error_payload[0]:
        raise RuntimeError(f"checkpoint round trip failed on rank 0: {error_payload[0]}")
    return metrics


def _require_harness_contract(args):
    """Refuse, before any expensive work, a backend, data mode or target the harness cannot honour."""
    expected = _expected_backend(args)
    if args.backend != expected:
        raise ValueError(f"model {args.model!r} needs backend {expected!r}, got {args.backend!r}")
    if args.data_mode not in _HARNESS_DATA_MODES[args.harness]:
        raise ValueError(
            f"harness {args.harness!r} reads data modes {list(_HARNESS_DATA_MODES[args.harness])}, got {args.data_mode!r}"
        )
    if args.harness == "native":
        _require_reachable_stop_target(args)
        return
    targets = {
        "--convergence-top1": args.convergence_top1,
        "--convergence-eval-loss": args.convergence_eval_loss,
        "--convergence-train-loss": args.convergence_train_loss,
        "--target-top5": args.target_top5,
    }
    requested = [flag for flag, value in targets.items() if value is not None]
    if args.stop_on_convergence:
        requested.insert(0, "--stop-on-convergence")
    if requested:
        raise ValueError(f"harness {args.harness!r} has no convergence tracking; got {requested}")


def _write_artifact(args, artifact):
    """Rank 0's result file; the error text, empty on success, is shared through ``_finish``."""
    try:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(artifact, indent=2))
        print("PYTORCH_VISION_OK " + json.dumps(artifact["metrics"]), flush=True)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""


def _run_vision_harness(args, rank, world_size, device, local_rank):
    """The HF Trainer and task harnesses drive their own loops and return rank 0's artifact."""
    bench = sys.modules[__name__]
    if args.harness == "task":
        return _vision_task_module("base").run_task(bench, args, rank, world_size, device, local_rank)
    return _vision_task_module("hf_trainer").run_hf_trainer(bench, args, rank, world_size, device)


def main():
    args = _parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    _require_harness_contract(args)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    _start_distributed(device, local_rank, args.collective_timeout_seconds, args.startup_timeout_seconds)

    torch.manual_seed(_SEED_BASE)
    torch.cuda.manual_seed_all(_SEED_BASE)

    if args.harness != "native":
        artifact = _run_vision_harness(args, rank, world_size, device, local_rank)
        _finish(rank, world_size, _write_artifact(args, artifact) if rank == 0 else "", args.collective_timeout_seconds)
        return

    model = _build_model(args, device)
    model = DistributedDataParallel(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    model.train()

    optimizer = _build_optimizer(model, args)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    # Validation loss stays plain cross-entropy so it compares across recipes.
    eval_loss_fn = torch.nn.CrossEntropyLoss()

    rocal_loader = None
    validation_loader = None
    data_loader_metrics = {}
    if args.data_mode == "rocal":
        rocal_loader = _build_rocal_loader(args, rank, world_size, split="train")
        if args.eval_enabled:
            # Size the eval batch so the per-rank shard divides exactly; see
            # _exact_eval_batch_size. Without this the final partial batch is
            # padded with repeats that corrupt the per-class distribution.
            eval_ranks = world_size if args.eval_steps is not None else _eval_ranks(args.eval_sample_count, world_size)
            shard = args.eval_sample_count // eval_ranks if args.eval_sample_count else 0
            eval_bs = _exact_eval_batch_size(shard, args.batch_size)
            if rank == 0 and (eval_bs != args.batch_size or eval_ranks != world_size):
                print(
                    f"PYTORCH_VISION_EVAL_BATCH shard={shard} train_bs={args.batch_size} eval_bs={eval_bs} "
                    f"eval_ranks={eval_ranks}/{world_size}",
                    flush=True,
                )
            validation_loader = _EvalLoader(
                (lambda: _build_rocal_loader(args, rank, eval_ranks, split="val", batch_size=eval_bs))
                if rank < eval_ranks
                else None,
                rebuild_each_pass=bool(args.eval_sample_count and args.eval_sample_count % eval_ranks),
                ranks=eval_ranks,
            )
        _wait_for_all_ranks("rocal_loaders", args.setup_timeout_seconds)
        measured_loader_metrics = _measure_rocal_loader(rocal_loader, args, device, rank, world_size)
        if measured_loader_metrics is not None:
            data_loader_metrics = measured_loader_metrics
        rocal_loader.reset()
        image_batches, label_batches = _distributed_next_rocal_batches(
            rocal_loader,
            args.gradient_accumulation_steps,
            args.channels_last,
            device,
            args.augmentation == "heavy",
        )
    else:
        generator = torch.Generator(device=device)
        generator.manual_seed(_SEED_BASE + rank)
        image_batches = [
            torch.randn(
                args.batch_size,
                3,
                args.image_size,
                args.image_size,
                device=device,
                generator=generator,
            )
            for _ in range(args.gradient_accumulation_steps)
        ]
        label_batches = [
            torch.randint(
                0,
                args.num_classes,
                (args.batch_size,),
                device=device,
                generator=generator,
            )
            for _ in range(args.gradient_accumulation_steps)
        ]
        if args.channels_last:
            image_batches = [images.contiguous(memory_format=torch.channels_last) for images in image_batches]

    batches_per_epoch = _rocal_batches_per_epoch(rocal_loader, world_size) if rocal_loader is not None else None
    steps_per_epoch = (
        math.ceil(batches_per_epoch / args.gradient_accumulation_steps) if batches_per_epoch is not None else None
    )
    args.steps_per_epoch = steps_per_epoch
    scheduler = _build_lr_scheduler(optimizer, args, steps_per_epoch)
    learning_rate_initial = optimizer.param_groups[0]["lr"]

    dist.barrier()
    for _ in range(args.warmup_steps):
        if rocal_loader is not None:
            image_batches, label_batches = _distributed_next_rocal_batches(
                rocal_loader,
                args.gradient_accumulation_steps,
                args.channels_last,
                device,
                args.augmentation == "heavy",
            )
        _train_step(
            model,
            optimizer,
            loss_fn,
            image_batches,
            label_batches,
            args.precision,
        )
        scheduler.step()
    torch.cuda.synchronize(device)
    dist.barrier()
    _mark_warmup_done(rank)
    torch.cuda.reset_peak_memory_stats(device)
    if rocal_loader is not None:
        rocal_loader.reset()

    local_times = []
    losses = []
    loss_time_series = []
    convergence_tracker = ConvergenceTracker(args, device)
    milestone_losses = {}
    evaluations = []
    all_finite = True
    # Energy is scoped to the measured window only. Warmup, the loader benchmark, and
    # checkpoint validation are excluded so images/kWh divides the same work it measures.
    # Energy is measured on rank 0's node only; on multi-node runs it is a
    # per-node figure, not a cluster total.

    tracker, codecarbon = _start_codecarbon(args, rank, torch.cuda.device_count())
    window_start = time.perf_counter()
    milestones = _parse_milestones(args.milestone_steps)
    target_steps = args.measure_steps
    if args.max_epochs is not None:
        if rocal_loader is None:
            raise ValueError("epoch-based modes require rocAL data")
        target_steps = steps_per_epoch * args.max_epochs
    step = 0
    local_images_processed = 0
    eval_seconds = 0.0
    while step < target_steps:
        if _duration_cap_reached(args, window_start, device):
            break
        wall_start = time.perf_counter()
        if rocal_loader is not None:
            batches = _distributed_next_rocal_batches(
                rocal_loader,
                args.gradient_accumulation_steps,
                args.channels_last,
                device,
                args.augmentation == "heavy",
            )
            if batches is None:
                raise RuntimeError(f"rocAL epoch ended before expected optimizer step {step + 1}/{target_steps}")
            image_batches, label_batches = batches
        local_images_processed += sum(labels.numel() for labels in label_batches)
        # Perf steps skip the extra norm reduction so throughput is unchanged.
        grad_norms = [] if args.run_mode != "perf" else None
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        loss = _train_step(
            model,
            optimizer,
            loss_fn,
            image_batches,
            label_batches,
            args.precision,
            grad_norms,
        )
        scheduler.step()
        stop.record()
        stop.synchronize()
        local_times.append(
            (time.perf_counter() - wall_start) * 1000.0 if rocal_loader is not None else float(start.elapsed_time(stop))
        )
        loss_value = float(loss.detach())
        if args.run_mode != "perf":
            loss_value = _reduce_mean(loss_value, world_size, device)
        losses.append(loss_value)
        step += 1
        elapsed = time.perf_counter() - window_start
        if step % args.loss_curve_sample_every == 0:
            point = {"step": step, "loss": loss_value, "time_seconds": elapsed}
            if grad_norms:
                point["grad_norm"] = grad_norms[0]
            loss_time_series.append(point)
        if step in milestones:
            milestone_losses[str(step)] = loss_value
        all_finite = all_finite and math.isfinite(loss_value)
        if step % args.loss_curve_sample_every == 0 and convergence_tracker.observe_sample(
            step, elapsed, loss_time_series
        ):
            break
        epoch_boundary = steps_per_epoch and step % steps_per_epoch == 0
        if validation_loader is not None and epoch_boundary and (step // steps_per_epoch) % args.eval_every_epochs == 0:
            eval_start = time.perf_counter()
            evaluation = _evaluate(model, validation_loader, eval_loss_fn, args, device)
            # Stamped after evaluation: the result did not exist until it finished.
            eval_done = time.perf_counter()
            eval_seconds += eval_done - eval_start
            evaluation.update({"step": step, "time_seconds": eval_done - window_start})
            evaluations.append(evaluation)
            if convergence_tracker.observe_evaluation(step, evaluation["time_seconds"], evaluation):
                break
    _require_measured_steps(losses, target_steps, args)
    if validation_loader is not None and (not evaluations or evaluations[-1]["step"] != step):
        eval_start = time.perf_counter()
        evaluation = _evaluate(model, validation_loader, eval_loss_fn, args, device)
        eval_done = time.perf_counter()
        eval_seconds += eval_done - eval_start
        evaluation.update({"step": step, "time_seconds": eval_done - window_start})
        evaluations.append(evaluation)
        convergence_tracker.observe_evaluation(step, evaluation["time_seconds"], evaluation)
    torch.cuda.synchronize(device)
    # Evaluation passes are excluded so images/s measures training throughput only.
    measured_window_s = _reduce_max(time.perf_counter() - window_start - eval_seconds, device)
    codecarbon = _stop_codecarbon(tracker, codecarbon, rank)
    critical_times = _gather_step_times(local_times, rank, world_size, device)
    first_loss = _reduce_mean(losses[0], world_size, device)
    final_loss = _reduce_mean(losses[-1], world_size, device)

    finite_tensor = torch.tensor(1 if all_finite else 0, device=device)
    dist.all_reduce(finite_tensor, op=dist.ReduceOp.MIN)
    if not finite_tensor.item():
        raise RuntimeError("non-finite loss observed during the measured window")

    allocated_gib, reserved_gib = _peak_memory_gib(device)
    processed_images = torch.tensor(local_images_processed, dtype=torch.int64, device=device)
    dist.all_reduce(processed_images, op=dist.ReduceOp.SUM)

    args.completed_steps = step
    learning_rate_final = optimizer.param_groups[0]["lr"]
    checkpoint_metrics = (
        _checkpoint_roundtrip(
            model,
            optimizer,
            scheduler,
            loss_fn,
            image_batches,
            label_batches,
            args,
            device,
            rank,
        )
        if args.checkpoint_path
        else {}
    )
    if args.codecarbon_required and not codecarbon.get("active"):
        raise RuntimeError(f"required CodeCarbon tracking failed: {codecarbon.get('reason')}")

    artifact_error = ""
    if rank == 0:
        try:
            global_batch = args.batch_size * args.gradient_accumulation_steps * world_size
            total_images = int(processed_images.item())
            images_per_sec = total_images / measured_window_s
            images_per_sec_per_gpu = images_per_sec / world_size
            tflops_per_sec_per_gpu = images_per_sec_per_gpu * args.training_flops_per_image / 1e12
            loss_values = [point["loss"] for point in loss_time_series]
            convergence = convergence_tracker.point()
            final_evaluation = evaluations[-1] if evaluations else {}
            milestone_metrics = _scorecard_milestone_metrics(milestone_losses)
            codecarbon_metrics = {}
            if codecarbon.get("active") and "emissions_kg_co2eq" in codecarbon:
                codecarbon_metrics = {"codecarbon_tracking_active": 1.0}
            artifact = {
                "schema_version": 1,
                "workload": args.workload,
                "model": args.model,
                "backend": args.backend,
                "precision": args.precision,
                "image_size": args.image_size,
                "batch_size_per_gpu": args.batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_global_batch_size": global_batch,
                "world_size": world_size,
                "phase": args.phase,
                "run_mode": args.run_mode,
                "synthetic_data": args.data_mode == "synthetic",
                "data_mode": args.data_mode,
                "rocal_device": args.rocal_device,
                "augmentation": args.augmentation,
                "dataset_path": args.dataset_path,
                "harness": "native",
                "task": args.task,
                "task_options": args.task_options,
                "model_id": args.model_id,
                "pretrained": bool(args.pretrained),
                "torch_version": torch.__version__,
                "hip_version": torch.version.hip,
                "device": torch.cuda.get_device_name(device),
                "measurement_window_s": measured_window_s,
                "completed_steps": step,
                "processed_images": total_images,
                "completed_epochs": step // steps_per_epoch if steps_per_epoch else None,
                "steps_per_epoch": steps_per_epoch,
                "batches_per_epoch": batches_per_epoch,
                "samples_per_rank_per_epoch": (
                    _rocal_samples_per_rank(rocal_loader, world_size) if rocal_loader is not None else None
                ),
                "loss_time_series": loss_time_series,
                "milestone_losses": milestone_losses,
                "evaluations": evaluations,
                "codecarbon": codecarbon,
                "training_flops_per_image": args.training_flops_per_image,
                "peak_tflops_per_gpu": args.peak_tflops_per_gpu,
                "lr_schedule": {
                    "name": args.lr_schedule,
                    "warmup_epochs": args.lr_warmup_epochs,
                    "milestones_epochs": [
                        int(epoch) for epoch in args.lr_milestones_epochs.split(",") if epoch.strip()
                    ],
                    "gamma": args.lr_gamma,
                },
                "step_times_ms": critical_times,
                "metrics": {
                    "images_per_sec": images_per_sec,
                    "images_per_sec_per_gpu": images_per_sec_per_gpu,
                    "tflops_per_sec_per_gpu": tflops_per_sec_per_gpu,
                    "mfu_pct": 100.0 * tflops_per_sec_per_gpu / args.peak_tflops_per_gpu,
                    **_step_time_metrics(critical_times),
                    "peak_memory_allocated_gb": allocated_gib,
                    "peak_memory_reserved_gb": reserved_gib,
                    **data_loader_metrics,
                    "learning_rate_initial": learning_rate_initial,
                    "learning_rate_final": learning_rate_final,
                    **checkpoint_metrics,
                    "first_loss": first_loss,
                    "final_loss": final_loss,
                    **milestone_metrics,
                    "loss_curve_points": len(loss_time_series),
                    "loss_decreased": float(_loss_decreased(loss_values, args.loss_curve_minimum_points)),
                    **final_evaluation,
                    **(
                        {
                            "steps_to_target": convergence["step"],
                            "time_to_target_seconds": convergence["time_seconds"],
                        }
                        if convergence is not None
                        else {}
                    ),
                    **codecarbon_metrics,
                },
            }
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(artifact, indent=2))
            print("PYTORCH_VISION_OK " + json.dumps(artifact["metrics"]), flush=True)
        except Exception as exc:
            artifact_error = f"{type(exc).__name__}: {exc}"

    _finish(rank, world_size, artifact_error, args.collective_timeout_seconds)


def _finish(rank, world_size, artifact_error, timeout_s):
    """Wait until every rank is done with the GPU, then leave.

    The exit is coordinated through the rendezvous store rather than a
    collective: NCCL sends are asynchronous, so a rank that exits straight
    after its last collective can cut off data its peers are still receiving.
    A final broadcast ended that way on four nodes, with the peers unpickling
    garbage after a 120 s timeout. Each rank synchronizes its device before
    checking in, so the count reaching world_size means no transfer is left.

    ``_get_default_store`` is a private torch API, present on the two torch builds
    the smoke runs on (2.10 and 2.14); see ``_wait_for_all_ranks``.
    """
    store = dist.distributed_c10d._get_default_store()
    if rank == 0:
        store.set("cvs_artifact_error", artifact_error)
    torch.cuda.synchronize()
    store.add("cvs_ranks_done", 1)
    deadline = time.monotonic() + timeout_s
    while store.add("cvs_ranks_done", 0) < world_size:
        if time.monotonic() > deadline:
            raise RuntimeError(f"ranks did not all finish within {timeout_s}s of rank {rank}")
        time.sleep(0.2)
    error = store.get("cvs_artifact_error").decode()
    if error:
        raise RuntimeError(f"result artifact failed on rank 0: {error}")
    _exit_cleanly()


STARTUP_OK = "PYTORCH_VISION_STARTUP_OK"
STARTUP_FAILED = "PYTORCH_VISION_STARTUP_FAILED"
WARMUP_OK = "PYTORCH_VISION_WARMUP_OK"


def _mark_warmup_done(rank):
    """Tell the launcher that the measured window has begun.

    FSDP and the HF Trainer create their remaining communicators during warmup,
    where the libdrm_amdgpu segfault described in _start_distributed also
    lands, so a launch that ends before this line is relaunched like a failed
    start.
    """
    if rank == 0:
        print(WARMUP_OK, flush=True)


def _start_distributed(device, local_rank, collective_timeout_s, startup_timeout_s, timer=threading.Timer):
    """Bring up NCCL and prove it with one all-reduce, or leave at once.

    On MI325X with ROCm 7.2.4 about one 32-rank start in ten segfaults a rank
    inside libdrm_amdgpu during the NCCL connect. The surviving ranks then wait
    in NCCL teardown until the launch timeout. Any failure here, or no progress
    within startup_timeout_s, prints STARTUP_FAILED and exits without
    destructors, so the launcher can tell a failed start from a failed run.
    ``timer`` is the deadline's clock, so tests can fire it by hand.
    """

    def fail(reason):
        print(f"{STARTUP_FAILED} local_rank={local_rank} {reason}", flush=True)
        sys.stderr.flush()
        os._exit(1)

    deadline = timer(startup_timeout_s, fail, args=(f"no progress in {startup_timeout_s}s",))
    deadline.daemon = True
    deadline.start()
    try:
        dist.init_process_group(
            backend="nccl",
            device_id=device,
            timeout=datetime.timedelta(seconds=collective_timeout_s),
        )
        probe = torch.ones(1, device=device)
        dist.all_reduce(probe)
        torch.cuda.synchronize()
    except Exception as exc:
        fail(f"{type(exc).__name__}: {exc}".splitlines()[0])
    deadline.cancel()
    if local_rank == 0:
        print(STARTUP_OK, flush=True)


def _wait_for_all_ranks(name, timeout_s):
    """Meet every rank through the rendezvous store rather than through NCCL.

    Per-rank setup can take minutes longer on one node than another: listing
    ImageNet's 1.28M files on a node that had never read them took 5m40s while
    the warm node finished in seconds and timed out in its first collective.
    Ranks that arrive early wait here, outside NCCL's collective timeout.

    ``_get_default_store`` is a private torch API. It is present on the two torch
    builds the smoke runs on (2.10 and 2.14); a torch release that removes it
    fails here with an AttributeError at the first call, not midway through a run.
    """
    store = dist.distributed_c10d._get_default_store()
    key = f"pytorch_vision_ready/{name}"
    store.add(key, 1)
    deadline = time.monotonic() + timeout_s
    while store.add(key, 0) < dist.get_world_size():
        if time.monotonic() > deadline:
            raise RuntimeError(f"not every rank finished {name} within {timeout_s}s")
        time.sleep(0.5)


_RANK0_PHASES = itertools.count()


def _wait_for_rank0(name, timeout_s):
    """Hold the other ranks in the rendezvous store while rank 0 works alone.

    The NCCL collective timeout stays short so a hung collective in training
    fails fast. COCOeval over val2017 or a checkpoint written to a shared
    filesystem can run past it on rank 0, so every rank meets here first and
    enters the following broadcast together. Every rank calls this in the same
    order, so the counter gives each call its own store key.
    """
    _wait_for_all_ranks(f"{name}/{next(_RANK0_PHASES)}", timeout_s)


def _exit_cleanly():
    """Leave without running rocAL and HIP static destructors.

    They segfault a rank at interpreter exit after a clean run, and destroying
    the process group first does the same on more than one node. The result
    file is already written.

    The line written first tells an operator reading the log that the process
    chose to exit here, as opposed to dying.
    """
    sys.stderr.write("pytorch_vision: exiting without interpreter cleanup (result already written)\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
