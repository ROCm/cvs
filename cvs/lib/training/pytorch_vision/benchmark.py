"""Container-side ResNet training benchmark launched with torchrun."""

import argparse
import contextlib
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=["torchvision"], default="torchvision")
    parser.add_argument("--precision", choices=["BF16", "FP16", "FP32"], default="BF16")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=50)
    parser.add_argument(
        "--run-mode",
        choices=["smoke", "perf", "train_5k", "train_to_accuracy"],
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
    parser.add_argument("--data-mode", choices=["synthetic", "rocal"], default="synthetic")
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


def _percentile(values, percentile):
    """Nearest-rank percentile; sorts a copy, so the input order does not matter."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil((percentile / 100.0) * len(ordered)) - 1)
    return ordered[max(index, 0)]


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


def _build_model(args, device):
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
    mean = [0.485 * 255, 0.456 * 255, 0.406 * 255]
    std = [0.229 * 255, 0.224 * 255, 0.225 * 255]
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
            # 256 for a 224 crop; small-image sets such as CIFAR keep the same
            # 0.875 crop ratio instead of being upscaled to ImageNet size.
            resized = fn.resize(
                decoded,
                resize_shorter=round(args.image_size * 256 / 224),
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


# The tracker polls AMDSMI from a background thread. In the PyTorch LLM trainer
# that thread corrupted rank 0's heap alongside RCCL's own AMDSMI use, so it
# runs in its own process and only exchanges JSON lines with the trainer.
# CodeCarbon's first reading waits on a hardware probe and its last on the final
# power sample, each a few seconds; this bounds both against a wedged worker.
