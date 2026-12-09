"""Shared harness for the detection, segmentation and multimodal SFT tasks.

benchmark.py owns image classification. ``run_task`` drives the other workloads through one loop
that emits the same artifact contract plus each task's own quality metric.

Nothing here imports benchmark.py: its helpers arrive through the ``bench`` argument, limited to
``BENCH_API``. The modules of this package import each other with relative imports only, because
the job stages them into one directory with no other part of the repository.
"""

from __future__ import annotations

import contextlib
import functools

import torch
import torch.distributed as dist

# Every attribute of the benchmark module that the package reads.
BENCH_API = (
    "_LOADER_WORKERS",
    "_PREFETCH_FACTOR",
    "_SEED_BASE",
    "_accuracy_from_totals",
    "_autocast",
    "_data_loader_images_per_sec",
    "_duration_cap_reached",
    "_eval_resize_shorter",
    "_gather_step_times",
    "_input_normalization",
    "_loss_decreased",
    "_mark_warmup_done",
    "_nested_equal",
    "_nested_max_abs_delta",
    "_parse_milestones",
    "_peak_memory_gib",
    "_reduce_max",
    "_reduce_mean",
    "_reduce_min",
    "_require_measured_steps",
    "_scorecard_milestone_metrics",
    "_start_codecarbon",
    "_step_time_metrics",
    "_stop_codecarbon",
    "_to_cpu",
    "_wait_for_all_ranks",
    "_wait_for_rank0",
)

_TASK_MODULES = ()
TASKS = {}


def check_bench(bench):
    missing = [name for name in BENCH_API if not hasattr(bench, name)]
    if missing:
        raise RuntimeError(f"benchmark module lacks {missing}; benchmark.py and vision_tasks are out of step")


def take_first(items, limit, what):
    """The first ``limit`` items, or all of them for no limit; a split shorter than asked for is an error."""
    if limit is None:
        return items
    if limit > len(items):
        raise ValueError(f"{what} has {len(items)} samples, fewer than the {limit} requested by eval_sample_count")
    return items[:limit]


def on_rank0(bench, args, rank, description, work):
    """Run ``work`` on rank 0 and give every rank its result, or its error.

    Rank 0 can fail alone (a full disk, an unreadable file). Its peers would wait in the next
    collective until the setup timeout and report a store timeout instead of the cause.
    """
    outcome = [None]
    if rank == 0:
        try:
            outcome[0] = (work(), "")
        except Exception as exc:
            outcome[0] = (None, f"{type(exc).__name__}: {exc}")
    bench._wait_for_rank0(description.replace(" ", "_"), args.setup_timeout_seconds)
    dist.broadcast_object_list(outcome, src=0)
    value, error = outcome[0]
    if error:
        raise RuntimeError(f"{description} failed on rank 0: {error}")
    return value


def is_fsdp(model):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    return isinstance(model, FSDP)


def _microstep_sync(model, index, accumulation_steps, reduce_every_microbatch=False):
    """Return the context a microbatch backward pass runs in.

    Every microbatch but the last skips the gradient reduction through
    no_sync(). FSDP then keeps whole, unsharded gradients between microbatches,
    which for a 72B model adds well over 100 GB per GPU. With
    reduce_every_microbatch each microbatch reduce-scatters its gradients
    instead, so they stay sharded at the cost of one extra reduction per step.
    """
    skip_reduction = index < accumulation_steps - 1 and not reduce_every_microbatch
    if skip_reduction and hasattr(model, "no_sync"):
        return model.no_sync()
    return contextlib.nullcontext()


def _apply_activation_checkpointing(model, layer_classes):
    """Recompute each ``layer_classes`` block in the backward pass instead of storing its activations.

    checkpoint_wrapper is a private torch module; its interface is the one on torch 2.10 and 2.14,
    the versions this suite is tested on.
    """
    try:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"activation checkpointing needs torch's private checkpoint_wrapper, which torch {torch.__version__} "
            "does not provide (tested on 2.10 and 2.14)"
        ) from exc
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda module: isinstance(module, tuple(layer_classes)),
    )


def _wrap(model, args, device, local_rank, layer_classes=(), sync_from_rank0=False):
    opts = args.task_options
    if opts["strategy"] not in ("ddp", "fsdp"):
        raise ValueError(f"strategy must be 'ddp' or 'fsdp', got {opts['strategy']!r}")
    if opts["strategy"] == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        return DistributedDataParallel(
            model.to(device),
            device_ids=[local_rank],
            find_unused_parameters=opts["find_unused_parameters"],
        )
    if not layer_classes:
        raise ValueError("strategy 'fsdp' needs the task to name its transformer layer classes")
    if args.precision != "BF16":
        raise ValueError(f"FSDP mixed precision is BF16 only, got precision {args.precision!r}")
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=set(layer_classes))
    strategy = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
    }[args.fsdp_strategy]
    wrapped = FSDP(
        model,
        auto_wrap_policy=policy,
        sharding_strategy=strategy,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16
        ),
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
        sync_module_states=sync_from_rank0,
        param_init_fn=(lambda m: m.to_empty(device=device, recurse=False)) if sync_from_rank0 else None,
    )
    if opts["activation_checkpointing"]:
        _apply_activation_checkpointing(wrapped, layer_classes)
    return wrapped


def make_loader(bench, dataset, batch_size, rank, world_size, collate, shuffle, workers, drop_last=True):
    from torch.utils.data import DataLoader, DistributedSampler

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, seed=bench._SEED_BASE)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=workers > 0,
        prefetch_factor=bench._PREFETCH_FACTOR if workers > 0 else None,
    )


def _cycle(loader):
    epoch = 0
    while True:
        loader.sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def shard(dataset, rank, world_size):
    """Strided, unpadded slice: every evaluation sample is scored exactly once."""
    return torch.utils.data.Subset(dataset, list(range(rank, len(dataset), world_size)))


def _local(value):
    # A sharded tensor is a DTensor or a ShardedTensor, depending on the state-dict API; both
    # expose their local shard under these names on torch 2.10 and 2.14.
    if hasattr(value, "to_local"):
        return value.to_local()
    if hasattr(value, "local_tensor"):
        return value.local_tensor()
    return value


def gather_objects(value, world_size):
    gathered = [None] * world_size
    dist.all_gather_object(gathered, value)
    return gathered
