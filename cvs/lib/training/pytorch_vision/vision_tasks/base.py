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
import importlib
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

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

_TASK_MODULES = ("detection", "segmentation", "vlm")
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


class _Task:
    """One workload: model, data, loss, and its quality evaluation.

    A subclass registers itself under its ``task=`` name in ``TASKS``.
    """

    unit = "images"
    measures_loader = True

    def __init_subclass__(cls, task=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if task is not None:
            TASKS[task] = cls

    def __init__(self, bench, args, rank, world_size, device, local_rank):
        self.bench = bench
        self.args = args
        self.opts = args.task_options
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.local_rank = local_rank

    @property
    def eval_limit(self):
        """How many evaluation samples to load; without evaluation the split is left whole."""
        return self.args.eval_sample_count if self.args.eval_enabled else None

    def _wrap(self, model, **kwargs):
        # Rank 0 alone may still be reading weights or data here; FSDP's
        # rank-0 broadcast would otherwise time the other ranks out.
        self.bench._wait_for_all_ranks("task_setup", self.args.setup_timeout_seconds)
        return _wrap(model, self.args, self.device, self.local_rank, **kwargs)

    def tokens(self, batch):
        return 0

    def samples(self, batch):
        raise NotImplementedError

    def flops(self, samples, tokens):
        return samples * self.args.training_flops_per_image


def _save_and_reload(args, device, original, restore):
    """Write ``original`` to the checkpoint path and read it back through ``restore`` (rank 0)."""
    path = Path(args.checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        start = time.perf_counter()
        with path.open("wb") as stream:
            torch.save({"model": original}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        save_seconds = time.perf_counter() - start
        start = time.perf_counter()
        restored = restore(torch.load(path, map_location="cpu", weights_only=True)["model"])
        torch.cuda.synchronize(device)
        load_seconds = time.perf_counter() - start
    except Exception:
        if not args.keep_checkpoint:
            with contextlib.suppress(OSError):  # the failure being raised is the one to report
                path.unlink(missing_ok=True)
        raise
    if not args.keep_checkpoint:
        path.unlink(missing_ok=True)
    return save_seconds, load_seconds, restored


def roundtrip_on_rank0(bench, args, device, rank, original, restore):
    """Serialize ``original``, reload it through ``restore`` and compare, all on rank 0.

    ``restore(loaded)`` returns the state dict the reloaded model holds. Any rank 0 failure is
    raised on every rank. The result is the same dict on every rank.
    """

    def work():
        save_seconds, load_seconds, restored = _save_and_reload(args, device, original, restore)
        return {
            "checkpoint_save_seconds": save_seconds,
            "checkpoint_load_seconds": load_seconds,
            "checkpoint_state_match": float(bench._nested_equal(original, restored)),
            "checkpoint_resume_model_max_abs_delta": bench._nested_max_abs_delta(original, restored),
        }

    return on_rank0(bench, args, rank, "checkpoint round trip", work)


def _ddp_roundtrip(bench, model, args, device, rank):
    raw = model.module
    original = bench._to_cpu(raw.state_dict())

    def restore(loaded):
        # Zeroed first, so a load that does nothing cannot pass for one that restored the weights.
        with torch.no_grad():
            for tensor in raw.state_dict().values():
                tensor.zero_()
        raw.load_state_dict(loaded, strict=True)
        return bench._to_cpu(raw.state_dict())

    return roundtrip_on_rank0(bench, args, device, rank, original, restore)


def _fsdp_roundtrip(bench, model, args, device, rank):
    """A sharded torch.distributed.checkpoint, so each rank only moves its own shard.

    That is the only layout a 72B model can round-trip without gathering it.
    """
    import shutil

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

    directory = Path(args.checkpoint_path).with_suffix("")
    state = get_model_state_dict(model)
    reference = {k: _local(v).detach().cpu().clone() for k, v in state.items()}
    dist.barrier()
    start = time.perf_counter()
    dcp.save(state, checkpoint_id=str(directory))
    dist.barrier()
    save_seconds = time.perf_counter() - start
    restored = get_model_state_dict(model)
    for value in restored.values():
        _local(value).detach().zero_()
    dist.barrier()
    start = time.perf_counter()
    dcp.load(restored, checkpoint_id=str(directory))
    set_model_state_dict(model, restored)
    dist.barrier()
    load_seconds = time.perf_counter() - start
    current = {k: _local(v).detach().cpu() for k, v in get_model_state_dict(model).items()}
    if not args.keep_checkpoint:
        on_rank0(bench, args, rank, "checkpoint cleanup", lambda: shutil.rmtree(directory))
    return {
        "checkpoint_save_seconds": bench._reduce_max(save_seconds, device),
        "checkpoint_load_seconds": bench._reduce_max(load_seconds, device),
        "checkpoint_state_match": bench._reduce_min(float(bench._nested_equal(reference, current)), device),
        "checkpoint_resume_model_max_abs_delta": bench._reduce_max(
            bench._nested_max_abs_delta(reference, current), device
        ),
    }


def checkpoint_roundtrip(bench, model, args, device, rank):
    """Save the trained weights, reload them and report whether they came back exactly."""
    if is_fsdp(model):
        return _fsdp_roundtrip(bench, model, args, device, rank)
    return _ddp_roundtrip(bench, model, args, device, rank)


def measure_loader(
    bench, loader, warmup_steps, timed_steps, accumulation_steps, images_per_step, device, rank, world_size
):
    """Loader-only throughput: ``data_loader_images_per_sec`` as the native path defines it."""
    needed = (warmup_steps + timed_steps) * accumulation_steps
    if len(loader) < needed:
        raise RuntimeError(
            f"data loader benchmark needs {needed} batches ({warmup_steps} warmup + {timed_steps} timed steps of "
            f"{accumulation_steps} microbatches) but the loader yields {len(loader)}"
        )
    iterator = iter(loader)
    fetch_times_ms = []
    for index in range(warmup_steps + timed_steps):
        start = time.perf_counter()
        for _ in range(accumulation_steps):
            next(iterator)
        if index >= warmup_steps:
            fetch_times_ms.append((time.perf_counter() - start) * 1000.0)
    return bench._data_loader_images_per_sec(fetch_times_ms, images_per_step, rank, world_size, device)


def _make_step(task, model, optimizer, batches):
    args = task.args
    max_grad_norm = task.opts["max_grad_norm"]

    def run_step():
        optimizer.zero_grad(set_to_none=True)
        losses, samples, tokens = [], 0, 0
        for index in range(args.gradient_accumulation_steps):
            batch = next(batches)
            sync = _microstep_sync(model, index, args.gradient_accumulation_steps, task.opts["reduce_every_microbatch"])
            with sync:
                with task.bench._autocast(args.precision):
                    loss = task.loss(model, batch)
                (loss / args.gradient_accumulation_steps).backward()
            losses.append(loss.detach().float())
            samples += task.samples(batch)
            tokens += task.tokens(batch)
        if hasattr(model, "clip_grad_norm_"):
            model.clip_grad_norm_(max_grad_norm)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        return torch.stack(losses).mean(), samples, tokens

    return run_step


@dataclass
class _Window:
    start: float
    tracker: object
    codecarbon: dict
    step_times: list = field(default_factory=list)
    losses: list = field(default_factory=list)
    loss_series: list = field(default_factory=list)
    milestone_losses: dict = field(default_factory=dict)
    samples: int = 0
    tokens: int = 0


@dataclass
class _Measured:
    seconds: float
    codecarbon: dict
    samples: float
    tokens: float
    critical_times: list
    allocated_gib: float
    reserved_gib: float
    first_loss: float
    final_loss: float


def _train_window(bench, task, run_step, target_steps):
    """The measured steps. The stop decision is collective, so every rank leaves at the same step."""
    args, device = task.args, task.device
    milestones = bench._parse_milestones(args.milestone_steps)
    tracker, codecarbon = bench._start_codecarbon(args, task.rank, torch.cuda.device_count())
    window = _Window(start=time.perf_counter(), tracker=tracker, codecarbon=codecarbon)
    while len(window.losses) < target_steps:
        if bench._duration_cap_reached(args, window.start, device):
            break
        started = time.perf_counter()
        loss, samples, tokens = run_step()
        torch.cuda.synchronize(device)
        window.step_times.append((time.perf_counter() - started) * 1000.0)
        window.samples += samples
        window.tokens += tokens
        value = float(loss)
        if args.run_mode != "perf":
            value = bench._reduce_mean(value, task.world_size, device)
        window.losses.append(value)
        step = len(window.losses)
        if step % args.loss_curve_sample_every == 0:
            window.loss_series.append({"step": step, "loss": value, "time_seconds": time.perf_counter() - window.start})
        if step in milestones:
            window.milestone_losses[str(step)] = value
    bench._require_measured_steps(window.losses, target_steps, args)
    return window


def _close_window(bench, task, window):
    args, device, world_size = task.args, task.device, task.world_size
    torch.cuda.synchronize(device)
    seconds = bench._reduce_max(time.perf_counter() - window.start, device)
    codecarbon = bench._stop_codecarbon(window.tracker, window.codecarbon, task.rank)
    if args.codecarbon_required and not codecarbon.get("active"):
        raise RuntimeError(f"required CodeCarbon tracking failed: {codecarbon.get('reason')}")
    if bench._reduce_min(float(all(math.isfinite(value) for value in window.losses)), device) <= 0:
        raise RuntimeError("non-finite loss observed during the measured window")
    counts = torch.tensor([window.samples, window.tokens], dtype=torch.float64, device=device)
    dist.all_reduce(counts)
    allocated_gib, reserved_gib = bench._peak_memory_gib(device)
    return _Measured(
        seconds=seconds,
        codecarbon=codecarbon,
        samples=float(counts[0]),
        tokens=float(counts[1]),
        critical_times=bench._gather_step_times(window.step_times, task.rank, world_size, device),
        allocated_gib=allocated_gib,
        reserved_gib=reserved_gib,
        first_loss=bench._reduce_mean(window.losses[0], world_size, device),
        final_loss=bench._reduce_mean(window.losses[-1], world_size, device),
    )


def _evaluate(task, model, window_start):
    """Run the task's evaluation and return it with the time it finished, after it finished."""
    evaluation = task.evaluate(model)
    scored = int(evaluation["eval_sample_count"])
    if scored != task.args.eval_sample_count:
        raise RuntimeError(
            f"{task.args.task} evaluation scored {scored} samples, expected {task.args.eval_sample_count}"
        )
    return evaluation, time.perf_counter() - window_start


def _window_metrics(task, window, measured, loader_rate, checkpoint, evaluation):
    bench, args, world_size = task.bench, task.args, task.world_size
    samples_per_sec = measured.samples / measured.seconds
    per_gpu = samples_per_sec / world_size
    tflops = task.flops(measured.samples, measured.tokens) / measured.seconds / world_size / 1e12
    metrics = {
        "images_per_sec": samples_per_sec,
        "images_per_sec_per_gpu": per_gpu,
        "tflops_per_sec_per_gpu": tflops,
        "mfu_pct": 100.0 * tflops / args.peak_tflops_per_gpu,
        **bench._step_time_metrics(measured.critical_times),
        "peak_memory_allocated_gb": measured.allocated_gib,
        "peak_memory_reserved_gb": measured.reserved_gib,
        "first_loss": measured.first_loss,
        "final_loss": measured.final_loss,
        "loss_curve_points": float(len(window.loss_series)),
        "loss_decreased": float(
            bench._loss_decreased([point["loss"] for point in window.loss_series], args.loss_curve_minimum_points)
        ),
        **bench._scorecard_milestone_metrics(window.milestone_losses),
        **checkpoint,
        **evaluation,
    }
    if task.unit == "samples":
        metrics["multimodal_samples_per_sec"] = samples_per_sec
        metrics["tokens_per_sec"] = measured.tokens / measured.seconds
    if loader_rate is not None:
        metrics["data_loader_images_per_sec"] = loader_rate
    if measured.codecarbon.get("active") and "emissions_kg_co2eq" in measured.codecarbon:
        metrics["codecarbon_tracking_active"] = 1.0
    return metrics


def _artifact(task, window, measured, metrics, evaluation, evaluation_seconds, steps_per_epoch):
    args = task.args
    step = len(window.losses)
    return {
        "schema_version": 1,
        "workload": args.workload,
        "task": args.task,
        "model": args.model,
        "model_id": args.model_id,
        "backend": args.backend,
        "precision": args.precision,
        "image_size": args.image_size,
        "batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_global_batch_size": args.batch_size * args.gradient_accumulation_steps * task.world_size,
        "world_size": task.world_size,
        "phase": args.phase,
        "run_mode": args.run_mode,
        "synthetic_data": False,
        "data_mode": args.data_mode,
        "rocal_device": args.rocal_device,
        "augmentation": args.augmentation,
        "dataset_path": args.dataset_path,
        "harness": "task",
        "task_options": task.opts,
        "pretrained": bool(args.pretrained),
        "fsdp_strategy": args.fsdp_strategy,
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "device": torch.cuda.get_device_name(task.device),
        "measurement_window_s": measured.seconds,
        "completed_steps": step,
        "completed_epochs": step // steps_per_epoch if args.max_epochs is not None else None,
        "steps_per_epoch": steps_per_epoch,
        "processed_images": int(measured.samples),
        "processed_tokens": int(measured.tokens),
        "loss_time_series": window.loss_series,
        "milestone_losses": window.milestone_losses,
        "evaluations": [dict(evaluation, step=step, time_seconds=evaluation_seconds)] if evaluation else [],
        "step_times_ms": measured.critical_times,
        "training_flops_per_image": args.training_flops_per_image,
        "peak_tflops_per_gpu": args.peak_tflops_per_gpu,
        "codecarbon": measured.codecarbon,
        "metrics": metrics,
    }


def run_task(bench, args, rank, world_size, device, local_rank):
    """Train and evaluate one task; rank 0 returns the result artifact, every other rank None."""
    check_bench(bench)
    for name in _TASK_MODULES:
        importlib.import_module(f".{name}", __package__)
    if args.task not in TASKS:
        raise ValueError(f"unknown task {args.task!r}; known {sorted(TASKS)}")
    task = TASKS[args.task](bench, args, rank, world_size, device, local_rank)
    model = task.build()
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loader = make_loader(
        bench,
        task.train_set,
        args.batch_size,
        rank,
        world_size,
        task.collate,
        True,
        workers=task.opts["loader_workers"],
    )
    if rank == 0:
        print(
            f"PYTORCH_VISION_TASK task={args.task} train={len(task.train_set)} eval={len(task.eval_set)} "
            f"strategy={task.opts['strategy']}",
            flush=True,
        )
    loader_rate = None
    if task.measures_loader:
        loader_rate = measure_loader(
            bench,
            loader,
            args.loader_warmup_steps,
            args.loader_benchmark_steps,
            args.gradient_accumulation_steps,
            args.batch_size * args.gradient_accumulation_steps * world_size,
            device,
            rank,
            world_size,
        )
    steps_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    target_steps = steps_per_epoch * args.max_epochs if args.max_epochs is not None else args.measure_steps
    run_step = _make_step(task, model, optimizer, _cycle(loader))

    for _ in range(args.warmup_steps):
        run_step()
    torch.cuda.synchronize(device)
    dist.barrier()
    bench._mark_warmup_done(rank)
    torch.cuda.reset_peak_memory_stats(device)

    window = _train_window(bench, task, run_step, target_steps)
    measured = _close_window(bench, task, window)
    checkpoint = checkpoint_roundtrip(bench, model, args, device, rank) if args.checkpoint_path else {}
    evaluation, evaluation_seconds = _evaluate(task, model, window.start) if args.eval_enabled else ({}, None)
    if rank != 0:
        return None
    metrics = _window_metrics(task, window, measured, loader_rate, checkpoint, evaluation)
    return _artifact(task, window, measured, metrics, evaluation, evaluation_seconds, steps_per_epoch)
