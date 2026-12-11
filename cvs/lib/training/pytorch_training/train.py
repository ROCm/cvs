"""In-container LLM training benchmark for the CVS PyTorch Training suite.

Launched by torchrun on every node. Builds a HuggingFace causal LM on the meta
device, shards it with FSDP2, trains on pre-tokenized text, and has rank 0
write one JSON artifact holding every metric the suite gates or records.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

import training_runtime as runtime
from trainer.checkpoint import checkpoint_roundtrip, export_hf
from trainer.data import SyntheticTokens, TokenWindows, data_parallel
from trainer.model import build_mesh, build_model, build_optimizer
from trainer.runtime import versions
from trainer.stats import loss_decreased, milestone_losses, percentile, perplexity, target_point
from trainer.step import evaluate, train_step


TRAINING = runtime.Suite("PYTORCH_TRAINING")
WARMUP_OK = "PYTORCH_TRAINING_WARMUP_OK"
RUN_OK = "PYTORCH_TRAINING_OK "


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--init", choices=["random", "pretrained"], default="random")
    p.add_argument("--precision", choices=["BF16", "FP8", "MXFP8", "MXFP4"], default="BF16")
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--micro-batch-size", type=int, required=True)
    p.add_argument("--gradient-accumulation-steps", type=int, required=True)
    p.add_argument("--activation-checkpointing-every", type=int, default=1)
    p.add_argument("--master-weights", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--loss-chunk-tokens", type=int, default=0)
    p.add_argument("--data-mode", choices=["tokens", "synthetic"], default="tokens")
    p.add_argument("--train-tokens", default="")
    p.add_argument("--eval-tokens", default="")
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--max-duration-seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--run-mode", required=True)
    p.add_argument("--phase", required=True)
    p.add_argument("--eval-enabled", action="store_true")
    p.add_argument("--eval-every-steps", type=int, default=0)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--milestone-steps", default="")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--min-learning-rate-ratio", type=float, default=0.1)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    p.add_argument("--lr-warmup-steps", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--fsdp-strategy", choices=["full_shard", "hybrid_shard"], default="full_shard")
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--gpus-per-node", type=int, required=True)
    p.add_argument("--peak-tflops-per-gpu", type=float, required=True)
    p.add_argument("--training-flops-per-token", type=float, default=0.0)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--keep-checkpoint", action="store_true")
    p.add_argument("--resume-steps", type=int, default=2)
    p.add_argument("--loss-curve-sample-every", type=int, default=1)
    p.add_argument("--loss-curve-minimum-points", type=int, default=2)
    p.add_argument("--convergence-train-loss", type=float, default=None)
    p.add_argument("--convergence-eval-loss", type=float, default=None)
    p.add_argument("--codecarbon-enabled", action="store_true")
    p.add_argument("--codecarbon-required", action="store_true")
    p.add_argument("--codecarbon-measure-power-secs", type=int, default=5)
    p.add_argument("--codecarbon-country-iso-code", default="")
    p.add_argument("--export-hf-dir", default="")
    p.add_argument("--output", required=True)
    p.add_argument("--collective-timeout-seconds", type=int, default=600)
    p.add_argument("--startup-timeout-seconds", type=int, default=300)
    p.add_argument("--setup-timeout-seconds", type=int, default=1800)
    return p.parse_args()


def run(args, rank, local_rank, world_size, device):
    torch.manual_seed(args.seed)
    mesh = build_mesh(args, world_size)
    setup_start = time.perf_counter()
    model, config, derived_flops, model_info = build_model(args, device, mesh, rank)
    runtime.wait_for_all_ranks(TRAINING, "model", args.setup_timeout_seconds)
    setup_seconds = time.perf_counter() - setup_start
    flops_per_token = args.training_flops_per_token or derived_flops
    optimizer, scheduler = build_optimizer(model, args)
    if args.data_mode == "tokens":
        data = TokenWindows(args.train_tokens, args.seq_len)
        eval_data = TokenWindows(args.eval_tokens, args.seq_len) if args.eval_enabled else None
    else:
        data = SyntheticTokens(model_info["vocab_size"], args.seq_len, args.seed)
        eval_data = None

    _, dp_size = data_parallel(rank, world_size, args)
    global_batch_size = args.micro_batch_size * args.gradient_accumulation_steps * dp_size
    tokens_per_step = global_batch_size * args.seq_len
    milestones = [int(s) for s in args.milestone_steps.split(",") if s]
    loss_series, evaluations, step_times = [], [], []
    learning_rates = []
    step = 0

    for _ in range(args.warmup_steps):
        train_step(model, optimizer, scheduler, data, step, args, rank, world_size, device)
        step += 1
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(WARMUP_OK, flush=True)

    tracker, codecarbon = runtime.start_codecarbon(args, rank, args.gpus_per_node)
    train_start = time.perf_counter()
    measured = 0
    while True:
        if args.run_mode == "soak":
            if time.perf_counter() - train_start >= args.max_duration_seconds:
                break
        elif measured >= args.steps:
            break
        elif args.max_duration_seconds and time.perf_counter() - train_start >= args.max_duration_seconds:
            break
        learning_rates.append(scheduler.get_last_lr()[0])
        begin = time.perf_counter()
        loss, grad_norm = train_step(model, optimizer, scheduler, data, step, args, rank, world_size, device)
        elapsed = time.perf_counter() - begin
        step += 1
        measured += 1
        step_times.append(elapsed)
        if not math.isfinite(loss):
            raise RuntimeError(f"training loss became {loss} at step {step}")
        if measured == 1 or measured % args.loss_curve_sample_every == 0 or step in milestones:
            loss_series.append(
                {
                    "step": step,
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "time_seconds": time.perf_counter() - train_start,
                }
            )
        if rank == 0 and (measured <= 3 or measured % 10 == 0):
            print(f"step {step} loss {loss:.4f} grad_norm {grad_norm:.3f} step_ms {elapsed * 1000:.1f}", flush=True)
        if eval_data is not None and args.eval_every_steps and step % args.eval_every_steps == 0:
            eval_loss, _ = evaluate(model, eval_data, args, rank, world_size, device)
            evaluations.append(
                {"step": step, "eval_loss": eval_loss, "time_seconds": time.perf_counter() - train_start}
            )
    train_seconds = time.perf_counter() - train_start
    codecarbon = runtime.stop_codecarbon(tracker, codecarbon, rank)

    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    measured_seconds = sum(step_times)
    tokens_per_sec = tokens_per_step * measured / measured_seconds
    tflops_per_gpu = tokens_per_sec / world_size * flops_per_token / 1e12
    losses = [p["loss"] for p in loss_series]
    metrics = {
        "tokens_per_sec": tokens_per_sec,
        "tokens_per_sec_per_gpu": tokens_per_sec / world_size,
        "tflops_per_sec_per_gpu": tflops_per_gpu,
        "mfu_pct": tflops_per_gpu / args.peak_tflops_per_gpu * 100.0,
        "step_time_mean_ms": measured_seconds / measured * 1000.0,
        "step_time_p50_ms": percentile(step_times, 50) * 1000.0,
        "step_time_p95_ms": percentile(step_times, 95) * 1000.0,
        "peak_memory_allocated_gb": float(peak[0]) / 2**30,
        "peak_memory_reserved_gb": float(peak[1]) / 2**30,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "learning_rate_initial": learning_rates[0],
        "learning_rate_final": scheduler.get_last_lr()[0],
        "loss_curve_points": float(len(losses)),
        "loss_decreased": 1.0 if loss_decreased(losses, args.loss_curve_minimum_points) else 0.0,
    }
    metrics.update(milestone_losses(loss_series, milestones))

    if eval_data is not None:
        eval_loss, eval_tokens = evaluate(model, eval_data, args, rank, world_size, device)
        evaluations.append({"step": step, "eval_loss": eval_loss, "time_seconds": train_seconds})
        metrics.update(
            {
                "eval_loss": eval_loss,
                "perplexity": perplexity(eval_loss),
                "eval_tokens": float(eval_tokens),
                "eval_completed": 1.0,
            }
        )
    hit = target_point(loss_series, evaluations, args.convergence_train_loss, args.convergence_eval_loss)
    if hit is not None:
        metrics["steps_to_target"] = float(hit["step"])
        metrics["time_to_target_seconds"] = float(hit["time_seconds"])

    checkpoint, uninterrupted, replayed = checkpoint_roundtrip(
        model, optimizer, scheduler, data, step, args, rank, local_rank, world_size, device
    )
    metrics.update(checkpoint)
    if args.export_hf_dir:
        export_hf(model, config, args, rank)

    return {
        "workload": args.workload,
        "model": args.model,
        "precision": args.precision,
        "init": args.init,
        "seq_len": args.seq_len,
        "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "global_batch_size": global_batch_size,
        "world_size": world_size,
        "num_nodes": world_size // args.gpus_per_node,
        "phase": args.phase,
        "run_mode": args.run_mode,
        "data_mode": args.data_mode,
        "fsdp_strategy": args.fsdp_strategy,
        "tensor_parallel": args.tensor_parallel,
        "data_parallel": dp_size,
        "activation_checkpointing_every": args.activation_checkpointing_every,
        "master_weights": args.master_weights,
        "attn_implementation": args.attn_implementation,
        "loss_chunk_tokens": args.loss_chunk_tokens,
        "training_flops_per_token": flops_per_token,
        "derived_flops_per_token": derived_flops,
        "peak_tflops_per_gpu": args.peak_tflops_per_gpu,
        "completed_steps": measured,
        "warmup_steps": args.warmup_steps,
        "processed_tokens": tokens_per_step * measured,
        "train_seconds": train_seconds,
        "setup_seconds": setup_seconds,
        "model_info": model_info,
        "versions": versions(),
        "codecarbon": codecarbon,
        "checkpoint_losses": {"uninterrupted": uninterrupted, "replayed": replayed},
        "loss_time_series": loss_series,
        "evaluations": evaluations,
        "metrics": metrics,
    }


def main():
    args = _parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    runtime.start_distributed(
        TRAINING, device, local_rank, args.collective_timeout_seconds, args.startup_timeout_seconds
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    artifact = run(args, rank, local_rank, world_size, device)
    artifact_error = ""
    if rank == 0:
        try:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(artifact, indent=2, sort_keys=True))
            os.replace(tmp, out)
            print(RUN_OK + json.dumps(artifact["metrics"]), flush=True)
        except Exception as exc:
            artifact_error = f"{type(exc).__name__}: {exc}"
    runtime.finish(
        rank,
        world_size,
        artifact_error,
        args.collective_timeout_seconds,
        exit_cleanly=lambda: runtime.exit_cleanly(TRAINING),
    )


if __name__ == "__main__":
    main()
