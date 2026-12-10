"""Training step and evaluation of the in-container LLM trainer."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import data_parallel, micro_batch_indices


def _cross_entropy_sum(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="sum")


def _cross_entropy(logits, labels, chunk_tokens=0):
    flat = logits.reshape(-1, logits.size(-1))
    targets = labels.reshape(-1)
    if chunk_tokens <= 0 or flat.size(0) <= chunk_tokens:
        return F.cross_entropy(flat.float(), targets)
    from torch.utils.checkpoint import checkpoint

    # Recomputed in backward so only one chunk's fp32 logits and softmax
    # are alive at a time.
    total = torch.zeros((), dtype=torch.float32, device=flat.device)
    for start in range(0, flat.size(0), chunk_tokens):
        end = start + chunk_tokens
        total = total + checkpoint(_cross_entropy_sum, flat[start:end], targets[start:end], use_reentrant=False)
    return total / (targets != -100).sum().clamp(min=1)


def _sync_replicated_grads(model):
    """Average the gradients of TP-replicated parameters over the TP group.

    FSDP reduces each TP rank's gradients over a different set of data-parallel
    ranks, which round differently, so the replicated weights (embeddings,
    norms, output head) would drift apart by ULPs. DCP keeps one copy of a
    replicated shard, and a reload would then hand a rank its peer's copy.
    """
    for param in model.parameters():
        mesh = getattr(param, "device_mesh", None)
        names = (mesh.mesh_dim_names or ()) if mesh is not None else ()
        if param.grad is None or "tp" not in names:
            continue
        if param.placements[names.index("tp")].is_replicate():
            dist.all_reduce(param.grad.to_local(), op=dist.ReduceOp.AVG, group=mesh.get_group("tp"))


def train_step(model, optimizer, scheduler, data, step, args, rank, world_size, device):
    accumulated = torch.zeros((), dtype=torch.float32, device=device)
    for micro in range(args.gradient_accumulation_steps):
        inputs, labels = data.batch(micro_batch_indices(step, micro, args, rank, world_size), device)
        logits = model(input_ids=inputs, use_cache=False).logits
        loss = _cross_entropy(logits, labels, args.loss_chunk_tokens) / args.gradient_accumulation_steps
        del logits
        loss.backward()
        accumulated += loss.detach()
    if args.tensor_parallel > 1:
        _sync_replicated_grads(model)
    if args.grad_clip_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        if hasattr(grad_norm, "full_tensor"):
            grad_norm = grad_norm.full_tensor()
    else:
        grad_norm = torch.zeros((), device=device)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    dist.all_reduce(accumulated, op=dist.ReduceOp.AVG)
    return float(accumulated.item()), float(grad_norm)


def evaluation_windows(window_count, eval_batches, dp_size):
    """Forward passes per rank over distinct held-out windows, one window each.

    Every rank must run the same number of forwards because FSDP all-gathers
    inside each one, so the window count is rounded down to a multiple of
    the data-parallel width rather than repeating windows. With fewer
    windows than data-parallel ranks there is one pass, and the ranks past
    the last window repeat one that evaluate() leaves out of the loss.
    """
    if window_count < 1:
        raise ValueError("held-out text has no full windows")
    return max(1, min(eval_batches, window_count // dp_size))


def evaluate(model, data, args, rank, world_size, device):
    model.eval()
    dp_rank, dp_size = data_parallel(rank, world_size, args)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    with torch.no_grad():
        for batch in range(evaluation_windows(data.count, args.eval_batches, dp_size)):
            index = batch * dp_size + dp_rank
            inputs, labels = data.batch([index % data.count], device, shuffle=False)
            logits = model(input_ids=inputs, use_cache=False).logits
            if index < data.count:
                totals[0] += _cross_entropy(logits, labels, args.loss_chunk_tokens).double() * labels.numel()
                totals[1] += labels.numel()
            del logits
    model.train()
    dist.all_reduce(totals)
    # Each tensor-parallel group scored its windows once per member.
    return float(totals[0] / totals[1]), int(totals[1]) // args.tensor_parallel
