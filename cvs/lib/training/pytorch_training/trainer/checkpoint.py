"""Checkpoint round trip and Hugging Face export of the in-container LLM trainer."""

import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .step import train_step


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        for key in sorted(node, key=str):
            yield from _flatten(node[key], f"{prefix}/{key}")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from _flatten(value, f"{prefix}[{index}]")
    else:
        yield prefix, node


_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _fingerprint(state, device):
    """Exact bit-pattern digest of this rank's shard of a state dict.

    Holding a reference copy of a 70B model's fp32 weights and Adam moments
    would need about 100 GB of host memory per rank, so equality is decided
    on a positional integer checksum of the raw bits instead.

    The int64 sums wrap modulo 2**64 on purpose. The same wrap applies before
    the save and after the reload, so equal states always match, and reducing
    the sums would not make a collision any less likely.
    """
    digest = torch.zeros(2, dtype=torch.int64, device=device)
    chunk = 1 << 26
    scalars = []
    for index, (path, value) in enumerate(_flatten(state)):
        if not torch.is_tensor(value):
            scalars.append(f"{path}={value!r}")
            continue
        local = value.to_local() if hasattr(value, "to_local") else value
        flat = local.detach().reshape(-1)
        if flat.numel() == 0:
            continue
        bits = flat.contiguous().view(_INT_VIEW[flat.element_size()]).to(device)
        for start in range(0, bits.numel(), chunk):
            part = bits[start : start + chunk].to(torch.int64)
            weights = torch.arange(start + 1, start + part.numel() + 1, device=device, dtype=torch.int64) % 65521
            digest[0] += part.sum() * (index + 1)
            digest[1] += (part * weights).sum()
    return digest.tolist(), scalars


def _share_dcp_metadata(directory, rank, local_rank):
    """Give every node the .metadata file that only rank 0 writes.

    Each node writes its shards to its own local disk, so the reload on a
    node other than rank 0's would find its shards but no metadata.
    """
    meta = Path(directory) / ".metadata"
    payload = [meta.read_bytes() if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    if local_rank == 0 and not meta.exists():
        meta.write_bytes(payload[0])
    dist.barrier()


_REPLICATED_FILE = "replicated.pt"


def _split_replicated(node):
    """Split a state dict into its DTensor shards and everything else.

    DCP deduplicates replicated entries (Adam step counts, param groups) and
    spreads them over the ranks' files, so on node-local disks a reload needs
    files that only another node holds. Saving just the shards through DCP
    keeps every rank's reads in its own file.
    """
    if isinstance(node, dict):
        sharded, replicated = {}, {}
        for key, value in node.items():
            s, r = _split_replicated(value)
            if s is not None:
                sharded[key] = s
            if r is not None:
                replicated[key] = r
        return sharded or None, replicated or None
    if hasattr(node, "to_local"):
        return node, None
    return None, node


def _load_replicated(directory):
    """Tensors, containers and scalars only: the file sits on a disk other jobs can write."""
    return torch.load(Path(directory) / _REPLICATED_FILE, map_location="cpu", weights_only=True)


def _merge_replicated(sharded, replicated, template):
    if isinstance(template, dict):
        return {
            key: _merge_replicated((sharded or {}).get(key), (replicated or {}).get(key), value)
            for key, value in template.items()
        }
    if hasattr(template, "to_local"):
        return sharded
    if torch.is_tensor(template):
        return replicated.to(device=template.device, dtype=template.dtype)
    return replicated


def _local_checkpoint_bytes(directory, rank):
    return sum(p.stat().st_size for p in Path(directory).glob(f"__{rank}_*.distcp"))


def checkpoint_roundtrip(model, optimizer, scheduler, data, step, args, rank, local_rank, world_size, device):
    """Save, run K steps, reload, rerun the same K steps, and compare.

    The replayed losses match the uninterrupted ones only if model weights,
    optimizer moments, step counts, and the LR schedule all came back intact.
    """
    if args.resume_steps < 1:
        # With no replayed step there is nothing to compare, and an empty
        # comparison would report a zero loss delta as if the reload matched.
        raise ValueError(f"checkpoint round trip needs resume_steps >= 1, got {args.resume_steps}")
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    directory = Path(args.checkpoint_dir) / f"step_{step}"
    if local_rank == 0:
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    model_state, optim_state = get_state_dict(model, optimizer)
    before, before_scalars = _fingerprint({"model": model_state, "optim": optim_state}, device)
    schedule = scheduler.state_dict()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    sharded, replicated = _split_replicated({"model": model_state, "optim": optim_state})
    # The overlapping loader stages through pinned host buffers, which ran
    # out (hipErrorOutOfMemory) on Qwen3-30B-A3B's ~55k expert tensors.
    writer = dcp.FileSystemWriter(str(directory), per_thread_copy_ahead=0)
    dcp.save(sharded, storage_writer=writer)
    if local_rank == 0:
        torch.save(replicated, directory / _REPLICATED_FILE)
    dist.barrier()
    save_seconds = time.perf_counter() - start
    _share_dcp_metadata(directory, rank, local_rank)
    size = torch.tensor([_local_checkpoint_bytes(directory, rank)], dtype=torch.float64, device=device)
    dist.all_reduce(size)
    del model_state, optim_state, sharded, replicated

    uninterrupted = [
        train_step(model, optimizer, scheduler, data, step + k, args, rank, world_size, device)[0]
        for k in range(args.resume_steps)
    ]

    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    model_state, optim_state = get_state_dict(model, optimizer)
    template = {"model": model_state, "optim": optim_state}
    sharded, _ = _split_replicated(template)
    dcp.load(sharded, checkpoint_id=str(directory))
    restored = _merge_replicated(sharded, _load_replicated(directory), template)
    set_state_dict(model, optimizer, model_state_dict=restored["model"], optim_state_dict=restored["optim"])
    scheduler.load_state_dict(schedule)
    torch.cuda.synchronize()
    dist.barrier()
    load_seconds = time.perf_counter() - start
    model_state, optim_state = get_state_dict(model, optimizer)
    after, after_scalars = _fingerprint({"model": model_state, "optim": optim_state}, device)
    del model_state, optim_state, restored, template, sharded
    verdict = torch.tensor([1.0 if (before == after and before_scalars == after_scalars) else 0.0], device=device)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)

    replayed = [
        train_step(model, optimizer, scheduler, data, step + k, args, rank, world_size, device)[0]
        for k in range(args.resume_steps)
    ]
    timings = torch.tensor([save_seconds, load_seconds], dtype=torch.float64, device=device)
    dist.all_reduce(timings, op=dist.ReduceOp.MAX)
    dist.barrier()
    if local_rank == 0 and not args.keep_checkpoint:
        shutil.rmtree(directory, ignore_errors=True)
    return (
        {
            "checkpoint_save_seconds": float(timings[0]),
            "checkpoint_load_seconds": float(timings[1]),
            "checkpoint_io_seconds": float(timings[0] + timings[1]),
            "checkpoint_size_gb": float(size.item()) / 1e9,
            "checkpoint_state_match": float(verdict.item()),
            "checkpoint_loss_delta": max(abs(a - b) for a, b in zip(uninterrupted, replayed)),
        },
        uninterrupted,
        replayed,
    )


def export_hf(model, config, args, rank):
    """Gather full weights to rank 0 and write a HF checkpoint for lm-eval."""
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        out = Path(args.export_hf_dir)
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        tensors = {key: value.to(torch.bfloat16).contiguous() for key, value in state.items()}
        if getattr(config, "tie_word_embeddings", False):
            tensors.pop("lm_head.weight", None)
        save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
        config.save_pretrained(out)
        for item in Path(args.model_path).iterdir():
            if item.name.startswith(("tokenizer", "special_tokens", "vocab", "merges", "generation_config")):
                shutil.copy2(item, out / item.name)
    del state
    dist.barrier()
