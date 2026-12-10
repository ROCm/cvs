"""CodeCarbon tracking and distributed process control of the in-container LLM trainer."""

import contextlib
import datetime
import importlib.metadata
import json
import math
import os
import select
import subprocess  # nosec B404 # fixed argv, no untrusted input
import sys
import threading
import time

import torch
import torch.distributed as dist


STARTUP_OK = "PYTORCH_TRAINING_STARTUP_OK"
STARTUP_FAILED = "PYTORCH_TRAINING_STARTUP_FAILED"
# CodeCarbon's first reading waits on a hardware probe and its last on the final
# power sample, each a few seconds; this bounds both against a wedged worker.
CODECARBON_WORKER_TIMEOUT_S = 120


# The tracker polls AMDSMI from a background thread. Inside rank 0 that thread
# corrupted the trainer's heap within minutes on long MoE and multi-node runs,
# so it runs in its own process and only exchanges JSON lines with the trainer.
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
energy = getattr(getattr(tracker, "final_emissions_data", None), "energy_consumed", None)
print(json.dumps({"emissions": emissions, "energy": energy}), file=result, flush=True)
"""


def _read_worker_line(proc, timeout_s):
    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
    line = proc.stdout.readline() if ready else ""
    if not line:
        proc.kill()
        raise RuntimeError(f"CodeCarbon worker gave no result (exit code {proc.wait()})")
    return json.loads(line)


def start_codecarbon(args, rank, local_gpu_count):
    payload = {"version": None, "tracker": "amdsmi", "gpu_count": 0, "active": False, "reason": "disabled"}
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
            payload.update({"version": version, "gpu_count": gpu_count, "active": True, "reason": ""})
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


def stop_codecarbon(tracker, payload, rank):
    if rank == 0 and tracker is not None:
        try:
            tracker.stdin.close()
            result = _read_worker_line(tracker, CODECARBON_WORKER_TIMEOUT_S)
            tracker.wait(timeout=CODECARBON_WORKER_TIMEOUT_S)
            emissions, energy = result["emissions"], result["energy"]
            if emissions is None or not math.isfinite(float(emissions)):
                raise RuntimeError(f"invalid emissions result: {emissions!r}")
            payload["emissions_kg_co2eq"] = float(emissions)
            if energy is not None and math.isfinite(float(energy)) and float(energy) > 0:
                payload["energy_kwh"] = float(energy)
        except Exception as exc:
            tracker.kill()
            payload.update({"active": False, "reason": f"{type(exc).__name__}: {exc}"})
    state = [payload]
    dist.broadcast_object_list(state, src=0)
    return state[0]


def start_distributed(device, local_rank, collective_timeout_s, startup_timeout_s):
    """Bring up NCCL and prove it with one all-reduce, or leave at once.

    About one 32-rank start in ten on MI325X segfaults a rank inside
    libdrm_amdgpu during the NCCL connect, and the survivors then wait in
    teardown until the launch timeout. STARTUP_FAILED lets the launcher tell
    a failed start from a failed run and relaunch.
    """

    def fail(reason):
        print(f"{STARTUP_FAILED} local_rank={local_rank} {reason}", flush=True)
        sys.stderr.flush()
        os._exit(1)

    deadline = threading.Timer(startup_timeout_s, fail, args=(f"no progress in {startup_timeout_s}s",))
    deadline.daemon = True
    deadline.start()
    try:
        dist.init_process_group(
            backend="nccl", device_id=device, timeout=datetime.timedelta(seconds=collective_timeout_s)
        )
        probe = torch.ones(1, device=device)
        dist.all_reduce(probe)
        torch.cuda.synchronize()
    except Exception as exc:
        fail(f"{type(exc).__name__}: {exc}".splitlines()[0])
    deadline.cancel()
    if local_rank == 0:
        print(STARTUP_OK, flush=True)


def wait_for_all_ranks(name, timeout_s):
    """Meet every rank through the rendezvous store rather than through NCCL.

    Rank 0 reading 140 GB of pretrained weights takes minutes while the other
    ranks are idle; waiting here keeps them out of the collective timeout.
    """
    store = dist.distributed_c10d._get_default_store()
    key = f"pytorch_training_ready/{name}"
    store.add(key, 1)
    deadline = time.monotonic() + timeout_s
    while store.add(key, 0) < dist.get_world_size():
        if time.monotonic() > deadline:
            raise RuntimeError(f"not every rank finished {name} within {timeout_s}s")
        time.sleep(0.5)


def finish(rank, world_size, artifact_error, timeout_s):
    """Wait until every rank is done with the GPU, then leave.

    A rank that exits straight after its last collective can cut off data its
    peers are still receiving, so exit is coordinated through the store.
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
    # HIP static destructors segfault a rank at interpreter exit after a clean
    # run; the artifact is already on disk.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def versions():
    out = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    for name in ("transformers", "torchao", "accelerate"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            out[name] = importlib.metadata.version(name)
    return out
