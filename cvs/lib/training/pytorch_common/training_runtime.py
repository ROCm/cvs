"""Runtime helpers shared by the PyTorch vision and LLM training benchmarks.

Each suite passes its own ``Suite``, so the startup markers and the rendezvous
keys stay per suite while the code is shared. This file is staged beside the
in-container script, so it imports only the standard library and torch.
"""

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


class Suite:
    """One suite's names: the marker prefix and the rendezvous key prefix."""

    def __init__(self, name):
        self.label = name.lower()
        self.startup_ok = f"{name}_STARTUP_OK"
        self.startup_failed = f"{name}_STARTUP_FAILED"
        self.ready_key = f"{self.label}_ready"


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


def read_worker_line(proc, timeout_s):
    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
    line = proc.stdout.readline() if ready else ""
    if not line:
        proc.kill()
        raise RuntimeError(f"CodeCarbon worker gave no result (exit code {proc.wait()})")
    return json.loads(line)


def start_codecarbon(args, rank, local_gpu_count):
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
            gpu_count = read_worker_line(tracker, CODECARBON_WORKER_TIMEOUT_S)["gpu_count"]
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


def stop_codecarbon(tracker, payload, rank):
    if rank == 0 and tracker is not None:
        try:
            tracker.stdin.close()
            result = read_worker_line(tracker, CODECARBON_WORKER_TIMEOUT_S)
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


def start_distributed(suite, device, local_rank, collective_timeout_s, startup_timeout_s, timer=threading.Timer):
    """Bring up NCCL and prove it with one all-reduce, or leave at once.

    On MI325X with ROCm 7.2.4 about one 32-rank start in ten segfaults a rank
    inside libdrm_amdgpu during the NCCL connect. The surviving ranks then wait
    in NCCL teardown until the launch timeout. Any failure here, or no progress
    within startup_timeout_s, prints the suite's startup-failed marker and exits
    without destructors, so the launcher can tell a failed start from a failed run.
    ``timer`` is the deadline's clock, so tests can fire it by hand.
    """

    def fail(reason):
        print(f"{suite.startup_failed} local_rank={local_rank} {reason}", flush=True)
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
        print(suite.startup_ok, flush=True)


def wait_for_all_ranks(suite, name, timeout_s):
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
    key = f"{suite.ready_key}/{name}"
    store.add(key, 1)
    deadline = time.monotonic() + timeout_s
    while store.add(key, 0) < dist.get_world_size():
        if time.monotonic() > deadline:
            raise RuntimeError(f"not every rank finished {name} within {timeout_s}s")
        time.sleep(0.5)


def finish(rank, world_size, artifact_error, timeout_s, exit_cleanly):
    """Wait until every rank is done with the GPU, then leave.

    The exit is coordinated through the rendezvous store rather than a
    collective: NCCL sends are asynchronous, so a rank that exits straight
    after its last collective can cut off data its peers are still receiving.
    A final broadcast ended that way on four nodes, with the peers unpickling
    garbage after a 120 s timeout. Each rank synchronizes its device before
    checking in, so the count reaching world_size means no transfer is left.

    ``exit_cleanly`` is called with no arguments once the artifact is confirmed.
    The caller passes it in, so tests can stop the process from exiting.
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
    exit_cleanly()


def exit_cleanly(suite):
    """Leave without running rocAL and HIP static destructors.

    They segfault a rank at interpreter exit after a clean run, and destroying
    the process group first does the same on more than one node. The result
    file is already written.

    The line written first tells an operator reading the log that the process
    chose to exit here, as opposed to dying.
    """
    sys.stderr.write(f"{suite.label}: exiting without interpreter cleanup (result already written)\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
