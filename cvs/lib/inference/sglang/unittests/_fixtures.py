'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

A minimal SGLang config per mode, loaded through ``load_variant``, for the
controller unit tests.
'''

import copy
import json
import tempfile
from pathlib import Path

from cvs.lib.inference.sglang import sglang_config_loader as loader

CELL = "ISL=1024,OSL=256,TP={tp},PP={pp},CONC=32"
_NNODES = {"single": None, "distributed": 2, "disaggregated": 2}
# The result lines sglang.bench_serving prints that SGLang parses.
BENCH_LOG = "\n".join(
    [
        "Successful requests: 100",
        "Benchmark duration (s): 120.5",
        "Total input tokens: 819200",
        "Total generated tokens: 51200",
        "Request throughput (req/s): 0.83",
        "Output token throughput (tok/s): 426.67",
        *(
            f"{stat} {name} (ms): 10.0"
            for name in ("E2E Latency", "TTFT", "TPOT", "ITL")
            for stat in ("Mean", "Median", "P90", "P95", "P99")
        ),
        "Serving Benchmark Result",
    ]
)


def sglang_config(mode, server=None, env=None, hosts=None, **top):
    """Load a minimal config for ``mode`` on ``hosts`` (default n0, n1).

    ``server`` and ``env`` update ``server_params`` and ``container.env``; other
    keywords replace top-level blocks. Ports and concurrency are off SGLang's
    defaults, so a reader that falls back to a default shows in the command.
    """
    server_params = {"model": "/root/models/m", "tp": 8, "pp": 1, "port": 8010, "master_port": 41000}
    if _NNODES[mode] is not None:
        server_params["nnodes"] = _NNODES[mode]
    if mode == "disaggregated":
        server_params["kv_transfer_backend"] = "mooncake"
    server_params.update(server or {})
    cell = CELL.format(tp=server_params["tp"], pp=server_params.get("pp", 1))
    config = {
        "paths": {
            "shared_fs": "/home/u",
            "models_dir": "/root/models",
            "log_dir": "/logs",
            "hf_token_file": "/home/u/.hf_token",
        },
        "container": {"name": "sglang_container", "image": "rocm/sgl-dev:tag", "env": dict(env or {})},
        "server_params": server_params,
        "benchmark_params": {"num_prompts": 10, "random_range_ratio": 1.0},
        "sweeps": {cell: {}},
        "runs": [cell],
    }
    config.update(copy.deepcopy(top))
    hosts = ["n0", "n1"] if hosts is None else hosts
    cluster = {"username": "u", "node_dict": {host: {} for host in hosts}}
    if hosts:
        cluster["head_node_dict"] = {"mgmt_ip": hosts[0]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(config))
        return loader.load_variant(path, cluster, mode, warn=False)


def perf_cell(config):
    """The config's first perf cell, as the collection hook builds it."""
    return loader.perf_cells_for_variant(config)[0]
