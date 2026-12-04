'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Golden commands for one shipped SGLang config per mode.

Each case loads a shipped config, builds the controller the suite's conftest
builds, and runs the stages its test module runs against an orchestrator that
only records commands. The result is compared with golden_sglang_commands.json,
which pins what the 0.3.x loader built for the same configs:

  - container: the block passed to the orchestrator for docker run, after the
    merge with the cluster file's container block.
  - commands: every orchestrator call and sleep, in order, from env scripts,
    server and router launches, readiness polls, each perf cell's client and
    completion polls, lm-eval, and NIAH where the config runs it.
  - perf_cells and acc_cells: the pytest IDs, keys and flattened threshold
    values the collection hooks produce, less the record-only ``info`` specs;
    the test reads main's metric names as the shared ones.
  - served_model: what the support-matrix gate reads.

The image probe for the CLI forms is left out: the 0.3.x loader read the forms
from the config's sglang_cli block, and SGLang now always probes; an unreadable
probe falls back to the forms every shipped config names.

The distributed_job_cluster case uses a cluster file as a Slurm or SPUR job
writes it: scheduler hostnames, agent ports and no container block.

After an intended change, regenerate the golden file from the repo root with:

    python -m cvs.lib.inference.sglang.unittests.test_sglang_golden_commands --write
'''

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle
from cvs.lib.inference.sglang.sglang_wide_ep_lib import distributed_controller_class
from cvs.lib.support_matrix.support_matrix_lib import served_model_name

CONFIG_DIR = Path(__file__).resolve().parents[4] / "input" / "config_file" / "inference" / "sglang"
GOLDEN = Path(__file__).with_name("golden_sglang_commands.json")
CLI_PROBE_MARKER = "CVS_SGLANG_CLI"
CLUSTER_CONTAINER = {
    "runtime": {"args": {"volumes": ["/cluster-volume:/cluster-volume"], "devices": ["/dev/cluster-device"]}},
    "env": {"CLUSTER_ENV_VAR": "from-cluster"},
}
_PLACEHOLDER_RE = re.compile(r"<changeme(?:-[^<>]*)?>", re.IGNORECASE)


def _ssh_cluster(hosts):
    return {
        "username": "cvs",
        "node_dict": {host: {"vpc_ip": host} for host in hosts},
        "head_node_dict": {"mgmt_ip": hosts[0]},
        "container": CLUSTER_CONTAINER,
    }


def _job_cluster(hosts):
    return {
        "orchestrator": "baremetal",
        "username": "cvs",
        "priv_key_file": "/home/cvs/.ssh/id_rsa",
        "node_dict": {host: {"vpc_ip": host, "agent_port": 41000 + index} for index, host in enumerate(hosts)},
        "head_node_dict": {"mgmt_ip": hosts[0]},
        "agent_token_file": "/shared/run/agents/token",
    }


# name: (shipped config, mode, cluster, server_params edits)
CASES = {
    "single": ("mi3xx_sglang_llama_70b_single.json", "single", _ssh_cluster(["node0", "node1"]), {}),
    "distributed": ("mi3xx_sglang_llama_70b_distributed.json", "distributed", _ssh_cluster(["node0", "node1"]), {}),
    "wide_ep": ("mi3xx_sglang_deepseek_v4_flash_distributed.json", "distributed", _ssh_cluster(["node0", "node1"]), {}),
    "disaggregated": (
        "mi3xx_sglang_llama_70b_disaggregated.json",
        "disaggregated",
        _ssh_cluster(["node0", "node1"]),
        {},
    ),
    "disaggregated_long_context": (
        "mi3xx_sglang_llama_70b_disaggregated.json",
        "disaggregated",
        _ssh_cluster(["node0", "node1"]),
        {"lng_ctx_activate": True},
    ),
    "distributed_job_cluster": (
        "mi3xx_sglang_llama_70b_distributed.json",
        "distributed",
        _job_cluster(["gpu-a017.job", "gpu-a018.job"]),
        {},
    ),
}


def _write_filled_config(template, out_dir, server_edits):
    """Write a copy of a shipped config with each <changeme> filled with its own token."""

    def fill(node, name):
        if isinstance(node, dict):
            return {key: item if key.startswith("_") else fill(item, key) for key, item in node.items()}
        if isinstance(node, list):
            return [fill(item, f"{name}-{index}") for index, item in enumerate(node)]
        if isinstance(node, str):
            return _PLACEHOLDER_RE.sub(f"filled-{name}", node)
        return node

    config = fill(json.loads(template.read_text()), "")
    config["threshold_json"] = str(template.parent / config["threshold_json"])
    config["server_params"].update(server_edits)
    out_path = Path(out_dir) / template.name
    out_path.write_text(json.dumps(config))
    return out_path


def _load(config_file, cluster, mode):
    """Load one config for the suite.

    Returns (variant, inference, bp_dict, container, perf_cells, acc_cells): the
    object the fixtures give the stages as variant_config, the two controller
    dicts, the merged container block and the cells the collection hooks build.
    """
    from cvs.lib.inference.sglang import sglang_config_loader as loader

    variant = loader.load_variant(config_file, cluster, mode, warn=False)
    return (
        variant,
        variant.inference,
        variant.bp_dict,
        loader.orchestrator_container(cluster, variant),
        loader.perf_cells_for_variant(variant),
        loader.acc_cells_for_variant(variant),
    )


class _RecordingOrch:
    def __init__(self, hosts):
        self.hosts = list(hosts)
        self.head_node = self.hosts[0]
        self.records = []

    def _record(self, kind, hosts, timeout, cmd):
        target = ",".join(hosts) if hosts else "all"
        label = f"{kind} {target}" if timeout is None else f"{kind} {target} [timeout={timeout}]"
        if CLI_PROBE_MARKER not in cmd:
            self.records.append(f"{label}: {cmd}")

    def exec(self, cmd, hosts=None, timeout=None, **_kwargs):
        self._record("exec", hosts, timeout, cmd)
        targets = hosts or self.hosts
        if cmd.startswith("test -s "):
            return {host: {"exit_code": 0} for host in targets}
        if "WIDE_EP_DP_ATTENTION=" in cmd:
            return {host: "WIDE_EP_DP_ATTENTION=attn-dp-size" for host in targets}
        return {}

    def exec_cmd_list(self, cmds, timeout=None, **_kwargs):
        for cmd in cmds:
            self._record("exec_cmd_list", None, timeout, cmd)
        return {}

    def exec_on_host(self, cmd, hosts=None, timeout=None, **_kwargs):
        self._record("exec_on_host", hosts, timeout, cmd)
        return {}


def _flat_values(specs):
    return {metric: float(spec["value"]) for metric, spec in (specs or {}).items() if spec["kind"] != "info"}


# Main's names for the metrics the shipped threshold files gate.
MAIN_METRIC_NAMES = {
    "output_throughput_per_sec": "output_throughput",
    "mean_e2e_latency_ms": "mean_e2el_ms",
    "goodput": "success_rate",
}


def _shared_names(case):
    case = copy.deepcopy(case)
    for cell in case["perf_cells"]:
        cell["thresholds"] = {MAIN_METRIC_NAMES.get(name, name): value for name, value in cell["thresholds"].items()}
    return case


def _controller(mode, inference, bp_dict, orch):
    model = bp_dict["model"]
    if mode == "single":
        return SglangSingle(model, inference, bp_dict, orch=orch, gpu_type="mi325")
    if mode == "distributed":
        return distributed_controller_class(inference)(model, inference, bp_dict, orch=orch, gpu_type="mi325")
    return SglangDisaggPD(model, inference, bp_dict, orch=orch, gpu_type="mi325")


def _run_cell(im, perf_cell, env_stage):
    bench = im.bp_dict["inference_tests"]["bench_serv_random"]
    bench.clear()
    bench.update(perf_cell["benchmark_params"])
    bench["input_length"] = perf_cell["isl"]
    bench["output_length"] = perf_cell["osl"]
    bench.setdefault("expected_results", {})["auto"] = dict(perf_cell["specs"])
    im.bp_dict["max_concurrency"] = perf_cell["conc"]
    getattr(im, env_stage)()
    im.benchserv_test_random(d_type="auto", verify=False)


def _run_stages(mode, im, perf_cells, acc_cells):
    if mode == "single":
        im.setup_server_container_env()
        im.launch_server()
        im.poll_and_check_server_ready()
        lm_eval_env = cell_env = "setup_server_container_env"
    elif mode == "distributed":
        if hasattr(im, "wide_ep_preflight_failures"):
            im.wide_ep_preflight_failures()
        im.setup_server_container_env()
        im.launch_server()
        im.poll_and_check_server_ready()
        lm_eval_env = cell_env = "setup_benchmark_serv_container_env"
    else:
        im.setup_prefill_container_env()
        im.launch_prefill_servers()
        im.setup_decode_container_env()
        im.launch_decode_servers()
        im.poll_and_check_server_ready()
        im.setup_proxy_router_container_env()
        im.launch_proxy_router()
        for acc_cell in acc_cells:
            im.setup_benchmark_serv_container_env()
            bench = im.bp_dict["inference_tests"]["long_ctx_niah"]
            bench["input_length"] = acc_cell["isl"]
            bench["output_length"] = acc_cell["osl"]
            bench.setdefault("expected_results", {})["auto"] = _flat_values(acc_cell["specs"])
            im.run_long_context_niah_accuracy(isl=int(acc_cell["isl"]), osl=int(acc_cell["osl"]))
        lm_eval_env = cell_env = "setup_benchmark_serv_container_env"
    for bench_key in ("hellaswag", "gsm8k"):
        getattr(im, lm_eval_env)()
        getattr(im, f"run_lm_eval_{bench_key}_benchmark_test")()
    for perf_cell in perf_cells:
        _run_cell(im, perf_cell, cell_env)


def record_case(name):
    template, mode, cluster, server_edits = CASES[name]
    with tempfile.TemporaryDirectory() as tmp:
        config_file = _write_filled_config(CONFIG_DIR / template, tmp, server_edits)
        variant, inference, bp_dict, container, perf_cells, acc_cells = _load(config_file, cluster, mode)
    hosts = list(inference.get("_execution_hosts") or [])
    orch = _RecordingOrch(hosts)

    def sleep(seconds):
        orch.records.append(f"sleep {seconds}")

    saved_errors = list(globals.error_list)
    try:
        with mock.patch("time.sleep", side_effect=sleep):
            im = _controller(mode, copy.deepcopy(inference), copy.deepcopy(bp_dict), orch)
            _run_stages(mode, im, perf_cells, acc_cells)
    finally:
        globals.error_list = saved_errors
    return {
        "container": container,
        "served_model": served_model_name(variant),
        "perf_cells": [
            {
                "id": f"isl{cell['isl']}-osl{cell['osl']}-c{cell['conc']}",
                "cell_key": cell["cell_key"],
                "thresholds": _flat_values(cell["specs"]),
            }
            for cell in perf_cells
        ],
        "acc_cells": [
            {
                "id": f"acc-isl{cell['isl']}-osl{cell['osl']}",
                "cell_key": cell["cell_key"],
                "thresholds": _flat_values(cell["specs"]),
            }
            for cell in acc_cells
        ],
        "commands": orch.records,
    }


class TestGoldenCommands(unittest.TestCase):
    maxDiff = None

    def test_each_case_matches_main(self):
        golden = json.loads(GOLDEN.read_text())
        self.assertEqual(sorted(golden), sorted(CASES))
        for name in CASES:
            with self.subTest(case=name):
                self.assertEqual(record_case(name), _shared_names(golden[name]))

    def test_server_commands_trust_remote_code_and_clients_do_not(self):
        golden = json.loads(GOLDEN.read_text())
        for name, case in golden.items():
            launches = [cmd for cmd in case["commands"] if "sglang.launch_server --model" in cmd]
            clients = [cmd for cmd in case["commands"] if "--dataset-name random" in cmd]
            with self.subTest(case=name):
                self.assertTrue(launches)
                self.assertTrue(clients)
                self.assertTrue(all("--trust-remote-code" in cmd for cmd in launches))
                self.assertFalse(any("--trust-remote-code" in cmd for cmd in clients))

    def test_quoted_lm_eval_limit_renders_as_written(self):
        golden = json.loads(GOLDEN.read_text())
        lm_eval = [cmd for cmd in golden["single"]["commands"] if "lm_eval" in cmd and "--limit" in cmd]
        self.assertTrue(lm_eval)
        self.assertTrue(all("--limit 100 " in cmd for cmd in lm_eval))


if __name__ == "__main__" and "--write" in sys.argv:
    GOLDEN.write_text(json.dumps({name: record_case(name) for name in CASES}, indent=1, sort_keys=True) + "\n")
