'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs/lib/inference/sglang/sglang_config_loader.py.

They pin: a 0.3.x config loads as SglangConfig with one warning and gives the
model a hand-converted copy gives; every old key moves, drops or fails; the mode
comes from the caller and picks hosts and node counts; shared fields SGLang
can't run fail per mode; the controllers keep the 0.3.x poll timing, NIAH
and lm-eval verdicts.
'''

import copy
import json
import re
import shlex
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from cvs.lib.inference.sglang import sglang_common
from cvs.lib.inference.sglang import sglang_config_loader as loader
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.utils.config_loader import ConfigError
from cvs.lib.report.profiles.hooks.sglang_run_card import sglang_run_card_display
from cvs.lib.utils.model_query_lib import LmEvalBenchmark, LongContextNiahBenchmark
from cvs.unittests.support import write_filled_config

CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=64"
CELL_8K = "ISL=8192,OSL=1024,TP=8,PP=1,CONC=64"
CELL_PP2 = "ISL=1024,OSL=1024,TP=8,PP=2,CONC=64"
ACC = "ACC_ISL=131072,OSL=1024"
CLUSTER = {"username": "u", "node_dict": {"n0": {}, "n1": {}, "n2": {}}, "head_node_dict": {"mgmt_ip": "n0"}}

OLD_THRESHOLDS = {
    "_comment": "old kinds",
    CELL: {
        "output_throughput_per_sec": {"kind": "min_tok_s", "value": 900},
        "mean_ttft_ms": {"kind": "max_ms", "value": 60000},
        "mfu": {"kind": "min", "value": 0.02},
    },
    CELL_8K: {"output_throughput_per_sec": {"kind": "min_tok_s", "value": 450}},
    ACC: {"pass_rate": {"kind": "min", "value": 0.9}},
    "BENCH=lm_eval_gsm8k": {"exact_match,flexible-extract": {"kind": "min", "value": 0.95}},
}


def _flags(config):
    """The extra launch flags the controllers render, one entry per flag."""
    return [line.removesuffix(" \\") for line in sglang_common.server_flags_block(config, "").splitlines()]


def _old_config():
    """A 0.3.x config in the shipped shape, quoted numbers included."""
    return {
        "enforce_thresholds": False,
        "gpu_name": "<changeme> mi325",
        "threshold_json": "thresholds.json",
        "paths": {
            "shared_fs": "/home/u",
            "models_dir": "/root/models",
            "log_dir": "/home/u/LOGS",
            "hf_token_file": "/home/u/.hf_token",
        },
        "container": {
            "lifetime": "per_run",
            "name": "sglang_container",
            "image": "rocm/sgl-dev:tag",
            "runtime": {
                "name": "docker",
                "args": {
                    "network": "host",
                    "ipc": "host",
                    "privileged": True,
                    "shm_size": "128G",
                    "volumes": ["/home/u:/home/u"],
                    "devices": ["/dev/kfd"],
                    "env": {
                        "NCCL_IB_HCA": "rdma0,rdma1",
                        "NCCL_SOCKET_IFNAME": "eno0",
                        "GLOO_SOCKET_IFNAME": "eno0",
                        "GLOO_TCP_IFNAME": "eno0",
                        "NCCL_DEBUG": "ERROR",
                        "SGLANG_USE_AITER": "1",
                    },
                },
            },
        },
        "sglang_cli": {
            "split_cuda_graph_flags": False,
            "router_binary": "sglang_router.launch_router",
            "benchmark_module": "sglang.bench_serving",
        },
        "server_params": {
            "backend": "sglang",
            "nnodes": "2",
            "log_level": "info",
            "model": "meta-llama/Llama-3.1-70B-Instruct",
            "max_concurrency": "256",
            "tensor_parallelism": "8",
            "pipeline_parallelism": "1",
            "memory_fraction": "0.85",
            "tokenizer_mode": "auto",
            "inference_poll_iterations": "16",
            "inference_poll_total_timeout_sec": "7200",
            "add_flags": ["--attention-backend aiter"],
        },
        "benchmark_params": {
            "backend": "sglang",
            "data_set_name": "random",
            "num_prompts": "100",
            "random_range_ratio": "0.5",
            "model_num_params": "70000000000",
            "peak_gpu_tflops": "2615",
        },
        "accuracy": {
            "tasks": [
                {
                    "id": "lm_eval_gsm8k",
                    "backend": "sglang",
                    "lm_eval_model": "local-completions",
                    "tasks": "gsm8k",
                    "num_fewshot": "5",
                    "limit": "100",
                    "num_concurrent": "4",
                }
            ]
        },
        "sweeps": {CELL: {}, CELL_8K: {}},
        "sweep": {"_comment": "runs", "runs": [{"combo": CELL}]},
    }


def _new_config():
    """The same config written on the shared names by hand."""
    return {
        "enforce_thresholds": False,
        "threshold_json": "thresholds_new.json",
        "paths": _old_config()["paths"],
        "container": {
            "lifetime": "per_run",
            "name": "sglang_container",
            "image": "rocm/sgl-dev:tag",
            "runtime": {
                "name": "docker",
                "args": {
                    "network": "host",
                    "ipc": "host",
                    "privileged": True,
                    "shm_size": "128G",
                    "volumes": ["/home/u:/home/u"],
                    "devices": ["/dev/kfd"],
                },
            },
            "env": dict(_old_config()["container"]["runtime"]["args"]["env"]),
        },
        "server_params": {
            "model": "meta-llama/Llama-3.1-70B-Instruct",
            "tp": 8,
            "pp": 1,
            "nnodes": 2,
            "port": 8000,
            "master_port": 40001,
            "engine_args": {"attention_backend": "aiter", "mem_fraction_static": 0.85, "log_level": "info"},
        },
        "benchmark_params": {"num_prompts": 100, "random_range_ratio": 0.5},
        "sglang": {"model_num_params": 70000000000, "peak_gpu_tflops": 2615},
        "timeouts": {"client_s": 1500},
        "sweeps": {CELL: {}, CELL_8K: {}},
        "runs": [CELL],
        "accuracy": {
            "lm_eval": {
                "tasks": [
                    {
                        "id": "lm_eval_gsm8k",
                        "lm_eval_model": "local-completions",
                        "tasks": "gsm8k",
                        "num_fewshot": 5,
                        "limit": 100,
                        "num_concurrent": 4,
                    }
                ]
            }
        },
    }


GSM8K_SCORE = "gsm8k.exact_match__flexible-extract"


def _disagg_config(**server):
    """The new-shape config for a disaggregated run, with ``server`` overriding its server_params."""
    config = _new_config()
    config["server_params"].update({"kv_transfer_backend": "mori", **server})
    return config


NEW_THRESHOLDS = {
    CELL: {
        "output_throughput": {"kind": "min", "value": 900},
        "mean_ttft_ms": {"kind": "max", "value": 60000},
        "mfu": {"kind": "min", "value": 0.02},
    },
    CELL_8K: {"output_throughput": {"kind": "min", "value": 450}},
    "accuracy": {"lm_eval": {"lm_eval_gsm8k": {GSM8K_SCORE: {"kind": "min", "value": 0.95}}}},
}


class _Files:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def write(self, config, thresholds=None, name="config.json"):
        if thresholds is not None and config.get("threshold_json"):
            (self.dir / config["threshold_json"]).write_text(json.dumps(thresholds))
        path = self.dir / name
        path.write_text(json.dumps(config))
        return path

    def close(self):
        self._tmp.cleanup()


class _Case(unittest.TestCase):
    def setUp(self):
        self.files = _Files()
        self.addCleanup(self.files.close)

    def load(self, config, mode="distributed", thresholds=None, cluster=CLUSTER, warn=False):
        if thresholds is None and config.get("threshold_json"):
            thresholds = OLD_THRESHOLDS
        return loader.load_variant(self.files.write(config, thresholds), cluster, mode, warn=warn)

    def old(self, server=None, benchmark=None, **top):
        config = _old_config()
        config["server_params"].update(server or {})
        config["benchmark_params"].update(benchmark or {})
        config.update(top)
        return config


class TestPreReleaseConfigs(_Case):
    def test_pre_030_configs_fail(self):
        legacy_root = {"config": {"container_image": "img"}, "benchmark_params": {"default": {}}}
        for config, marker in (
            (legacy_root, "config"),
            ({"container_image": "img", "benchmark_params": {}}, "container_image"),
            ({"server_params": {"benchmark_serv_node": "n0"}}, "server_params.benchmark_serv_node"),
            ({"server_params": {"proxy_router_serv_port": "8000"}}, "server_params.proxy_router_serv_port"),
        ):
            with self.subTest(marker=marker):
                with self.assertRaisesRegex(ValueError, rf"older than 0\.3\.0 \(it sets {marker}\)"):
                    self.load(config, thresholds={})

    def test_030_configs_with_02x_router_keys_load(self):
        loaded = self.load(self.old(server={"benchmark_serv_node": "n9", "proxy_router_serv_port": "8010"}))
        self.assertEqual(loaded.server_params.port, 8010)
        self.assertEqual(loaded.hosts[0], "n0")
        both = self.load(self.old(server={"serve_port": "8020", "proxy_router_serv_port": "8010"}))
        self.assertEqual(both.server_params.port, 8010)


class TestShippedConfigs(unittest.TestCase):
    def test_every_shipped_config_loads_in_its_mode_with_no_old_key(self):
        config_dir = Path(__file__).resolve().parents[4] / "input" / "config_file" / "inference" / "sglang"
        configs = sorted(path for path in config_dir.glob("*.json") if not path.name.endswith("threshold.json"))
        self.assertEqual(len(configs), 24)
        for path in configs:
            mode = (
                "disaggregated" if "disagg" in path.name else "distributed" if "distributed" in path.name else "single"
            )
            with self.subTest(config=path.name), tempfile.TemporaryDirectory() as tmp:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    loaded = loader.load_variant(write_filled_config(path, tmp), CLUSTER, mode)
                self.assertEqual([str(w.message) for w in caught if issubclass(w.category, FutureWarning)], [])
                self.assertEqual(loader.resolve_old_sglang_keys(json.loads(path.read_text()), mode)[1], None)
                self.assertEqual(loaded.server_params.ep, "v4_flash_distributed" in path.name)
                if mode == "disaggregated":
                    named = "mori" if path.name.startswith("mi3xx_") else "mooncake"
                    self.assertEqual(loaded.server_params.kv_transfer_backend, named)
                    backend_flags = [f for f in _flags(loaded) if "transfer-backend" in f]
                    self.assertEqual(backend_flags, [f"--disaggregation-transfer-backend {named}"])


class TestShippedThresholdFiles(unittest.TestCase):
    """Each shipped threshold file, read from disk, against every config that names it."""

    def setUp(self):
        config_dir = Path(__file__).resolve().parents[4] / "input" / "config_file" / "inference" / "sglang"
        self.files = {}
        for path in sorted(config_dir.glob("*.json")):
            if path.name.endswith("threshold.json"):
                continue
            config = json.loads(path.read_text())
            mode = (
                "disaggregated" if "disagg" in path.name else "distributed" if "distributed" in path.name else "single"
            )
            self.files.setdefault(config["threshold_json"], []).append((mode, config))
        self.thresholds = {name: json.loads((config_dir / name).read_text()) for name in self.files}
        self.assertEqual(len(self.thresholds), 10)

    def _cells(self, name):
        return {key: cell for key, cell in self.thresholds[name].items() if key.startswith("ISL=")}

    def test_every_metric_is_reported_in_each_mode_the_file_serves(self):
        for name, configs in self.files.items():
            for mode in {mode for mode, _config in configs}:
                with self.subTest(file=name, mode=mode):
                    names = {metric for cell in self._cells(name).values() for metric in cell}
                    self.assertEqual(sorted(names - reported_metrics(mode)), [])

    def test_perf_kinds_are_min_or_max(self):
        for name in self.files:
            with self.subTest(file=name):
                specs = [spec for cell in self._cells(name).values() for spec in cell.values()]
                self.assertTrue(specs and all(spec["kind"] in ("min", "max") for spec in specs))

    def test_every_sweeps_key_has_a_cell(self):
        for name, configs in self.files.items():
            for mode, config in configs:
                with self.subTest(file=name, mode=mode):
                    sweeps = {key for key in config["sweeps"] if not key.startswith("_")}
                    self.assertEqual(sorted(sweeps - set(self._cells(name))), [])

    def test_lm_eval_bars_name_the_score_each_task_reads(self):
        for name, configs in self.files.items():
            lm_eval = self.thresholds[name]["accuracy"]["lm_eval"]
            for mode, config in configs:
                with self.subTest(file=name, mode=mode):
                    self.assertEqual(
                        sorted(lm_eval), sorted(task["id"] for task in config["accuracy"]["lm_eval"]["tasks"])
                    )
            for task_id, cell in lm_eval.items():
                with self.subTest(file=name, task=task_id):
                    self.assertEqual(list(cell), [sglang_common.LM_EVAL_SPECS[task_id]["default_metric_key"]])

    def test_niah_bar_is_a_pass_rate(self):
        for name in self.files:
            with self.subTest(file=name):
                custom_eval = self.thresholds[name]["accuracy"]["custom_eval"]
                self.assertEqual(list(custom_eval), ["niah_isl131072_osl1024"])
                self.assertEqual(list(custom_eval["niah_isl131072_osl1024"]), ["pass_rate"])


class TestOldKeys(_Case):
    def test_load_variant_end_to_end(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            old = self.load(self.old(), warn=True)
        future = [warning for warning in caught if issubclass(warning.category, FutureWarning)]
        self.assertEqual(len(future), 1)
        self.assertIn("server_params.tensor_parallelism -> server_params.tp", str(future[0].message))
        self.assertIn("threshold kinds max_ms -> max, min_tok_s -> min.", str(future[0].message))
        self.assertNotIn(".kind -> ", str(future[0].message))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            new = self.load(_new_config(), thresholds=NEW_THRESHOLDS, warn=True)
        self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])
        self.assertEqual(old.model_dump(exclude={"threshold_json"}), new.model_dump(exclude={"threshold_json"}))

    def test_old_kinds_alone_warn_by_kind(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            old_kind = {"output_throughput": {"kind": "min_tok_s", "value": 450}}
            loaded = self.load(_new_config(), thresholds={**NEW_THRESHOLDS, CELL_8K: old_kind}, warn=True)
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(future), 1)
        self.assertIn("Deprecated SGLang config keys: threshold kinds min_tok_s -> min.", future[0])
        self.assertEqual(loaded.thresholds.get(CELL_8K)["output_throughput"]["kind"], "min")

    def test_old_key_rows(self):
        config = self.load(self.old(server={"serve_port": "8010", "dist_init_port": "41000"}))
        server = config.server_params
        rows = {
            "parallelism and nnodes": ((server.tp, server.pp, server.nnodes), (8, 1, 2)),
            "ports": ((server.port, server.master_port), (8010, 41000)),
            "flags": (
                server.engine_args,
                {"attention_backend": "aiter", "mem_fraction_static": 0.85, "log_level": "info"},
            ),
            "env": (config.container.env["GLOO_TCP_IFNAME"], "eno0"),
            "poll keys": (config.timeouts.client_s, 1500),
            "runs": (config.runs, [CELL]),
            "tasks": ([task.id for task in config.accuracy.lm_eval.tasks], ["lm_eval_gsm8k"]),
            "kinds": (config.thresholds.get(CELL)["mean_ttft_ms"]["kind"], "max"),
            "bench cell": (list(config.thresholds.accuracy.lm_eval), ["lm_eval_gsm8k"]),
            "mfu inputs": (config.sglang.model_dump(), {"model_num_params": 70e9, "peak_gpu_tflops": 2615.0}),
        }
        for name, (actual, expected) in rows.items():
            with self.subTest(row=name):
                self.assertEqual(actual, expected)
        defaults = self.load(self.old()).server_params
        self.assertEqual((defaults.port, defaults.master_port), (8000, 40001))

    def test_empty_runs_take_every_perf_cell_in_main_order(self):
        config = self.old(sweep={"runs": []}, sweeps={CELL_8K: {}, CELL: {}})
        self.assertEqual(self.load(config).runs, [CELL, CELL_8K])
        del config["sweep"]
        self.assertEqual(self.load(config).runs, [CELL, CELL_8K])

    def test_old_mode_and_schema_keys_drop(self):
        for top in ({"topology": "distributed"}, {"framework": "sglang_single"}, {"schema_version": 1}):
            with self.subTest(top=top):
                loaded = self.load(self.old(server={"nnodes": "1"}, **top), mode="single")
                self.assertEqual(loaded.hosts, ["n0"])
        for top, name in (({"framework": "vllm"}, "framework"), ({"schema_version": 2}, "schema_version")):
            with self.subTest(top=top):
                with self.assertRaisesRegex(ValueError, rf"Unsupported SGLang config options: {name}\b"):
                    self.load(self.old(**top))

    def test_every_hf_token_name_drops(self):
        config = self.old()
        config["container"]["runtime"]["args"]["env"].update(
            {"HUGGING_FACE_HUB_TOKEN": "fake-cred", "hf_token": "fake-cred"}
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = self.load(config, warn=True)
        self.assertFalse({"HUGGING_FACE_HUB_TOKEN", "hf_token"} & set(loaded.container.env))
        docker_env = loader.orchestrator_container(CLUSTER, loaded)["env"]
        self.assertNotIn("fake-cred", json.dumps(docker_env) + sglang_common.extra_env_exports(loaded.container.env))
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertIn("container.runtime.args.env.HUGGING_FACE_HUB_TOKEN (dropped)", future[0])
        self.assertIn("container.runtime.args.env.hf_token (dropped)", future[0])

    def test_lm_eval_task_display_and_install_keys(self):
        config = self.old()
        task = config["accuracy"]["tasks"][0]
        task.update({"label": "GSM8K", "pip_install": "true"})
        del task["tasks"]
        loaded = self.load(config)
        self.assertEqual(loaded.accuracy.lm_eval.tasks[0].task_names(), ["gsm8k"])
        task["pip_install"] = False
        with self.assertRaisesRegex(ValueError, r"accuracy\.tasks\.0\.pip_install"):
            self.load(config)

    def test_quoted_threshold_values_and_unsupported_kinds(self):
        thresholds = copy.deepcopy(OLD_THRESHOLDS)
        thresholds[CELL]["mean_ttft_ms"]["value"] = "60000"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = self.load(self.old(), thresholds=thresholds, warn=True)
        self.assertEqual(loaded.thresholds.get(CELL)["mean_ttft_ms"], {"kind": "max", "value": 60000.0})
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertIn("quoted threshold values -> numbers", future[0])
        for kind in ("within", "min_ratio"):
            with self.subTest(kind=kind):
                bad = copy.deepcopy(OLD_THRESHOLDS)
                bad["BENCH=lm_eval_gsm8k"]["exact_match,flexible-extract"]["kind"] = kind
                with self.assertRaisesRegex(ValueError, f"Unsupported SGLang threshold kinds: {kind};"):
                    self.load(self.old(), thresholds=bad)

    def test_enforce_thresholds_text_reads_as_before(self):
        for text, expected in (("off", True), ("n", True), ("", True), ("false", False), ("No", False)):
            with self.subTest(text=text):
                self.assertIs(self.load(self.old(enforce_thresholds=text)).enforce_thresholds, expected)

    def test_dead_keys_drop_at_any_value(self):
        config = self.old(
            server={
                "prefill_policy": "round_robin",
                "decode_policy": "x",
                "max_concurrency": "1",
                "tokenizer_mode": "slow",
            }
        )
        config["accuracy"]["tasks"][0]["backend"] = "vllm"
        loaded = self.load(config)
        self.assertEqual(loaded.benchmark_params.tokenizer_mode, "auto")
        self.assertEqual(loaded.accuracy.lm_eval.tasks[0].backend, "")

    def test_role_port_off_default_fails(self):
        self.load(self.old(server={"prefill_serv_port": "30001", "proxy_router_port": "8000"}))
        for server, benchmark, name in (
            ({"prefill_serv_port": "31000"}, {}, "server_params.prefill_serv_port"),
            ({"decode_coordinator_port": "1"}, {}, "server_params.decode_coordinator_port"),
            ({"proxy_router_port": "9000"}, {}, "server_params.proxy_router_port"),
            ({"backend": "vllm"}, {}, "server_params.backend"),
            ({}, {"data_set_name": "sharegpt"}, "benchmark_params.data_set_name"),
        ):
            with self.subTest(key=name):
                with self.assertRaisesRegex(ValueError, rf"Unsupported SGLang config options: {name}\b"):
                    self.load(self.old(server=server, benchmark=benchmark))

    def test_add_flags_to_engine_args(self):
        flags = ["--attention-backend aiter", "--enable-foo", "--chunked-prefill-size=4096", "--cuda-graph-bs 1 2 4"]
        loaded = self.load(self.old(server={"add_flags": flags}))
        self.assertEqual(
            loaded.server_params.engine_args,
            {
                "attention_backend": "aiter",
                "enable_foo": True,
                "chunked_prefill_size": 4096,
                "cuda_graph_bs": [1, 2, 4],
                "mem_fraction_static": 0.85,
                "log_level": "info",
            },
        )
        self.assertEqual(
            sglang_common.server_flags_block(loaded, "").splitlines(),
            [
                "--attention-backend aiter \\",
                "--enable-foo \\",
                "--chunked-prefill-size 4096 \\",
                "--cuda-graph-bs 1 2 4 \\",
            ],
        )
        self.assertEqual(sglang_common.engine_arg(loaded, "mem_fraction_static", None), "0.85")
        as_text = self.load(
            self.old(server={"add_flags": "--attention-backend aiter --enable-foo", "memory_fraction": "0.50"})
        )
        self.assertEqual(
            sglang_common.server_flags_block(as_text, "").splitlines(),
            ["--attention-backend aiter \\", "--enable-foo \\"],
        )
        self.assertEqual(sglang_common.engine_arg(as_text, "mem_fraction_static", None), "0.50")
        argv = self.load(
            self.old(
                server={"add_flags": ["--attention-backend", "aiter", "--json-model-override-args", "'{\"a\": 1}'"]}
            )
        )
        self.assertEqual(argv.server_params.engine_args["json_model_override_args"], '{"a": 1}')
        self.assertEqual(
            sglang_common.server_flags_block(argv, "").splitlines(),
            ["--attention-backend aiter \\", "--json-model-override-args '{\"a\": 1}' \\"],
        )
        self.assertEqual(sglang_common.server_flags_block(self.load(self.old(server={"add_flags": None})), ""), "")
        spaced = _new_config()
        spaced["server_params"]["engine_args"].update({"chat_template": "/m/my t.jinja", "override": {"a": 1}})
        flags = sglang_common.server_flags_block(self.load(spaced, thresholds=NEW_THRESHOLDS), "").splitlines()
        self.assertEqual(shlex.split(flags[1].removesuffix(" \\")), ["--chat-template", "/m/my t.jinja"])
        self.assertEqual(shlex.split(flags[2].removesuffix(" \\")), ["--override", '{"a":1}'])
        for bad, message in (
            (["--x '1"], "unmatched quote"),
            (["attention-backend aiter"], "must start with a --lowercase-flag"),
            (["--Attention aiter"], "must start with a --lowercase-flag"),
            (["--x 1", "--x 2"], "sets --x twice"),
            (["--mem-fraction-static 0.7"], "server_params.memory_fraction and server_params.add_flags"),
        ):
            with self.subTest(add_flags=bad):
                with self.assertRaisesRegex(ValueError, message):
                    self.load(self.old(server={"add_flags": bad}))
        refused = _new_config()
        refused["server_params"]["engine_args"]["enable_foo"] = False
        with self.assertRaisesRegex(ConfigError, "enable_foo=false is ambiguous"):
            self.load(refused, thresholds=NEW_THRESHOLDS)

    def test_runtime_env_to_container_env_drops_hf_token(self):
        config = self.old()
        config["container"]["runtime"]["args"]["env"].update(
            {"HF_TOKEN": "fake-cred", "ADD_EXPORT_ENV": ["export EXTRA=1", "MORE=2"], "HSA_FORCE_FINE_GRAIN_PCIE": ""}
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = self.load(config, warn=True)
        self.assertNotIn("HF_TOKEN", loaded.container.env)
        self.assertEqual((loaded.container.env["EXTRA"], loaded.container.env["MORE"]), ("1", "2"))
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertIn("container.runtime.args.env.HF_TOKEN (dropped)", future[0])
        docker_env = loader.orchestrator_container(CLUSTER, loaded)["env"]
        exports = sglang_common.extra_env_exports(loaded.container.env)
        self.assertNotIn("fake-cred", json.dumps(docker_env) + exports)
        self.assertEqual(docker_env["HSA_FORCE_FINE_GRAIN_PCIE"], "1")
        self.assertIn("export EXTRA=1", exports.splitlines())
        self.assertNotIn("NCCL_DEBUG", exports)

    def test_wide_ep_to_ep_and_dp(self):
        wide = {
            "tensor_parallelism": "16",
            "enable_wideEP": "true",
            "expert_parallelism": "16",
            "attn_data_parallelism": "16",
            "deepep_mode": "normal",
            "add_flags": ["--moe-a2a-backend mori"],
        }
        thresholds = {CELL.replace("TP=8", "TP=16"): {}}
        sweeps = {key: {} for key in thresholds}
        config = self.old(server=wide, sweeps=sweeps, sweep={"runs": list(thresholds)})
        loaded = self.load(config, thresholds=thresholds)
        self.assertEqual((loaded.server_params.ep, loaded.server_params.dp), (True, 16))
        self.assertEqual(loaded.server_params.engine_args["deepep_mode"], "normal")
        self.assertEqual(sglang_common.server_flags_block(loaded, ""), "--moe-a2a-backend mori \\")
        off = self.load(self.old(server={**wide, "tensor_parallelism": "8", "enable_wideEP": False}))
        self.assertFalse(off.server_params.ep)
        self.assertNotIn("deepep_mode", off.server_params.engine_args)
        for server, message in (
            ({"expert_parallelism": "8"}, "expert_parallelism must equal tensor_parallelism"),
            ({"attn_data_parallelism": "8"}, "attn_data_parallelism must equal tensor_parallelism"),
            ({"enable_wideEP": "yes"}, "enable_wideEP must be true or false"),
            ({"deepep_mode": "fast"}, "deepep_mode in normal"),
        ):
            with self.subTest(server=server):
                with self.assertRaisesRegex(ValueError, message):
                    self.load(
                        self.old(server={**wide, **server}, sweeps=sweeps, sweep={"runs": list(thresholds)}),
                        thresholds=thresholds,
                    )
        for server, message in (
            ({"ep": True}, "needs server_params.dp equal to server_params.tp"),
            ({"ep": True, "dp": 4}, "needs server_params.dp equal to server_params.tp"),
            ({"dp": 8}, "server_params.dp above 1 only with server_params.ep true"),
        ):
            with self.subTest(server=server):
                config = _new_config()
                config["server_params"].update(server)
                with self.assertRaisesRegex(ConfigError, message):
                    self.load(config, thresholds=NEW_THRESHOLDS)
        shared_shape = _new_config()
        shared_shape["server_params"].update({"ep": True, "dp": 8})
        loaded = self.load(shared_shape, thresholds=NEW_THRESHOLDS)
        self.assertEqual((loaded.server_params.ep, loaded.server_params.dp), (True, 8))

    def test_long_context_moves_only_when_activated(self):
        keys = {"context_length": "163840", "chunked_prefill_size": "8192", "max_prefill_tokens": "8192"}
        chunking = {"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}
        active = self.load(self.old(server={**keys, "lng_ctx_activate": True}), mode="disaggregated")
        self.assertEqual(active.server_params.max_model_length, 163840)
        self.assertEqual(active.server_params.prefill_engine_args, chunking)
        self.assertNotIn("chunked_prefill_size", active.server_params.engine_args)
        self.assertEqual(
            sglang_common._long_context_cli_flags(active),
            ["--context-length 163840", "--chunked-prefill-size 8192", "--max-prefill-tokens 8192"],
        )
        for mode in ("single", "distributed"):
            with self.subTest(mode=mode):
                server = {**keys, "lng_ctx_activate": True, "nnodes": "1" if mode == "single" else "2"}
                plain = self.load(self.old(server=server), mode=mode)
                self.assertEqual(plain.server_params.max_model_length, 163840)
                self.assertEqual(plain.server_params.prefill_engine_args, {})
                self.assertLessEqual(chunking.items(), plain.server_params.engine_args.items())
                flags = sglang_common.server_flags_block(plain, "")
                for flag in ("--context-length 163840", "--chunked-prefill-size 8192", "--max-prefill-tokens 8192"):
                    self.assertEqual(flags.count(flag), 1)
        for server in ({**keys, "lng_ctx_activate": "false"}, dict(keys)):
            for mode in ("distributed", "disaggregated"):
                with self.subTest(server=server, mode=mode):
                    inactive = self.load(self.old(server=server), mode=mode)
                    self.assertIsNone(inactive.server_params.max_model_length)
                    self.assertEqual(inactive.server_params.prefill_engine_args, {})
                    self.assertNotIn("chunked_prefill_size", inactive.server_params.engine_args)
                    self.assertEqual(sglang_common._long_context_cli_flags(inactive), [])

    def test_long_context_value_must_be_a_positive_whole_number(self):
        server = {"lng_ctx_activate": True, "chunked_prefill_size": "big"}
        with self.assertRaisesRegex(ValueError, r"server_params\.chunked_prefill_size must be a number"):
            self.load(self.old(server=server), mode="disaggregated")
        for key, value in (
            ("chunked_prefill_size", 8192.5),
            ("max_prefill_tokens", "4096.7"),
            ("chunked_prefill_size", "1e4"),
            ("chunked_prefill_size", True),
            ("chunked_prefill_size", 0),
        ):
            for mode in ("single", "disaggregated"):
                with self.subTest(key=key, value=value, mode=mode):
                    server = {"lng_ctx_activate": True, "context_length": "32768", "chunked_prefill_size": "8192"}
                    server.update({key: value, "nnodes": "1" if mode == "single" else "2"})
                    with self.assertRaisesRegex(ValueError, rf"server_params\.{key} must be a positive whole number"):
                        self.load(self.old(server=server), mode=mode)
        for mode in ("single", "disaggregated"):
            with self.subTest(null_in=mode):
                server = {"lng_ctx_activate": True, "context_length": "32768", "chunked_prefill_size": None}
                server["nnodes"] = "1" if mode == "single" else "2"
                with self.assertRaisesRegex(ValueError, r"server_params\.chunked_prefill_size must be a number"):
                    self.load(self.old(server=server), mode=mode)
        whole = {"lng_ctx_activate": True, "chunked_prefill_size": 8192.0}
        self.assertEqual(
            self.load(self.old(server=whole), mode="disaggregated").server_params.prefill_engine_args,
            {"chunked_prefill_size": 8192},
        )

    def test_old_long_context_outside_disaggregated_mode_needs_a_context_length(self):
        need_length = r"NIAH need server_params\.max_model_length\s*$"
        cases = (
            ({"chunked_prefill_size": "8192"}, need_length),
            ({"chunked_prefill_size": "8192", "context_length": None}, need_length),
            (
                {"context_length": "32768", "max_prefill_tokens": "4096"},
                r"NIAH need server_params\.chunked_prefill_size\s*$",
            ),
        )
        for edit, error in cases:
            for mode, nnodes in (("single", "1"), ("distributed", "2")):
                with self.subTest(edit=edit, mode=mode):
                    server = {"lng_ctx_activate": True, "nnodes": nnodes, **edit}
                    with self.assertRaisesRegex(ValueError, error):
                        self.load(self.old(server=server), mode=mode)
        migrated = {"lng_ctx_activate": True, "chunked_prefill_size": "4096", "max_model_length": 65536, "nnodes": "1"}
        loaded = self.load(self.old(server=migrated), mode="single")
        flags = sglang_common.server_flags_block(loaded, "")
        self.assertIn("--context-length 65536", flags)
        self.assertIn("--chunked-prefill-size 4096", flags)

    def test_old_backend_row(self):
        for backend in ("mooncake", "mori", "nixl"):
            with self.subTest(backend=backend):
                flags = ["--attention-backend aiter", f"--disaggregation-transfer-backend {backend}"]
                loaded = self.load(self.old(server={"add_flags": flags}), mode="disaggregated")
                self.assertEqual(loaded.server_params.kv_transfer_backend, backend)
                self.assertEqual(
                    loaded.server_params.engine_args,
                    {"attention_backend": "aiter", "mem_fraction_static": 0.85, "log_level": "info"},
                )
                self.assertEqual(
                    _flags(loaded),
                    ["--attention-backend aiter", f"--disaggregation-transfer-backend {backend}"],
                )

    def test_old_backend_flag_without_a_name_fails(self):
        for flag in (
            "--disaggregation-transfer-backend=",
            "--disaggregation-transfer-backend ''",
            "--disaggregation-transfer-backend 0",
        ):
            with self.subTest(flag=flag):
                old = self.old(server={"add_flags": ["--attention-backend aiter", flag]})
                with self.assertRaisesRegex(ValueError, r"server_params\.kv_transfer_backend"):
                    self.load(old, mode="disaggregated")

    def test_backend_move_is_named_in_the_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.load(self.old(), mode="disaggregated", warn=True)
        message = " ".join(str(w.message) for w in caught if issubclass(w.category, FutureWarning))
        self.assertIn(
            "no disaggregation transfer backend (SGLang's default) -> server_params.kv_transfer_backend mooncake",
            message,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flags = ["--attention-backend aiter", "--disaggregation-transfer-backend mori"]
            self.load(self.old(server={"add_flags": flags}), mode="disaggregated", warn=True)
        message = " ".join(str(w.message) for w in caught if issubclass(w.category, FutureWarning))
        self.assertIn(", disaggregation transfer backend -> server_params.kv_transfer_backend mori", message)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.load(_disagg_config(), mode="disaggregated", thresholds=NEW_THRESHOLDS, warn=True)
        self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])

    def test_old_config_without_backend_gets_mooncake(self):
        loaded = self.load(self.old(), mode="disaggregated")
        self.assertEqual(loaded.server_params.kv_transfer_backend, "mooncake")
        self.assertEqual(_flags(loaded), ["--attention-backend aiter", "--disaggregation-transfer-backend mooncake"])

    def test_backend_row_needs_an_old_key(self):
        no_flags = self.old()
        del no_flags["server_params"]["add_flags"]
        self.assertEqual(self.load(no_flags, mode="disaggregated").server_params.kv_transfer_backend, "mooncake")
        new_with_flags = _new_config()
        new_with_flags["server_params"]["add_flags"] = ["--disaggregation-transfer-backend nixl"]
        loaded = self.load(new_with_flags, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        self.assertEqual(loaded.server_params.kv_transfer_backend, "nixl")
        self.assertNotIn("disaggregation_transfer_backend", loaded.server_params.engine_args)

    def test_long_context_value_wins_over_add_flags_outside_disaggregated_mode(self):
        server = {"lng_ctx_activate": True, "context_length": "32768", "chunked_prefill_size": "8192"}
        server["add_flags"] = ["--attention-backend aiter", "--chunked-prefill-size 4096"]
        loaded = self.load(self.old(server=server))
        self.assertEqual(loaded.server_params.engine_args["chunked_prefill_size"], 8192)

    def test_blank_old_max_prefill_tokens_is_left_out(self):
        for blank in (None, ""):
            with self.subTest(max_prefill_tokens=blank):
                server = {"lng_ctx_activate": True, "context_length": "32768", "chunked_prefill_size": "8192"}
                server.update({"max_prefill_tokens": blank, "nnodes": "1"})
                loaded = self.load(self.old(server=server), mode="single")
                self.assertNotIn("max_prefill_tokens", loaded.server_params.engine_args)
                self.assertNotIn("--max-prefill-tokens", sglang_common.server_flags_block(loaded, ""))

    def test_old_long_context_key_and_prefill_map_must_agree(self):
        server = {"lng_ctx_activate": True, "context_length": "32768", "chunked_prefill_size": "8192"}
        clash = self.old(server={**server, "prefill_engine_args": {"chunked_prefill_size": 4096}})
        with self.assertRaisesRegex(
            ValueError, r"Conflicting SGLang config options: server_params\.chunked_prefill_size"
        ):
            self.load(clash, mode="disaggregated")
        same = self.old(server={**server, "prefill_engine_args": {"chunked_prefill_size": 8192}})
        self.assertEqual(
            self.load(same, mode="disaggregated").server_params.prefill_engine_args, {"chunked_prefill_size": 8192}
        )

    def test_backend_row_ignores_unrelated_old_keys(self):
        stray = _new_config()
        stray["server_params"]["log_level"] = "info"
        stray["server_params"]["engine_args"].pop("log_level")
        with self.assertRaisesRegex(ValueError, r"server_params\.kv_transfer_backend"):
            self.load(stray, mode="disaggregated", thresholds=NEW_THRESHOLDS)

    def test_old_backend_flag_stays_a_flag_outside_disaggregated_mode(self):
        flags = ["--attention-backend aiter", "--disaggregation-transfer-backend mori"]
        loaded = self.load(self.old(server={"add_flags": flags}))
        self.assertIsNone(loaded.server_params.kv_transfer_backend)
        self.assertEqual(loaded.server_params.engine_args["disaggregation_transfer_backend"], "mori")

    def test_old_flags_and_new_backend_together(self):
        mixed = self.old(server={"kv_transfer_backend": "nixl"})
        self.assertEqual(self.load(mixed, mode="disaggregated").server_params.kv_transfer_backend, "nixl")
        mixed["server_params"]["add_flags"].append("--disaggregation-transfer-backend mori")
        with self.assertRaisesRegex(ValueError, r"Conflicting SGLang config options: .*kv_transfer_backend"):
            self.load(mixed, mode="disaggregated")

    def test_sglang_cli_drops(self):
        self.assertNotIn("sglang_cli", self.load(self.old()).model_dump())

    def test_mfu_inputs_move_to_sglang_block(self):
        main_bench = _old_config()["benchmark_params"]
        self.assertEqual(
            sglang_common.mfu_inputs(self.load(self.old())),
            (float(main_bench["peak_gpu_tflops"]), float(main_bench["model_num_params"])),
        )
        bare = self.old()
        for key in ("model_num_params", "peak_gpu_tflops"):
            del bare["benchmark_params"][key]
        self.assertEqual(sglang_common.mfu_inputs(self.load(bare)), (1300.0, 70e9))


class TestNiah(_Case):
    NIAH = {
        "num_prompts": "6",
        "seed": "42",
        "request_timeout_sec": "7200",
        "exec_timeout_sec": "21600",
        "tolerance_frac": "0.05",
        "enable_thinking": False,
    }

    def disagg(self, niah=None, lng=True):
        server = {"lng_ctx_activate": lng, "context_length": "163840", "chunked_prefill_size": "8192"}
        return self.old(server=server, long_ctx_niah=dict(niah or self.NIAH))

    def test_niah_entries_only_in_disaggregated_mode(self):
        loaded = self.load(self.disagg(), mode="disaggregated")
        entry = loaded.accuracy.custom_eval[0]
        self.assertEqual(
            (entry.id, entry.isl, entry.osl, entry.num_prompts, entry.seed),
            ("niah_isl131072_osl1024", 131072, 1024, 6, 42),
        )
        self.assertEqual(loaded.thresholds.accuracy.custom_eval[entry.id]["pass_rate"].value, 0.9)
        self.assertEqual(
            loader.acc_cells_for_variant(loaded),
            [
                {
                    "cell_key": ACC,
                    "isl": "131072",
                    "osl": "1024",
                    "specs": {"pass_rate": {"kind": "min", "value": 0.9}},
                    "entry": entry,
                }
            ],
        )
        for mode, lng in (("distributed", True), ("disaggregated", False)):
            with self.subTest(mode=mode, lng=lng):
                dropped = self.load(self.disagg(lng=lng), mode=mode)
                self.assertEqual(dropped.accuracy.custom_eval, [])
                self.assertEqual(loader.acc_cells_for_variant(dropped), [])
        disagree = _new_config()
        disagree["server_params"]["max_model_length"] = 163840
        disagree["server_params"]["prefill_engine_args"] = {"chunked_prefill_size": 8192}
        disagree["server_params"]["kv_transfer_backend"] = "mori"
        disagree["accuracy"]["custom_eval"] = [
            {"type": "niah", "id": "a", "isl": 1000, "num_prompts": 6},
            {"type": "niah", "id": "b", "isl": 2000, "num_prompts": 8},
        ]
        with self.assertRaisesRegex(ConfigError, "one num_prompts, seed, enable_thinking"):
            self.load(disagree, mode="disaggregated", thresholds=NEW_THRESHOLDS)

    def test_niah_on_without_niah_cells_fails(self):
        thresholds = {key: cell for key, cell in OLD_THRESHOLDS.items() if not key.startswith("ACC_")}
        with self.assertRaisesRegex(ValueError, "no NIAH cells"):
            self.load(self.disagg(), mode="disaggregated", thresholds=thresholds)

    def test_niah_on_without_block_or_niah_cells_loads_without_niah(self):
        thresholds = {key: cell for key, cell in OLD_THRESHOLDS.items() if not key.startswith("ACC_")}
        config = self.disagg()
        del config["long_ctx_niah"]
        loaded = self.load(config, mode="disaggregated", thresholds=thresholds)
        self.assertEqual(loaded.accuracy.custom_eval, [])
        self.assertEqual(loader.acc_cells_for_variant(loaded), [])

    def test_niah_on_takes_new_shape_bars(self):
        thresholds = {key: cell for key, cell in OLD_THRESHOLDS.items() if not key.startswith("ACC_")}
        thresholds["accuracy"] = {
            "custom_eval": {
                "niah_isl131072_osl1024": {"pass_rate": {"kind": "min", "value": 0.9}},
                "niah_isl65536_osl512": {"pass_rate": {"kind": "min", "value": 0.7}},
            }
        }
        loaded = self.load(self.disagg(), mode="disaggregated", thresholds=thresholds)
        self.assertEqual(
            [(e.id, e.isl, e.osl, e.num_prompts) for e in loaded.accuracy.custom_eval],
            [("niah_isl65536_osl512", 65536, 512, 6), ("niah_isl131072_osl1024", 131072, 1024, 6)],
        )
        self.assertEqual(loader.acc_cells_for_variant(loaded)[1]["specs"], {"pass_rate": {"kind": "min", "value": 0.9}})
        with self.assertRaisesRegex(ValueError, r"long_ctx_niah\.tolerance_frac"):
            self.load(self.disagg({**self.NIAH, "tolerance_frac": "0.1"}), mode="disaggregated", thresholds=thresholds)
        for bad in ("niah_isl1_osl2_x", "niah_8k"):
            with self.subTest(bar=bad):
                named = copy.deepcopy(thresholds)
                named["accuracy"]["custom_eval"][bad] = {"pass_rate": {"kind": "min", "value": 0.5}}
                with self.assertRaisesRegex(ValueError, rf"\['{bad}'\] name no ISL and OSL"):
                    self.load(self.disagg(), mode="disaggregated", thresholds=named)
        mixed = copy.deepcopy(thresholds)
        mixed[ACC] = OLD_THRESHOLDS[ACC]
        with self.assertRaisesRegex(ValueError, "both ACC_ISL cells and accuracy.custom_eval bars"):
            self.load(self.disagg(), mode="disaggregated", thresholds=mixed)
        no_block = self.disagg()
        del no_block["long_ctx_niah"]
        defaults = self.load(no_block, mode="disaggregated", thresholds=thresholds)
        self.assertEqual(
            [(e.id, e.num_prompts) for e in defaults.accuracy.custom_eval][1], ("niah_isl131072_osl1024", 16)
        )

    def test_niah_settings_drop_at_default_else_fail(self):
        self.load(self.disagg(), mode="disaggregated")
        for value in (False, 0, None):
            with self.subTest(local_files_only=value):
                loaded = self.load(self.disagg({**self.NIAH, "local_files_only": value}), mode="disaggregated")
                self.assertNotIn("local_files_only", self._controller_niah(loaded)[0])
        for key, value in (
            ("request_timeout_sec", "60"),
            ("exec_timeout_sec", "60"),
            ("local_files_only", True),
            ("local_files_only", "false"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, rf"long_ctx_niah\.{key}"):
                    self.load(self.disagg({**self.NIAH, key: value}), mode="disaggregated")

    def _main_verdict(self, settings, actual):
        """The verdict main's NIAH check gives ``actual`` with ``settings`` as main's config wrote them."""
        bench = {**settings, "expected_results": {"auto": {"pass_rate": 0.9}}}
        _cmd, scoring = LongContextNiahBenchmark.prepare(
            bench, port=8000, model_id="m", isl=131072, osl=1024, log_dir="/l", log_basename="b.log"
        )
        text = json.dumps({"task": "long_ctx_niah", "pass_rate": actual})
        return LongContextNiahBenchmark.check_results(
            text, **LongContextNiahBenchmark.check_kwargs_from_scoring(scoring)
        )[0]

    def _controller_niah(self, loaded, actual=0.9):
        """Run the disaggregated controller's NIAH stage on ``loaded``'s cell; return its prepare input and verdict."""
        orch = mock.Mock(hosts=["n0", "n1"], head_node="n0")
        orch.exec_on_host.return_value = {"n0": "Mon Nov  9 12:00"}
        orch.exec.return_value = {"n0": json.dumps({"task": "long_ctx_niah", "pass_rate": actual})}
        im = SglangDisaggPD(loaded, orch=orch)
        with (
            mock.patch.object(LongContextNiahBenchmark, "prepare", wraps=LongContextNiahBenchmark.prepare) as prepare,
            mock.patch("cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep"),
            mock.patch("cvs.lib.inference.sglang.sglang_disagg_lib.fail_test"),
        ):
            summary = im.run_long_context_niah_accuracy(loader.acc_cells_for_variant(loaded)[0])
        return prepare.call_args.args[0], summary["passed"]

    def test_niah_tolerance_folds_into_pass_rate(self):
        loaded = self.load(self.disagg({**self.NIAH, "tolerance_frac": "0.1"}), mode="disaggregated")
        folded = loader.acc_cells_for_variant(loaded)[0]["specs"]["pass_rate"]["value"]
        self.assertAlmostEqual(folded, 0.9 * 0.9 / 0.95)
        for actual, passed in ((0.8105, True), (0.8095, False)):
            with self.subTest(actual=actual):
                self.assertIs(self._main_verdict({**self.NIAH, "tolerance_frac": "0.1"}, actual), passed)
                self.assertIs(self._controller_niah(loaded, actual)[1], passed)

    def test_niah_enable_thinking_moves_to_entry(self):
        loaded = self.load(self.disagg(), mode="disaggregated")
        self.assertIs(loaded.accuracy.custom_eval[0].enable_thinking, False)

        def prepared(bench):
            bench = {**bench, "expected_results": {"auto": {"pass_rate": 0.9}}}
            return LongContextNiahBenchmark.prepare(
                bench, port=8000, model_id="m", isl=131072, osl=1024, log_dir="/l", log_basename="b.log"
            )

        self.assertEqual(prepared(self._controller_niah(loaded)[0]), prepared(self.NIAH))
        seeded = self.load(self.disagg({**self.NIAH, "seed": "7"}), mode="disaggregated")
        self.assertEqual(self._controller_niah(seeded)[0]["seed"], 7)
        main = {key: value for key, value in self.NIAH.items() if key != "enable_thinking"}
        unset = self.load(self.disagg(main), mode="disaggregated")
        self.assertIsNone(unset.accuracy.custom_eval[0].enable_thinking)
        self.assertEqual(prepared(self._controller_niah(unset)[0]), prepared(main))


class TestCellsAndTiming(_Case):
    def pp2(self, thresholds):
        config = self.old(
            server={"pipeline_parallelism": "2"},
            sweeps={CELL_PP2: {"num_prompts": 50}},
            sweep={"runs": [{"combo": CELL_PP2}]},
        )
        return self.load(config, thresholds=thresholds)

    def test_shape_matched_cell_copied(self):
        loaded = self.pp2(OLD_THRESHOLDS)
        self.assertEqual(loaded.thresholds.get(CELL_PP2), loaded.thresholds.get(CELL))
        self.assertEqual(loaded.thresholds.get(CELL_PP2)["mean_ttft_ms"], {"kind": "max", "value": 60000})
        cell = loader.perf_cells_for_variant(loaded)[0]
        self.assertEqual((cell["cell_key"], cell["pp"], cell["num_prompts"]), (CELL_PP2, "2", 50))
        self.assertEqual(loader.perf_specs_for_cell(loaded.thresholds, 1024, 1024, 64)["mean_ttft_ms"], 60000.0)

    def test_empty_runs_take_the_server_parallelism(self):
        config = self.old(server={"pipeline_parallelism": "2"}, sweep={"runs": []}, sweeps={CELL_PP2: {}})
        loaded = self.load(config)
        self.assertEqual(loaded.runs, [CELL_PP2, CELL_8K.replace("PP=1", "PP=2")])
        self.assertEqual(loaded.thresholds.get(CELL_PP2), loaded.thresholds.get(CELL))
        self.assertEqual(loaded.sweeps[CELL_8K.replace("PP=1", "PP=2")], {})

    def test_empty_runs_prefer_the_cell_with_the_server_parallelism(self):
        pp2_cell = {"output_throughput": {"kind": "min", "value": 1}}
        thresholds = {**OLD_THRESHOLDS, CELL_PP2: pp2_cell}
        for pp, run, value in (("1", CELL, 900), ("2", CELL_PP2, 1)):
            with self.subTest(pp=pp):
                config = self.old(server={"pipeline_parallelism": pp}, sweep={"runs": []}, sweeps={run: {}})
                loaded = self.load(config, thresholds=thresholds)
                self.assertEqual(loaded.runs, [run, CELL_8K.replace("PP=1", f"PP={pp}")])
                self.assertEqual(loaded.thresholds.get(run)["output_throughput"]["value"], value)

    def test_empty_runs_without_the_server_cell_still_fail_on_a_collision(self):
        other = CELL.replace("TP=8", "TP=4")
        thresholds = {**OLD_THRESHOLDS, other: {"output_throughput": {"kind": "min", "value": 1}}}
        config = self.old(server={"pipeline_parallelism": "2"}, sweep={"runs": []}, sweeps={CELL_PP2: {}})
        with self.assertRaisesRegex(ValueError, "all run as .* with this server's TP and PP; keep one"):
            self.load(config, thresholds=thresholds)

    def test_named_runs_take_the_server_parallelism(self):
        config = self.old(
            server={"pipeline_parallelism": "2"},
            sweeps={CELL_PP2: {"num_prompts": 50}},
            sweep={"runs": [{"combo": CELL}]},
        )
        loaded = self.load(config)
        self.assertEqual(loaded.runs, [CELL_PP2])
        self.assertEqual(loaded.thresholds.get(CELL_PP2), loaded.thresholds.get(CELL))
        self.assertEqual(loader.perf_cells_for_variant(loaded)[0]["num_prompts"], 50)

    def test_a_named_run_uses_its_own_cell_first(self):
        other = CELL.replace("TP=8,PP=1", "TP=4,PP=2")
        thresholds = {**OLD_THRESHOLDS, other: {"output_throughput_per_sec": {"kind": "min_tok_s", "value": 1}}}
        loaded = self.load(self.old(sweep={"runs": [{"combo": other}]}), thresholds=thresholds)
        self.assertEqual(loaded.runs, [CELL])
        self.assertEqual(loaded.thresholds.get(CELL)["output_throughput"]["value"], 900)
        pp2 = self.load(
            self.old(server={"pipeline_parallelism": "2"}, sweeps={CELL_PP2: {}}, sweep={"runs": [{"combo": other}]}),
            thresholds=thresholds,
        )
        self.assertEqual(pp2.thresholds.get(CELL_PP2)["output_throughput"], {"kind": "min", "value": 1})

    def test_runs_that_collapse_onto_one_key_fail(self):
        config = self.old(server={"pipeline_parallelism": "2"}, sweep={"runs": [{"combo": CELL}, {"combo": CELL_PP2}]})
        with self.assertRaisesRegex(ValueError, "all run as .* with this server's TP and PP; keep one"):
            self.load(config)

    def test_two_shape_matches_fail(self):
        thresholds = {**OLD_THRESHOLDS, CELL.replace("TP=8", "TP=4"): {}}
        with self.assertRaisesRegex(ValueError, "matches threshold cells"):
            self.pp2(thresholds)

    def test_every_run_needs_a_cell(self):
        with self.assertRaisesRegex(ConfigError, "runs missing from the threshold file"):
            self.pp2({CELL_8K: {}})
        unnamed = self.old(threshold_json="")
        loaded = self.load(unnamed, thresholds={})
        self.assertFalse(loaded.enforce_thresholds)
        self.assertEqual(loader.perf_cells_for_variant(loaded)[0]["specs"], {})

    def _polls(self, iterations, total, fetch_s):
        clock = [0.0]
        fetched = []

        def fetch():
            clock[0] += fetch_s
            fetched.append(clock[0])
            return {"n0": "running"}

        with (
            mock.patch.object(sglang_common.time, "time", side_effect=lambda: clock[0]),
            mock.patch.object(sglang_common.time, "sleep", side_effect=lambda s: clock.__setitem__(0, clock[0] + s)),
        ):
            sglang_common.poll_for_inference_completion(
                fetch,
                lambda out: out,
                iterations=iterations,
                waittime_between_iters=60,
                total_timeout=total,
                inference_poll_iterations=iterations,
            )
        return len(fetched)

    def test_client_s_round_trip(self):
        for iterations, total, client_s, polls in (
            ("16", "7200", 1500, 16),
            ("40", "7200", 3660, 40),
            ("40", "100", 330, 3),
        ):
            with self.subTest(iterations=iterations, total=total):
                loaded = self.load(
                    self.old(
                        server={"inference_poll_iterations": iterations, "inference_poll_total_timeout_sec": total}
                    )
                )
                self.assertEqual(loaded.timeouts.client_s, client_s)
                derived = sglang_common.client_poll_schedule(loaded.timeouts.client_s)
                self.assertEqual(self._polls(int(iterations), int(total), 0), polls)
                self.assertEqual(self._polls(*derived, 0), polls)
                self.assertEqual(self._polls(*derived, 10), polls)
        unset = self.load(_new_config() | {"timeouts": {}}, thresholds=NEW_THRESHOLDS)
        self.assertEqual(sglang_common.client_poll_schedule(unset.timeouts.client_s), (16, 3600))

    def test_short_client_s_still_polls_once(self):
        for client_s, polls in ((30, 1), (60, 1), (61, 1), (151, 2)):
            with self.subTest(client_s=client_s):
                config = _new_config() | {"timeouts": {"client_s": client_s}}
                loaded = self.load(config, thresholds=NEW_THRESHOLDS)
                self.assertEqual(sglang_common.client_poll_schedule(loaded.timeouts.client_s)[0], polls)

    def test_server_ready_s_reaches_the_controllers(self):
        self.assertIsNone(self.load(self.old()).timeouts.server_ready_s)
        short = _new_config() | {"timeouts": {"server_ready_s": 300}}
        self.assertEqual(self.load(short, thresholds=NEW_THRESHOLDS).timeouts.server_ready_s, 300)


class TestChecksAndModes(_Case):
    def test_not_implemented_by_mode(self):
        niah = [{"type": "niah", "id": "a", "isl": 1000}]
        cases = (
            ("single", {"server_params": {"dp": 2}}, "server_params.dp"),
            ("distributed", {"benchmark_params": {"seed": 7}}, "benchmark_params.seed"),
            ("disaggregated", {"benchmark_params": {"client_args": {"x": 1}}}, "benchmark_params.client_args"),
            (
                "single",
                {"server_params": {"ep": True, "dp": 8}},
                "server_params.dp, server_params.ep",
            ),
            ("distributed", {"accuracy": {"custom_eval": niah}}, "accuracy.custom_eval"),
            ("single", {"lm_eval_field": {"gen_kwargs": {"temperature": 0}}}, "accuracy.lm_eval.tasks.0.gen_kwargs"),
        )
        for mode, edit, names in cases:
            with self.subTest(mode=mode, names=names):
                config = _new_config()
                for section, values in edit.items():
                    if section == "lm_eval_field":
                        config["accuracy"]["lm_eval"]["tasks"][0].update(values)
                    else:
                        config[section].update(values)
                with self.assertRaisesRegex(ConfigError, rf"not implemented for SGLang: {names};"):
                    self.load(config, mode=mode, thresholds=NEW_THRESHOLDS)
        disagg = _new_config()
        disagg["server_params"].update(
            {
                "max_model_length": 163840,
                "prefill_engine_args": {"chunked_prefill_size": 8192},
                "kv_transfer_backend": "mori",
            }
        )
        disagg["accuracy"]["custom_eval"] = niah
        self.assertEqual(
            len(self.load(disagg, mode="disaggregated", thresholds=NEW_THRESHOLDS).accuracy.custom_eval), 1
        )
        niah_thresholds = copy.deepcopy(NEW_THRESHOLDS)
        niah_thresholds["accuracy"]["custom_eval"] = {"a": {"pass_rate": {"kind": "min", "value": 0.9}}}
        for mode in ("single", "distributed"):
            with self.subTest(mode=mode):
                config = _new_config()
                config["server_params"]["nnodes"] = 1 if mode == "single" else 2
                loaded = self.load(config, mode=mode, thresholds=niah_thresholds)
                self.assertEqual(list(loaded.accuracy.custom_eval), [])
                self.assertEqual(list(loaded.thresholds.accuracy.custom_eval), ["a"])
                self.assertEqual(loader.acc_cells_for_variant(loaded), [])
        self.load(disagg, mode="disaggregated", thresholds=niah_thresholds)

    def test_config_wide_settings_in_sweeps_fail_at_load(self):
        new = _new_config()
        new["sweeps"][CELL] = {"peak_gpu_tflops": 9999}
        with self.assertRaisesRegex(
            ConfigError,
            rf"sweeps\.{CELL} sets peak_gpu_tflops, which applies to every cell; .* sglang\.peak_gpu_tflops",
        ):
            self.load(new, thresholds=NEW_THRESHOLDS)
        for name, home in (("model_num_params", "sglang.model_num_params"), ("enforce_thresholds", "top-level")):
            with self.subTest(name=name):
                old = self.old(sweeps={CELL: {name: 1 if name == "model_num_params" else False}, CELL_8K: {}})
                with self.assertRaisesRegex(ConfigError, rf"sweeps\.{CELL} sets {name}, .*{home}"):
                    self.load(old)

    def test_mode_from_module_node_counts(self):
        for mode, server, hosts in (
            ("single", {"nnodes": "1"}, ["n0"]),
            ("distributed", {}, ["n0", "n1"]),
            ("disaggregated", {}, ["n0", "n1"]),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(self.load(self.old(server=server), mode=mode).hosts, hosts)
        self.assertEqual(self.load(self.old(server={"nnodes": "1"}), mode="single", cluster={}).hosts, [])
        for mode, nnodes, message in (
            ("single", "2", "single-node SGLang runs on one host; set server_params.nnodes to 1"),
            ("distributed", "1", "distributed SGLang requires server_params.nnodes >= 2"),
            ("disaggregated", "1", "disaggregated SGLang requires server_params.nnodes >= 2"),
            ("disaggregated", "3", "requires an even server_params.nnodes"),
        ):
            with self.subTest(mode=mode, nnodes=nnodes):
                with self.assertRaisesRegex(ConfigError, message):
                    self.load(self.old(server={"nnodes": nnodes}), mode=mode)
        unset = _new_config()
        del unset["server_params"]["nnodes"]
        with self.assertRaisesRegex(ConfigError, "distributed SGLang requires server_params.nnodes >= 2"):
            self.load(unset, mode="distributed", thresholds=NEW_THRESHOLDS)
        with self.assertRaisesRegex(ValueError, "cluster.json only has 3"):
            self.load(self.old(server={"nnodes": "4"}), mode="distributed")
        with self.assertRaisesRegex(ValueError, "unknown SGLang mode 'wide_ep'"):
            self.load(self.old(), mode="wide_ep")

    def test_errors_without_values(self):
        old = _old_config()
        old["server_params"].update({"lng_ctx_activate": True, "context_length": "1", "chunked_prefill_size": "1"})
        for section, key in (("long_ctx_niah", "exec_timeout_sec"), ("long_ctx_niah", "tolerance_frac")):
            with self.subTest(key=key):
                bad = copy.deepcopy(old)
                bad[section] = {key: "fake-cred-value"}
                with self.assertRaises(ValueError) as caught:
                    self.load(bad, mode="disaggregated")
                self.assertIn(f"{section}.{key} must be a number", str(caught.exception))
                self.assertNotIn("fake-cred-value", str(caught.exception))
        task = copy.deepcopy(old)
        task["accuracy"]["tasks"][0]["tolerance_frac"] = "fake-cred-value"
        with self.assertRaisesRegex(ValueError, r"accuracy\.tasks\.0\.tolerance_frac must be a number$"):
            self.load(task)

    def test_max_model_length_alone_is_the_context_length(self):
        for mode, nnodes in (("single", 1), ("distributed", 2), ("disaggregated", 2)):
            with self.subTest(mode=mode):
                config = _new_config()
                config["server_params"].update({"max_model_length": 32768, "nnodes": nnodes})
                if mode == "disaggregated":
                    config["server_params"]["kv_transfer_backend"] = "mori"
                loaded = self.load(config, mode=mode, thresholds=NEW_THRESHOLDS)
                self.assertFalse(loaded.long_context_active)
                flags = sglang_common.server_flags_block(loaded, "")
                self.assertIn("--context-length 32768", flags)
                self.assertNotIn("--chunked-prefill-size", flags)

    def test_context_length_set_twice_fails(self):
        config = _new_config()
        config["server_params"]["max_model_length"] = 32768
        config["server_params"]["engine_args"]["context_length"] = 65536
        with self.assertRaisesRegex(ConfigError, "set the context length once"):
            self.load(config, thresholds=NEW_THRESHOLDS)

    def test_long_context_flags_checked_at_load(self):
        niah = _disagg_config()
        niah["accuracy"]["custom_eval"] = [{"type": "niah", "id": "a", "isl": 1000}]
        need = r"NIAH need server_params\.prefill_engine_args\.chunked_prefill_size\s*$"
        with self.assertRaisesRegex(ConfigError, need):
            self.load(niah, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        tokens_only = _disagg_config(prefill_engine_args={"max_prefill_tokens": 8192})
        with self.assertRaisesRegex(ConfigError, need):
            self.load(tokens_only, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        smallest = _disagg_config(prefill_engine_args={"chunked_prefill_size": 1, "max_prefill_tokens": 1})
        self.assertEqual(
            self.load(smallest, mode="disaggregated", thresholds=NEW_THRESHOLDS).server_params.prefill_engine_args,
            {"chunked_prefill_size": 1, "max_prefill_tokens": 1},
        )
        for value in (0, -1, True, "8192", 81.5, None):
            with self.subTest(value=value):
                bad = _disagg_config(prefill_engine_args={"chunked_prefill_size": value})
                with self.assertRaisesRegex(ConfigError, r"chunked_prefill_size must be a positive integer"):
                    self.load(bad, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        for value in (None, 0):
            with self.subTest(max_prefill_tokens=value):
                bad = _disagg_config(prefill_engine_args={"chunked_prefill_size": 8192, "max_prefill_tokens": value})
                with self.assertRaisesRegex(ConfigError, r"max_prefill_tokens must be a positive integer"):
                    self.load(bad, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        old = _old_config()
        old["server_params"].update({"lng_ctx_activate": True, "chunked_prefill_size": "8192"})
        loaded = self.load(old, mode="disaggregated")
        self.assertIsNone(loaded.server_params.max_model_length)
        self.assertTrue(loaded.long_context_active)
        self.assertEqual(loaded.server_params.prefill_engine_args, {"chunked_prefill_size": 8192})
        single = _new_config()
        single["server_params"].update({"nnodes": 1, "engine_args": {"chunked_prefill_size": 8192}})
        self.assertFalse(self.load(single, mode="single", thresholds=NEW_THRESHOLDS).long_context_active)

    def test_disaggregated_needs_a_known_backend(self):
        missing = _disagg_config()
        del missing["server_params"]["kv_transfer_backend"]
        with self.assertRaisesRegex(
            ConfigError, r"need server_params\.kv_transfer_backend: one of mooncake, mori, nixl"
        ):
            self.load(missing, mode="disaggregated", thresholds=NEW_THRESHOLDS)
        for backend in ("mooncake", "mori", "nixl"):
            with self.subTest(backend=backend):
                loaded = self.load(
                    _disagg_config(kv_transfer_backend=backend), mode="disaggregated", thresholds=NEW_THRESHOLDS
                )
                self.assertEqual(_flags(loaded)[-1], f"--disaggregation-transfer-backend {backend}")

    def test_disaggregated_fields_outside_disaggregated_mode(self):
        for mode, nnodes in (("single", 1), ("distributed", 2)):
            for name, value in (
                ("kv_transfer_backend", "mori"),
                ("prefill_engine_args", {"chunked_prefill_size": 8192}),
                ("decode_engine_args", {"max_running_requests": 8}),
            ):
                with self.subTest(mode=mode, name=name):
                    config = _new_config()
                    config["server_params"].update({"nnodes": nnodes, name: value})
                    with self.assertRaisesRegex(ConfigError, rf"not implemented for SGLang: server_params\.{name};"):
                        self.load(config, mode=mode, thresholds=NEW_THRESHOLDS)

    def test_role_flags_share_the_not_implemented_error(self):
        config = _disagg_config(decode_engine_args={"max_running_requests": 8})
        config["benchmark_params"]["seed"] = 1
        error = r"not implemented for SGLang: benchmark_params\.seed, server_params\.decode_engine_args\.max_running_requests;"
        with self.assertRaisesRegex(ConfigError, error):
            self.load(config, mode="disaggregated", thresholds=NEW_THRESHOLDS)

    def test_sglang_role_flags_refused(self):
        cases = (
            (
                {"engine_args": {"attention_backend": "aiter", "disaggregation_transfer_backend": "nixl"}},
                r"engine_args cannot set disaggregation_transfer_backend",
            ),
            (
                {"prefill_engine_args": {"chunked_prefill_size": 8192, "max_running_requests": 8}},
                r"not implemented for SGLang: server_params\.prefill_engine_args\.max_running_requests;",
            ),
            (
                {"decode_engine_args": {"chunked_prefill_size": 8192}},
                r"not implemented for SGLang: server_params\.decode_engine_args\.chunked_prefill_size;",
            ),
        )
        for edit, error in cases:
            with self.subTest(edit=edit):
                with self.assertRaisesRegex(ConfigError, error):
                    self.load(_disagg_config(**edit), mode="disaggregated", thresholds=NEW_THRESHOLDS)

    def test_lm_eval_bar_reaches_the_controller(self):
        loaded = self.load(_new_config(), thresholds=NEW_THRESHOLDS)
        bench = loaded.lm_eval_settings("lm_eval_gsm8k")
        self.assertEqual(bench["expected_results"], {"gsm8k": {GSM8K_SCORE: 0.95}})
        self.assertEqual(bench["expected_kinds"], {"gsm8k": {GSM8K_SCORE: "min"}})
        self.assertEqual(repr(bench["limit"]), "100")
        no_task = _new_config()
        no_task["accuracy"] = {}
        self.assertEqual(
            self.load(no_task, thresholds=NEW_THRESHOLDS).lm_eval_settings("lm_eval_gsm8k"),
            {"expected_results": bench["expected_results"], "expected_kinds": bench["expected_kinds"]},
        )

    def test_expected_kinds_from_specs(self):
        self.assertEqual(
            loader.expected_kinds_from_specs(
                {
                    "a": {"kind": "min", "value": 0.9},
                    "b": {"value": 0.8},
                    "c": {"kind": "", "value": 0.7},
                    "d": {"kind": None, "value": 0.6},
                    "e": 0.5,
                }
            ),
            {"a": "min", "b": "min", "c": "", "d": None, "e": "target"},
        )

    def test_kinds_sglang_cannot_gate_fail_at_load(self):
        perf = "or records them as info; these specs set another kind: thresholds ISL"
        accuracy = "accuracy bars take kind min; these specs set another kind: thresholds accuracy"
        cases = (
            ((CELL, "mean_ttft_ms"), "min", perf),
            ((CELL, "output_throughput"), "max", perf),
            (("accuracy", "lm_eval", "lm_eval_gsm8k", GSM8K_SCORE), "max", accuracy),
            (("accuracy", "lm_eval", "lm_eval_gsm8k", GSM8K_SCORE), "info", accuracy),
        )
        for path, kind, message in cases:
            with self.subTest(path=path, kind=kind):
                thresholds = copy.deepcopy(NEW_THRESHOLDS)
                node = thresholds
                for part in path:
                    node = node[part]
                node["kind"] = kind
                with self.assertRaises(ConfigError) as caught:
                    self.load(_new_config(), thresholds=thresholds)
                self.assertIn(message, str(caught.exception))
                self.assertEqual(str(caught.exception).count("these specs set another kind"), 1)
        both = copy.deepcopy(NEW_THRESHOLDS)
        both[CELL]["mean_ttft_ms"]["kind"] = "min"
        both["accuracy"]["lm_eval"]["lm_eval_gsm8k"][GSM8K_SCORE]["kind"] = "info"
        with self.assertRaises(ConfigError) as caught:
            self.load(_new_config(), thresholds=both)
        self.assertIn(perf, str(caught.exception))
        self.assertIn(accuracy, str(caught.exception))

    def test_view_helpers_on_a_loaded_config(self):
        cluster = {
            **CLUSTER,
            "container": {"env": {"CLUSTER_ENV_VAR": "x"}, "runtime": {"args": {"volumes": ["/c:/c"]}}},
        }
        loaded = self.load(_new_config(), thresholds=NEW_THRESHOLDS, cluster=cluster)
        container = loader.orchestrator_container(cluster, loaded)
        self.assertEqual(container["runtime"]["args"]["volumes"], ["/home/u:/home/u"])
        self.assertEqual(container["env"]["CLUSTER_ENV_VAR"], "x")
        self.assertEqual(container["env"]["HSA_FORCE_FINE_GRAIN_PCIE"], "1")
        self.assertEqual(loaded.cell_key(1024, 1024, 64), CELL)
        self.assertEqual(loaded.gpu_arch, "\u2014")
        loaded.bind_gpu_type("mi325")
        rows = {label: value for label, value, _link in sglang_run_card_display(loaded, {})}
        self.assertEqual((rows["Model"], rows["GPU"], rows["TP"]), ("meta-llama/Llama-3.1-70B-Instruct", "mi325", "8"))


def _mode_config(mode):
    config = _disagg_config() if mode == "disaggregated" else _new_config()
    config["server_params"]["nnodes"] = 1 if mode == "single" else 2
    return config


SINGLE_FILL = {
    "mean_tpot_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "success_rate",
}
DISAGG_ONLY_FILL = {"mean_itl_ms", "median_itl_ms", "p99_itl_ms"}


class TestMetricNames(_Case):
    def test_old_metric_names(self):
        old_names = {
            "output_throughput_per_sec": ("output_throughput", "min_tok_s", "min"),
            "request_throughput_per_sec": ("request_throughput", "min_tok_s", "min"),
            "output_throughput_per_gpu_per_sec": ("output_throughput_per_gpu", "min_tok_s", "min"),
            "goodput": ("success_rate", "min", "min"),
            **{
                f"{stat}_e2e_latency_ms": (f"{stat}_e2el_ms", "max_ms", "max")
                for stat in ("mean", "median", "p90", "p95", "p99")
            },
        }
        cell = {old: {"kind": kind, "value": index + 1} for index, (old, (_, kind, _)) in enumerate(old_names.items())}
        thresholds = {
            CELL: cell,
            "BENCH=lm_eval_gsm8k": {"exact_match,flexible-extract": {"kind": "min", "value": 0.95}},
            "BENCH=lm_eval_hellaswag": {"acc_norm,none": {"kind": "min", "value": 0.8}},
        }
        config = self.old()
        config["accuracy"]["tasks"].append({"id": "lm_eval_hellaswag", "tasks": "hellaswag"})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = self.load(config, mode="disaggregated", thresholds=thresholds, warn=True)
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(future), 1)
        self.assertEqual(future[0].count("threshold metrics "), 1)
        self.assertIn(
            "lm-eval scores acc_norm,none -> hellaswag.acc_norm__none, exact_match,flexible-extract -> "
            f"{GSM8K_SCORE}, ",
            future[0],
        )
        specs = loaded.thresholds.get(CELL)
        for index, (old, (new, _, kind)) in enumerate(old_names.items()):
            with self.subTest(old=old):
                self.assertNotIn(old, specs)
                self.assertEqual(specs[new], {"kind": kind, "value": index + 1})
                self.assertIn(f"{old} -> {new}", future[0])
        self.assertEqual(
            {task: list(cell) for task, cell in loaded.thresholds.accuracy.lm_eval.items()},
            {"lm_eval_gsm8k": [GSM8K_SCORE], "lm_eval_hellaswag": ["hellaswag.acc_norm__none"]},
        )
        for bench_key, task, bar in (("lm_eval_gsm8k", "gsm8k", 0.95), ("lm_eval_hellaswag", "hellaswag", 0.8)):
            spec = sglang_common.LM_EVAL_SPECS[bench_key]
            _cmd, scoring = LmEvalBenchmark.prepare(
                loaded.lm_eval_settings(bench_key),
                port=8000,
                model_id="m",
                task_name=task,
                default_tasks=task,
                default_metric=spec["default_metric"],
                default_metric_key=spec["default_metric_key"],
                log_dir="/l",
                log_basename="b.log",
            )
            self.assertEqual(scoring["expected"], bar)
            self.assertEqual(scoring["expected_kind"], "min")

    def test_old_names_in_the_new_layout_and_copied_cells(self):
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds[CELL]["goodput"] = {"kind": "min", "value": 0.99}
        loaded = self.load(_new_config(), thresholds=thresholds)
        self.assertEqual(loaded.thresholds.get(CELL)["success_rate"], {"kind": "min", "value": 0.99})
        pp2 = self.old(
            server={"pipeline_parallelism": "2"}, sweeps={CELL_PP2: {}}, sweep={"runs": [{"combo": CELL_PP2}]}
        )
        copied = self.load(pp2).thresholds.get(CELL_PP2)
        self.assertEqual(copied["output_throughput"], {"kind": "min", "value": 900})
        self.assertNotIn("output_throughput_per_sec", copied)

    def test_cell_with_old_and_new_name_fails(self):
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds[CELL]["output_throughput_per_sec"] = {"kind": "min", "value": 1}
        with self.assertRaisesRegex(ValueError, "sets both output_throughput_per_sec and output_throughput"):
            self.load(_new_config(), thresholds=thresholds)
        bench = {**OLD_THRESHOLDS["BENCH=lm_eval_gsm8k"], GSM8K_SCORE: {"kind": "min", "value": 1}}
        with self.assertRaisesRegex(ValueError, f"sets both exact_match,flexible-extract and {GSM8K_SCORE}"):
            self.load(self.old(), thresholds={**OLD_THRESHOLDS, "BENCH=lm_eval_gsm8k": bench})

    def test_fill_by_mode(self):
        for mode, fill in (
            ("single", SINGLE_FILL),
            ("distributed", SINGLE_FILL),
            ("disaggregated", SINGLE_FILL | DISAGG_ONLY_FILL),
        ):
            with self.subTest(mode=mode):
                specs = self.load(_mode_config(mode), mode=mode, thresholds=NEW_THRESHOLDS).thresholds.get(CELL)
                self.assertEqual({metric for metric, spec in specs.items() if spec["kind"] == "info"}, fill)
                self.assertEqual(specs["mean_ttft_ms"], {"kind": "max", "value": 60000})
                self.assertEqual(specs["mfu"], {"kind": "min", "value": 0.02})

    def test_empty_cell_stays_empty(self):
        thresholds = {**NEW_THRESHOLDS, CELL_8K: {}}
        for mode in loader.MODES:
            with self.subTest(mode=mode):
                loaded = self.load(_mode_config(mode), mode=mode, thresholds=thresholds)
                self.assertEqual(loaded.thresholds.get(CELL_8K), {})

    def test_written_info_spec_passes_through(self):
        written = copy.deepcopy(NEW_THRESHOLDS)
        written[CELL]["median_ttft_ms"] = {"kind": "info", "value": 5}
        loaded = self.load(_new_config(), thresholds=written)
        self.assertEqual(loaded.thresholds.get(CELL)["median_ttft_ms"], {"kind": "info", "value": 5})
        self.assertEqual(
            loader.perf_specs_for_cell(loaded.thresholds, 1024, 1024, 64),
            {"output_throughput": 900.0, "mean_ttft_ms": 60000.0, "mfu": 0.02},
        )

    def test_comment_key_is_ignored(self):
        commented = {**NEW_THRESHOLDS, CELL: {"mfu": {"kind": "min", "value": 0.02}, "_comment": "note"}}
        specs = self.load(_new_config(), thresholds=commented).thresholds.get(CELL)
        self.assertEqual(
            {metric for metric, spec in specs.items() if spec["kind"] == "info"},
            SINGLE_FILL | {"output_throughput", "mean_ttft_ms"},
        )

    def test_lm_eval_bar_without_its_scoring_key_fails_at_load(self):
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"] = {
            "exact_match,flexible-extract": {"kind": "min", "value": 0.95}
        }
        with self.assertRaisesRegex(
            ConfigError, f"scores each lm-eval task by one key; set accuracy.lm_eval.lm_eval_gsm8k.{GSM8K_SCORE}"
        ):
            self.load(_new_config(), thresholds=thresholds)
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"][GSM8K_SCORE] = {"kind": "min", "value": 0.95}
        loaded = self.load(_new_config(), thresholds=thresholds)
        self.assertEqual(loaded.lm_eval_settings("lm_eval_gsm8k")["expected_results"]["gsm8k"][GSM8K_SCORE], 0.95)

    def test_empty_cell_still_fails_when_enforced(self):
        config = _new_config() | {"enforce_thresholds": True}
        loaded = self.load(config, thresholds={**NEW_THRESHOLDS, CELL: {}})
        specs = loader.perf_cells_for_variant(loaded)[0]["specs"]
        self.assertEqual(specs, {})
        subtests = mock.Mock()
        with mock.patch.object(sglang_common.time, "sleep"):
            passed, _end = sglang_common.verify_inference_results_subtests(
                {"n0": {"output_throughput": "900"}}, specs, mock.Mock(), subtests, "bench_serv"
            )
        self.assertFalse(passed)

    def test_unreported_spec_fails(self):
        cases = (
            ("single", "total_token_throughput", "info"),
            ("distributed", "failed", "info"),
            ("single", "p90_ttft_ms", "max"),
            ("single", "p95_tpot_ms", "max"),
            ("disaggregated", "p95_itl_ms", "max"),
            ("disaggregated", "gpu_compute_util_pct", "info"),
            ("disaggregated", "p50_queue_time_ms", "max"),
            ("single", "output_throughput_per_gpu", "min"),
            ("distributed", "mean_itl_ms", "max"),
            ("distributed", "p90_e2el_ms", "info"),
            ("single", "output_throughput_typo", "min"),
        )
        for mode, metric, kind in cases:
            with self.subTest(mode=mode, metric=metric):
                thresholds = copy.deepcopy(NEW_THRESHOLDS)
                thresholds[CELL][metric] = {"kind": kind, "value": 1}
                with self.assertRaisesRegex(
                    ConfigError, rf"not implemented for SGLang: thresholds {re.escape(CELL)}\.{metric};"
                ):
                    self.load(_mode_config(mode), mode=mode, thresholds=thresholds)

    def test_reported_specs_load(self):
        disaggregated = copy.deepcopy(NEW_THRESHOLDS)
        written = {metric: {"kind": "max", "value": 1} for metric in ("mean_itl_ms", "p95_e2el_ms")}
        written["output_throughput_per_gpu"] = {"kind": "min", "value": 1}
        disaggregated[CELL].update(written)
        loaded = self.load(_mode_config("disaggregated"), mode="disaggregated", thresholds=disaggregated)
        self.assertEqual({metric: loaded.thresholds.get(CELL)[metric] for metric in written}, written)
        unrun = copy.deepcopy(NEW_THRESHOLDS)
        unrun[CELL_8K]["output_throughput_per_gpu"] = {"kind": "min", "value": 1}
        unrun[CELL]["p99_e2el_ms"] = {"kind": "max", "value": 1}
        loaded = self.load(_new_config(), mode="distributed", thresholds=unrun)
        self.assertEqual(loaded.thresholds.get(CELL)["p99_e2el_ms"], {"kind": "max", "value": 1})
        self.assertEqual(loaded.thresholds.get(CELL_8K)["output_throughput_per_gpu"], {"kind": "min", "value": 1})
        counts = copy.deepcopy(NEW_THRESHOLDS)
        counts[CELL]["successful_requests"] = {"kind": "min", "value": 100}
        loaded = self.load(_mode_config("single"), mode="single", thresholds=counts)
        self.assertEqual(loaded.thresholds.get(CELL)["successful_requests"], {"kind": "min", "value": 100})


if __name__ == "__main__":
    unittest.main()
