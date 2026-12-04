'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs/lib/inference/sglang/sglang_config_loader.py.

They pin: a 0.3.x config loads as SglangConfig with one warning and gives the
model a hand-converted copy gives; every old key moves, drops or fails as the
port plan's key table says; the mode comes from the caller and picks hosts and
node counts as main did; shared fields SGLang can't run fail per mode; the
controller views keep main's poll timing, NIAH and lm-eval verdicts.
'''

import copy
import json
import re
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from cvs.lib.inference.sglang import sglang_common
from cvs.lib.inference.sglang import sglang_config_loader as loader
from cvs.lib.utils.config_loader import ConfigError
from cvs.lib.utils.model_query_lib import LmEvalBenchmark, LongContextNiahBenchmark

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
            (self.old(server={"benchmark_serv_node": "n0"}), "server_params.benchmark_serv_node"),
            (self.old(server={"proxy_router_serv_port": "8000"}), "server_params.proxy_router_serv_port"),
        ):
            with self.subTest(marker=marker):
                with self.assertRaisesRegex(ValueError, rf"older than 0\.3\.0 \(it sets {marker}\)"):
                    self.load(config, thresholds={})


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
        self.assertEqual(old.inference, new.inference)
        self.assertEqual(old.bp_dict | {"threshold_file": ""}, new.bp_dict | {"threshold_file": ""})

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
        self.assertEqual(config.inference["proxy_router_serv_port"], "8010")
        self.assertEqual(config.inference["dist_init_port"], "41000")

    def test_empty_runs_take_every_perf_cell_in_main_order(self):
        config = self.old(sweep={"runs": []}, sweeps={CELL_8K: {}, CELL: {}})
        self.assertEqual(self.load(config).runs, [CELL, CELL_8K])
        del config["sweep"]
        self.assertEqual(self.load(config).runs, [CELL, CELL_8K])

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
        self.assertNotIn("prefill_policy", loaded.inference)
        self.assertNotIn("max_concurrency", loaded.inference)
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
            loaded.bp_dict["add_flags"],
            ["--attention-backend aiter", "--enable-foo", "--chunked-prefill-size 4096", "--cuda-graph-bs 1 2 4"],
        )
        self.assertEqual(loaded.bp_dict["memory_fraction"], "0.85")
        as_text = self.load(
            self.old(server={"add_flags": "--attention-backend aiter --enable-foo", "memory_fraction": "0.50"})
        )
        self.assertEqual(as_text.bp_dict["add_flags"], ["--attention-backend aiter", "--enable-foo"])
        self.assertEqual(as_text.bp_dict["memory_fraction"], "0.50")
        for bad, message in (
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
        self.assertNotIn("fake-cred", json.dumps(loaded.server_env) + json.dumps(loaded.bp_dict))
        self.assertEqual(loaded.server_env["HSA_FORCE_FINE_GRAIN_PCIE"], "1")
        self.assertIn("EXTRA=1", loaded.bp_dict["add_export_env"])
        self.assertNotIn("NCCL_DEBUG=ERROR", loaded.bp_dict["add_export_env"])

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
        self.assertEqual(
            {
                key: loaded.bp_dict[key]
                for key in ("enable_wideEP", "expert_parallelism", "attn_data_parallelism", "deepep_mode")
            },
            {"enable_wideEP": True, "expert_parallelism": "16", "attn_data_parallelism": "16", "deepep_mode": "normal"},
        )
        self.assertEqual(loaded.bp_dict["add_flags"], ["--moe-a2a-backend mori"])
        off = self.load(self.old(server={**wide, "tensor_parallelism": "8", "enable_wideEP": False}))
        self.assertFalse(off.server_params.ep)
        self.assertNotIn("deepep_mode", off.server_params.engine_args)
        for server, message in (
            ({"expert_parallelism": "8"}, "expert_parallelism must equal tensor_parallelism"),
            ({"attn_data_parallelism": "8"}, "attn_data_parallelism must equal tensor_parallelism"),
            ({"enable_wideEP": "yes"}, "enable_wideEP must be true or false"),
            ({"deepep_mode": "fast"}, "deepep_mode in normal"),
            ({"add_flags": ["--tp-size 16"]}, "add_flags may not set --tp-size"),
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
        self.assertEqual(self.load(shared_shape, thresholds=NEW_THRESHOLDS).bp_dict["attn_data_parallelism"], "8")

    def test_long_context_moves_only_when_activated(self):
        keys = {"context_length": "163840", "chunked_prefill_size": "8192", "max_prefill_tokens": "8192"}
        active = self.load(self.old(server={**keys, "lng_ctx_activate": True}))
        self.assertEqual(active.server_params.max_model_length, 163840)
        self.assertEqual(
            active.server_params.long_context.model_dump(), {"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}
        )
        self.assertEqual(
            sglang_common._long_context_cli_flags(active.bp_dict),
            ["--context-length 163840", "--chunked-prefill-size 8192", "--max-prefill-tokens 8192"],
        )
        for server in ({**keys, "lng_ctx_activate": "false"}, dict(keys)):
            with self.subTest(server=server):
                inactive = self.load(self.old(server=server))
                self.assertIsNone(inactive.server_params.max_model_length)
                self.assertEqual(sglang_common._long_context_cli_flags(inactive.bp_dict), [])

    def test_sglang_cli_drops_and_probe_runs(self):
        loaded = self.load(self.old())
        self.assertNotIn("sglang_cli", loaded.inference)
        owner = mock.Mock(inf_dict=loaded.inference, spec=["inf_dict", "_container_exec"])
        owner._container_exec.return_value = {}
        self.assertEqual(sglang_common.resolve_sglang_cli(owner, ["n0"]), sglang_common.SGLANG_CLI_LATEST)
        owner._container_exec.assert_called_once()

    def test_mfu_inputs_move_to_sglang_block(self):
        bench = self.load(self.old()).bp_dict["inference_tests"]["bench_serv_random"]
        main_bench = _old_config()["benchmark_params"]
        for key in ("model_num_params", "peak_gpu_tflops"):
            self.assertEqual(float(bench[key]), float(main_bench[key]))
        bare = self.old()
        for key in ("model_num_params", "peak_gpu_tflops"):
            del bare["benchmark_params"][key]
        self.assertFalse(
            {"model_num_params", "peak_gpu_tflops"}
            & set(self.load(bare).bp_dict["inference_tests"]["bench_serv_random"])
        )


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
            [{"cell_key": ACC, "isl": "131072", "osl": "1024", "specs": {"pass_rate": {"kind": "min", "value": 0.9}}}],
        )
        for mode, lng in (("distributed", True), ("disaggregated", False)):
            with self.subTest(mode=mode, lng=lng):
                dropped = self.load(self.disagg(lng=lng), mode=mode)
                self.assertEqual(dropped.accuracy.custom_eval, [])
                self.assertEqual(loader.acc_cells_for_variant(dropped), [])
                self.assertNotIn("long_ctx_niah", dropped.bp_dict["inference_tests"])
        disagree = _new_config()
        disagree["server_params"]["max_model_length"] = 163840
        disagree["server_params"]["long_context"] = {"chunked_prefill_size": 8192}
        disagree["accuracy"]["custom_eval"] = [
            {"type": "niah", "id": "a", "isl": 1000, "num_prompts": 6},
            {"type": "niah", "id": "b", "isl": 2000, "num_prompts": 8},
        ]
        with self.assertRaisesRegex(ConfigError, "one num_prompts, seed, enable_thinking"):
            self.load(disagree, mode="disaggregated", thresholds=NEW_THRESHOLDS)

    def test_niah_settings_drop_at_default_else_fail(self):
        self.load(self.disagg(), mode="disaggregated")
        for key, value in (("request_timeout_sec", "60"), ("exec_timeout_sec", "60"), ("local_files_only", True)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, rf"long_ctx_niah\.{key}"):
                    self.load(self.disagg({**self.NIAH, key: value}), mode="disaggregated")

    def _niah_verdict(self, bp_dict, expected, actual):
        bench = copy.deepcopy(bp_dict["inference_tests"]["long_ctx_niah"])
        bench["expected_results"] = {"auto": {"pass_rate": expected}}
        _cmd, scoring = LongContextNiahBenchmark.prepare(
            bench, port=8000, model_id="m", isl=131072, osl=1024, log_dir="/l", log_basename="b.log"
        )
        text = json.dumps({"task": "long_ctx_niah", "pass_rate": actual})
        return LongContextNiahBenchmark.check_results(
            text, **LongContextNiahBenchmark.check_kwargs_from_scoring(scoring)
        )[0]

    def test_niah_tolerance_folds_into_pass_rate(self):
        loaded = self.load(self.disagg({**self.NIAH, "tolerance_frac": "0.1"}), mode="disaggregated")
        folded = loader.acc_cells_for_variant(loaded)[0]["specs"]["pass_rate"]["value"]
        self.assertAlmostEqual(folded, 0.9 * 0.9 / 0.95)
        main_bp = {"inference_tests": {"long_ctx_niah": {**self.NIAH, "tolerance_frac": "0.1"}}}
        for actual in (0.8105, 0.8095):
            with self.subTest(actual=actual):
                self.assertEqual(
                    self._niah_verdict(loaded.bp_dict, folded, actual), self._niah_verdict(main_bp, 0.9, actual)
                )
        self.assertTrue(self._niah_verdict(loaded.bp_dict, folded, 0.8105))
        self.assertFalse(self._niah_verdict(loaded.bp_dict, folded, 0.8095))

    def test_niah_enable_thinking_moves_to_entry(self):
        loaded = self.load(self.disagg(), mode="disaggregated")
        self.assertIs(loaded.accuracy.custom_eval[0].enable_thinking, False)

        def prepared(bench):
            bench = {**bench, "expected_results": {"auto": {"pass_rate": 0.9}}}
            return LongContextNiahBenchmark.prepare(
                bench, port=8000, model_id="m", isl=131072, osl=1024, log_dir="/l", log_basename="b.log"
            )

        self.assertEqual(prepared(loaded.bp_dict["inference_tests"]["long_ctx_niah"]), prepared(self.NIAH))
        unset = self.load(
            self.disagg({key: value for key, value in self.NIAH.items() if key != "enable_thinking"}),
            mode="disaggregated",
        )
        self.assertIsNone(unset.accuracy.custom_eval[0].enable_thinking)
        self.assertNotIn("enable_thinking", unset.bp_dict["inference_tests"]["long_ctx_niah"])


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
        self.assertEqual((cell["cell_key"], cell["pp"], cell["benchmark_params"]["num_prompts"]), (CELL_PP2, "2", 50))
        self.assertEqual(loader.perf_specs_for_cell(loaded.thresholds, 1024, 1024, 64)["mean_ttft_ms"], 60000.0)

    def test_empty_runs_take_the_server_parallelism(self):
        config = self.old(server={"pipeline_parallelism": "2"}, sweep={"runs": []}, sweeps={CELL_PP2: {}})
        loaded = self.load(config)
        self.assertEqual(loaded.runs, [CELL_PP2, CELL_8K.replace("PP=1", "PP=2")])
        self.assertEqual(loaded.thresholds.get(CELL_PP2), loaded.thresholds.get(CELL))
        self.assertEqual(loaded.sweeps[CELL_8K.replace("PP=1", "PP=2")], {})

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

    def _polls(self, bp_dict, fetch_s):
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
                iterations=int(bp_dict["inference_poll_iterations"]),
                waittime_between_iters=60,
                total_timeout=int(bp_dict["inference_poll_total_timeout_sec"]),
                inference_poll_iterations=int(bp_dict["inference_poll_iterations"]),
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
                main_bp = {"inference_poll_iterations": iterations, "inference_poll_total_timeout_sec": total}
                self.assertEqual(self._polls(main_bp, 0), polls)
                self.assertEqual(self._polls(loaded.bp_dict, 0), polls)
                self.assertEqual(self._polls(loaded.bp_dict, 10), polls)
        self.assertNotIn(
            "inference_poll_iterations", self.load(_new_config() | {"timeouts": {}}, thresholds=NEW_THRESHOLDS).bp_dict
        )

    def test_server_ready_schedule(self):
        self.assertEqual(sglang_common.server_ready_schedule(self.load(self.old()).inference), (120, 16))
        ready = _new_config() | {"timeouts": {"client_s": 1500, "server_ready_s": 1920}}
        self.assertEqual(
            sglang_common.server_ready_schedule(self.load(ready, thresholds=NEW_THRESHOLDS).inference), (120, 16)
        )
        short = _new_config() | {"timeouts": {"server_ready_s": 300}}
        self.assertEqual(
            sglang_common.server_ready_schedule(self.load(short, thresholds=NEW_THRESHOLDS).inference), (120, 3)
        )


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
        disagg["server_params"].update({"max_model_length": 163840, "long_context": {"chunked_prefill_size": 8192}})
        disagg["accuracy"]["custom_eval"] = niah
        self.assertEqual(
            len(self.load(disagg, mode="disaggregated", thresholds=NEW_THRESHOLDS).accuracy.custom_eval), 1
        )
        niah_thresholds = copy.deepcopy(NEW_THRESHOLDS)
        niah_thresholds["accuracy"]["custom_eval"] = {"a": {"pass_rate": {"kind": "min", "value": 0.9}}}
        with self.assertRaisesRegex(ConfigError, r"not implemented for SGLang: thresholds accuracy\.custom_eval;"):
            self.load(_new_config(), mode="single", thresholds=niah_thresholds)
        self.load(disagg, mode="disaggregated", thresholds=niah_thresholds)

    def test_mode_from_module_node_counts(self):
        single = self.load(self.old(), mode="single")
        self.assertEqual(single.inference["_execution_hosts"], ["n0"])
        distributed = self.load(self.old(), mode="distributed")
        self.assertEqual(distributed.inference["server_node_list"], ["n0", "n1"])
        disagg = self.load(self.old(), mode="disaggregated")
        self.assertEqual(
            (disagg.inference["prefill_node_list"], disagg.inference["decode_node_list"]), (["n0"], ["n1"])
        )
        self.assertEqual(self.load(self.old(), mode="single", cluster={}).inference.get("_execution_hosts"), None)
        for mode, nnodes, message in (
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
        config = _new_config()
        config["server_params"]["tp"] = "fake-cred-value"
        config["benchmark_params"]["unknown_key"] = "fake-cred-value"
        with self.assertRaises(ConfigError) as caught:
            self.load(config, thresholds=NEW_THRESHOLDS)
        message = str(caught.exception)
        self.assertIn("server_params.tp", message)
        self.assertIn("benchmark_params.unknown_key", message)
        self.assertNotIn("fake-cred-value", message)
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

    def test_long_context_flags_checked_at_load(self):
        for server in ({"max_model_length": 163840}, {"long_context": {"chunked_prefill_size": 8192}}):
            with self.subTest(server=server):
                config = _new_config()
                config["server_params"].update(server)
                with self.assertRaisesRegex(ConfigError, "SGLang long-context runs and NIAH need server_params"):
                    self.load(config, thresholds=NEW_THRESHOLDS)
        old = _old_config()
        old["server_params"].update({"lng_ctx_activate": True, "chunked_prefill_size": "8192"})
        loaded = self.load(old, mode="disaggregated")
        self.assertIsNone(loaded.server_params.max_model_length)
        with self.assertRaisesRegex(ConfigError, r"NIAH need server_params\.max_model_length\s*$"):
            self.load(old, mode="distributed")

    def test_lm_eval_bar_keeps_two_sided_band(self):
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"][GSM8K_SCORE]["kind"] = "max"
        loaded = self.load(_new_config(), thresholds=thresholds)
        bench = loaded.bp_dict["inference_tests"]["lm_eval_gsm8k"]
        self.assertEqual(bench["expected_results"], {"gsm8k": {GSM8K_SCORE: 0.95}})
        _cmd, scoring = LmEvalBenchmark.prepare(
            bench,
            port=8000,
            model_id="m",
            task_name="gsm8k",
            default_tasks="gsm8k",
            default_metric="exact_match",
            default_metric_key=sglang_common.LM_EVAL_SPECS["lm_eval_gsm8k"]["default_metric_key"],
            log_dir="/l",
            log_basename="b.log",
            default_num_concurrent="4",
        )
        for actual, passed in ((0.95 * 1.04, True), (0.95 * 1.06, False), (0.95 * 0.94, False)):
            with (
                self.subTest(actual=actual),
                mock.patch.object(LmEvalBenchmark, "parse_metric_value", return_value=actual),
            ):
                ok, _summary, _err = LmEvalBenchmark.check_results(
                    "gsm8k", **LmEvalBenchmark.check_kwargs_from_scoring(scoring)
                )
                self.assertIs(ok, passed)


SINGLE_FILL = {
    "mean_tpot_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
    "success_rate",
}
DISAGG_ONLY_FILL = {"mean_itl_ms", "median_itl_ms", "p99_itl_ms", "p90_e2el_ms", "p95_e2el_ms"}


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
            CELL_8K: {},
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
        specs = loaded.thresholds.get(CELL)
        for index, (old, (new, _, kind)) in enumerate(old_names.items()):
            with self.subTest(old=old):
                self.assertNotIn(old, specs)
                self.assertEqual(specs[new], {"kind": kind, "value": index + 1})
                self.assertIn(f"thresholds.{CELL}.{old}", future[0])
        self.assertEqual(
            {task: list(cell) for task, cell in loaded.thresholds.accuracy.lm_eval.items()},
            {"lm_eval_gsm8k": [GSM8K_SCORE], "lm_eval_hellaswag": ["hellaswag.acc_norm__none"]},
        )
        tests = loaded.bp_dict["inference_tests"]
        for bench_key, task, bar in (("lm_eval_gsm8k", "gsm8k", 0.95), ("lm_eval_hellaswag", "hellaswag", 0.8)):
            spec = sglang_common.LM_EVAL_SPECS[bench_key]
            _cmd, scoring = LmEvalBenchmark.prepare(
                tests[bench_key],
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

    def test_old_names_in_the_new_layout_and_copied_cells(self):
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds[CELL]["goodput"] = {"kind": "min", "value": 0.99}
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"] = {
            "exact_match,flexible-extract": {"kind": "min", "value": 0.95}
        }
        loaded = self.load(_new_config(), thresholds=thresholds)
        self.assertEqual(loaded.thresholds.get(CELL)["success_rate"], {"kind": "min", "value": 0.99})
        self.assertEqual(list(loaded.thresholds.accuracy.lm_eval["lm_eval_gsm8k"]), [GSM8K_SCORE])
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
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"]["exact_match,flexible-extract"] = {"kind": "min", "value": 1}
        with self.assertRaisesRegex(ValueError, f"sets both exact_match,flexible-extract and {GSM8K_SCORE}"):
            self.load(_new_config(), thresholds=thresholds)

    def test_fill_by_mode(self):
        config = _new_config()
        for mode, fill in (
            ("single", SINGLE_FILL),
            ("distributed", SINGLE_FILL),
            ("disaggregated", SINGLE_FILL | DISAGG_ONLY_FILL),
        ):
            with self.subTest(mode=mode):
                specs = self.load(config, mode=mode, thresholds=NEW_THRESHOLDS).thresholds.get(CELL)
                self.assertEqual({metric for metric, spec in specs.items() if spec["kind"] == "info"}, fill)
                self.assertEqual(specs["mean_ttft_ms"], {"kind": "max", "value": 60000})
                self.assertEqual(specs["mfu"], {"kind": "min", "value": 0.02})
        written = copy.deepcopy(NEW_THRESHOLDS)
        written[CELL]["median_ttft_ms"] = {"kind": "max", "value": 5}
        specs = self.load(_new_config(), thresholds=written).thresholds.get(CELL)
        self.assertEqual(specs["median_ttft_ms"], {"kind": "max", "value": 5})
        self.assertNotIn(
            "median_ttft_ms",
            loader.perf_specs_for_cell(self.load(_new_config(), thresholds=NEW_THRESHOLDS).thresholds, 1024, 1024, 64),
        )

    def test_unreported_spec_fails(self):
        cases = (
            ("single", "total_token_throughput", "info"),
            ("distributed", "failed", "max"),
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
                    self.load(_new_config(), mode=mode, thresholds=thresholds)
        thresholds = copy.deepcopy(NEW_THRESHOLDS)
        thresholds[CELL].update(
            {metric: {"kind": "max", "value": 1} for metric in ("mean_itl_ms", "p95_e2el_ms")}
            | {"output_throughput_per_gpu": {"kind": "min", "value": 1}}
        )
        self.load(_new_config(), mode="disaggregated", thresholds=thresholds)
        counts = copy.deepcopy(NEW_THRESHOLDS)
        counts[CELL]["successful_requests"] = {"kind": "min", "value": 100}
        loaded = self.load(_new_config(), mode="single", thresholds=counts)
        self.assertEqual(loaded.thresholds.get(CELL)["successful_requests"], {"kind": "min", "value": 100})


if __name__ == "__main__":
    unittest.main()
