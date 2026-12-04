'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs/lib/inference/sglang/sglang_config_loader.py.

They pin: a 0.3.x config loads as SglangConfig with one warning and gives the
model a hand-converted copy gives; every old key moves, drops or fails as the
port plan's key table says; the mode comes from the caller and picks hosts and
node counts as main did; shared fields SGLang can't run fail per mode; the
controllers keep main's poll timing, NIAH and lm-eval verdicts.
'''

import copy
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from cvs.lib.inference.sglang import sglang_common
from cvs.lib.inference.sglang import sglang_config_loader as loader
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_wide_ep_lib import SglangWideEP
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


NEW_THRESHOLDS = {
    CELL: {
        "output_throughput_per_sec": {"kind": "min", "value": 900},
        "mean_ttft_ms": {"kind": "max", "value": 60000},
        "mfu": {"kind": "min", "value": 0.02},
    },
    CELL_8K: {"output_throughput_per_sec": {"kind": "min", "value": 450}},
    "accuracy": {"lm_eval": {"lm_eval_gsm8k": {"exact_match,flexible-extract": {"kind": "min", "value": 0.95}}}},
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

    def test_old_kinds_alone_warn_by_kind(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = self.load(
                _new_config(), thresholds={**NEW_THRESHOLDS, CELL_8K: OLD_THRESHOLDS[CELL_8K]}, warn=True
            )
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(future), 1)
        self.assertIn("Deprecated SGLang config keys: threshold kinds min_tok_s -> min.", future[0])
        self.assertEqual(loaded.thresholds.get(CELL_8K)["output_throughput_per_sec"]["kind"], "min")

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
            ({"add_flags": ["--tp-size 16"]}, "engine_args may not set tp_size"),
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
        orch = mock.Mock(hosts=["n0", "n1"])
        orch.exec_on_host.return_value = {"n0": "Mon Nov  9 12:00"}
        env = SglangWideEP(self.load(shared_shape, thresholds=NEW_THRESHOLDS), orch=orch)._server_env_body()
        self.assertIn("export EP=8\nexport ATTN_DP=8\n", env)

    def test_long_context_moves_only_when_activated(self):
        keys = {"context_length": "163840", "chunked_prefill_size": "8192", "max_prefill_tokens": "8192"}
        active = self.load(self.old(server={**keys, "lng_ctx_activate": True}))
        self.assertEqual(active.server_params.max_model_length, 163840)
        self.assertEqual(
            active.server_params.long_context.model_dump(), {"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}
        )
        self.assertEqual(
            sglang_common._long_context_cli_flags(active),
            ["--context-length 163840", "--chunked-prefill-size 8192", "--max-prefill-tokens 8192"],
        )
        for server in ({**keys, "lng_ctx_activate": "false"}, dict(keys)):
            with self.subTest(server=server):
                inactive = self.load(self.old(server=server))
                self.assertIsNone(inactive.server_params.max_model_length)
                self.assertEqual(sglang_common._long_context_cli_flags(inactive), [])

    def test_sglang_cli_drops_and_probe_runs(self):
        self.assertNotIn("sglang_cli", self.load(self.old()).model_dump())
        owner = mock.Mock(spec=["_container_exec"])
        owner._container_exec.return_value = {}
        self.assertEqual(sglang_common.resolve_sglang_cli(owner, ["n0"]), sglang_common.SGLANG_CLI_LATEST)
        owner._container_exec.assert_called_once()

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
        self.assertEqual(
            (cell["cell_key"], cell["pp"], cell["benchmark_overrides"]["num_prompts"]), (CELL_PP2, "2", 50)
        )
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

    def test_server_ready_schedule(self):
        self.assertEqual(sglang_common.server_ready_schedule(self.load(self.old()).timeouts.server_ready_s), (120, 16))
        ready = _new_config() | {"timeouts": {"client_s": 1500, "server_ready_s": 1920}}
        self.assertEqual(
            sglang_common.server_ready_schedule(self.load(ready, thresholds=NEW_THRESHOLDS).timeouts.server_ready_s),
            (120, 16),
        )
        short = _new_config() | {"timeouts": {"server_ready_s": 300}}
        self.assertEqual(
            sglang_common.server_ready_schedule(self.load(short, thresholds=NEW_THRESHOLDS).timeouts.server_ready_s),
            (120, 3),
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

    def test_mfu_inputs_in_sweeps_fail_at_load(self):
        new = _new_config()
        new["sweeps"][CELL] = {"peak_gpu_tflops": 9999}
        with self.assertRaisesRegex(ConfigError, rf"sweeps\.{CELL} sets peak_gpu_tflops; set it in the sglang block"):
            self.load(new, thresholds=NEW_THRESHOLDS)
        old = self.old(sweeps={CELL: {"model_num_params": 1}, CELL_8K: {}})
        with self.assertRaisesRegex(ConfigError, rf"sweeps\.{CELL} sets model_num_params; set it in the sglang block"):
            self.load(old)

    def test_mode_from_module_node_counts(self):
        for mode, hosts in (("single", ["n0"]), ("distributed", ["n0", "n1"]), ("disaggregated", ["n0", "n1"])):
            with self.subTest(mode=mode):
                self.assertEqual(self.load(self.old(), mode=mode).hosts, hosts)
        self.assertEqual(self.load(self.old(), mode="single", cluster={}).hosts, [])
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
        thresholds["accuracy"]["lm_eval"]["lm_eval_gsm8k"]["exact_match,flexible-extract"]["kind"] = "max"
        loaded = self.load(_new_config(), thresholds=thresholds)
        bench = loaded.lm_eval_settings("lm_eval_gsm8k")
        self.assertEqual(bench["expected_results"], {"gsm8k": {"exact_match,flexible-extract": 0.95}})
        no_task = _new_config()
        no_task["accuracy"] = {}
        self.assertEqual(
            self.load(no_task, thresholds=thresholds).lm_eval_settings("lm_eval_gsm8k"),
            {"expected_results": bench["expected_results"]},
        )
        _cmd, scoring = LmEvalBenchmark.prepare(
            bench,
            port=8000,
            model_id="m",
            task_name="gsm8k",
            default_tasks="gsm8k",
            default_metric="exact_match",
            default_metric_key="exact_match,flexible-extract",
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


if __name__ == "__main__":
    unittest.main()
