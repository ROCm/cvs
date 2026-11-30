import json
import tempfile
import unittest
import warnings
from pathlib import Path

from cvs.lib.inference.atom.atom_inference_config import (
    _QUEUE_PREFILL_METRICS,
    REQUIRED_METRICS,
    UNFILLED_METRICS,
    GPU_METRICS,
    ConfigError,
    load_inference_config,
)
from cvs.lib.inference.atom.atom_parsing import CLIENT_METRICS
from cvs.parsers.schemas import UNIFIED_GATED_METRICS

CELL = "ISL=128,OSL=32,TP=8,PP=1,CONC=1"
CELL_PP2 = "ISL=128,OSL=32,TP=8,PP=2,CONC=1"


def _new_config(**overrides):
    config = {
        "threshold_json": "",
        "paths": {"shared_fs": "/home/{user-id}", "models_dir": "/models", "log_dir": "/l", "hf_token_file": "/t"},
        "model": {"id": "m", "remote": 0, "precision": "fp8"},
        "container": {"name": "c", "image": "rocm/atom:latest", "runtime": {"name": "docker"}},
        "server_params": {"model": "m", "tp": 8},
        "benchmark_params": {"num_prompts": 32},
        "sweeps": {CELL: {}},
        "runs": [CELL],
        "atom": {"driver": "vllm_atom"},
    }
    config.update(overrides)
    return config


def _old_config(**server):
    return {
        "threshold_json": "",
        "paths": {"shared_fs": "/home/{user-id}", "models_dir": "/models", "log_dir": "/l", "hf_token_file": "/t"},
        "model": {"id": "m", "remote": 0, "precision": "fp8"},
        "container": {"name": "c", "image": "rocm/atom:latest", "runtime": {"name": "docker"}},
        "server_params": {"backend": "vllm_atom", "model": "m", "tensor_parallelism": "8", **server},
        "benchmark_params": {"data_set_name": "random", "num_prompts": "32"},
        "sweeps": {CELL: {}},
        "runs": [],
    }


def _load(config, thresholds=None, stem="mi355x_atom_test", category=FutureWarning):
    with tempfile.TemporaryDirectory() as tmp:
        config = dict(config)
        if thresholds is not None:
            config["threshold_json"] = "t_threshold.json"
            (Path(tmp) / "t_threshold.json").write_text(json.dumps(thresholds))
        path = Path(tmp) / f"{stem}.json"
        path.write_text(json.dumps(config))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_inference_config(path, {"username": "jdoe"})
    return loaded, [str(w.message) for w in caught if issubclass(w.category, category)]


def _required_cell():
    return {metric: {"kind": "info", "value": 0} for metric in REQUIRED_METRICS}


class TestLoad(unittest.TestCase):
    def test_a_minimal_new_config_loads_with_atom_defaults_and_no_warning(self):
        loaded, caught = _load(_new_config())
        self.assertEqual(caught, [])
        self.assertEqual(loaded.server_params.port, 8000)
        self.assertEqual(loaded.atom.driver, "vllm_atom")
        self.assertEqual(loaded.gpu_arch, "mi355x")
        self.assertEqual(loaded.runs, [CELL])
        self.assertEqual(loaded.cell_key(128, 32, 1), CELL)
        self.assertEqual(loaded.expected_cells(), [CELL])

    def test_an_explicit_gpu_arch_wins_over_the_file_name(self):
        loaded, _ = _load(_new_config(gpu_arch="mi300x"))
        self.assertEqual(loaded.gpu_arch, "mi300x")

    def test_a_file_name_without_a_gpu_prefix_fails_when_gpu_arch_is_absent(self):
        with self.assertRaisesRegex(ValueError, "config filename must be"):
            _load(_new_config(), stem="atom_test")

    def test_mxfp4_on_gfx942_defaults_the_triton_env(self):
        config = _new_config(model={"id": "m", "remote": 0, "precision": "mxfp4"})
        gfx942, _ = _load(config, stem="mi325x_atom_test")
        gfx950, _ = _load(config, stem="mi355x_atom_test")
        self.assertEqual(gfx942.atom.env, {"ATOM_USE_TRITON_MOE": "1", "ATOM_USE_TRITON_GEMM": "1"})
        self.assertEqual(gfx950.atom.env, {})

    def test_an_ib_hca_name_in_ib_netdev_becomes_auto(self):
        loaded, _ = _load(_new_config(atom={"driver": "vllm_atom", "ib_netdev": "mlx5_0"}))
        self.assertEqual(loaded.atom.ib_netdev, "auto")
        loaded, _ = _load(_new_config(atom={"driver": "vllm_atom", "ib_netdev": "ens1"}))
        self.assertEqual(loaded.atom.ib_netdev, "ens1")


class TestOldKeys(unittest.TestCase):
    def test_an_old_serving_config_loads_with_one_warning_naming_each_old_key(self):
        loaded, caught = _load(_old_config(pipeline_parallelism="1", port_no="9000", context_length="4096"))
        self.assertEqual(len(caught), 1)
        for old in ("server_params.tensor_parallelism -> server_params.tp", "server_params.backend -> atom.driver"):
            self.assertIn(old, caught[0])
        self.assertEqual((loaded.server_params.tp, loaded.server_params.pp), (8, 1))
        self.assertEqual((loaded.server_params.port, loaded.server_params.max_model_length), (9000, 4096))
        self.assertEqual(loaded.runs, [CELL])

    def test_backend_maps_to_the_driver_as_before(self):
        cases = {"vllm": "vllm_atom", "vllm_atom": "vllm_atom", "sglang": "sglang", "VLLM": "vllm_atom"}
        for backend, driver in cases.items():
            with self.subTest(backend=backend):
                config = _old_config(backend=backend)
                if driver == "sglang":
                    config["server_params"]["add_flags"] = ["--trust-remote-code"]
                loaded, _ = _load(config)
                self.assertEqual(loaded.atom.driver, driver)
        config = _old_config(backend="atom")
        config["server_params"]["atom_args"] = ["-tp", "8"]
        with self.assertRaises(ConfigError):
            _load(config)

    def test_an_unknown_backend_fails_naming_the_key(self):
        with self.assertRaisesRegex(ValueError, "unsupported server_params.backend"):
            _load(_old_config(backend="triton"))

    def test_a_missing_backend_means_the_atom_driver(self):
        config = _old_config()
        del config["server_params"]["backend"]
        with self.assertRaises(ConfigError) as caught:
            _load(config)
        self.assertIn("atom.atom_args", str(caught.exception))

    def test_ports_follow_the_old_precedence(self):
        loaded, _ = _load(_old_config(proxy_router_serv_port="8100", port_no="8200", dist_init_port="29600"))
        self.assertEqual((loaded.server_params.port, loaded.server_params.master_port), (8100, 29600))
        loaded, _ = _load(_old_config(port_no="8200", master_port="29700", dist_init_port="29600"))
        self.assertEqual((loaded.server_params.port, loaded.server_params.master_port), (8200, 29700))

    def test_context_length_and_benchmark_max_model_length_must_agree(self):
        config = _old_config(context_length="4096")
        config["benchmark_params"]["max_model_length"] = "8192"
        with self.assertRaisesRegex(ValueError, "Conflicting ATOM config options"):
            _load(config)
        config["benchmark_params"]["max_model_length"] = "4096"
        loaded, _ = _load(config)
        self.assertEqual(loaded.server_params.max_model_length, 4096)

    def test_serve_args_become_snake_case_engine_args(self):
        loaded, _ = _load(_old_config(serve_args={"kv-cache-dtype": "fp8", "trust-remote-code": True}))
        self.assertEqual(loaded.server_params.engine_args, {"kv_cache_dtype": "fp8", "trust_remote_code": True})

    def test_serve_args_and_add_flags_belong_to_their_own_driver(self):
        with self.assertRaisesRegex(ValueError, "only read by the vllm_atom driver"):
            _load(_old_config(backend="sglang", serve_args={"dtype": "bf16"}))
        with self.assertRaisesRegex(ValueError, "only read by the sglang driver"):
            _load(_old_config(add_flags=["--x"]))

    def test_add_flags_become_sglang_args(self):
        loaded, _ = _load(_old_config(backend="sglang", add_flags=["--kv-cache-dtype", "fp8_e4m3"]))
        self.assertEqual(loaded.atom.sglang_args, ["--kv-cache-dtype", "fp8_e4m3"])

    def test_the_default_dataset_drops_and_another_becomes_a_client_flag(self):
        loaded, _ = _load(_old_config())
        self.assertEqual(loaded.benchmark_params.client_args, {})
        config = _old_config()
        config["benchmark_params"]["data_set_name"] = "sharegpt"
        loaded, _ = _load(config)
        self.assertEqual(loaded.benchmark_params.client_args, {"dataset_name": "sharegpt"})

    def test_wait_and_run_keys_land_on_the_atom_block_and_a_quoted_bool_reads_as_bool(self):
        config = _old_config(server_warmup_wait_s="10", server_poll_wait_time="5")
        config["benchmark_params"].update(
            {"client_poll_count": "7", "client_poll_wait_time": "3", "reuse_server_across_sweep": "false"}
        )
        loaded, _ = _load(config)
        atom = loaded.atom
        self.assertEqual((atom.server_warmup_wait_s, atom.server_poll_wait_s), (10, 5))
        self.assertEqual((atom.client_poll_count, atom.client_poll_wait_s), (7, 3))
        self.assertFalse(atom.reuse_server_across_sweep)

    def test_empty_runs_select_every_sweeps_key(self):
        config = _old_config()
        config["sweeps"] = {CELL: {}, "ISL=256,OSL=32,TP=8,PP=1,CONC=1": {}}
        loaded, _ = _load(config)
        self.assertEqual(loaded.runs, list(config["sweeps"]))

    def test_old_threshold_kinds_and_layout_convert(self):
        thresholds = {
            CELL: {"p99_ttft_ms": {"kind": "max_ms", "value": 100}},
            "accuracy": {"gsm8k_flex": {"exact_match": {"kind": "min", "value": 0.5}}},
            "quant_parity": {"quant_parity.probe_match": {"kind": "info", "value": 0.0}},
        }
        config = _old_config()
        config["enforce_thresholds"] = False
        loaded, caught = _load(config, thresholds)
        self.assertEqual(len(caught), 1)
        self.assertEqual(loaded.thresholds.get(CELL)["p99_ttft_ms"], {"kind": "max", "value": 100})
        self.assertIn("gsm8k_flex", loaded.thresholds.accuracy.lm_eval)
        self.assertIn("quant_parity.probe_match", loaded.thresholds.accuracy.quant_parity)

    def test_a_key_with_no_place_fails_naming_the_path(self):
        with self.assertRaises(ConfigError) as caught:
            _load(_old_config(memory_fraction="0.9"))
        self.assertIn("server_params.memory_fraction", str(caught.exception))


class TestNotImplemented(unittest.TestCase):
    FIELD_VALUES = {
        "server_params.dp": ("server_params", {"model": "m", "tp": 8, "dp": 2}),
        "server_params.ep": ("server_params", {"model": "m", "tp": 8, "ep": True}),
        "server_params.prefill_nnodes": ("server_params", {"model": "m", "tp": 8, "prefill_nnodes": 1}),
        "server_params.long_context": (
            "server_params",
            {"model": "m", "tp": 8, "long_context": {"max_prefill_tokens": 1}},
        ),
    }

    def test_each_refused_field_fails_naming_it(self):
        for name, (block, value) in self.FIELD_VALUES.items():
            with self.subTest(field=name):
                with self.assertRaises(ConfigError) as caught:
                    _load(_new_config(**{block: value}))
                self.assertIn(f"not implemented for ATOM: {name}", str(caught.exception))

    def test_each_refused_field_at_its_default_loads(self):
        defaults = {
            "server_params": {"model": "m", "tp": 8, "dp": 1, "ep": False, "prefill_nnodes": None, "long_context": {}},
            "accuracy": {"custom_eval": []},
        }
        loaded, _ = _load(_new_config(**defaults))
        self.assertEqual(loaded.server_params.dp, 1)

    def test_several_problems_give_one_error_naming_all_of_them(self):
        config = _new_config(server_params={"model": "m", "tp": 8, "dp": 2, "ep": True, "prefill_nnodes": 1})
        with self.assertRaises(ConfigError) as caught:
            _load(config)
        self.assertEqual(len(caught.exception.problems), 1)
        for name in ("server_params.dp", "server_params.ep", "server_params.prefill_nnodes"):
            self.assertIn(name, caught.exception.problems[0])

    def test_queue_and_prefill_specs_fail_on_the_atom_and_sglang_drivers_only(self):
        metrics = ["p50_queue_time_ms", "p95_prefill_time_ms"]
        for driver in ("atom", "sglang"):
            for metric in metrics:
                with self.subTest(driver=driver, metric=metric):
                    config = _new_config(enforce_thresholds=False)
                    if driver == "atom":
                        config["atom"] = {"driver": "atom", "atom_args": ["-tp", "8"]}
                    else:
                        config["atom"] = {"driver": "sglang"}
                    with self.assertRaises(ConfigError) as caught:
                        _load(config, {CELL: {metric: {"kind": "info", "value": 0}}})
                    self.assertIn(f"thresholds {CELL}.{metric}", str(caught.exception))
        for metric in metrics:
            with self.subTest(driver="vllm_atom", metric=metric):
                loaded, _ = _load(_new_config(enforce_thresholds=False), {CELL: {metric: {"kind": "info", "value": 0}}})
                self.assertIn(metric, loaded.thresholds.get(CELL))

    def test_gpu_specs_are_not_refused_and_stay_out_of_the_fill(self):
        thresholds = {CELL: {"peak_gpu_memory_mb": {"kind": "max", "value": 1}}}
        loaded, _ = _load(_new_config(enforce_thresholds=False), thresholds)
        self.assertIn("peak_gpu_memory_mb", loaded.thresholds.get(CELL))
        self.assertEqual(set(GPU_METRICS) & set(loaded.thresholds.get(CELL)), {"peak_gpu_memory_mb"})

    def test_custom_eval_niah_cells_load_and_their_threshold_section_is_accepted(self):
        config = _new_config(
            accuracy={"custom_eval": [{"type": "niah", "id": "n", "isl": 128}]},
            enforce_thresholds=False,
        )
        thresholds = {CELL: {}, "accuracy": {"custom_eval": {"n": {"recall": {"kind": "min", "value": 1}}}}}
        loaded, _ = _load(config, thresholds)
        self.assertEqual(loaded.accuracy.custom_eval[0].id, "n")

    def test_refused_and_unfilled_lists_are_consistent(self):
        reportable = {name for name, _unit in CLIENT_METRICS}
        self.assertEqual(set(_QUEUE_PREFILL_METRICS) & reportable, set())
        self.assertEqual(GPU_METRICS & REQUIRED_METRICS, set())
        self.assertLessEqual(UNFILLED_METRICS, UNIFIED_GATED_METRICS)

    def test_a_shipped_p90_spec_is_accepted(self):
        thresholds = {CELL: {"p90_ttft_ms": {"kind": "max", "value": 100}}}
        loaded, _ = _load(_new_config(enforce_thresholds=False), thresholds)
        self.assertEqual(loaded.thresholds.get(CELL)["p90_ttft_ms"], {"kind": "max", "value": 100})


class TestRequiredMetrics(unittest.TestCase):
    def test_enforced_thresholds_need_every_required_metric_in_every_run_cell(self):
        thresholds = {CELL: {"failed": {"kind": "max", "value": 0}}}
        with self.assertRaises(ConfigError) as caught:
            _load(_new_config(enforce_thresholds=True), thresholds)
        self.assertIn("missing required metric specs", str(caught.exception))
        loaded, _ = _load(_new_config(enforce_thresholds=True), {CELL: _required_cell()})
        self.assertTrue(REQUIRED_METRICS <= set(loaded.thresholds.get(CELL)))


class TestDriverRules(unittest.TestCase):
    def test_atom_driver_needs_inline_server_args(self):
        with self.assertRaisesRegex(ConfigError, "atom.atom_args"):
            _load(_new_config(atom={"driver": "atom"}))
        loaded, _ = _load(_new_config(atom={"driver": "atom", "atom_args": ["-tp", "8"]}))
        self.assertEqual(loaded.atom.atom_args, ["-tp", "8"])

    def test_atom_driver_cannot_run_pipeline_parallel_across_nodes(self):
        config = _new_config(
            server_params={"model": "m", "tp": 8, "pp": 2, "nnodes": 2},
            atom={"driver": "atom", "atom_args": ["-tp", "8"]},
            sweeps={CELL_PP2: {}},
            runs=[CELL_PP2],
        )
        with self.assertRaisesRegex(ConfigError, "cannot execute pipeline parallel"):
            _load(config)

    def test_pipeline_drivers_need_pp_exactly_when_multinode(self):
        multinode = _new_config(server_params={"model": "m", "tp": 8, "nnodes": 2})
        with self.assertRaisesRegex(ConfigError, "requires server_params.pp>1"):
            _load(multinode)
        ray = _new_config(
            server_params={"model": "m", "tp": 8, "nnodes": 2, "engine_args": {"distributed_executor_backend": "ray"}}
        )
        loaded, _ = _load(ray)
        self.assertEqual(loaded.server_params.nnodes, 2)
        single_pp = _new_config(server_params={"model": "m", "tp": 8, "pp": 2}, sweeps={CELL_PP2: {}}, runs=[CELL_PP2])
        with self.assertRaisesRegex(ConfigError, "requires nnodes > 1"):
            _load(single_pp)

    def test_multinode_scaling_baseline_needs_efficiency_specs_when_enforced_and_warns_otherwise(self):
        base = {
            "server_params": {"model": "m", "tp": 8, "pp": 2, "nnodes": 2},
            "benchmark_params": {"num_prompts": 32, "scaling_baseline_output_throughput": 1000.0},
            "sweeps": {CELL_PP2: {}},
            "runs": [CELL_PP2],
        }
        with self.assertRaisesRegex(ConfigError, "scaling.efficiency_pct"):
            _load(_new_config(enforce_thresholds=True, **base), {CELL_PP2: _required_cell()})
        _, caught = _load(_new_config(enforce_thresholds=False, **base), category=UserWarning)
        self.assertTrue(any("scaling.efficiency_pct" in message for message in caught))
        scaled = {CELL_PP2: {**_required_cell(), "scaling.efficiency_pct": {"kind": "min", "value": 0.5}}}
        loaded, _ = _load(_new_config(enforce_thresholds=True, **base), scaled)
        self.assertEqual(loaded.runs, [CELL_PP2])


if __name__ == "__main__":
    unittest.main()
