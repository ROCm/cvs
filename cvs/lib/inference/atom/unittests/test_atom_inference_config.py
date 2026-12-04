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
    resolve_old_atom_keys,
    wait_schedule,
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


def _write(tmp, config, thresholds, stem):
    config = dict(config)
    if thresholds is not None:
        config["threshold_json"] = "t_threshold.json"
        (Path(tmp) / "t_threshold.json").write_text(json.dumps(thresholds))
    path = Path(tmp) / f"{stem}.json"
    path.write_text(json.dumps(config))
    return path


def _load(config, thresholds=None, stem="mi355x_atom_test", category=FutureWarning):
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, config, thresholds, stem)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_inference_config(path, {"username": "jdoe"})
    return loaded, [str(w.message) for w in caught if issubclass(w.category, category)]


def _legacy_body(**params):
    return {
        "enforce_thresholds": False,
        "container": {"name": "c", "image": "rocm/atom:latest", "runtime": {"name": "docker"}},
        "roles": {"server": {"atom_args": ["-tp", "8"], "env": {"AITER_FLAG": "1"}}},
        "params": {"driver": "atom", **params},
        "sweeps": {CELL: {}},
        "runs": [],
    }


def _legacy_config(**params):
    return {
        "threshold_json": "",
        "paths": {"shared_fs": "/home/{user-id}", "models_dir": "/models", "log_dir": "/l", "hf_token_file": "/t"},
        "model": {"id": "m", "remote": 0, "precision": "fp8"},
        **_legacy_body(**params),
    }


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

    def test_gpu_arch_comes_from_the_file_name(self):
        loaded, caught = _load(_new_config(gpu_arch="mi355x"))
        self.assertEqual(loaded.gpu_arch, "mi355x")
        self.assertIn("gpu_arch (dropped)", caught[0])
        with self.assertRaisesRegex(ValueError, "options: gpu_arch;"):
            _load(_new_config(gpu_arch="mi300x"))
        loaded, caught = _load(_new_config(gpu_arch="mi300x"), stem="atom_test")
        self.assertEqual((loaded.gpu_arch, caught), ("mi300x", []))

    def test_a_file_name_without_a_gpu_prefix_fails_when_gpu_arch_is_absent(self):
        with self.assertRaisesRegex(ValueError, "config filename must be"):
            _load(_new_config(), stem="atom_test")

    def test_mxfp4_on_gfx942_defaults_the_triton_env(self):
        config = _new_config(model={"id": "m", "remote": 0, "precision": "mxfp4"})
        gfx942, _ = _load(config, stem="mi325x_atom_test")
        gfx950, _ = _load(config, stem="mi355x_atom_test")
        self.assertEqual(gfx942.container.env, {"ATOM_USE_TRITON_MOE": "1", "ATOM_USE_TRITON_GEMM": "1"})
        self.assertEqual(gfx950.container.env, {})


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

    def test_reuse_server_lands_on_the_atom_block_and_a_quoted_bool_reads_as_bool(self):
        config = _old_config()
        config["benchmark_params"]["reuse_server_across_sweep"] = "false"
        loaded, _ = _load(config)
        self.assertFalse(loaded.atom.reuse_server_across_sweep)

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
            _load(_old_config(not_an_atom_key="1"))
        self.assertIn("server_params.not_an_atom_key", str(caught.exception))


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
        loaded, _ = _load(_new_config(server_params={"model": "m", "tp": 8, "dp": 1, "ep": False}))
        self.assertEqual(loaded.server_params.dp, 1)

    def test_several_problems_give_one_error_naming_all_of_them(self):
        config = _new_config(server_params={"model": "m", "tp": 8, "dp": 2, "ep": True})
        with self.assertRaises(ConfigError) as caught:
            _load(config)
        self.assertEqual(len(caught.exception.problems), 1)
        for name in ("server_params.dp", "server_params.ep"):
            self.assertIn(name, caught.exception.problems[0])

    def test_an_empty_cell_gains_no_info_specs(self):
        # Every shared gated metric is either required or one ATOM does not record.
        loaded, _ = _load(_new_config(enforce_thresholds=False), {CELL: {}})
        self.assertEqual(set(loaded.thresholds.get(CELL)), set())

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


class TestMetricNames(unittest.TestCase):
    def test_old_atom_metric_names_convert_to_the_shared_names(self):
        thresholds = {
            CELL: {
                "output_tput_per_gpu": {"kind": "min_tok_s", "value": 10},
                "scaling.efficiency_pct": {"kind": "min", "value": 50},
            }
        }
        loaded, caught = _load(_new_config(enforce_thresholds=False), thresholds)
        cell = loaded.thresholds.get(CELL)
        self.assertEqual(
            (cell["output_throughput_per_gpu"]["kind"], cell["output_throughput_per_gpu"]["value"]), ("min", 10)
        )
        self.assertEqual(cell["scaling_efficiency_pct"]["value"], 50)
        self.assertNotIn("output_tput_per_gpu", cell)
        self.assertEqual(len(caught), 1)
        self.assertIn("output_tput_per_gpu -> thresholds", caught[0])
        self.assertIn("scaling.efficiency_pct -> thresholds", caught[0])

    def test_a_cell_with_the_old_and_the_new_name_fails_naming_both(self):
        spec = {"kind": "min", "value": 10}
        thresholds = {CELL: {"output_tput_per_gpu": spec, "output_throughput_per_gpu": spec}}
        with self.assertRaisesRegex(ValueError, "both output_tput_per_gpu and output_throughput_per_gpu"):
            _load(_new_config(enforce_thresholds=False), thresholds)


class TestAccuracyMetricNames(unittest.TestCase):
    MTP_OLD = {
        "mtp.acceptance_rate": {"kind": "min", "value": 0.5},
        "mtp.empty_or_repeat_ratio": {"kind": "max", "value": 0},
        "accuracy.chat_template_ok": {"kind": "min", "value": 1},
    }
    MTP_NEW = {
        "spec_acceptance_rate": {"kind": "min", "value": 0.5},
        "mtp_quality.empty_or_repeat_ratio": {"kind": "max", "value": 0},
        "mtp_quality.chat_template_match": {"kind": "min", "value": 1},
    }

    def _mtp_config(self):
        return _new_config(enforce_thresholds=False, accuracy={"mtp_quality": {"enabled": True}})

    def _niah_config(self):
        return _new_config(
            enforce_thresholds=False, accuracy={"custom_eval": [{"type": "niah", "id": "n", "isl": 128}]}
        )

    def test_old_mtp_names_convert_in_either_threshold_layout(self):
        for thresholds in (
            {CELL: {}, "mtp_quality": dict(self.MTP_OLD)},
            {CELL: {}, "accuracy": {"mtp_quality": dict(self.MTP_OLD)}},
        ):
            with self.subTest(layout=sorted(thresholds)):
                loaded, caught = _load(self._mtp_config(), thresholds)
                self.assertEqual(_spec_view(loaded.thresholds.accuracy.mtp_quality), self.MTP_NEW)
                self.assertEqual(len(caught), 1)

    def test_old_niah_name_converts_in_either_threshold_layout(self):
        spec = {"kind": "min", "value": 0.8}
        for thresholds in (
            {CELL: {}, "long_context_accuracy": {"n": {"accuracy.niah_pass_rate__n": spec}}},
            {CELL: {}, "accuracy": {"custom_eval": {"n": {"accuracy.niah_pass_rate__n": spec}}}},
        ):
            with self.subTest(layout=sorted(thresholds)):
                loaded, caught = _load(self._niah_config(), thresholds)
                self.assertEqual(_spec_view(loaded.thresholds.accuracy.custom_eval["n"]), {"pass_rate": spec})
                self.assertEqual(len(caught), 1)

    def test_a_section_with_the_old_and_the_new_name_fails_naming_both(self):
        spec = {"kind": "min", "value": 0.5}
        cases = (
            (
                self._mtp_config(),
                {CELL: {}, "mtp_quality": {"mtp.acceptance_rate": spec, "spec_acceptance_rate": spec}},
            ),
            (
                self._niah_config(),
                {CELL: {}, "accuracy": {"custom_eval": {"n": {"accuracy.niah_pass_rate__n": spec, "pass_rate": spec}}}},
            ),
        )
        for config, thresholds in cases:
            with self.subTest(thresholds=sorted(thresholds)):
                with self.assertRaisesRegex(ValueError, "sets both"):
                    _load(config, thresholds)


def _spec_view(section):
    return {
        name: (spec.model_dump(exclude_unset=True) if hasattr(spec, "model_dump") else spec)
        for name, spec in section.items()
    }


class TestDriverRules(unittest.TestCase):
    def test_atom_driver_needs_inline_server_args(self):
        with self.assertRaisesRegex(ConfigError, "atom.atom_args"):
            _load(_new_config(atom={"driver": "atom"}))
        loaded, _ = _load(_new_config(atom={"driver": "atom", "atom_args": ["-tp", "8"]}))
        self.assertEqual(loaded.atom.atom_args, ["-tp", "8"])

    def test_engine_args_are_only_accepted_by_the_vllm_atom_driver(self):
        engine_args = {"gpu_memory_utilization": "0.9"}
        server_params = {"model": "m", "tp": 8, "engine_args": engine_args}
        with self.assertRaisesRegex(ConfigError, "only read by the vllm_atom driver"):
            _load(_new_config(server_params=server_params, atom={"driver": "atom", "atom_args": ["-tp", "8"]}))
        loaded, _ = _load(_new_config(server_params=server_params))
        self.assertEqual(loaded.server_params.engine_args, engine_args)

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
        with self.assertRaisesRegex(ConfigError, "scaling_efficiency_pct"):
            _load(_new_config(enforce_thresholds=True, **base), {CELL_PP2: _required_cell()})
        _, caught = _load(_new_config(enforce_thresholds=False, **base), category=UserWarning)
        self.assertTrue(any("scaling_efficiency_pct" in message for message in caught))
        scaled = {CELL_PP2: {**_required_cell(), "scaling_efficiency_pct": {"kind": "min", "value": 0.5}}}
        loaded, _ = _load(_new_config(enforce_thresholds=True, **base), scaled)
        self.assertEqual(loaded.runs, [CELL_PP2])


class TestDeadKeys(unittest.TestCase):
    def test_keys_main_never_read_drop_at_any_value_named_in_one_warning(self):
        config = _old_config(
            log_level="debug",
            max_concurrency="64",
            memory_fraction="0.5",
            inference_poll_iterations="16",
            benchmark_serv_node="node1",
            server_node_list=["node1", "node2"],
        )
        config["benchmark_params"].update(model_num_params="671000000000", peak_gpu_tflops="2615", backend="sglang")
        loaded, caught = _load(config)
        self.assertEqual(len(caught), 1)
        for path in (
            "server_params.log_level",
            "server_params.max_concurrency",
            "server_params.memory_fraction",
            "server_params.inference_poll_iterations",
            "server_params.benchmark_serv_node",
            "server_params.server_node_list",
            "benchmark_params.model_num_params",
            "benchmark_params.peak_gpu_tflops",
            "benchmark_params.backend",
        ):
            self.assertIn(f"{path} (dropped)", caught[0])
        self.assertEqual(loaded.atom.driver, "vllm_atom")

    def test_keys_with_an_old_default_drop_only_at_it(self):
        cases = (
            ("server_params", "tokenizer_mode", "auto", "slow"),
            ("benchmark_params", "metric_percentiles", "95, 99", "90,99"),
        )
        for section, name, default, other in cases:
            with self.subTest(key=name):
                config = _old_config()
                config[section][name] = default
                _, caught = _load(config)
                self.assertIn(f"{section}.{name} (dropped)", caught[0])
                config[section][name] = other
                with self.assertRaisesRegex(ValueError, f"options: {section}.{name};"):
                    _load(config)

    def test_reference_config_stem_drops_at_any_value(self):
        for stem in ("", "llama_fp16"):
            with self.subTest(stem=stem):
                old = {"quant_parity": {"enabled": True, "reference_config_stem": stem}}
                converted, message = resolve_old_atom_keys(old)
                self.assertEqual(converted, {"accuracy": {"quant_parity": {"enabled": True}}})
                self.assertIn("quant_parity.reference_config_stem (dropped)", message)


class TestTimeouts(unittest.TestCase):
    def test_server_waits_become_server_ready_s(self):
        config = _old_config(
            server_precheck_wait_s="20", server_warmup_wait_s="300", server_poll_count="120", server_poll_wait_time="30"
        )
        loaded, caught = _load(config)
        self.assertEqual(loaded.timeouts.server_ready_s, 20 + 300 + 120 * 30)
        for name in ("server_precheck_wait_s", "server_warmup_wait_s", "server_poll_count", "server_poll_wait_time"):
            self.assertIn(f"server_params.{name} -> timeouts.server_ready_s", caught[0])

    def test_server_waits_in_benchmark_params_count_when_server_params_lacks_them(self):
        config = _old_config(server_poll_count="5")
        config["benchmark_params"].update(server_poll_count="99", server_warmup_wait_s="100")
        loaded, caught = _load(config)
        self.assertEqual(loaded.timeouts.server_ready_s, 30 + 100 + 5 * 60)
        self.assertIn("benchmark_params.server_warmup_wait_s -> timeouts.server_ready_s", caught[0])
        self.assertIn("benchmark_params.server_poll_count (dropped)", caught[0])

    def test_client_waits_become_client_s_with_each_layouts_default_count(self):
        config = _old_config()
        config["benchmark_params"]["client_poll_wait_time"] = "30"
        loaded, _ = _load(config)
        self.assertEqual(loaded.timeouts.client_s, 120 + 80 * 30)
        loaded, _ = _load(_legacy_config(client_initial_wait_s="90"), {CELL: {}})
        self.assertEqual(loaded.timeouts.client_s, 90 + 50 * 60)

    def test_no_wait_keys_leave_the_timeouts_null(self):
        loaded, caught = _load(_new_config())
        self.assertEqual((loaded.timeouts.server_ready_s, loaded.timeouts.client_s, caught), (None, None, []))

    def test_derived_waits_and_counts_equal_mains_for_the_shipped_values(self):
        main_waits = {
            "server_precheck_wait_s": 30,
            "server_warmup_wait_s": 330,
            "server_poll_wait_s": 60,
            "client_initial_wait_s": 120,
            "client_poll_wait_s": 60,
        }
        for server_polls, client_polls in ((60, 80), (120, 150), (60, 50)):
            with self.subTest(server_polls=server_polls, client_polls=client_polls):
                config = _old_config(server_poll_count=str(server_polls))
                config["benchmark_params"]["client_poll_count"] = str(client_polls)
                loaded, _ = _load(config)
                expected = {**main_waits, "server_poll_count": server_polls, "client_poll_count": client_polls}
                self.assertEqual(wait_schedule(loaded.timeouts), expected)
        loaded, _ = _load(_new_config())
        self.assertEqual(
            wait_schedule(loaded.timeouts), {**main_waits, "server_poll_count": 60, "client_poll_count": 80}
        )


class TestAccuracyMoves(unittest.TestCase):
    def test_lm_eval_tasks_move_under_accuracy_lm_eval(self):
        config = _new_config(enforce_thresholds=False, accuracy={"tasks": [{"id": "gsm8k_flex", "task": "gsm8k"}]})
        loaded, caught = _load(
            config, {CELL: {}, "accuracy": {"gsm8k_flex": {"exact_match": {"kind": "min", "value": 0.5}}}}
        )
        self.assertEqual([task.id for task in loaded.accuracy.lm_eval.tasks], ["gsm8k_flex"])
        self.assertIn("exact_match", loaded.thresholds.accuracy.lm_eval["gsm8k_flex"])
        self.assertIn("accuracy.tasks -> accuracy.lm_eval.tasks", caught[0])

    def test_long_context_cells_become_niah_custom_evals(self):
        config = _new_config(
            enforce_thresholds=False,
            long_context_accuracy={"cells": [{"id": "niah_8k", "isl": 8192, "num_prompts": 4}]},
        )
        thresholds = {CELL: {}, "long_context_accuracy": {"niah_8k": {"recall": {"kind": "min", "value": 0.9}}}}
        loaded, caught = _load(config, thresholds)
        niah = loaded.accuracy.custom_eval[0]
        self.assertEqual((niah.type, niah.id, niah.isl, niah.osl, niah.num_prompts), ("niah", "niah_8k", 8192, 32, 4))
        self.assertIn("recall", loaded.thresholds.accuracy.custom_eval["niah_8k"])
        self.assertIn("long_context_accuracy.cells -> accuracy.custom_eval", caught[0])
        self.assertIn("thresholds.long_context_accuracy -> thresholds.accuracy.custom_eval", caught[0])

    def test_quant_parity_moves_under_accuracy_without_its_dropped_key(self):
        config = _new_config(
            enforce_thresholds=False, quant_parity={"enabled": True, "probe_prompt": "p", "reference_config_stem": ""}
        )
        thresholds = {CELL: {}, "quant_parity": {"quant_parity.probe_match": {"kind": "info", "value": 0}}}
        loaded, caught = _load(config, thresholds)
        self.assertEqual((loaded.accuracy.quant_parity.enabled, loaded.accuracy.quant_parity.probe_prompt), (True, "p"))
        self.assertIn("quant_parity.probe_match", loaded.thresholds.accuracy.quant_parity)
        self.assertIn("quant_parity -> accuracy.quant_parity", caught[0])

    def test_mtp_quality_moves_under_accuracy(self):
        config = _new_config(enforce_thresholds=False, mtp_quality={"enabled": True, "chat_template_prompt": "hi"})
        thresholds = {CELL: {}, "mtp_quality": {"mtp.acceptance_rate": {"kind": "min", "value": 0}}}
        loaded, caught = _load(config, thresholds)
        self.assertEqual(
            (loaded.accuracy.mtp_quality.enabled, loaded.accuracy.mtp_quality.chat_template_prompt), (True, "hi")
        )
        self.assertIn("spec_acceptance_rate", loaded.thresholds.accuracy.mtp_quality)
        self.assertIn("mtp_quality -> accuracy.mtp_quality", caught[0])
        self.assertIn("thresholds.mtp_quality -> thresholds.accuracy.mtp_quality", caught[0])


class TestPlaceholders(unittest.TestCase):
    def test_a_changeme_image_fails_naming_the_field(self):
        config = _new_config()
        config["container"]["image"] = "<changeme>"
        with self.assertRaises(ConfigError) as caught:
            _load(config)
        message = str(caught.exception)
        self.assertIn("container", message)
        self.assertIn("image", message)
        self.assertNotIn("rocm/atom", message)

    def test_three_changeme_values_fail_once_listing_every_field(self):
        config = _new_config()
        config["container"]["image"] = "<changeme>"
        config["paths"]["log_dir"] = "<changeme>"
        config["model"]["id"] = "<changeme>"
        with self.assertRaises(ConfigError) as caught:
            _load(config)
        message = str(caught.exception)
        for field in ("image", "log_dir", "id"):
            self.assertIn(field, message)


class TestContainerEnvConversion(unittest.TestCase):
    MULTINODE = {"nnodes": "2", "pipeline_parallelism": "2"}

    def _multinode(self, **server):
        config = _old_config(**self.MULTINODE, **server)
        config["sweeps"] = {CELL_PP2: {}}
        return config

    def test_both_old_env_blocks_move_into_container_env_with_the_runtime_value_winning(self):
        config = _old_config(env={"A": "1", "B": "2"})
        config["container"]["runtime"]["args"] = {"env": {"B": "3", "C": "4", "D": None}}
        loaded, caught = _load(config)
        self.assertEqual(loaded.container.env, {"A": "1", "B": "3", "C": "4"})
        self.assertEqual(len(caught), 1)
        self.assertIn("server_params.env.A -> container.env.A", caught[0])
        self.assertIn("container.runtime.args.env.C -> container.env.C", caught[0])
        self.assertIn("container.runtime.args.env.D (dropped)", caught[0])

    def test_an_empty_old_env_block_is_dropped(self):
        loaded, caught = _load(_old_config(env={}))
        self.assertEqual(loaded.container.env, {})
        self.assertIn("server_params.env (dropped)", caught[0])

    def test_a_token_in_the_old_env_fails_naming_the_key_and_not_the_value(self):
        with self.assertRaises(ConfigError) as caught:
            _load(_old_config(env={"HF_TOKEN": "secret-value"}))
        self.assertIn("HF_TOKEN", str(caught.exception))
        self.assertNotIn("secret-value", str(caught.exception))

    def test_explicit_device_keys_become_the_variables_the_job_exported(self):
        loaded, caught = _load(self._multinode(ib_hca_devices=["mlx5_0", "mlx5_1"], ib_netdev="ens1"))
        self.assertEqual(
            loaded.container.env,
            {
                "NCCL_IB_HCA": "mlx5_0,mlx5_1",
                "NCCL_SOCKET_IFNAME": "ens1",
                "GLOO_SOCKET_IFNAME": "ens1",
                "TP_SOCKET_IFNAME": "ens1",
            },
        )
        self.assertIn("server_params.ib_netdev -> container.env.NCCL_SOCKET_IFNAME", caught[0])
        self.assertNotIn("server_params.ib_netdev.GLOO_SOCKET_IFNAME", caught[0])

    def test_the_servers_own_env_wins_over_the_device_keys(self):
        config = self._multinode(
            ib_hca_devices=["mlx5_0"],
            ib_netdev="ens1",
            env={"NCCL_IB_HCA": "ionic_0", "NCCL_SOCKET_IFNAME": "ens3"},
        )
        loaded, _ = _load(config)
        self.assertEqual(
            loaded.container.env,
            {
                "NCCL_IB_HCA": "ionic_0",
                "NCCL_SOCKET_IFNAME": "ens3",
                "GLOO_SOCKET_IFNAME": "ens1",
                "TP_SOCKET_IFNAME": "ens1",
            },
        )

    def test_auto_and_an_hca_name_leave_discovery_in_charge(self):
        loaded, caught = _load(self._multinode(ib_hca_devices="auto", ib_netdev="mlx5_0"))
        self.assertEqual(loaded.container.env, {})
        self.assertIn("server_params.ib_hca_devices (dropped)", caught[0])
        self.assertIn("server_params.ib_netdev (dropped)", caught[0])

    def test_a_single_node_run_never_read_the_device_keys(self):
        loaded, _ = _load(_old_config(ib_hca_devices=["mlx5_0"], ib_netdev="ens1"))
        self.assertEqual(loaded.container.env, {})

    def test_an_hca_string_that_is_not_auto_fails_naming_the_key(self):
        with self.assertRaisesRegex(ValueError, "ib_hca_devices"):
            _load(self._multinode(ib_hca_devices="mlx5_0"))

    def test_the_atom_block_has_no_env_or_device_keys(self):
        for name in ("env", "ib_hca_devices", "ib_netdev"):
            with self.subTest(name=name):
                with self.assertRaises(ConfigError):
                    _load(_new_config(atom={"driver": "vllm_atom", name: {} if name == "env" else "auto"}))


class TestLegacyLayout(unittest.TestCase):
    def test_a_flat_legacy_config_loads_with_one_warning_and_the_legacy_defaults(self):
        loaded, caught = _load(_legacy_config(), {CELL: {}})
        self.assertEqual(len(caught), 1)
        self.assertIn("Deprecated ATOM config layout", caught[0])
        self.assertEqual(loaded.atom.driver, "atom")
        self.assertEqual(loaded.atom.atom_args, ["-tp", "8"])
        self.assertEqual(loaded.container.env, {"AITER_FLAG": "1"})
        self.assertEqual(loaded.server_params.tp, 8)
        self.assertEqual(loaded.server_params.max_model_length, 8192)
        self.assertEqual(loaded.benchmark_params.num_prompts, 1000)
        self.assertEqual(loaded.benchmark_params.random_range_ratio, 0.8)
        self.assertEqual(loaded.timeouts.client_s, 120 + 50 * 60)
        self.assertFalse(loaded.atom.reuse_server_across_sweep)
        self.assertEqual(loaded.runs, [CELL])

    def _profiles_config(self, default="perf"):
        mtp = _legacy_body()
        mtp["roles"]["server"]["atom_args"] = ["-tp", "8", "--method", "mtp"]
        mtp["threshold_profile"] = "spec"
        config = {
            **{k: v for k, v in _legacy_config().items() if k in ("threshold_json", "paths", "model")},
            "schema_version": 2,
            "framework": "atom",
            "profiles": {"perf": _legacy_body(), "mtp3": mtp},
        }
        if default is not None:
            config["default_profile"] = default
        return config

    def test_a_profile_config_runs_its_default_profile_and_says_to_split_the_file(self):
        thresholds = {
            "profiles": {
                "perf": {CELL: {"failed": {"kind": "max", "value": 0}}},
                "spec": {CELL: {"failed": {"kind": "max", "value": 5}}},
            }
        }
        perf, caught = _load(self._profiles_config(), thresholds)
        self.assertEqual(len(caught), 1)
        self.assertIn("uses the default profile 'perf'", caught[0])
        self.assertIn("<stem>_<profile>.json", caught[0])
        self.assertEqual(perf.atom.atom_args, ["-tp", "8"])
        self.assertEqual(perf.thresholds.get(CELL)["failed"]["value"], 0)
        spec, _ = _load(self._profiles_config(default="mtp3"), thresholds)
        self.assertEqual(spec.atom.atom_args[-2:], ["--method", "mtp"])
        self.assertEqual(spec.thresholds.get(CELL)["failed"]["value"], 5)

    def test_a_profile_config_without_a_known_default_fails_naming_the_profiles(self):
        for default in (None, "x"):
            with self.subTest(default=default):
                with self.assertRaisesRegex(ValueError, r"not one of the profiles \(mtp3, perf\)"):
                    _load(self._profiles_config(default=default))

    def test_a_threshold_profile_file_selects_perf_for_a_flat_legacy_config(self):
        thresholds = {"profiles": {"perf": {CELL: {"failed": {"kind": "max", "value": 3}}}}}
        loaded, _ = _load(_legacy_config(), thresholds)
        self.assertEqual(loaded.thresholds.get(CELL)["failed"]["value"], 3)

    def test_a_legacy_sweep_block_becomes_sweeps_and_runs(self):
        config = _legacy_config()
        del config["sweeps"], config["runs"]
        config["sweep"] = {
            "sequence_combinations": [{"name": "short", "isl": 128, "osl": 32}],
            "runs": [{"combo": "short", "concurrency": 1}],
        }
        loaded, _ = _load(config, {CELL: {}})
        self.assertEqual(loaded.runs, [CELL])

    def test_the_legacy_vllm_driver_converts_with_todays_mapping(self):
        loaded, _ = _load(_legacy_config(driver="vllm"), {CELL: {}})
        self.assertEqual(loaded.atom.driver, "vllm_atom")

    def test_bench_extra_args_become_client_flags(self):
        loaded, _ = _load(_legacy_config(bench_extra_args="--use-chat-template --max-tokens 9"), {CELL: {}})
        self.assertEqual(loaded.benchmark_params.client_args, {"use_chat_template": True, "max_tokens": "9"})
        with self.assertRaisesRegex(ValueError, "params.bench_extra_args"):
            _load(_legacy_config(bench_extra_args="positional"), {CELL: {}})

    def test_a_legacy_only_param_loads_only_at_the_value_every_run_used(self):
        loaded, _ = _load(_legacy_config(base_url="http://0.0.0.0", result_filename="results"), {CELL: {}})
        self.assertEqual(loaded.atom.driver, "atom")
        for name, value in (("base_url", "http://10.0.0.1"), ("percentile_metrics", "ttft"), ("bogus", "1")):
            with self.subTest(param=name):
                with self.assertRaisesRegex(ValueError, f"params.{name}"):
                    _load(_legacy_config(**{name: value}), {CELL: {}})


if __name__ == "__main__":
    unittest.main()
