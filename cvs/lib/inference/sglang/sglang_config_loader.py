'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

SGLang config model and loader.

`SglangConfig` is the shared `InferenceVariantConfig` plus the `sglang` block
and the checks only SGLang needs. `load_variant` loads a config through the
shared inference load path for the mode its test module runs, with SGLang's
old-key rules below, so a 0.3.x config and its threshold file still load with
one warning. The job controllers read the validated config directly.
'''

import math
import re
import shlex
from copy import deepcopy

from pydantic import Field, PositiveFloat, PrivateAttr, create_model, model_validator
from typing import Optional

from cvs.lib.inference.sglang.sglang_common import (
    CLIENT_FIRST_WAIT_S,
    CLIENT_POLL_INTERVAL_S,
    assign_disagg_pd_roles,
    _is_sglang_latency_metric,
    DEFAULT_SGLANG_DECODE_COORD_PORT,
    DEFAULT_SGLANG_DECODE_SERV_PORT,
    DEFAULT_SGLANG_DIST_INIT_PORT,
    DEFAULT_SGLANG_PREFILL_COORD_PORT,
    DEFAULT_SGLANG_PREFILL_SERV_PORT,
    DEFAULT_SGLANG_SERVE_PORT,
    LM_EVAL_SPECS,
    WIDE_EP_FLAG,
    WIDE_EP_ONLY_KEYS,
    long_context_requested,
    resolve_distributed_execution_hosts,
    resolve_single_execution_hosts,
    validate_wide_ep_layout,
    wide_ep_enabled,
)
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.inference.utils.serving_flags import merged_container, refuse_false
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    OldKey,
    _Forbid,
    check_kv_transfer_backend,
    check_not_implemented,
    fill_info_specs,
    not_implemented_names,
    old_timeout_rule,
    parse_cell_key,
    resolve_old_keys,
)

MODES = ("single", "distributed", "disaggregated")

# Shared fields SGLang does not run yet, in the order the error names them, with
# the modes that run each one anyway.
_NOT_IMPLEMENTED_FIELDS = (
    ("server_params.dp", ("distributed",)),
    ("server_params.ep", ("distributed",)),
    ("server_params.prefill_nnodes", ()),
    ("server_params.prefill_engine_args", ("disaggregated",)),
    ("server_params.decode_engine_args", ("disaggregated",)),
    ("server_params.kv_transfer_backend", ("disaggregated",)),
    ("benchmark_params.seed", ()),
    ("benchmark_params.request_rate", ()),
    ("benchmark_params.burstiness", ()),
    ("benchmark_params.random_prefix_len", ()),
    ("benchmark_params.tokenizer_mode", ()),
    ("benchmark_params.client_args", ()),
    ("benchmark_params.scaling_baseline_output_throughput", ()),
    ("accuracy.custom_eval", ("disaggregated",)),
    ("accuracy.quant_parity", ()),
    ("accuracy.mtp_quality", ()),
)
# A config's accuracy.custom_eval entries run only in disaggregated mode (above), but a threshold
# file's custom_eval bars load in every mode, because one file serves every mode.
_NOT_IMPLEMENTED_THRESHOLD_SECTIONS = ("quant_parity", "mtp_quality")
# The lm-eval task fields SGLang's lm-eval command passes on.
_LM_EVAL_FIELDS = frozenset(
    {
        "id",
        "tasks",
        "task",
        "lm_eval_model",
        "extra_model_args",
        "num_concurrent",
        "num_fewshot",
        "batch_size",
        "limit",
        "exec_timeout_sec",
    }
)
# sglang.bench_serving before v0.5.8 prints no P90 or P99 E2E line and before v0.5.14 no
# P95 one, so filling them would fail every cell on those images; a written spec still gates.
_UNFILLED_METRICS = frozenset({"p90_e2el_ms", "p95_e2el_ms", "p99_e2el_ms"})
_NIAH_SETTINGS = ("num_prompts", "seed", "enable_thinking")
# The prefill flags SGLang's disaggregated controller reads; any other role flag is not run yet.
_LONG_CONTEXT_FLAGS = ("chunked_prefill_size", "max_prefill_tokens")
_BACKEND_FLAG = "disaggregation_transfer_backend"
# SGLang's own backend when a 0.3.x config names none.
_OLD_DEFAULT_BACKEND = "mooncake"
# The controllers read these once per run, so a sweeps entry can't set them; where each one goes instead.
_CONFIG_WIDE_SETTINGS = {
    "model_num_params": "sglang.model_num_params (benchmark_params.model_num_params in a 0.3.0 config)",
    "peak_gpu_tflops": "sglang.peak_gpu_tflops (benchmark_params.peak_gpu_tflops in a 0.3.0 config)",
    "enforce_thresholds": "the top-level enforce_thresholds",
}


SglangBlock = create_model(
    "SglangBlock",
    __base__=_Forbid,
    # MFU inputs; unset, the controllers use 70e9 parameters and 1300 TFLOPS.
    model_num_params=(Optional[PositiveFloat], None),
    peak_gpu_tflops=(Optional[PositiveFloat], None),
)


def _gated_kinds(config):
    """Perf and accuracy specs whose kind SGLang can't gate, as two lists.

    Perf direction comes from the metric name, and a perf spec may also be ``info``;
    accuracy bars are minimums.
    """
    perf = []
    for cell_key, cell in config.thresholds.cells.items():
        for metric, spec in cell.items():
            if spec.kind not in ("info", "max" if _is_sglang_latency_metric(metric) else "min"):
                perf.append(f"thresholds {cell_key}.{metric}")
    accuracy = []
    for section in ("lm_eval", "custom_eval"):
        for entry_id, cell in getattr(config.thresholds.accuracy, section).items():
            accuracy.extend(
                f"thresholds accuracy.{section}.{entry_id}.{m}" for m, spec in cell.items() if spec.kind != "min"
            )
    return perf, accuracy


def _check_sglang(self):
    refuse_false(self.server_params.engine_args, "server_params.engine_args")
    if self.server_params.max_model_length is not None and "context_length" in self.server_params.engine_args:
        raise ValueError("set the context length once: server_params.max_model_length or engine_args.context_length")
    perf, accuracy = _gated_kinds(self)
    problems = []
    if perf:
        problems.append(
            "SGLang gates latency metrics as max and every other metric as min, or records them as info; "
            f"these specs set another kind: {', '.join(perf)}"
        )
    if accuracy:
        problems.append(f"SGLang accuracy bars take kind min; these specs set another kind: {', '.join(accuracy)}")
    if problems:
        raise ValueError("; ".join(problems))
    unscored = [
        f"accuracy.lm_eval.{task_id}.{LM_EVAL_SPECS[task_id]['default_metric_key']}"
        for task_id, cell in self.thresholds.accuracy.lm_eval.items()
        if cell and task_id in LM_EVAL_SPECS and LM_EVAL_SPECS[task_id]["default_metric_key"] not in cell
    ]
    if unscored:
        raise ValueError(f"SGLang scores each lm-eval task by one key; set {', '.join(unscored)}")
    for key, overrides in self.sweeps.items():
        for name, home in _CONFIG_WIDE_SETTINGS.items():
            if name in overrides:
                raise ValueError(
                    f"sweeps.{key} sets {name}, which applies to every cell; remove it here and set {home}"
                )
    if self.threshold_json:
        missing = [key for key in self.runs if key not in self.thresholds.cells]
        if missing:
            raise ValueError(f"runs missing from the threshold file: {missing}")
    return self


def _not_implemented(config, mode):
    names = not_implemented_names(
        config,
        fields=[name for name, modes in _NOT_IMPLEMENTED_FIELDS if mode not in modes],
        metrics={metric for key in config.runs for metric in config.thresholds.cells.get(key, {})}
        - reported_metrics(mode),
        threshold_sections=list(_NOT_IMPLEMENTED_THRESHOLD_SECTIONS),
    )
    for index, task in enumerate(config.accuracy.lm_eval.tasks):
        names.extend(
            f"accuracy.lm_eval.tasks.{index}.{field}" for field in sorted(task.model_fields_set - _LM_EVAL_FIELDS)
        )
    if mode == "disaggregated":
        names.extend(_role_flags_not_implemented(config.server_params))
    return names


def _check_node_count(config, mode):
    nnodes = config.server_params.nnodes or 1
    if mode == "single" and nnodes > 1:
        raise ValueError("single-node SGLang runs on one host; set server_params.nnodes to 1")
    if mode == "distributed" and nnodes < 2:
        raise ValueError("distributed SGLang requires server_params.nnodes >= 2")
    if mode == "disaggregated":
        if nnodes < 2:
            raise ValueError("disaggregated SGLang requires server_params.nnodes >= 2")
        if nnodes % 2:
            raise ValueError("disaggregated SGLang requires an even server_params.nnodes so prefill and decode match")


def _long_context_on(config):
    """Long-context mode, which a NIAH entry or a long-context prefill flag turns on."""
    prefill = config.server_params.prefill_engine_args
    return bool(config.accuracy.custom_eval) or any(name in prefill for name in _LONG_CONTEXT_FLAGS)


def _whole(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _role_flags_not_implemented(server):
    names = [
        f"server_params.prefill_engine_args.{name}"
        for name in server.prefill_engine_args
        if name not in _LONG_CONTEXT_FLAGS
    ]
    names.extend(f"server_params.decode_engine_args.{name}" for name in server.decode_engine_args)
    return names


def _check_disaggregated(config):
    server = config.server_params
    check_kv_transfer_backend(server)
    if _BACKEND_FLAG in server.engine_args:
        raise ValueError(f"engine_args cannot set {_BACKEND_FLAG}; set server_params.kv_transfer_backend")
    for name in _LONG_CONTEXT_FLAGS:
        if name not in server.prefill_engine_args:
            continue
        value = server.prefill_engine_args[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"server_params.prefill_engine_args.{name} must be a positive integer")
    if _long_context_on(config) and "chunked_prefill_size" not in server.prefill_engine_args:
        # The disaggregated controller defaults the context length to 131072.
        raise ValueError(
            "SGLang long-context runs and NIAH need server_params.prefill_engine_args.chunked_prefill_size"
        )


def _mode_check(mode):
    def check(self):
        check_not_implemented("SGLang", _not_implemented(self, mode))
        _check_node_count(self, mode)
        server = self.server_params
        if server.ep:
            if server.dp != server.tp:
                raise ValueError("SGLang wide expert parallelism needs server_params.dp equal to server_params.tp")
            validate_wide_ep_layout(server)
        elif server.dp != 1:
            raise ValueError("SGLang runs server_params.dp above 1 only with server_params.ep true")
        if mode == "disaggregated":
            _check_disaggregated(self)
        settings = {tuple(getattr(entry, name) for name in _NIAH_SETTINGS) for entry in self.accuracy.custom_eval}
        if len(settings) > 1:
            raise ValueError(f"SGLang runs every NIAH entry with one {', '.join(_NIAH_SETTINGS)}; set them alike")
        return self

    return check


class _SglangVariant(InferenceVariantConfig):
    _mode = PrivateAttr(default="")
    _hosts = PrivateAttr(default_factory=list)
    _gpu_type = PrivateAttr(default=None)

    @property
    def mode(self):
        return self._mode

    @property
    def hosts(self):
        """The cluster hosts this mode runs on, in ``node_dict`` order; empty without a ``node_dict``."""
        return list(self._hosts)

    @property
    def long_context_active(self):
        """True when the servers take the long-context flags; NIAH runs need them too."""
        return _long_context_on(self)

    def lm_eval_settings(self, task_id):
        """The settings dict ``LmEvalBenchmark.prepare`` reads for one lm-eval task, with its threshold.

        A threshold with no task of that id runs lm-eval with its defaults.
        """
        task = {task.id: task for task in self.accuracy.lm_eval.tasks}.get(task_id)
        settings = {}
        if task is not None:
            settings = {
                field: _whole(getattr(task, field))
                for field in sorted(task.model_fields_set & _LM_EVAL_FIELDS - {"id", "task", "tasks"})
            }
            settings["tasks"] = ",".join(task.task_names())
        specs = self.lm_eval_thresholds(task_id)
        if specs:
            task_name = task_id.removeprefix("lm_eval_")
            settings["expected_results"] = {task_name: flat_expected_from_specs(specs)}
            settings["expected_kinds"] = {task_name: expected_kinds_from_specs(specs)}
        return settings

    @property
    def gpu_arch(self):
        return self._gpu_type or "\u2014"

    def bind_gpu_type(self, gpu_type):
        self._gpu_type = gpu_type

    def cell_key(self, isl, osl, concurrency, **_unused):
        return f"ISL={isl},OSL={osl},TP={self.server_params.tp},PP={self.server_params.pp},CONC={concurrency}"


SglangConfig = create_model(
    "SglangConfig",
    __base__=_SglangVariant,
    __validators__={"_check_sglang": model_validator(mode="after")(_check_sglang)},
    sglang=(SglangBlock, Field(default_factory=SglangBlock)),
)

_MODE_MODELS = {
    mode: create_model(
        f"SglangConfig{mode.title()}",
        __base__=SglangConfig,
        __validators__={"_check_mode": model_validator(mode="after")(_mode_check(mode))},
    )
    for mode in MODES
}


# ---------- old SGLang keys ----------

_OLD_KEYS = {
    "server_params.tensor_parallelism": "server_params.tp",
    "server_params.pipeline_parallelism": "server_params.pp",
    "benchmark_params.model_num_params": "sglang.model_num_params",
    "benchmark_params.peak_gpu_tflops": "sglang.peak_gpu_tflops",
    "gpu_name": OLD_KEY_DROPPED,
    "sglang_cli": OLD_KEY_DROPPED,
    # The test module picks the mode.
    "topology": OLD_KEY_DROPPED,
    "server_params.prefill_policy": OLD_KEY_DROPPED,
    "server_params.decode_policy": OLD_KEY_DROPPED,
    "server_params.max_concurrency": OLD_KEY_DROPPED,
    "server_params.tokenizer_mode": OLD_KEY_DROPPED,
}
# Old top-level keys that drop at the values SGLang 0.3.x accepted and fail at any other.
_OLD_TOP_LEVEL_VALUES = {"framework": ("sglang", "sglang_single"), "schema_version": ("1",)}
# Old keys that drop at the one value SGLang runs and fail at any other.
_OLD_FIXED_VALUES = (
    ("server_params", "backend", "sglang"),
    ("benchmark_params", "backend", "sglang"),
    ("benchmark_params", "data_set_name", "random"),
    ("server_params", "prefill_serv_port", DEFAULT_SGLANG_PREFILL_SERV_PORT),
    ("server_params", "decode_serv_port", DEFAULT_SGLANG_DECODE_SERV_PORT),
    ("server_params", "prefill_coordinator_port", DEFAULT_SGLANG_PREFILL_COORD_PORT),
    ("server_params", "decode_coordinator_port", DEFAULT_SGLANG_DECODE_COORD_PORT),
)
# Old server keys that become native flags in engine_args.
_OLD_FLAG_KEYS = (("memory_fraction", "mem_fraction_static"), ("log_level", "log_level"))
_OLD_CLIENT_WAITS = (
    ("server_params", "inference_poll_iterations", 16),
    ("server_params", "inference_poll_total_timeout_sec", 3600),
)
_HF_TOKEN_NAMES = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})
_OLD_THRESHOLD_KINDS = {"max_ms": "max", "min_tok_s": "min"}
_OLD_UNSUPPORTED_KINDS = frozenset({"within", "min_ratio"})
_OLD_METRIC_NAMES = {
    "output_throughput_per_sec": "output_throughput",
    "request_throughput_per_sec": "request_throughput",
    "output_throughput_per_gpu_per_sec": "output_throughput_per_gpu",
    "goodput": "success_rate",
    **{f"{stat}_e2e_latency_ms": f"{stat}_e2el_ms" for stat in ("mean", "median", "p90", "p95", "p99")},
}
_OLD_NIAH_DEFAULTS = {"request_timeout_sec": 7200, "exec_timeout_sec": 21600}
_OLD_TOLERANCE = 0.05
_OLD_NIAH_PROMPTS = 16
_FLAG_RE = re.compile(r"^--[a-z][a-z0-9-]*$")
ACC_CELL_RE = re.compile(r"^ACC_ISL=(?P<isl>\d+),OSL=(?P<osl>\d+)$")
_BENCH_PREFIX = "BENCH="


def _section(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _server(config):
    return _section(config, "server_params")


def _is_old_config(config):
    return "tensor_parallelism" in _server(config)


def _refuse_pre_030(raw, config_path):
    marker = None
    if "benchmark_params" in raw:
        marker = next((key for key in ("config", "container_image") if key in raw), None)
    if marker is None and not _is_old_config(raw):
        marker = next(
            (
                f"server_params.{key}"
                for key in ("benchmark_serv_node", "proxy_router_serv_port")
                if key in _server(raw)
            ),
            None,
        )
    if marker is not None:
        raise ValueError(
            f"{config_path} is an SGLang config older than 0.3.0 (it sets {marker}), which is no longer supported; "
            "rewrite it from a shipped sample config"
        )


def _old_number(value, kind, where):
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number") from None


def _old_count(value, where):
    """An old positive whole-number value, written as a number or as its text."""
    whole = ValueError(f"{where} must be a positive whole number")
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise whole
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            _old_number(value, float, where)
            raise whole from None
    number = _old_number(value, int, where)
    if number < 1:
        raise whole
    return number


def _same_value(value, expected):
    return str(value).strip() == str(expected)


def _fixed_value_rule(config):
    rows = {}
    for key, accepted in _OLD_TOP_LEVEL_VALUES.items():
        if key in config:
            same = any(_same_value(config[key], value) for value in accepted)
            rows[key] = OLD_KEY_DROPPED if same else OLD_KEY_UNMAPPED
    for section, key, expected in _OLD_FIXED_VALUES:
        values = _section(config, section)
        if key in values:
            rows[f"{section}.{key}"] = OLD_KEY_DROPPED if _same_value(values[key], expected) else OLD_KEY_UNMAPPED
    return rows


def _port_rule(config):
    """``serve_port`` and ``dist_init_port``, with SGLang's own defaults for an old config that leaves them out."""
    if not _is_old_config(config):
        return {}
    server = _server(config)
    rows = {}
    # The router serves on proxy_router_serv_port when set, else serve_port.
    if "proxy_router_serv_port" in server:
        rows["server_params.proxy_router_serv_port"] = OldKey("server_params.port")
        if "serve_port" in server:
            rows["server_params.serve_port"] = OLD_KEY_DROPPED
    if "benchmark_serv_node" in server:
        rows["server_params.benchmark_serv_node"] = OLD_KEY_DROPPED
    for old, new, default in (
        ("serve_port", "port", DEFAULT_SGLANG_SERVE_PORT),
        ("dist_init_port", "master_port", DEFAULT_SGLANG_DIST_INIT_PORT),
    ):
        if old in server:
            rows.setdefault(f"server_params.{old}", OldKey(f"server_params.{new}"))
        elif new not in server and not (new == "port" and "proxy_router_serv_port" in server):
            rows[f"server_params.{old}"] = OldKey(f"server_params.{new}", value=int(default))
    if "proxy_router_port" in server:
        serve_port = server.get("proxy_router_serv_port", server.get("serve_port", DEFAULT_SGLANG_SERVE_PORT))
        same = _same_value(server["proxy_router_port"], str(serve_port).strip())
        rows["server_params.proxy_router_port"] = OLD_KEY_DROPPED if same else OLD_KEY_UNMAPPED
    return rows


def _flag_value(value):
    """A flag's text as a number when the number writes back as the same text, else the text."""
    if not isinstance(value, str):
        return value
    for kind in (int, float):
        try:
            number = kind(value)
        except ValueError:
            continue
        if str(number) == value:
            return number
    return value


def _parse_add_flags(raw):
    """Map ``add_flags`` to snake_case flags, reading the entries as one list of shell words.

    The controllers wrote each entry into a bash script as is, so a value
    is a shell word: quotes group it, and a flag's values may follow it in the next entry.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("server_params.add_flags must be a list of strings")
    try:
        tokens = shlex.split(" ".join(str(entry) for entry in entries))
    except ValueError:
        raise ValueError("server_params.add_flags has an unmatched quote") from None
    flags = {}
    name = None
    for token in tokens:
        if token.startswith("--"):
            name, equals, value = token.partition("=")
            if not _FLAG_RE.fullmatch(name):
                raise ValueError(
                    "server_params.add_flags entries must start with a --lowercase-flag; move this one to engine_args"
                )
            key = name[2:].replace("-", "_")
            if key in flags:
                raise ValueError(f"server_params.add_flags sets --{name[2:]} twice")
            flags[key] = [value] if equals else []
        elif name is None:
            raise ValueError("server_params.add_flags entries must start with a --lowercase-flag")
        else:
            flags[name[2:].replace("-", "_")].append(token)
    return {
        key: True if not values else _flag_value(values[0]) if len(values) == 1 else [_flag_value(v) for v in values]
        for key, values in flags.items()
    }


def _engine_args_rule(mode):
    """Move ``add_flags`` and the old server flag keys into one ``engine_args`` map.

    In disaggregated mode the backend flag moves to ``kv_transfer_backend`` instead (``_backend_rule``).
    """

    def rule(config):
        server = _server(config)
        moved = dict(_parse_add_flags(server["add_flags"])) if "add_flags" in server else {}
        if mode == "disaggregated":
            moved.pop(_BACKEND_FLAG, None)
        return _engine_args_rows(server, moved)

    return rule


def _engine_args_rows(server, moved):
    old_keys = [key for key, _flag in _OLD_FLAG_KEYS if key in server]
    flag_keys = list(_OLD_FLAG_KEYS)
    if "deepep_mode" in server and _wide_ep_on(server):
        old_keys.append("deepep_mode")
        flag_keys.append(("deepep_mode", "deepep_mode"))
    for key, flag in flag_keys:
        if key not in server:
            continue
        if flag in moved and not _same_value(moved[flag], str(server[key]).strip()):
            raise ValueError(
                f"Conflicting SGLang config options: server_params.{key} and server_params.add_flags "
                f"--{flag.replace('_', '-')} must have the same value when both are provided"
            )
        moved[flag] = _flag_value(server[key])
    if "add_flags" not in server and not old_keys:
        return {}
    row = OldKey("server_params.engine_args", value={**_section(server, "engine_args"), **moved}, conflict="replace")
    rows = {f"server_params.{key}": row for key in old_keys}
    if "add_flags" in server:
        rows["server_params.add_flags"] = row
    return rows


def _wide_ep_on(server):
    try:
        return wide_ep_enabled(server)
    except ValueError:
        raise ValueError(f"server_params.{WIDE_EP_FLAG} must be true or false") from None


def _wide_ep_rule(config):
    server = _server(config)
    rows = {}
    if WIDE_EP_FLAG not in server:
        rows.update({f"server_params.{key}": OLD_KEY_DROPPED for key in WIDE_EP_ONLY_KEYS if key in server})
        return rows
    if not _wide_ep_on(server):
        rows[f"server_params.{WIDE_EP_FLAG}"] = OLD_KEY_DROPPED
        rows.update({f"server_params.{key}": OLD_KEY_DROPPED for key in WIDE_EP_ONLY_KEYS if key in server})
        return rows
    rows[f"server_params.{WIDE_EP_FLAG}"] = OldKey("server_params.ep", value=True)
    tp = server.get("tensor_parallelism", server.get("tp"))
    for key, new in (("expert_parallelism", OLD_KEY_DROPPED), ("attn_data_parallelism", "server_params.dp")):
        if key not in server:
            raise ValueError(f"sglang_distributed with {WIDE_EP_FLAG} requires {key}")
        if not _same_value(server[key], str(tp).strip()):
            raise ValueError(f"server_params.{key} must equal tensor_parallelism with {WIDE_EP_FLAG}")
        rows[f"server_params.{key}"] = new
    return rows


def _backend_rule(mode):
    """A 0.3.x disaggregated config keeps the backend its flags name, or SGLang's own default."""

    def rule(config):
        server = _server(config)
        if mode != "disaggregated" or not (_is_old_config(config) or "add_flags" in server):
            return {}
        backend = _parse_add_flags(server["add_flags"]).get(_BACKEND_FLAG) if "add_flags" in server else None
        if backend is None and "kv_transfer_backend" in server:
            return {}
        row = OldKey("server_params.kv_transfer_backend", value=_OLD_DEFAULT_BACKEND if backend is None else backend)
        return {f"server_params.add_flags.{_BACKEND_FLAG}": row}

    return rule


def _long_context_rule(mode):
    """The long-context keys move only with ``lng_ctx_activate`` true; otherwise they drop.

    The two chunking keys are prefill flags in disaggregated mode and plain flags otherwise.
    """
    flags = "server_params.prefill_engine_args" if mode == "disaggregated" else "server_params.engine_args"
    # engine_args may already hold add_flags' copy, which the old long-context value beat on main.
    conflict = "fail" if mode == "disaggregated" else "replace"

    def rule(config):
        server = _server(config)
        active = long_context_requested(server.get("lng_ctx_activate"))
        rows = {"server_params.lng_ctx_activate": OLD_KEY_DROPPED} if "lng_ctx_activate" in server else {}
        if "context_length" in server:
            rows["server_params.context_length"] = "server_params.max_model_length" if active else OLD_KEY_DROPPED
        moved = [key for key in _LONG_CONTEXT_FLAGS if key in server]
        for key in moved:
            # 0.3.x left out a blank max_prefill_tokens.
            blank = key == "max_prefill_tokens" and server[key] in (None, "")
            rows[f"server_params.{key}"] = (
                OldKey(f"{flags}.{key}", value=_old_count(server[key], f"server_params.{key}"), conflict=conflict)
                if active and not blank
                else OLD_KEY_DROPPED
            )
        if active and moved and mode != "disaggregated":
            # These keys become plain engine_args here, which no model check reads.
            needed = []
            if server.get("context_length") in (None, "") and server.get("max_model_length") is None:
                needed.append("server_params.max_model_length")
            if "chunked_prefill_size" not in server:
                needed.append("server_params.chunked_prefill_size")
            if needed:
                raise ValueError(f"SGLang long-context runs and NIAH need {', '.join(needed)}")
        return rows

    return rule


def _container_env_rule(config):
    runtime = _section(_section(config, "container"), "runtime")
    args = _section(runtime, "args")
    if "env" not in args:
        return {}
    env = {}
    for key, value in _section(args, "env").items():
        if key == "ADD_EXPORT_ENV":
            for line in value if isinstance(value, list) else [value]:
                line = str(line).strip().removeprefix("export ").strip()
                if "=" in line:
                    name, _, setting = line.partition("=")
                    env[name.strip()] = setting.strip()
        elif value is not None and not isinstance(value, (list, dict)):
            env[key] = str(value)
    # The token is read from paths.hf_token_file inside the container.
    tokens = [name for name in env if name.upper() in _HF_TOKEN_NAMES]
    for name in tokens:
        env.pop(name)
    rows = {("container", "runtime", "args", "env"): OldKey("container.env", value=env)}
    for name in tokens:
        if name in _section(args, "env"):
            rows[("container", "runtime", "args", "env", name)] = OLD_KEY_DROPPED
    return rows


def _client_s(iterations, total):
    """Seconds the old poll keys gave the client: the first wait plus 90 s per poll they allowed."""
    polls = min(iterations, math.ceil(max(total, 0) / CLIENT_POLL_INTERVAL_S) + 1)
    return CLIENT_FIRST_WAIT_S + CLIENT_POLL_INTERVAL_S * max(polls, 0)


def _lm_eval_tasks_rule(config):
    tasks = _section(config, "accuracy").get("tasks")
    if not isinstance(tasks, list):
        return {}
    converted = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            converted.append(task)
            continue
        task = {key: value for key, value in task.items() if key not in ("backend", "label")}
        if "pip_install" in task and not bool(task.pop("pip_install")):
            raise ValueError(
                f"Unsupported SGLang config options: accuracy.tasks.{index}.pip_install; "
                "SGLang's lm-eval stage always installs lm-eval"
            )
        if "tasks" not in task and "task" not in task and isinstance(task.get("id"), str):
            task["tasks"] = task["id"].removeprefix("lm_eval_")
        if "tolerance_frac" in task:
            if (
                _old_number(task.pop("tolerance_frac"), float, f"accuracy.tasks.{index}.tolerance_frac")
                != _OLD_TOLERANCE
            ):
                raise ValueError(
                    f"Unsupported SGLang config options: accuracy.tasks.{index}.tolerance_frac; "
                    "SGLang's lm-eval check keeps its 5% band"
                )
        converted.append(task)
    return {"accuracy.tasks": OldKey("accuracy.lm_eval.tasks", value=converted)}


def _perf_metric_name(metric):
    return _OLD_METRIC_NAMES.get(metric, metric)


def _lm_eval_metric_name(task_id):
    """Old lm-eval keys, ``<metric>,<filter>``, to ``<task>.<metric>__<filter>`` for the task ``task_id`` runs."""
    task = task_id.removeprefix("lm_eval_")

    def name(metric):
        return f"{task}.{metric}".replace(",", "__") if "," in metric else metric

    return name


def _new_metric_name(cell_key, cell, metric, rename):
    new = rename(metric)
    if new != metric and new in cell:
        raise ValueError(f"thresholds {cell_key} sets both {metric} and {new}; keep {new}")
    return new


def _converted_specs(cell, fold=None, rename=None, cell_key=""):
    specs = {}
    for metric, spec in cell.items():
        if not isinstance(spec, dict):
            specs[metric] = spec
            continue
        spec = dict(spec)
        if spec.get("kind") in _OLD_THRESHOLD_KINDS:
            spec["kind"] = _OLD_THRESHOLD_KINDS[spec["kind"]]
        if isinstance(spec.get("value"), str):
            spec["value"] = _old_number(spec["value"], float, f"threshold {metric} value")
        if fold is not None and metric == "pass_rate" and isinstance(spec.get("value"), (int, float)):
            spec["value"] = fold(spec["value"])
        specs[metric if rename is None else _new_metric_name(cell_key, cell, metric, rename)] = spec
    return specs


def _threshold_cells(config):
    return {
        key: cell
        for key, cell in _section(config, "thresholds").items()
        if key != "accuracy" and isinstance(cell, dict)
    }


def _perf_cell_keys(config):
    """Every perf threshold cell key, by ISL, OSL and CONC."""
    keys = []
    for key in _threshold_cells(config):
        try:
            axes = parse_cell_key(key)
        except ValueError:
            continue
        keys.append((axes["isl"], axes["osl"], axes["concurrency"], key))
    return [key for *_axes, key in sorted(keys, key=lambda item: item[:3])]


def _shape(key):
    axes = parse_cell_key(key)
    return axes["isl"], axes["osl"], axes["concurrency"]


def _shape_matches(keys, key):
    shape = _shape(key)
    matches = []
    for other in keys:
        try:
            if _shape(other) == shape:
                matches.append(other)
        except ValueError:
            continue
    return matches


def _old_run_pairs(config):
    """Each run as ``(key as written, key with the server's TP and PP)``.

    The runs are ``sweep.runs``, or every perf threshold cell when it names none,
    taking the cell keyed with the server's TP and PP where a file shared by
    several configs holds one cell per parallelism. The server runs every cell
    with its own parallelism, so a written key's TP and PP are only labels.
    """
    sweep = _section(config, "sweep")
    named = []
    for run in sweep.get("runs") or []:
        combo = run.get("combo") if isinstance(run, dict) else run
        named.append(str(combo or "").strip())
    server = _server(config)
    tp = str(server.get("tensor_parallelism", server.get("tp", ""))).strip()
    pp = str(server.get("pipeline_parallelism", server.get("pp", 1))).strip()
    pairs = []
    for key in named or _perf_cell_keys(config):
        try:
            axes = parse_cell_key(key)
        except ValueError:
            pairs.append((key, key))
            continue
        pairs.append((key, f"ISL={axes['isl']},OSL={axes['osl']},TP={tp},PP={pp},CONC={axes['concurrency']}"))
    collapsed = {}
    for source, run in pairs:
        collapsed.setdefault(run, []).append(source)
    if not named:
        pairs = [(source, run) for source, run in pairs if source == run or run not in collapsed[run]]
        collapsed = {run: [source for source, other in pairs if other == run] for run in collapsed}
    repeated = {run: sources for run, sources in collapsed.items() if len(sources) > 1}
    if repeated:
        run, sources = next(iter(repeated.items()))
        raise ValueError(f"SGLang runs {sources} all run as {run} with this server's TP and PP; keep one")
    return pairs


def _old_runs(config):
    return [run for _source, run in _old_run_pairs(config)]


def _threshold_rule(config):
    """``BENCH=`` cells, and a shape-matched cell for each run that lacks its own."""
    rows = {}
    cells = _threshold_cells(config)
    for key, cell in cells.items():
        if key.startswith(_BENCH_PREFIX):
            task_id = key[len(_BENCH_PREFIX) :]
            specs = _converted_specs(cell, rename=_lm_eval_metric_name(task_id), cell_key=key)
            rows[("thresholds", key)] = OldKey(("thresholds", "accuracy", "lm_eval", task_id), value=specs)
    if isinstance(config.get("runs"), list):
        pairs = [(run, run) for run in config["runs"]]
    else:
        pairs = _old_run_pairs(config)
    for source, run in pairs:
        if run in cells:
            continue
        if source in cells:
            rows[("thresholds", run)] = OldKey(("thresholds", run), value=_converted_specs(cells[source]))
            continue
        try:
            matches = _shape_matches(cells, run)
        except ValueError:
            continue
        if len(matches) > 1:
            raise ValueError(f"SGLang run {run} matches threshold cells {matches}; add a cell with this exact key")
        if matches:
            rows[("thresholds", run)] = OldKey(("thresholds", run), value=_converted_specs(cells[matches[0]]))
    return rows


def _runs_rule(config):
    """``sweep.runs`` becomes ``runs``; a run without a ``sweeps`` entry takes its one shape match's."""
    if "runs" in config or not (_is_old_config(config) or "sweep" in config):
        return {}
    runs = _old_runs(config)
    rows = {"sweep": OldKey("runs", value=runs)}
    sweeps = _section(config, "sweeps")
    server = _server(config)
    parallel = (
        str(server.get("tensor_parallelism", server.get("tp", ""))).strip(),
        str(server.get("pipeline_parallelism", server.get("pp", 1))).strip(),
    )
    for source, run in _old_run_pairs(config):
        if run in sweeps:
            continue
        if source in sweeps:
            rows[("sweeps", run)] = OldKey(("sweeps", run), value=dict(sweeps[source]))
            continue
        try:
            matches = _shape_matches(sweeps, run)
        except ValueError:
            continue
        if len(matches) > 1:
            raise ValueError(f"SGLang run {run} matches sweeps entries {matches}; add an entry with this exact key")
        rows[("sweeps", run)] = OldKey(("sweeps", run), value=dict(sweeps[matches[0]]) if matches else {})
    for key in sweeps:
        if key in runs or key.startswith("_"):
            continue
        try:
            axes = parse_cell_key(key)
        except ValueError:
            continue
        if (str(axes["tp"]), str(axes["pp"])) != parallel:
            rows[("sweeps", key)] = OLD_KEY_DROPPED
    return rows


_NIAH_ID_RE = re.compile(r"^niah_isl([0-9]+)_osl([0-9]+)$")


def _niah_rule(mode):
    """NIAH runs only in disaggregated mode with ``lng_ctx_activate`` true; otherwise its keys drop."""

    def rule(config):
        niah = config.get("long_ctx_niah")
        acc_cells = {key: cell for key, cell in _threshold_cells(config).items() if ACC_CELL_RE.fullmatch(key)}
        used = mode == "disaggregated" and long_context_requested(_server(config).get("lng_ctx_activate"))
        # A 0.3.0 config can read a new-shape threshold file, such as a shipped one.
        bars = _section(_section(_section(config, "thresholds"), "accuracy"), "custom_eval")
        if niah is None and not acc_cells and not (used and bars):
            return {}
        if not used:
            rows = {("thresholds", key): OLD_KEY_DROPPED for key in acc_cells}
            if niah is not None:
                rows["long_ctx_niah"] = OLD_KEY_DROPPED
            return rows
        niah = niah if isinstance(niah, dict) else {}
        unknown = sorted(set(niah) - {*_NIAH_SETTINGS, *_OLD_NIAH_DEFAULTS, "tolerance_frac", "local_files_only"})
        # The probe read bool(local_files_only), so any value but false, 0 or null set it.
        if niah.get("local_files_only"):
            unknown.append("local_files_only")
        off_default = [
            key
            for key, default in _OLD_NIAH_DEFAULTS.items()
            if key in niah and _old_number(niah[key], int, f"long_ctx_niah.{key}") != default
        ]
        if unknown or off_default:
            names = ", ".join(f"long_ctx_niah.{key}" for key in unknown + off_default)
            raise ValueError(f"Unsupported SGLang config options: {names}; they have no place in the new format")
        tolerance = _old_number(niah.get("tolerance_frac", _OLD_TOLERANCE), float, "long_ctx_niah.tolerance_frac")
        fold = None if tolerance == _OLD_TOLERANCE else (lambda value: value * (1 - tolerance) / (1 - _OLD_TOLERANCE))
        settings = {"num_prompts": niah.get("num_prompts", _OLD_NIAH_PROMPTS)}
        if "seed" in niah:
            settings["seed"] = niah["seed"]
        if niah.get("enable_thinking") is not None:
            settings["enable_thinking"] = _old_bool(niah["enable_thinking"], "long_ctx_niah.enable_thinking")
        entries = []
        rows = {}
        for key, cell in sorted(acc_cells.items(), key=lambda item: int(ACC_CELL_RE.fullmatch(item[0]).group(1))):
            isl, osl = ACC_CELL_RE.fullmatch(key).groups()
            entry_id = f"niah_isl{isl}_osl{osl}"
            entries.append({"type": "niah", "id": entry_id, "isl": int(isl), "osl": int(osl), **settings})
            rows[("thresholds", key)] = OldKey(
                ("thresholds", "accuracy", "custom_eval", entry_id), value=_converted_specs(cell, fold)
            )
        if acc_cells and bars:
            raise ValueError(
                "SGLang NIAH is on and the threshold file sets both ACC_ISL cells and accuracy.custom_eval bars; "
                "keep one"
            )
        unnamed = sorted(bar for bar in bars if not _NIAH_ID_RE.fullmatch(bar))
        if unnamed:
            raise ValueError(
                f"SGLang NIAH bars {unnamed} name no ISL and OSL; name each niah_isl<N>_osl<M> for a 0.3.0 config"
            )
        if not acc_cells:
            ids = sorted(map(_NIAH_ID_RE.fullmatch, bars), key=lambda m: int(m.group(1)))
            if not ids:
                raise ValueError("SGLang NIAH is on (lng_ctx_activate true) but the threshold file has no NIAH cells")
            if fold is not None:
                raise ValueError(
                    "Unsupported SGLang config options: long_ctx_niah.tolerance_frac; "
                    "set accuracy.custom_eval pass_rate bars directly"
                )
            for m in ids:
                entries.append(
                    {"type": "niah", "id": m.group(0), "isl": int(m.group(1)), "osl": int(m.group(2)), **settings}
                )
        rows["long_ctx_niah"] = OldKey("accuracy.custom_eval", value=entries)
        return rows

    return rule


def _old_bool(value, where):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"{where} must be true or false")


def resolve_old_sglang_keys(raw, mode):
    """Map an old SGLang config, with its attached ``thresholds``, to the shared names for ``mode``.

    Returns the converted config and one warning message, or the input and
    ``None`` when it holds no old key. Old threshold kinds and metric names are
    named once each, such as ``min_tok_s -> min``, rather than once per spec.
    """
    specs = [spec for cell in _threshold_cells(raw).values() for spec in cell.values() if isinstance(spec, dict)]
    unsupported = sorted({str(spec["kind"]) for spec in specs if spec.get("kind") in _OLD_UNSUPPORTED_KINDS})
    if unsupported:
        raise ValueError(
            f"Unsupported SGLang threshold kinds: {', '.join(unsupported)}; rewrite them as a min or max bound"
        )
    kinds = {
        spec["kind"]: _OLD_THRESHOLD_KINDS[spec["kind"]] for spec in specs if spec.get("kind") in _OLD_THRESHOLD_KINDS
    }
    quoted = any(isinstance(spec.get("value"), str) for spec in specs)
    names = {}
    scores = {}
    for key, cell in _threshold_cells(raw).items():
        if key.startswith(_BENCH_PREFIX):
            rename = _lm_eval_metric_name(key[len(_BENCH_PREFIX) :])
            scores.update({metric: rename(metric) for metric in cell if "," in metric})
        elif not ACC_CELL_RE.fullmatch(key):
            names.update({metric: _OLD_METRIC_NAMES[metric] for metric in cell if metric in _OLD_METRIC_NAMES})
    enforce = raw.get("enforce_thresholds")
    converted, keys = resolve_old_keys(
        raw,
        _OLD_KEYS,
        rules=(
            _fixed_value_rule,
            _port_rule,
            _wide_ep_rule,
            _engine_args_rule(mode),
            _backend_rule(mode),
            _long_context_rule(mode),
            _container_env_rule,
            old_timeout_rule("timeouts.client_s", _OLD_CLIENT_WAITS, _client_s),
            _lm_eval_tasks_rule,
            _runs_rule,
            _threshold_rule,
            _niah_rule(mode),
        ),
        message="{keys}",
        label="SGLang config",
    )
    changes = [keys] if keys else []
    backend = _server(converted).get("kv_transfer_backend")
    if backend is not None and "kv_transfer_backend" not in _server(raw):
        named = "add_flags" in _server(raw) and _BACKEND_FLAG in _parse_add_flags(_server(raw)["add_flags"])
        source = "disaggregation transfer backend" if named else "no disaggregation transfer backend (SGLang's default)"
        changes.append(f"{source} -> server_params.kv_transfer_backend {backend}")
    if kinds or quoted or names or isinstance(enforce, str):
        if converted is raw:
            converted = deepcopy(raw)
        for key, cell in _threshold_cells(converted).items():
            converted["thresholds"][key] = _converted_specs(cell, rename=_perf_metric_name, cell_key=key)
    if names:
        changes.append("threshold metrics " + ", ".join(f"{old} -> {new}" for old, new in sorted(names.items())))
    if scores:
        changes.append("lm-eval scores " + ", ".join(f"{old} -> {new}" for old, new in sorted(scores.items())))
    if kinds:
        changes.append("threshold kinds " + ", ".join(f"{old} -> {new}" for old, new in sorted(kinds.items())))
    if quoted:
        changes.append("quoted threshold values -> numbers")
    if isinstance(enforce, str):
        # The 0.3.x loader read any text but 0, false and no as true.
        converted["enforce_thresholds"] = enforce.strip().lower() not in ("0", "false", "no")
        changes.append(f"enforce_thresholds as text -> {str(converted['enforce_thresholds']).lower()}")
    keys = ", ".join(changes)
    if not keys:
        return converted, None
    return converted, (
        f"Deprecated SGLang config keys: {keys}. Use the new names; old keys will be removed in a future release."
    )


# ---------- hosts and container ----------


def _server_env(runtime_env):
    """The container's ``docker run -e`` set: the config's env with HSA's default."""
    env = dict(runtime_env)
    hsa = str(env.get("HSA_FORCE_FINE_GRAIN_PCIE") or "").strip()
    env["HSA_FORCE_FINE_GRAIN_PCIE"] = hsa or "1"
    return env


def _execution_hosts(config, mode, cluster_dict):
    if not cluster_dict.get("node_dict"):
        return []
    nnodes = config.server_params.nnodes
    if mode == "single":
        return resolve_single_execution_hosts(cluster_dict)
    if mode == "distributed":
        return resolve_distributed_execution_hosts(cluster_dict, nnodes)
    return assign_disagg_pd_roles(list(cluster_dict["node_dict"]), nnodes)["hosts"]


# ---------- public API ----------


def flat_expected_from_specs(specs):
    out = {}
    for metric, spec in specs.items():
        if isinstance(spec, dict) and "value" in spec:
            out[metric] = float(spec["value"])
        else:
            out[metric] = float(spec)
    return out


def expected_kinds_from_specs(specs):
    """The kind beside each accuracy value, so a min floor is not scored as a tolerance band.

    A spec dict carries its kind (defaulting to ``min`` when ``kind`` is omitted, without
    coalescing an explicit empty or invalid value); a bare number stays ``target`` for direct
    callers matching ``flat_expected_from_specs``.
    """
    return {metric: spec.get("kind", "min") if isinstance(spec, dict) else "target" for metric, spec in specs.items()}


def perf_cells_for_variant(config):
    """The configured performance cells, in run order, with each cell's client overrides resolved."""
    bench = config.benchmark_params
    cells = []
    for key in config.runs:
        axes = parse_cell_key(key)
        overrides = dict(config.sweeps[key])
        cells.append(
            {
                "cell_key": key,
                "isl": str(axes["isl"]),
                "osl": str(axes["osl"]),
                "tp": str(axes["tp"]),
                "pp": str(axes["pp"]),
                "conc": str(axes["concurrency"]),
                "specs": config.thresholds.get(key, {}),
                "num_prompts": overrides.get("num_prompts", bench.num_prompts),
                "random_range_ratio": overrides.get("random_range_ratio", bench.random_range_ratio),
            }
        )
    return cells


def acc_cells_for_variant(config):
    """One long-context NIAH cell per ``accuracy.custom_eval`` entry, shortest input first."""
    cells = []
    for entry in sorted(config.accuracy.custom_eval, key=lambda entry: entry.isl):
        cell = config.thresholds.accuracy.custom_eval.get(entry.id, {})
        cells.append(
            {
                "cell_key": f"ACC_ISL={entry.isl},OSL={entry.osl}",
                "isl": str(entry.isl),
                "osl": str(entry.osl),
                "specs": {metric: spec.model_dump(exclude_unset=True) for metric, spec in cell.items()},
                "entry": entry,
            }
        )
    return cells


def perf_specs_for_cell(thresholds, isl, osl, conc):
    """Flattened threshold gates for one perf cell, or ``{}`` when the cell has none.

    Cells match on ISL, OSL and CONC alone, so a run's results find their gates
    whatever TP and PP its key holds.
    """
    target = (int(isl), int(osl), int(conc))
    for key in thresholds.cells:
        if _shape(key) == target:
            return flat_expected_from_specs(
                {metric: spec for metric, spec in thresholds.get(key).items() if spec["kind"] != "info"}
            )
    return {}


def orchestrator_container(cluster_dict, config):
    """The cluster's container block with the config's merged over it, env as the controllers set it."""
    container = config.container.model_copy(update={"env": _server_env(config.container.env)})
    return merged_container(cluster_dict, config.model_copy(update={"container": container}))


def _resolve_and_fill(raw, mode):
    """SGLang's old keys, then an ``info`` spec for each gated metric a cell lacks.

    A cell with no spec stays empty, so with ``enforce_thresholds`` true it fails.
    """
    converted, message = resolve_old_sglang_keys(raw, mode)
    thresholds = converted["thresholds"]
    written = {
        key: cell
        for key, cell in thresholds.items()
        if not isinstance(cell, dict) or any(not metric.startswith("_") for metric in cell)
    }
    filled = fill_info_specs(written, (UNIFIED_GATED_METRICS & reported_metrics(mode)) - _UNFILLED_METRICS)
    return {**converted, "thresholds": {**thresholds, **filled}}, message


def load_variant(config_path, cluster_dict, mode, warn=True):
    """Load and validate one SGLang config for ``mode`` against its resolved cluster dict.

    Runs the shared inference load path with SGLang's old-key rules: placeholders,
    the threshold file it names (none records every metric without gating), one
    warning naming each old key unless ``warn`` is false, then validation, then
    the mode's hosts picked from ``cluster_dict``. A config older
    than 0.3.0 raises ValueError. A config that does not validate raises
    `ConfigError` naming each field, never a value.
    """
    if mode not in _MODE_MODELS:
        raise ValueError(f"unknown SGLang mode {mode!r}; expected one of {list(MODES)}")

    def resolve_old(raw):
        _refuse_pre_030(raw, config_path)
        return _resolve_and_fill(raw, mode)

    config = load_inference_variant(
        config_path, cluster_dict, _MODE_MODELS[mode], "SGLang", resolve_old=resolve_old, warn=warn
    )
    config._mode = mode
    config._hosts = _execution_hosts(config, mode, cluster_dict)
    return config
