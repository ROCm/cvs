'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

SGLang config model and loader.

`SglangConfig` is the shared `InferenceVariantConfig` plus the `sglang` block
and the checks only SGLang needs. `load_variant` loads a config through the
shared inference load path for the mode its test module runs, with SGLang's
old-key rules below, so a 0.3.x config and its threshold file still load with
one warning. The job controllers still read the ``inference`` and ``bp_dict``
dicts, which the loader rebuilds from the validated config in the key names
the controllers read.
'''

import json
import math
import re
from copy import deepcopy
from collections import namedtuple
from pathlib import Path

from pydantic import Field, PositiveFloat, PrivateAttr, create_model, model_validator
from typing import Optional

from cvs.lib.inference.sglang.sglang_common import (
    DEFAULT_SGLANG_DECODE_COORD_PORT,
    DEFAULT_SGLANG_DECODE_SERV_PORT,
    DEFAULT_SGLANG_DIST_INIT_PORT,
    DEFAULT_SGLANG_PREFILL_COORD_PORT,
    DEFAULT_SGLANG_PREFILL_SERV_PORT,
    DEFAULT_SGLANG_SERVE_PORT,
    WIDE_EP_FLAG,
    WIDE_EP_ONLY_KEYS,
    _DISAGG_PINNED_ROLE_KEYS,
    long_context_requested,
    resolve_disagg_execution_roles,
    resolve_distributed_execution_hosts,
    resolve_single_execution_hosts,
    stamp_disagg_roles,
    validate_wide_ep_layout,
    wide_ep_enabled,
)
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.inference.utils.serving_flags import merged_container, refuse_false, serialize_cli_options
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    OldKey,
    _Forbid,
    check_not_implemented,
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
_NOT_IMPLEMENTED_THRESHOLD_SECTIONS = (
    ("custom_eval", ("disaggregated",)),
    ("quant_parity", ()),
    ("mtp_quality", ()),
)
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
_LM_EVAL_BENCH_IDS = ("lm_eval_hellaswag", "lm_eval_gsm8k")
# The unified gated metrics SGLang can't report in each mode; the fill skips them.
_UNREPORTED_METRICS = {mode: UNIFIED_GATED_METRICS - reported_metrics(mode) for mode in MODES}
_NIAH_SETTINGS = ("num_prompts", "seed", "enable_thinking")

# The client starts polling 60 s after launch and polls every 90 s.
_CLIENT_FIRST_WAIT_S = 60
_CLIENT_POLL_INTERVAL_S = 90


SglangBlock = create_model(
    "SglangBlock",
    __base__=_Forbid,
    # MFU inputs; unset, the controllers use 70e9 parameters and 1300 TFLOPS.
    model_num_params=(Optional[PositiveFloat], None),
    peak_gpu_tflops=(Optional[PositiveFloat], None),
)

ControllerViews = namedtuple("ControllerViews", "inference bp_dict server_env")


def _check_sglang(self):
    refuse_false(self.server_params.engine_args, "server_params.engine_args")
    if self.threshold_json:
        missing = [key for key in self.runs if key not in self.thresholds.cells]
        if missing:
            raise ValueError(f"runs missing from the threshold file: {missing}")
    return self


def _not_implemented(config, mode):
    names = not_implemented_names(
        config,
        fields=[name for name, modes in _NOT_IMPLEMENTED_FIELDS if mode not in modes],
        metrics={metric for cell in config.thresholds.cells.values() for metric in cell} - reported_metrics(mode),
        threshold_sections=[name for name, modes in _NOT_IMPLEMENTED_THRESHOLD_SECTIONS if mode not in modes],
    )
    for index, task in enumerate(config.accuracy.lm_eval.tasks):
        names.extend(
            f"accuracy.lm_eval.tasks.{index}.{field}" for field in sorted(task.model_fields_set - _LM_EVAL_FIELDS)
        )
    return names


def _check_node_count(config, mode):
    nnodes = config.server_params.nnodes or 1
    if mode == "distributed" and nnodes < 2:
        raise ValueError("distributed SGLang requires server_params.nnodes >= 2")
    if mode == "disaggregated":
        if nnodes < 2:
            raise ValueError("disaggregated SGLang requires server_params.nnodes >= 2")
        if nnodes % 2:
            raise ValueError("disaggregated SGLang requires an even server_params.nnodes so prefill and decode match")


def _mode_check(mode):
    def check(self):
        check_not_implemented("SGLang", _not_implemented(self, mode))
        _check_node_count(self, mode)
        server = self.server_params
        if server.ep:
            if server.dp != server.tp:
                raise ValueError("SGLang wide expert parallelism needs server_params.dp equal to server_params.tp")
            validate_wide_ep_layout(_legacy_server_params(self), nnodes=server.nnodes)
        elif server.dp != 1:
            raise ValueError("SGLang runs server_params.dp above 1 only with server_params.ep true")
        if _legacy_server_params(self).get("lng_ctx_activate"):
            # The disaggregated controller defaults the context length to 131072.
            needed = [("server_params.long_context.chunked_prefill_size", server.long_context.chunked_prefill_size)]
            if mode != "disaggregated":
                needed.insert(0, ("server_params.max_model_length", server.max_model_length))
            missing = [name for name, value in needed if value is None]
            if missing:
                raise ValueError(f"SGLang long-context runs and NIAH need {', '.join(missing)}")
        settings = {tuple(getattr(entry, name) for name in _NIAH_SETTINGS) for entry in self.accuracy.custom_eval}
        if len(settings) > 1:
            raise ValueError(f"SGLang runs every NIAH entry with one {', '.join(_NIAH_SETTINGS)}; set them alike")
        self._mode = mode
        return self

    return check


class _SglangVariant(InferenceVariantConfig):
    _mode = PrivateAttr(default="")
    _views = PrivateAttr(default=None)
    _gpu_type = PrivateAttr(default=None)

    @property
    def mode(self):
        return self._mode

    @property
    def inference(self):
        return self._views.inference

    @property
    def bp_dict(self):
        return self._views.bp_dict

    @property
    def server_env(self):
        return self._views.server_env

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
        "SglangConfig",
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
    "server_params.prefill_policy": OLD_KEY_DROPPED,
    "server_params.decode_policy": OLD_KEY_DROPPED,
    "server_params.max_concurrency": OLD_KEY_DROPPED,
    "server_params.tokenizer_mode": OLD_KEY_DROPPED,
}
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
_OLD_THRESHOLD_KINDS = {"max_ms": "max", "min_tok_s": "min"}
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
_OLD_NIAH_SEED = 42
_FLAG_RE = re.compile(r"^--[a-z][a-z0-9-]*$")
_ACC_CELL_RE = re.compile(r"^ACC_ISL=(\d+),OSL=(\d+)$")
_BENCH_PREFIX = "BENCH="


def _section(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _server(config):
    return _section(config, "server_params")


def _is_old_config(config):
    return "tensor_parallelism" in _server(config)


def _refuse_pre_030(config_path):
    path = Path(config_path)
    if not path.is_file():
        return
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        return
    marker = None
    if "benchmark_params" in raw:
        marker = next((key for key in ("config", "container_image") if key in raw), None)
    if marker is None:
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
            f"{path} is an SGLang config older than 0.3.0 (it sets {marker}), which is no longer supported; "
            "rewrite it from a shipped sample config"
        )


def _old_number(value, kind, where):
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number") from None


def _same_value(value, expected):
    return str(value).strip() == str(expected)


def _fixed_value_rule(config):
    rows = {}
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
    for old, new, default in (
        ("serve_port", "port", DEFAULT_SGLANG_SERVE_PORT),
        ("dist_init_port", "master_port", DEFAULT_SGLANG_DIST_INIT_PORT),
    ):
        if old in server:
            rows[f"server_params.{old}"] = OldKey(f"server_params.{new}")
        elif new not in server:
            rows[f"server_params.{old}"] = OldKey(f"server_params.{new}", value=int(default))
    if "proxy_router_port" in server:
        serve_port = server.get("serve_port", DEFAULT_SGLANG_SERVE_PORT)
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
    """Map ``add_flags`` entries to snake_case flags, keeping each value's text."""
    if isinstance(raw, str):
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("server_params.add_flags must be a list of strings")
    flags = {}
    for entry in entries:
        name = None
        for token in str(entry).split():
            if token.startswith("--"):
                name, _, value = token.partition("=")
                if not _FLAG_RE.fullmatch(name):
                    raise ValueError(
                        "server_params.add_flags entries must start with a --lowercase-flag; move this one to engine_args"
                    )
                key = name[2:].replace("-", "_")
                if key in flags:
                    raise ValueError(f"server_params.add_flags sets --{name[2:]} twice")
                flags[key] = [value] if value else []
            elif name is None:
                raise ValueError("server_params.add_flags entries must start with a --lowercase-flag")
            else:
                flags[name[2:].replace("-", "_")].append(token)
    return {
        key: True if not values else _flag_value(values[0]) if len(values) == 1 else [_flag_value(v) for v in values]
        for key, values in flags.items()
    }


def _engine_args_rule(config):
    """Move ``add_flags`` and the old server flag keys into one ``engine_args`` map."""
    server = _server(config)
    moved = dict(_parse_add_flags(server["add_flags"])) if "add_flags" in server else {}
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


def _long_context_rule(config):
    server = _server(config)
    if "lng_ctx_activate" not in server:
        return {}
    active = long_context_requested(server["lng_ctx_activate"])
    rows = {"server_params.lng_ctx_activate": OLD_KEY_DROPPED}
    for key, new in (
        ("context_length", "server_params.max_model_length"),
        ("chunked_prefill_size", "server_params.long_context.chunked_prefill_size"),
        ("max_prefill_tokens", "server_params.long_context.max_prefill_tokens"),
    ):
        if key in server:
            rows[f"server_params.{key}"] = new if active else OLD_KEY_DROPPED
    return rows


def _inactive_long_context_rule(config):
    """The long-context keys apply only with ``lng_ctx_activate`` true; without the flag they drop."""
    server = _server(config)
    if "lng_ctx_activate" in server:
        return {}
    keys = ("context_length", "chunked_prefill_size", "max_prefill_tokens")
    return {f"server_params.{key}": OLD_KEY_DROPPED for key in keys if key in server}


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
    env.pop("HF_TOKEN", None)
    rows = {("container", "runtime", "args", "env"): OldKey("container.env", value=env)}
    if "HF_TOKEN" in _section(args, "env"):
        rows[("container", "runtime", "args", "env", "HF_TOKEN")] = OLD_KEY_DROPPED
    return rows


def _client_s(iterations, total):
    """Seconds the old poll keys gave the client: the first wait plus 90 s per poll they allowed."""
    polls = min(iterations, math.ceil(max(total, 0) / _CLIENT_POLL_INTERVAL_S) + 1)
    return _CLIENT_FIRST_WAIT_S + _CLIENT_POLL_INTERVAL_S * max(polls, 0)


def _lm_eval_tasks_rule(config):
    tasks = _section(config, "accuracy").get("tasks")
    if not isinstance(tasks, list):
        return {}
    converted = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            converted.append(task)
            continue
        task = {key: value for key, value in task.items() if key != "backend"}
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


def _converted_specs(cell, fold=None, rename=_perf_metric_name, cell_key=""):
    specs = {}
    for metric, spec in cell.items():
        if not isinstance(spec, dict):
            specs[metric] = spec
            continue
        spec = dict(spec)
        if spec.get("kind") in _OLD_THRESHOLD_KINDS:
            spec["kind"] = _OLD_THRESHOLD_KINDS[spec["kind"]]
        if fold is not None and metric == "pass_rate" and isinstance(spec.get("value"), (int, float)):
            spec["value"] = fold(spec["value"])
        specs[_new_metric_name(cell_key, cell, metric, rename)] = spec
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


def _old_runs(config):
    """The runs ``sweep.runs`` names, or every perf threshold cell keyed with the server's TP and PP."""
    sweep = _section(config, "sweep")
    runs = []
    for run in sweep.get("runs") or []:
        combo = run.get("combo") if isinstance(run, dict) else run
        runs.append(str(combo or "").strip())
    if runs:
        return runs
    server = _server(config)
    tp = str(server.get("tensor_parallelism", server.get("tp", ""))).strip()
    pp = str(server.get("pipeline_parallelism", server.get("pp", 1))).strip()
    keys = []
    for key in _perf_cell_keys(config):
        axes = parse_cell_key(key)
        run = f"ISL={axes['isl']},OSL={axes['osl']},TP={tp},PP={pp},CONC={axes['concurrency']}"
        if run not in keys:
            keys.append(run)
    return keys


def _threshold_rule(config):
    """Old metric names, ``BENCH=`` cells, and a shape-matched cell for each run that lacks its own."""
    rows = {}
    cells = _threshold_cells(config)
    for key, cell in cells.items():
        if key.startswith(_BENCH_PREFIX):
            task_id = key[len(_BENCH_PREFIX) :]
            specs = _converted_specs(cell, rename=_lm_eval_metric_name(task_id), cell_key=key)
            rows[("thresholds", key)] = OldKey(("thresholds", "accuracy", "lm_eval", task_id), value=specs)
        elif not _ACC_CELL_RE.fullmatch(key):
            for metric in cell:
                new = _new_metric_name(key, cell, metric, _perf_metric_name)
                if new != metric:
                    rows[("thresholds", key, metric)] = ("thresholds", key, new)
    lm_eval = _section(_section(_section(config, "thresholds"), "accuracy"), "lm_eval")
    for task_id, cell in lm_eval.items():
        if not isinstance(cell, dict):
            continue
        rename = _lm_eval_metric_name(task_id)
        for metric in cell:
            new = _new_metric_name(f"accuracy.lm_eval.{task_id}", cell, metric, rename)
            if new != metric:
                prefix = ("thresholds", "accuracy", "lm_eval", task_id)
                rows[(*prefix, metric)] = (*prefix, new)
    runs = config.get("runs") if isinstance(config.get("runs"), list) else _old_runs(config)
    for run in runs:
        if run in cells:
            continue
        try:
            matches = _shape_matches(cells, run)
        except ValueError:
            continue
        if len(matches) > 1:
            raise ValueError(f"SGLang run {run} matches threshold cells {matches}; add a cell with this exact key")
        if matches:
            rows[("thresholds", run)] = OldKey(
                ("thresholds", run), value=_converted_specs(cells[matches[0]], cell_key=matches[0])
            )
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
    for run in runs:
        if run in sweeps:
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


def _niah_rule(mode):
    """NIAH runs only in disaggregated mode with ``lng_ctx_activate`` true; otherwise its keys drop."""

    def rule(config):
        niah = config.get("long_ctx_niah")
        acc_cells = {key: cell for key, cell in _threshold_cells(config).items() if _ACC_CELL_RE.fullmatch(key)}
        if niah is None and not acc_cells:
            return {}
        used = mode == "disaggregated" and long_context_requested(_server(config).get("lng_ctx_activate"))
        if not used:
            rows = {("thresholds", key): OLD_KEY_DROPPED for key in acc_cells}
            if niah is not None:
                rows["long_ctx_niah"] = OLD_KEY_DROPPED
            return rows
        niah = niah if isinstance(niah, dict) else {}
        unknown = sorted(set(niah) - {*_NIAH_SETTINGS, *_OLD_NIAH_DEFAULTS, "tolerance_frac"})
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
        settings = {"num_prompts": niah.get("num_prompts", _OLD_NIAH_PROMPTS), "seed": niah.get("seed", _OLD_NIAH_SEED)}
        if niah.get("enable_thinking") is not None:
            settings["enable_thinking"] = _old_bool(niah["enable_thinking"], "long_ctx_niah.enable_thinking")
        entries = []
        rows = {}
        for key, cell in sorted(acc_cells.items(), key=lambda item: int(_ACC_CELL_RE.fullmatch(item[0]).group(1))):
            isl, osl = _ACC_CELL_RE.fullmatch(key).groups()
            entry_id = f"niah_isl{isl}_osl{osl}"
            entries.append({"type": "niah", "id": entry_id, "isl": int(isl), "osl": int(osl), **settings})
            rows[("thresholds", key)] = OldKey(
                ("thresholds", "accuracy", "custom_eval", entry_id), value=_converted_specs(cell, fold)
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
    ``None`` when it holds no old key. Old threshold kinds are named by kind,
    such as ``min_tok_s -> min``, rather than once per spec.
    """
    kinds = {
        spec["kind"]: _OLD_THRESHOLD_KINDS[spec["kind"]]
        for cell in _threshold_cells(raw).values()
        for spec in cell.values()
        if isinstance(spec, dict) and spec.get("kind") in _OLD_THRESHOLD_KINDS
    }
    converted, keys = resolve_old_keys(
        raw,
        _OLD_KEYS,
        rules=(
            _fixed_value_rule,
            _port_rule,
            _wide_ep_rule,
            _engine_args_rule,
            _long_context_rule,
            _inactive_long_context_rule,
            _container_env_rule,
            old_timeout_rule(
                "timeouts.client_s", _OLD_CLIENT_WAITS, _client_s, force=lambda config: _is_old_config(config)
            ),
            _lm_eval_tasks_rule,
            _runs_rule,
            _threshold_rule,
            _niah_rule(mode),
        ),
        message="{keys}",
        label="SGLang config",
    )
    if kinds:
        if converted is raw:
            converted = deepcopy(raw)
        for key, cell in _threshold_cells(converted).items():
            converted["thresholds"][key] = _converted_specs(cell)
        kind_changes = "threshold kinds " + ", ".join(f"{old} -> {new}" for old, new in sorted(kinds.items()))
        keys = f"{keys}, {kind_changes}" if keys else kind_changes
    if not keys:
        return converted, None
    return converted, (
        f"Deprecated SGLang config keys: {keys}. Use the new names; old keys will be removed in a future release."
    )


# ---------- controller views ----------


def _flag_entry(name, value):
    return " ".join(serialize_cli_options({name: value}))


def _legacy_server_params(config):
    """``server_params`` in the key names the controllers read."""
    server = config.server_params
    engine_args = dict(server.engine_args)
    legacy = {
        "model": server.model,
        "tensor_parallelism": str(server.tp),
        "pipeline_parallelism": str(server.pp),
        "serve_port": str(server.port),
        "dist_init_port": str(server.master_port),
    }
    if server.nnodes is not None:
        legacy["nnodes"] = str(server.nnodes)
    for flag, key in (("mem_fraction_static", "memory_fraction"), ("log_level", "log_level")):
        if flag in engine_args:
            legacy[key] = str(engine_args.pop(flag))
    if server.ep:
        legacy[WIDE_EP_FLAG] = True
        legacy["expert_parallelism"] = str(server.tp)
        legacy["attn_data_parallelism"] = str(server.dp)
        if "deepep_mode" in engine_args:
            legacy["deepep_mode"] = str(engine_args.pop("deepep_mode"))
    long_context = server.long_context
    if server.max_model_length is not None or config.accuracy.custom_eval or long_context.model_fields_set:
        legacy["lng_ctx_activate"] = True
        if server.max_model_length is not None:
            legacy["context_length"] = str(server.max_model_length)
        for key in ("chunked_prefill_size", "max_prefill_tokens"):
            if getattr(long_context, key) is not None:
                legacy[key] = str(getattr(long_context, key))
    if engine_args:
        legacy["add_flags"] = [_flag_entry(name, value) for name, value in engine_args.items()]
    client_s = config.timeouts.client_s
    if client_s is not None:
        polls = math.ceil(max(client_s - _CLIENT_FIRST_WAIT_S, 0) / _CLIENT_POLL_INTERVAL_S)
        legacy["inference_poll_iterations"] = str(polls)
        # A backstop only: the poll count bounds the wait, and a tighter total could
        # cut the last poll when each log read takes a few seconds.
        legacy["inference_poll_total_timeout_sec"] = str(2 * client_s)
    if config.timeouts.server_ready_s is not None:
        legacy["server_ready_s"] = str(config.timeouts.server_ready_s)
    return legacy


def _whole(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _legacy_lm_eval_task(task):
    values = {
        field: _whole(getattr(task, field))
        for field in sorted(task.model_fields_set & _LM_EVAL_FIELDS - {"task", "tasks"})
    }
    values["tasks"] = ",".join(task.task_names())
    return values


def _legacy_benchmark_params(config):
    benchmark = {
        "backend": "sglang",
        "num_prompts": config.benchmark_params.num_prompts,
        "random_range_ratio": config.benchmark_params.random_range_ratio,
    }
    benchmark.update(config.sglang.model_dump(exclude_none=True))
    return benchmark


def _legacy_threshold_cells(config):
    return {
        f"{_BENCH_PREFIX}{task_id}": {metric: spec.model_dump(exclude_unset=True) for metric, spec in cell.items()}
        for task_id, cell in config.thresholds.accuracy.lm_eval.items()
    }


def _legacy_raw(config):
    container = config.container
    raw = {
        "paths": config.paths.model_dump(),
        "container": {
            "image": container.image,
            "name": container.name,
            "lifetime": container.lifetime,
            "runtime": {"args": {**container.runtime.args.model_dump(), "env": dict(container.env)}},
        },
        "server_params": _legacy_server_params(config),
        "benchmark_params": _legacy_benchmark_params(config),
        "enforce_thresholds": config.enforce_thresholds,
        "threshold_json": config.threshold_json,
        "accuracy": {"tasks": [_legacy_lm_eval_task(task) for task in config.accuracy.lm_eval.tasks]},
    }
    if config.accuracy.custom_eval:
        entry = config.accuracy.custom_eval[0]
        niah = {"num_prompts": entry.num_prompts, "seed": entry.seed}
        if entry.enable_thinking is not None:
            niah["enable_thinking"] = entry.enable_thinking
        raw["long_ctx_niah"] = niah
    return raw


def _mounts_to_volume_dict(mounts):
    volumes = {}
    for mount in mounts:
        host, separator, container = str(mount).partition(":")
        if separator and host and container:
            volumes[host] = container
    return volumes


def _accuracy_tasks_to_inference_tests(accuracy):
    inference_tests = {}
    for raw_task in accuracy.get("tasks") or []:
        task = dict(raw_task)
        inference_tests[str(task.pop("id"))] = task
    return inference_tests


_RUNTIME_ENV_TO_INFERENCE = {
    "NCCL_IB_HCA": "nccl_ib_hca",
    "NCCL_SOCKET_IFNAME": "nccl_socket_ifname",
    "GLOO_SOCKET_IFNAME": "gloo_socket_ifname",
    "GLOO_TCP_IFNAME": "gloo_tcp_ifname",
    "NCCL_IB_GID_INDEX": "nccl_ib_gid_index",
    "NCCL_DEBUG": "nccl_debug",
    "HSA_FORCE_FINE_GRAIN_PCIE": "hsa_force_fine_grain_pcie",
}


def _add_export_env_from_runtime(runtime_env):
    """KEY=VALUE lines for in-container ``export`` from the env the controllers do not name."""
    entries = []
    for key, value in runtime_env.items():
        if key in _RUNTIME_ENV_TO_INFERENCE or key == "HF_TOKEN":
            continue
        line = f"{key}={value}"
        if line not in entries:
            entries.append(line)
    return entries


def _server_env(runtime_env):
    """The container's ``docker run -e`` set: the config's env with HSA's default."""
    env = dict(runtime_env)
    hsa = str(env.get("HSA_FORCE_FINE_GRAIN_PCIE") or "").strip()
    env["HSA_FORCE_FINE_GRAIN_PCIE"] = hsa or "1"
    # The token is read from hf_token_file inside the container. A literal
    # HF_TOKEN here becomes `docker run -e`, which the orchestrator logs.
    env.pop("HF_TOKEN", None)
    return env


def _unified_runtime_views(raw, thresholds):
    """Build the controller dicts from the legacy-named config."""
    paths = dict(raw.get("paths") or {})
    container = dict(raw.get("container") or {})
    runtime_args = dict((container.get("runtime") or {}).get("args") or {})
    server = dict(raw["server_params"])
    params = dict(server)

    benchmark = dict(raw.get("benchmark_params") or {})
    benchmark["enforce_thresholds"] = raw.get("enforce_thresholds", True)
    inference_tests = {"bench_serv_random": benchmark}
    if raw.get("long_ctx_niah") is not None:
        inference_tests["long_ctx_niah"] = dict(raw["long_ctx_niah"])
    inference_tests.update(_accuracy_tasks_to_inference_tests(raw.get("accuracy") or {}))
    params["inference_tests"] = inference_tests
    params["threshold_file"] = str(raw.get("threshold_json") or "")

    runtime_env = dict(runtime_args.get("env") or {})
    add_export_env = _add_export_env_from_runtime(runtime_env)
    if add_export_env:
        params["add_export_env"] = add_export_env

    inference = {
        "container_image": container.get("image"),
        "container_name": container.get("name"),
        "container_lifetime": container.get("lifetime", "per_run"),
        "hf_token_file": paths.get("hf_token_file"),
        "log_dir": paths.get("log_dir"),
        "shm_size": runtime_args.get("shm_size"),
        "container_config": {
            "device_list": list(runtime_args.get("devices") or []),
            "volume_dict": _mounts_to_volume_dict(list(runtime_args.get("volumes") or [])),
            "env_dict": dict(runtime_env),
        },
    }
    for key, value in server.items():
        if key in ("serve_port", "model"):
            continue
        inference[key] = value
    for env_key, inference_key in _RUNTIME_ENV_TO_INFERENCE.items():
        if env_key in runtime_env:
            inference[inference_key] = runtime_env[env_key]
    hsa_force = inference.get("hsa_force_fine_grain_pcie")
    hsa_force = "" if hsa_force is None else str(hsa_force).strip()
    inference["hsa_force_fine_grain_pcie"] = hsa_force or "1"
    inference["proxy_router_serv_port"] = str(server.get("serve_port") or DEFAULT_SGLANG_SERVE_PORT)
    inference["dist_init_port"] = str(inference.get("dist_init_port") or DEFAULT_SGLANG_DIST_INIT_PORT)
    inference["proxy_router_port"] = inference["proxy_router_serv_port"]
    inference["prefill_serv_port"] = DEFAULT_SGLANG_PREFILL_SERV_PORT
    inference["decode_serv_port"] = DEFAULT_SGLANG_DECODE_SERV_PORT
    inference["prefill_coordinator_port"] = DEFAULT_SGLANG_PREFILL_COORD_PORT
    inference["decode_coordinator_port"] = DEFAULT_SGLANG_DECODE_COORD_PORT

    for bench_name in _LM_EVAL_BENCH_IDS:
        specs = thresholds.get(f"{_BENCH_PREFIX}{bench_name}")
        if specs:
            bench = inference_tests.setdefault(bench_name, {})
            bench.setdefault("expected_results", {})[bench_name.removeprefix("lm_eval_")] = flat_expected_from_specs(
                specs
            )
    return inference, params, _server_env(runtime_env)


def _stamp_hosts(inference, mode, cluster_dict):
    if not cluster_dict.get("node_dict"):
        return
    if mode == "single":
        hosts = resolve_single_execution_hosts(cluster_dict)
        inference["_execution_hosts"] = list(hosts)
        inference["benchmark_serv_node"] = hosts[0]
    elif mode == "distributed":
        hosts = resolve_distributed_execution_hosts(cluster_dict, inference)
        inference["_execution_hosts"] = list(hosts)
        inference["server_node_list"] = list(hosts)
        inference["benchmark_serv_node"] = hosts[0]
    else:
        for key in _DISAGG_PINNED_ROLE_KEYS:
            inference.pop(key, None)
        stamp_disagg_roles(inference, resolve_disagg_execution_roles(cluster_dict, inference))


def controller_views(config, cluster_dict):
    """The ``inference`` and ``bp_dict`` dicts and container env the SGLang controllers read."""
    inference, bp_dict, server_env = _unified_runtime_views(_legacy_raw(config), _legacy_threshold_cells(config))
    bp_dict["model"] = config.server_params.model
    _stamp_hosts(inference, config.mode, cluster_dict)
    return ControllerViews(inference, bp_dict, server_env)


# ---------- public API ----------


def flat_expected_from_specs(specs):
    out = {}
    for metric, spec in specs.items():
        if isinstance(spec, dict) and "value" in spec:
            out[metric] = float(spec["value"])
        else:
            out[metric] = float(spec)
    return out


def perf_cells_for_variant(config):
    """The configured performance cells, in run order, with each cell's client overrides."""
    base_benchmark = dict(config.bp_dict["inference_tests"]["bench_serv_random"])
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
                "benchmark_overrides": overrides,
                "benchmark_params": {**base_benchmark, **overrides},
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
    container = config.container.model_copy(update={"env": dict(config.server_env)})
    return merged_container(cluster_dict, config.model_copy(update={"container": container}))


def load_variant(config_path, cluster_dict, mode, warn=True):
    """Load and validate one SGLang config for ``mode`` against its resolved cluster dict.

    Runs the shared inference load path with SGLang's old-key rules: placeholders,
    the threshold file it names (none records every metric without gating), one
    warning naming each old key unless ``warn`` is false, then validation, then
    the controller views with hosts picked from ``cluster_dict``. A config older
    than 0.3.0 raises ValueError. A config that does not validate raises
    `ConfigError` naming each field, never a value.
    """
    if mode not in _MODE_MODELS:
        raise ValueError(f"unknown SGLang mode {mode!r}; expected one of {list(MODES)}")
    _refuse_pre_030(config_path)
    config = load_inference_variant(
        config_path,
        cluster_dict,
        _MODE_MODELS[mode],
        "SGLang",
        resolve_old=lambda raw: resolve_old_sglang_keys(raw, mode),
        gated=UNIFIED_GATED_METRICS,
        unreported=_UNREPORTED_METRICS[mode],
        warn=warn,
    )
    config._views = controller_views(config, cluster_dict)
    return config
