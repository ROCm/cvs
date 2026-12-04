'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

ATOM config model and loader on the shared inference blocks.

`AtomConfig` is the shared `InferenceVariantConfig` plus the `atom` block and
the checks only ATOM needs. `load_inference_config` loads a config through the
shared inference load path with ATOM's old-key tables below, so a config in the
current ATOM serving dialect still loads, with one warning.
'''

import re
import shlex
import warnings
from typing import List, Literal

from pydantic import Field, create_model, model_validator

from cvs.lib import globals
from cvs.lib.inference.atom.atom_config_loader import (
    AtomRunCard,
    gpu_arch_from_config_path,
    merge_mxfp4_triton_env,
)
from cvs.lib.inference.atom.atom_parsing import GATED_METRICS
from cvs.lib.inference.utils.functional_config import FunctionalConfig
from cvs.lib.inference.utils.platform_config import PlatformConfig
from cvs.lib.utils.config_loader import ConfigError  # noqa: F401 - re-exported for ATOM callers
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    ModelSpec,
    OldKey,
    ServingServerParams,
    _Forbid,
    check_not_implemented,
    not_implemented_names,
    old_accuracy_rule,
    old_cell_kind_rule,
    old_timeout_rule,
    poll_schedule,
    resolve_old_keys,
)

log = globals.log

ATOM_DRIVERS = ("atom", "vllm_atom", "sglang")
# The context length the server runs with when server_params sets none.
DEFAULT_MAX_MODEL_LENGTH = 8192
_IB_HCA_NETDEV_RE = re.compile(r"^mlx5_\d+$", re.IGNORECASE)

# Shared fields ATOM does not run yet, one entry each so a later ticket can drop
# one without touching the others, in the order the error names them. ATOM runs
# custom_eval (its NIAH long-context cells) and quant_parity and mtp_quality.
_NOT_IMPLEMENTED_FIELDS = (
    "server_params.dp",
    "server_params.ep",
    "server_params.prefill_nnodes",
    "server_params.long_context",
)
# ATOM records no queue or prefill timing under these names yet, on any driver.
_QUEUE_PREFILL_METRICS = frozenset(
    {"p50_queue_time_ms", "p95_queue_time_ms", "p50_prefill_time_ms", "p95_prefill_time_ms"}
)
# A threshold spec on one fails on these drivers; the vllm_atom driver accepts it.
_DRIVERS_WITHOUT_QUEUE_PREFILL = frozenset({"atom", "sglang"})
# The GPU poll records these only when platform.gpu_metrics_poll is on, so the
# fill leaves them out rather than add rows that a run without the poll never fills.
GPU_METRICS = frozenset(
    {
        "peak_gpu_memory_mb",
        "model_load_memory_mb",
        "model_load_s",
        "gpu_bandwidth_util_pct",
        "gpu_compute_util_pct",
    }
)
# ATOM asks the client for the 95 and 99 percentiles only, so a p90 spec never
# has a value. Shipped threshold files still hold p90 specs, which stay accepted
# and are never filled in.
UNRECORDED_P90_METRICS = frozenset({"p90_ttft_ms", "p90_tpot_ms", "p90_e2el_ms"})
# Shared gated metrics the fill skips: ATOM does not record them under the shared name.
UNFILLED_METRICS = _QUEUE_PREFILL_METRICS | GPU_METRICS | UNRECORDED_P90_METRICS
# With thresholds enforced, every run needs a spec for each of these, as on main.
# That includes the p90 metrics, which ATOM never records, so an enforced config
# carries p90 specs that cannot pass; no shipped config enforces.
REQUIRED_METRICS = frozenset(GATED_METRICS)

# The job's first waits and poll intervals, as on main; the timeouts set how many polls it runs.
SERVER_PRECHECK_WAIT_S = 30
SERVER_WARMUP_WAIT_S = 330
SERVER_POLL_WAIT_S = 60
CLIENT_INITIAL_WAIT_S = 120
CLIENT_POLL_WAIT_S = 60
# With no timeouts set, the job waits as main did for a serving config.
DEFAULT_SERVER_READY_S = SERVER_PRECHECK_WAIT_S + SERVER_WARMUP_WAIT_S + 60 * SERVER_POLL_WAIT_S
DEFAULT_CLIENT_S = CLIENT_INITIAL_WAIT_S + 80 * CLIENT_POLL_WAIT_S


def wait_schedule(timeouts):
    """ATOM's waits and poll counts for ``timeouts``, keyed by the job's names.

    The first waits and poll intervals stay as on main and the totals set the
    poll counts, with the shared `poll_schedule`; a null total keeps main's default.
    """
    server_total = timeouts.server_ready_s or DEFAULT_SERVER_READY_S
    client_total = timeouts.client_s or DEFAULT_CLIENT_S
    precheck = min(SERVER_PRECHECK_WAIT_S, server_total)
    warmup, server_polls = poll_schedule(server_total - precheck, SERVER_WARMUP_WAIT_S, SERVER_POLL_WAIT_S)
    client_wait, client_polls = poll_schedule(client_total, CLIENT_INITIAL_WAIT_S, CLIENT_POLL_WAIT_S)
    return {
        "server_precheck_wait_s": precheck,
        "server_warmup_wait_s": warmup,
        "server_poll_count": server_polls,
        "server_poll_wait_s": SERVER_POLL_WAIT_S,
        "client_initial_wait_s": client_wait,
        "client_poll_count": client_polls,
        "client_poll_wait_s": CLIENT_POLL_WAIT_S,
    }


AtomBlock = create_model(
    "AtomBlock",
    __base__=_Forbid,
    driver=(Literal["atom", "vllm_atom", "sglang"], "atom"),
    # CLI tokens appended to ``python -m atom.entrypoints.openai_server`` (driver atom).
    atom_args=(List[str], Field(default_factory=list)),
    # CLI tokens appended to ``python3 -m sglang.launch_server`` (driver sglang).
    sglang_args=(List[str], Field(default_factory=list)),
    master_addr=(str, ""),
    reuse_server_across_sweep=(bool, True),
)

# ATOM serves on 8000 unless the config says otherwise.
AtomServerParams = create_model("AtomServerParams", __base__=ServingServerParams, port=(int, 8000))


def _fill_runs_from_sweeps(cls, data):
    if isinstance(data, dict) and not data.get("runs") and isinstance(data.get("sweeps"), dict):
        return {**data, "runs": list(data["sweeps"])}
    return data


def _check_atom(self):
    check_not_implemented("ATOM", not_implemented_names(self, fields=_NOT_IMPLEMENTED_FIELDS))
    server = self.server_params
    atom = self.atom
    nnodes = server.nnodes or 1
    self.container.env = merge_mxfp4_triton_env(self.model.precision, self.container.env, gpu_arch=self.gpu_arch)

    if atom.driver == "atom" and nnodes > 1 and server.pp > 1:
        raise ValueError(
            "atom.driver='atom' with nnodes>1 uses ATOM SPMD data parallel (-dp); "
            "standalone ATOM cannot execute pipeline parallel. For true PP>1 use "
            "atom.driver='vllm_atom' or 'sglang'."
        )
    if atom.driver in ("vllm_atom", "sglang"):
        is_ray = server.engine_args.get("distributed_executor_backend") == "ray"
        if nnodes > 1 and server.pp == 1 and not is_ray:
            raise ValueError(
                f"atom.driver={atom.driver!r} with nnodes={nnodes} requires server_params.pp>1 "
                f"(got pp={server.pp}) for multinode pipeline parallel"
            )
        if server.pp > 1 and nnodes == 1:
            raise ValueError(
                f"server_params.pp={server.pp} > 1 requires nnodes > 1 (got nnodes={nnodes}) "
                f"for atom.driver={atom.driver!r}"
            )
    if atom.driver == "atom" and not atom.atom_args:
        raise ValueError(
            "atom.driver='atom' requires atom.atom_args (inline ATOM openai_server CLI tokens, vLLM-style)"
        )
    if server.engine_args and atom.driver != "vllm_atom":
        raise ValueError(
            f"server_params.engine_args is only read by the vllm_atom driver (atom.driver={atom.driver!r}); "
            "use atom.atom_args or atom.sglang_args"
        )

    cells = self.thresholds.cells
    if self.enforce_thresholds:
        missing = {
            key: sorted(REQUIRED_METRICS - set(cells[key]))
            for key in self.runs
            if key in cells and REQUIRED_METRICS - set(cells[key])
        }
        if missing:
            raise ValueError(f"threshold cells missing required metric specs: {missing}")
    if nnodes > 1 and self.benchmark_params.scaling_baseline_output_throughput is not None:
        lacking = [key for key in self.runs if "scaling_efficiency_pct" not in cells.get(key, {})]
        if lacking:
            message = (
                "multinode config with scaling_baseline_output_throughput requires "
                f"scaling_efficiency_pct in every run cell; missing: {lacking}"
            )
            if self.enforce_thresholds:
                raise ValueError(message)
            warnings.warn(f"{message} (enforce_thresholds=false -> record-only)", stacklevel=2)
    return self


class _AtomVariant(InferenceVariantConfig):
    @property
    def max_model_length(self):
        return self.server_params.max_model_length or DEFAULT_MAX_MODEL_LENGTH

    def expected_cells(self):
        return list(self.runs)

    def cell_key(self, isl, osl, concurrency, **_unused):
        return f"ISL={isl},OSL={osl},TP={self.server_params.tp},PP={self.server_params.pp},CONC={concurrency}"


AtomConfig = create_model(
    "AtomConfig",
    __base__=_AtomVariant,
    __validators__={
        "_fill_runs_from_sweeps": model_validator(mode="before")(_fill_runs_from_sweeps),
        "_check_atom": model_validator(mode="after")(_check_atom),
    },
    # Filled from the config file name ({gpu}_atom_*.json) when the file omits it.
    gpu_arch=(str, ...),
    model=(ModelSpec, ...),
    server_params=(AtomServerParams, ...),
    atom=(AtomBlock, Field(default_factory=AtomBlock)),
    run_card=(AtomRunCard, Field(default_factory=AtomRunCard)),
    platform=(PlatformConfig, Field(default_factory=PlatformConfig)),
    functional=(FunctionalConfig, Field(default_factory=FunctionalConfig)),
)


# ---------- old ATOM keys ----------

_OLD_BACKEND_DRIVERS = {"atom": "atom", "vllm": "vllm_atom", "vllm_atom": "vllm_atom", "sglang": "sglang"}
_OLD_THRESHOLD_KINDS = {"max_ms": "max", "min_tok_s": "min"}
# ATOM metrics renamed to the shared inference names.
_OLD_METRIC_NAMES = {
    "output_tput_per_gpu": "output_throughput_per_gpu",
    "scaling.efficiency_pct": "scaling_efficiency_pct",
}
_OLD_MTP_METRIC_NAMES = {
    "mtp.acceptance_rate": "spec_acceptance_rate",
    "mtp.empty_or_repeat_ratio": "mtp_quality.empty_or_repeat_ratio",
    "accuracy.chat_template_ok": "mtp_quality.chat_template_match",
}
_OLD_NIAH_METRIC_PREFIX = "accuracy.niah_pass_rate__"
_OLD_KEYS = {
    "server_params.tensor_parallelism": "server_params.tp",
    "server_params.pipeline_parallelism": "server_params.pp",
    "server_params.context_length": "server_params.max_model_length",
    "benchmark_params.max_model_length": "server_params.max_model_length",
    "server_params.master_addr": "atom.master_addr",
    "benchmark_params.reuse_server_across_sweep": "atom.reuse_server_across_sweep",
    "accuracy.tasks": "accuracy.lm_eval.tasks",
    "mtp_quality": "accuracy.mtp_quality",
    "thresholds.quant_parity": "thresholds.accuracy.quant_parity",
    # Main never read these, so every value ran the same and each drops at any value.
    "server_params.log_level": OLD_KEY_DROPPED,
    "server_params.max_concurrency": OLD_KEY_DROPPED,
    "server_params.memory_fraction": OLD_KEY_DROPPED,
    "server_params.inference_poll_iterations": OLD_KEY_DROPPED,
    "server_params.benchmark_serv_node": OLD_KEY_DROPPED,
    "server_params.server_node_list": OLD_KEY_DROPPED,
    "benchmark_params.model_num_params": OLD_KEY_DROPPED,
    "benchmark_params.peak_gpu_tflops": OLD_KEY_DROPPED,
    "benchmark_params.backend": OLD_KEY_DROPPED,
    "quant_parity.reference_config_stem": OLD_KEY_DROPPED,
}
# Dropped keys with an old default: each drops at it, and any other value fails.
_DEAD_KEY_DEFAULTS = {
    ("server_params", "tokenizer_mode"): "auto",
    ("benchmark_params", "metric_percentiles"): "95,99",
}


def _section(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _old_driver(config):
    backend = _section(config, "server_params").get("backend", "atom")
    driver = _OLD_BACKEND_DRIVERS.get(str(backend).lower())
    if driver is None:
        raise ValueError(f"unsupported server_params.backend for atom suite: {backend!r}")
    return driver


def _backend_rule(config):
    if "backend" not in _section(config, "server_params"):
        return {}
    return {"server_params.backend": OldKey("atom.driver", value=_old_driver(config))}


def _first_set(section, *names):
    for name in names:
        value = section.get(name)
        if value not in (None, ""):
            return value
    return None


def _ports_rule(config):
    server = _section(config, "server_params")
    rows = {}
    # The proxy router port wins over port_no, and master_port over dist_init_port.
    port = _first_set(server, "proxy_router_serv_port", "port_no")
    for name in ("proxy_router_serv_port", "port_no"):
        if name in server and port is not None:
            rows[f"server_params.{name}"] = OldKey("server_params.port", value=port)
    master = _first_set(server, "master_port", "dist_init_port")
    if "dist_init_port" in server and master is not None:
        rows["server_params.dist_init_port"] = OldKey("server_params.master_port", value=master)
    return rows


def _flags_rule(config):
    server = _section(config, "server_params")
    rows = {}
    if "serve_args" in server and isinstance(server["serve_args"], dict):
        if _old_driver(config) != "vllm_atom":
            raise ValueError("server_params.serve_args is only read by the vllm_atom driver")
        snake = {str(name).replace("-", "_"): value for name, value in server["serve_args"].items()}
        rows["server_params.serve_args"] = OldKey("server_params.engine_args", value=snake)
    if "add_flags" in server:
        if _old_driver(config) != "sglang":
            raise ValueError("server_params.add_flags is only read by the sglang driver")
        rows["server_params.add_flags"] = OldKey("atom.sglang_args")
    return rows


SOCKET_NETDEV_ENV = ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME")


def _is_multinode(config):
    try:
        return int(str(_section(config, "server_params").get("nnodes") or 1)) > 1
    except ValueError:
        return False


def _merged_old_env(server, args):
    """The env main ran with: ``runtime.args.env`` over ``server_params.env``, nulls skipped."""
    env = dict(server.get("env")) if isinstance(server.get("env"), dict) else {}
    if isinstance(args.get("env"), dict):
        env.update({str(name): str(value) for name, value in args["env"].items() if value is not None})
    return env


def _env_rows(server, args, env):
    rows = {}
    for path, block in (
        (("server_params", "env"), server.get("env")),
        (("container", "runtime", "args", "env"), args.get("env")),
    ):
        if not isinstance(block, dict):
            continue
        if not block:
            rows[path] = OLD_KEY_DROPPED
        for name, value in block.items():
            if value is None and path[0] == "container":
                rows[(*path, name)] = OLD_KEY_DROPPED
            else:
                rows[(*path, name)] = OldKey(("container", "env", name), value=env[name])
    return rows


def _device_rows(server, env, multinode):
    """Explicit device keys become the variables main exported on a multinode run.

    The server's own env won over them. ``auto`` and an HCA name in ``ib_netdev``
    left discovery in charge, and a single-node run never read either key, so
    those drop.
    """
    rows = {}
    if "ib_hca_devices" in server:
        hcas = server["ib_hca_devices"]
        if hcas is None or hcas == "auto" or hcas == []:
            rows["server_params.ib_hca_devices"] = OLD_KEY_DROPPED
        elif not isinstance(hcas, list):
            rows["server_params.ib_hca_devices"] = OLD_KEY_UNMAPPED
        elif multinode and "NCCL_IB_HCA" not in env:
            rows["server_params.ib_hca_devices"] = OldKey(
                ("container", "env", "NCCL_IB_HCA"), value=",".join(str(name) for name in hcas)
            )
        else:
            rows["server_params.ib_hca_devices"] = OLD_KEY_DROPPED
    if "ib_netdev" in server:
        netdev = str(server["ib_netdev"] or "").strip()
        names = [name for name in SOCKET_NETDEV_ENV if name not in env]
        explicit = netdev and netdev.lower() != "auto" and not _IB_HCA_NETDEV_RE.match(netdev)
        if not (explicit and multinode and names):
            rows["server_params.ib_netdev"] = OLD_KEY_DROPPED
        else:
            rows["server_params.ib_netdev"] = OldKey(("container", "env", names[0]), value=netdev)
            for name in names[1:]:
                rows[("server_params", "ib_netdev", name)] = OldKey(("container", "env", name), value=netdev)
    return rows


def _env_rule(config):
    server = _section(config, "server_params")
    args = _section(_section(_section(config, "container"), "runtime"), "args")
    env = _merged_old_env(server, args)
    return {**_env_rows(server, args, env), **_device_rows(server, env, _is_multinode(config))}


def _client_rule(config):
    benchmark = _section(config, "benchmark_params")
    if "data_set_name" not in benchmark:
        return {}
    if benchmark["data_set_name"] == "random":
        return {"benchmark_params.data_set_name": OLD_KEY_DROPPED}
    return {"benchmark_params.data_set_name": OldKey("benchmark_params.client_args.dataset_name")}


_OLD_SERVER_WAITS = (
    ("server_params", "server_precheck_wait_s", SERVER_PRECHECK_WAIT_S),
    ("server_params", "server_warmup_wait_s", SERVER_WARMUP_WAIT_S),
    ("server_params", "server_poll_count", 60),
    ("server_params", "server_poll_wait_time", SERVER_POLL_WAIT_S),
)
# A serving config's default count; a legacy-layout config carries its own 50.
_OLD_CLIENT_WAITS = (
    ("benchmark_params", "client_initial_wait_s", CLIENT_INITIAL_WAIT_S),
    ("benchmark_params", "client_poll_count", 80),
    ("benchmark_params", "client_poll_wait_time", CLIENT_POLL_WAIT_S),
)


def _first_waits_plus_polls(*values):
    *first_waits, polls, per_poll = values
    return sum(first_waits) + polls * per_poll


_server_timeout = old_timeout_rule("timeouts.server_ready_s", _OLD_SERVER_WAITS, _first_waits_plus_polls)
_client_timeout_rule = old_timeout_rule("timeouts.client_s", _OLD_CLIENT_WAITS, _first_waits_plus_polls)


def _server_timeout_rule(config):
    """The server waits from server_params, else benchmark_params, as main read them."""
    server, bench = _section(config, "server_params"), _section(config, "benchmark_params")
    names = [name for _section_name, name, _default in _OLD_SERVER_WAITS]
    fallback = {name: bench[name] for name in names if name in bench and name not in server}
    rows = _server_timeout({**config, "server_params": {**server, **fallback}})
    for name in fallback:
        rows[f"benchmark_params.{name}"] = rows.pop(f"server_params.{name}")
    for name in names:
        if name in bench and name in server:
            rows[f"benchmark_params.{name}"] = OLD_KEY_DROPPED
    return rows


def _accuracy_rule(config):
    """quant_parity moves under accuracy without its dropped key; long-context cells become niah evals."""
    rows = {}
    if isinstance(config.get("quant_parity"), dict):
        kept = {k: v for k, v in config["quant_parity"].items() if k != "reference_config_stem"}
        rows["quant_parity"] = OldKey("accuracy.quant_parity", value=kept)
    cells = _section(config, "long_context_accuracy").get("cells")
    if isinstance(cells, list) and all(isinstance(cell, dict) for cell in cells):
        rows["long_context_accuracy.cells"] = OldKey(
            "accuracy.custom_eval", value=[{"type": "niah", **cell} for cell in cells]
        )
    return rows


def _renamed_specs(specs, names, where):
    """``specs`` with each old metric name in ``names`` renamed; a section that sets both names fails."""
    renamed = {}
    for metric, spec in specs.items():
        new = names.get(metric, metric)
        if new != metric and new in specs:
            raise ValueError(f"thresholds {where} sets both {metric} and {new}; keep {new}")
        renamed[new] = spec
    return renamed


def _niah_names(entry_id):
    return {f"{_OLD_NIAH_METRIC_PREFIX}{entry_id}": "pass_rate"}


def _accuracy_threshold_rule(config):
    """The MTP and long-context threshold sections move under accuracy, with the shared metric names."""
    thresholds = _section(config, "thresholds")
    accuracy = _section(thresholds, "accuracy")
    rows = {}
    if isinstance(thresholds.get("mtp_quality"), dict):
        value = _renamed_specs(thresholds["mtp_quality"], _OLD_MTP_METRIC_NAMES, "mtp_quality")
        rows["thresholds.mtp_quality"] = OldKey("thresholds.accuracy.mtp_quality", value=value)
    mtp = _section(accuracy, "mtp_quality")
    _renamed_specs(mtp, _OLD_MTP_METRIC_NAMES, "accuracy.mtp_quality")
    for old, new in _OLD_MTP_METRIC_NAMES.items():
        if old in mtp:
            rows[("thresholds", "accuracy", "mtp_quality", old)] = ("thresholds", "accuracy", "mtp_quality", new)
    if isinstance(thresholds.get("long_context_accuracy"), dict):
        value = {
            entry_id: _renamed_specs(specs, _niah_names(entry_id), f"long_context_accuracy.{entry_id}")
            if isinstance(specs, dict)
            else specs
            for entry_id, specs in thresholds["long_context_accuracy"].items()
        }
        rows["thresholds.long_context_accuracy"] = OldKey("thresholds.accuracy.custom_eval", value=value)
    for entry_id, specs in _section(accuracy, "custom_eval").items():
        if not isinstance(specs, dict):
            continue
        _renamed_specs(specs, _niah_names(entry_id), f"accuracy.custom_eval.{entry_id}")
        old = f"{_OLD_NIAH_METRIC_PREFIX}{entry_id}"
        if old in specs:
            rows[("thresholds", "accuracy", "custom_eval", entry_id, old)] = (
                "thresholds",
                "accuracy",
                "custom_eval",
                entry_id,
                "pass_rate",
            )
    return rows


def _fixed_value_row(value, expected):
    return OLD_KEY_DROPPED if value == expected else OLD_KEY_UNMAPPED


def _dead_default_rule(config):
    rows = {}
    for (section, name), default in _DEAD_KEY_DEFAULTS.items():
        if name in _section(config, section):
            value = str(_section(config, section)[name]).replace(" ", "")
            rows[f"{section}.{name}"] = _fixed_value_row(value, default)
    return rows


def _gpu_arch_rule(file_gpu_arch):
    """``gpu_arch`` drops when it matches the file name and fails when it does not."""

    def rule(config):
        if file_gpu_arch is None or "gpu_arch" not in config:
            return {}
        return {"gpu_arch": _fixed_value_row(str(config["gpu_arch"]).strip(), file_gpu_arch)}

    return rule


def _file_gpu_arch(config_path):
    try:
        return gpu_arch_from_config_path(config_path)
    except ValueError:
        return None


# ---------- legacy ATOM layout (params, roles, sweep, profiles) ----------

_LEGACY_SHARED_KEYS = frozenset({"schema_version", "framework", "gpu_arch", "paths", "model", "threshold_json"})
_LEGACY_LAYOUT_KEYS = frozenset(
    {"schema_version", "framework", "default_profile", "profiles", "params", "roles", "sweep"}
)
_LEGACY_LAYOUT_MESSAGE = (
    "Deprecated ATOM config layout (params, roles, sweep, profiles). Use server_params, "
    "benchmark_params, atom and sweeps; the old layout will be removed in a future release."
)
_PROFILES_MESSAGE = (
    " This run uses the default profile {profile!r}; split each profile into its own config file, "
    "<stem>_<profile>.json, with one threshold file per profile."
)
# Each legacy params key goes to the serving-schema path the old-key table maps,
# or to its current path where the serving schema has none.
_LEGACY_PARAM_PATHS = {
    "driver": "server_params.backend",
    "tensor_parallelism": "server_params.tensor_parallelism",
    "pipeline_parallel_size": "server_params.pipeline_parallelism",
    "nnodes": "server_params.nnodes",
    "port_no": "server_params.port_no",
    "master_addr": "server_params.master_addr",
    "master_port": "server_params.master_port",
    "server_precheck_wait_s": "server_params.server_precheck_wait_s",
    "server_warmup_wait_s": "server_params.server_warmup_wait_s",
    "server_poll_count": "server_params.server_poll_count",
    "server_poll_wait_time": "server_params.server_poll_wait_time",
    "max_model_length": "benchmark_params.max_model_length",
    "dataset_name": "benchmark_params.data_set_name",
    "num_prompts": "benchmark_params.num_prompts",
    "random_range_ratio": "benchmark_params.random_range_ratio",
    "metric_percentiles": "benchmark_params.metric_percentiles",
    "client_poll_count": "benchmark_params.client_poll_count",
    "client_poll_wait_time": "benchmark_params.client_poll_wait_time",
    "reuse_server_across_sweep": "benchmark_params.reuse_server_across_sweep",
    "scaling_baseline_output_throughput": "benchmark_params.scaling_baseline_output_throughput",
    "seed": "benchmark_params.seed",
    "request_rate": "benchmark_params.request_rate",
    "burstiness": "benchmark_params.burstiness",
    "random_prefix_len": "benchmark_params.random_prefix_len",
    "tokenizer_mode": "benchmark_params.tokenizer_mode",
    "client_initial_wait_s": "benchmark_params.client_initial_wait_s",
}
# Legacy defaults that differ from the current ones. A legacy file that omits
# one of these ran with the legacy value, so it is written in.
_LEGACY_PARAM_DEFAULTS = {
    "driver": "vllm",
    "tensor_parallelism": "8",
    "num_prompts": "1000",
    "random_range_ratio": "0.8",
    "max_model_length": "8192",
    "client_poll_count": "50",
    "reuse_server_across_sweep": "false",
}
# Legacy params with no current field; every run used these values.
_LEGACY_FIXED_PARAMS = {
    "backend": "vllm",
    "base_url": "http://0.0.0.0",
    "percentile_metrics": "ttft,tpot,itl,e2el",
    "bench_max_failed_requests": "0",
    "result_filename": "results",
}
_LEGACY_ROLE_PATHS = {
    "env": "server_params.env",
    "serve_args": "server_params.serve_args",
    "ib_hca_devices": "server_params.ib_hca_devices",
    "ib_netdev": "server_params.ib_netdev",
    "atom_args": "atom.atom_args",
    "sglang_args": "atom.sglang_args",
}


def _is_legacy_layout(raw):
    return any(isinstance(raw.get(name), dict) for name in ("params", "roles", "profiles"))


def _legacy_profile(raw):
    """The flat config and threshold cells the legacy loader picked with no profile option."""
    thresholds = raw.get("thresholds") or {}
    profiles = raw.get("profiles") if isinstance(raw.get("profiles"), dict) else None
    if profiles is None:
        flat, threshold_name = dict(raw), "perf"
    else:
        selected = str(raw.get("default_profile") or "").strip()
        if selected not in profiles:
            raise ValueError(
                f"default_profile {selected!r} is not one of the profiles ({', '.join(sorted(profiles))}); "
                "split each profile into its own config file"
            )
        body = dict(profiles[selected])
        threshold_name = str(body.pop("threshold_profile", None) or selected).strip()
        flat = {**{k: raw[k] for k in _LEGACY_SHARED_KEYS if k in raw}, **body}
    threshold_profiles = thresholds.get("profiles")
    if isinstance(threshold_profiles, dict):
        if threshold_name not in threshold_profiles:
            known = ", ".join(sorted(threshold_profiles))
            raise ValueError(f"threshold file has no profile {threshold_name!r} (known: {known})")
        thresholds = dict(threshold_profiles[threshold_name])
    return flat, thresholds


def _set_path(config, path, value):
    section, _, name = path.partition(".")
    config.setdefault(section, {})[name] = value


def _legacy_client_args(extra):
    """``params.bench_extra_args`` as client flags; the client appended the same tokens."""
    flags = {}
    tokens = shlex.split(extra)
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ValueError(f"params.bench_extra_args: {token!r} is not a --flag; use benchmark_params.client_args")
        name, has_equals, value = token[2:].partition("=")
        if not has_equals:
            if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                index += 1
                value = tokens[index]
            else:
                value = True
        name = name.replace("-", "_")
        if name in flags:
            raise ValueError(f"params.bench_extra_args: --{name} given twice")
        flags[name] = value
        index += 1
    return flags


def _legacy_cells(sweep, tp, pp):
    by_name = {combo["name"]: combo for combo in sweep.get("sequence_combinations") or []}
    return [
        f"ISL={by_name[run['combo']]['isl']},OSL={by_name[run['combo']]['osl']},TP={tp},PP={pp},CONC={run['concurrency']}"
        for run in sweep.get("runs") or []
    ]


def _legacy_to_serving(raw):
    """A legacy-layout config in the serving layout, which the ATOM old-key table then maps."""
    flat, thresholds = _legacy_profile(raw)
    params = {**_LEGACY_PARAM_DEFAULTS, **(flat.get("params") or {})}
    config = {k: v for k, v in flat.items() if k not in _LEGACY_LAYOUT_KEYS}
    config["server_params"] = {"model": (flat.get("model") or {}).get("id", "")}
    config["benchmark_params"] = {}
    for name, value in params.items():
        if name in _LEGACY_FIXED_PARAMS:
            if str(value).strip() != _LEGACY_FIXED_PARAMS[name]:
                raise ValueError(f"params.{name}: no current field; only {_LEGACY_FIXED_PARAMS[name]!r} is supported")
        elif name == "bench_extra_args":
            if str(value).strip():
                config["benchmark_params"]["client_args"] = _legacy_client_args(str(value))
        elif name not in _LEGACY_PARAM_PATHS:
            raise ValueError(f"params.{name}: not an ATOM params key")
        elif not (name == "scaling_baseline_output_throughput" and not str(value).strip()):
            _set_path(config, _LEGACY_PARAM_PATHS[name], value)
    for name, value in ((flat.get("roles") or {}).get("server") or {}).items():
        if name not in _LEGACY_ROLE_PATHS:
            raise ValueError(f"roles.server.{name}: not an ATOM roles.server key")
        if value or name in ("atom_args", "env"):
            _set_path(config, _LEGACY_ROLE_PATHS[name], value)

    if isinstance(flat.get("sweep"), dict) and "sweeps" not in flat:
        cells = _legacy_cells(flat["sweep"], params["tensor_parallelism"], params.get("pipeline_parallel_size", "1"))
        config["sweeps"], config["runs"] = {cell: {} for cell in cells}, cells
    else:
        config["runs"] = [run if isinstance(run, str) else str(run["combo"]) for run in config.get("runs") or []]
    kept = set(config["runs"] or config.get("sweeps") or ())
    config["thresholds"] = {k: v for k, v in thresholds.items() if not (str(k).startswith("ISL=") and k not in kept)}
    return config


def resolve_old_atom_keys(raw, file_gpu_arch=None):
    """Map an old ATOM config, with its attached ``thresholds``, to the current names.

    A legacy-layout config (``params``, ``roles``, ``sweep``, ``profiles``) is
    first laid out as a serving config, as the legacy loader picked it with no
    profile option: a ``profiles`` config runs its ``default_profile``. Returns
    the converted config and one warning message, or the input and ``None``
    when it holds no old key.
    """
    layout = None
    if _is_legacy_layout(raw):
        layout = _LEGACY_LAYOUT_MESSAGE
        if isinstance(raw.get("profiles"), dict):
            layout += _PROFILES_MESSAGE.format(profile=str(raw.get("default_profile") or "").strip())
        raw = _legacy_to_serving(raw)
    converted, message = resolve_old_keys(
        raw,
        _OLD_KEYS,
        rules=(
            _backend_rule,
            _ports_rule,
            _flags_rule,
            _env_rule,
            _client_rule,
            _server_timeout_rule,
            _client_timeout_rule,
            _accuracy_rule,
            _accuracy_threshold_rule,
            _dead_default_rule,
            _gpu_arch_rule(file_gpu_arch),
            old_cell_kind_rule(_OLD_THRESHOLD_KINDS, names=_OLD_METRIC_NAMES),
            old_accuracy_rule(_OLD_THRESHOLD_KINDS),
        ),
        message="Deprecated ATOM config keys: {keys}. Use the new names; old keys will be removed in a future release.",
        label="ATOM config",
    )
    return converted, " ".join(part for part in (layout, message) if part) or None


def load_inference_config(config_path, cluster_dict, warn=True):
    """Load and validate one ATOM config against its resolved cluster dict.

    Runs the shared inference load path with `AtomConfig` and ATOM's old-key
    tables: placeholders, the threshold file it names (none records every
    metric without gating), one warning naming each old key unless ``warn`` is
    false, then validation. ``gpu_arch`` comes from the
    ``{gpu}_atom_*.json`` file name; a config's own ``gpu_arch`` must match it,
    and is kept only when the file name has no such prefix. A config that does
    not validate raises `ConfigError` naming each field, never a value.
    """
    file_gpu_arch = _file_gpu_arch(config_path)

    def resolve_old(raw):
        converted, message = resolve_old_atom_keys(raw, file_gpu_arch)
        if not str(converted.get("gpu_arch") or "").strip():
            converted = {**converted, "gpu_arch": gpu_arch_from_config_path(config_path)}
        return converted, message

    return load_inference_variant(
        config_path,
        cluster_dict,
        AtomConfig,
        "ATOM",
        resolve_old=resolve_old,
        gated=UNIFIED_GATED_METRICS,
        required=REQUIRED_METRICS,
        unreported=UNFILLED_METRICS,
        warn=warn,
    )
