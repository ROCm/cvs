'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

ATOM config model, loader and the helpers the job, the suite and the reports
share: the run card, the MXFP4 Triton env defaults, ``gpu_arch`` from the config
file name, the pytest cell parametrization, the server reuse key, and the
container block with its read-only Hugging Face token mount.

``AtomConfig`` and ``load_variant`` are the ATOM config on the shared inference
load path, with the old-key tables that map 0.3.0 ATOM configs to it.
'''

from __future__ import annotations

import re
import shlex
import warnings
from pathlib import Path
from typing import List, Optional, Union

from pydantic import Field, create_model, field_validator, model_validator
from typing_extensions import Literal

from cvs.lib import globals
from cvs.lib.inference.atom.atom_parsing import GATED_METRICS
from cvs.lib.inference.utils.serving_flags import merged_container, model_requires_hf_download, refuse_false
from cvs.lib.utils.config_loader import ConfigError  # noqa: F401 - re-exported for ATOM callers
from cvs.lib.utils.config_loader import _Forbid
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    OldKey,
    ServingServerParams,
    check_flags,
    check_not_implemented,
    not_implemented_names,
    old_accuracy_rule,
    old_cell_kind_rule,
    old_timeout_rule,
    parse_cell_key,
    poll_schedule,
    resolve_old_keys,
)

log = globals.log

# Written by test_discover_topology / resolve_multinode_fabric — not user env.
_IB_HCA_NETDEV_RE = re.compile(r"^mlx5_\d+$", re.IGNORECASE)

# MI300X MXFP4 MoE + A4W4 GEMM require Triton; aiter A4W4 is unsupported on gfx942.
# atom.utils.envs treats only "1" as true — "true" is ignored.
# gfx950 (MI355X) has native MXFP4; do not force the Triton fallback there.
_MXFP4_TRITON_ENV = {
    "ATOM_USE_TRITON_MOE": "1",
    "ATOM_USE_TRITON_GEMM": "1",
}
_GFX942_ARCHES = frozenset({"mi3xx", "mi300x", "mi325x"})


def merge_mxfp4_triton_env(precision, env, gpu_arch=""):
    """Return server env with MXFP4 Triton defaults on gfx942 when unset."""
    merged = dict(env or {})
    if (precision or "").lower() != "mxfp4":
        return merged
    arch = (gpu_arch or "").strip().lower()
    if not arch or arch in _GFX942_ARCHES:
        for key, value in _MXFP4_TRITON_ENV.items():
            merged.setdefault(key, value)
    for key in _MXFP4_TRITON_ENV:
        if str(merged.get(key, "")).lower() == "true":
            merged[key] = "1"
    return merged


def resolved_atom_image_pin(variant):
    container = getattr(variant, "container", None)
    return str(getattr(container, "image", "") or "").strip()


def run_cells(variant):
    """Return ``(cases, ids)`` for pytest: one ``(seq_combo, concurrency)`` per run, in run order."""
    cases = []
    ids = []
    for key in variant.runs:
        axes = parse_cell_key(key)
        combo = {
            "name": f"isl{axes['isl']}_osl{axes['osl']}",
            "isl": str(axes["isl"]),
            "osl": str(axes["osl"]),
        }
        cases.append((combo, axes["concurrency"]))
        ids.append(f"{combo['name']}-conc{axes['concurrency']}")
    return cases, ids


def server_session_key(variant, isl, osl):
    """Stable key for server reuse across sweep cells with identical model/shape."""
    server = variant.server_params
    return (
        variant.model_id,
        variant.atom.driver,
        str(isl),
        str(osl),
        tuple(sorted(server.engine_args.items())),
        str(server.tp),
        str(server.nnodes or 1),
        str(server.pp),
        str(server.master_port),
    )


def expand_sweep_parametrize(variant, fixturenames):
    """Build pytest parametrize args for inference or metric-tier collection."""
    from cvs.lib.inference.atom.atom_parsing import METRIC_TIER_ORDER

    cases, ids = run_cells(variant)
    if "metric_tier" in fixturenames:
        if not cases:
            return None
        tier_cases = []
        tier_ids = []
        for (combo, c), cid in zip(cases, ids):
            for tier in METRIC_TIER_ORDER:
                tier_cases.append((combo, c, tier))
                tier_ids.append(f"{cid}-{tier}")
        return ("seq_combo,concurrency,metric_tier", tier_cases, tier_ids)
    if "seq_combo" in fixturenames and "concurrency" in fixturenames and cases:
        return ("seq_combo,concurrency", cases, ids)
    return None


_CONFIG_STEM_GPU_ARCH = re.compile(r"^([^_]+)_atom_")


def gpu_arch_from_config_path(config_path):
    """The GPU architecture in a ``{gpu}_atom_*.json`` config file name."""
    stem = Path(config_path).stem
    match = _CONFIG_STEM_GPU_ARCH.match(stem)
    if not match:
        raise ValueError(f"config filename must be {{gpu}}_atom_*.json to name the GPU (got {Path(config_path).name})")
    return match.group(1)


CONTAINER_HF_TOKEN_PATH = "/run/secrets/hf_token"


def hf_token_file_to_check(variant):
    """The token path every GPU node must hold before the run, or "" when none is needed.

    A set path is bind-mounted whatever the model, so it must exist on every
    node or docker creates it there as a root-owned directory. A hub id cannot
    run without a token, so an empty path is a config error, named here rather
    than as a failed ``test -f ''`` over SSH.
    """
    token_file = str(variant.paths.hf_token_file or "").strip()
    if not token_file and model_requires_hf_download(variant.model_id):
        raise ValueError(
            f"paths.hf_token_file must be set: server_params.model {variant.model_id!r} is a Hugging Face hub id"
        )
    return token_file


SECRET_ENV_KEYS = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"})


def _without_secret_env(env):
    if not isinstance(env, dict):
        return env
    return {key: value for key, value in env.items() if key not in SECRET_ENV_KEYS}


def _token_volume_parts(entry):
    parts = str(entry).split(":")
    if len(parts) >= 2 and parts[1] == CONTAINER_HF_TOKEN_PATH:
        return parts
    return None


def bind_hf_token_volume(block, host_path):
    """Bind ``host_path`` at the container token path, always read-only.

    An existing mount of that path is rewritten to ``:ro`` so a writable mapping
    cannot leave the host credential modifiable from inside the container.
    """
    host_path = str(host_path or "").strip()
    if not host_path or not isinstance(block, dict):
        return block
    runtime = block.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        return block
    args = runtime.setdefault("args", {})
    if not isinstance(args, dict):
        return block
    volumes = []
    saw_token_mount = False
    for entry in list(args.get("volumes") or []):
        parts = _token_volume_parts(entry)
        if parts is None:
            volumes.append(entry)
            continue
        saw_token_mount = True
        options = parts[2].split(",") if len(parts) >= 3 else []
        if "ro" in options:
            volumes.append(str(entry))
            continue
        host = parts[0] or host_path
        volumes.append(f"{host}:{CONTAINER_HF_TOKEN_PATH}:ro")
    if not saw_token_mount:
        volumes.append(f"{host_path}:{CONTAINER_HF_TOKEN_PATH}:ro")
    args["volumes"] = volumes
    return block


def atom_container_block(cluster_dict, variant):
    """The shared merged container block, minus secrets, plus the token file mount.

    Secret env keys are removed after the merge. Stripping the variant first
    would leave a token set in the cluster ``container.env`` or in
    ``runtime.args.env``, and both of those become ``docker -e`` flags.
    The token volume is appended after the merge. Putting it on the variant
    block first would replace cluster fallback volumes, because list values
    are replaced rather than concatenated.
    """
    merged = merged_container(cluster_dict, variant)
    blocks = [merged]
    runtime = merged.get("runtime")
    args = runtime.get("args") if isinstance(runtime, dict) else None
    if isinstance(args, dict):
        blocks.append(args)
    for block in blocks:
        if isinstance(block.get("env"), dict):
            block["env"] = _without_secret_env(block["env"])
    return bind_hf_token_volume(merged, variant.paths.hf_token_file)


# ---------- ATOM config on the shared inference load path ----------
# The server flags each driver's job writes itself; engine_args may not set them.
_HARNESS_FLAGS = {
    "atom": frozenset({"model", "server_port", "max_model_len"}),
    "vllm_atom": frozenset(
        {
            "host",
            "port",
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "max_model_len",
            "headless",
            "distributed_executor_backend",
            "nnodes",
            "node_rank",
            "master_addr",
            "master_port",
        }
    ),
    "sglang": frozenset({"host", "port", "model_path", "tp", "pp_size", "nnodes", "node_rank", "dist_init_addr"}),
}
# Flags that set the context length; on the atom and vllm_atom drivers the old-key rules fold them into
# server_params.max_model_length.
_CONTEXT_FLAGS = ("context_length", "max_model_len")

# Shared fields ATOM does not run yet, one entry each so a later ticket can drop
# one without touching the others, in the order the error names them. ATOM runs
# custom_eval (its NIAH long-context cells) and quant_parity and mtp_quality.
_NOT_IMPLEMENTED_FIELDS = (
    "server_params.dp",
    "server_params.ep",
    "server_params.prefill_nnodes",
    "server_params.prefill_engine_args",
    "server_params.decode_engine_args",
    "server_params.kv_transfer_backend",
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
# With thresholds enforced, every run needs a spec for each of ATOM's own gated
# metrics (not the shared UNIFIED_GATED_METRICS), as on main.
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
)


def _normalize_ib_netdev(cls, value):
    raw = (value or "").strip()
    if raw and raw.lower() != "auto" and _IB_HCA_NETDEV_RE.match(raw):
        log.warning(
            "ib_netdev=%r looks like an IB HCA name; coercing to 'auto' "
            "(socket netdev is discovered from cluster IPs at runtime)",
            raw,
        )
        return "auto"
    return value


def _check_atom(self):
    server = self.server_params
    atom = self.atom
    nnodes = server.nnodes or 1
    unreported = _QUEUE_PREFILL_METRICS if atom.driver in _DRIVERS_WITHOUT_QUEUE_PREFILL else frozenset()
    check_not_implemented("ATOM", not_implemented_names(self, fields=_NOT_IMPLEMENTED_FIELDS, metrics=unreported))
    check_flags(server.engine_args, "server_params.engine_args", _HARNESS_FLAGS[atom.driver])
    refuse_false(server.engine_args, "server_params.engine_args")

    if atom.driver == "atom" and nnodes > 1 and server.pp > 1:
        raise ValueError(
            "atom.driver='atom' with nnodes>1 uses ATOM SPMD data parallel (-dp); "
            "standalone ATOM cannot execute pipeline parallel. For true PP>1 use "
            "atom.driver='vllm_atom' or 'sglang'."
        )
    if atom.driver in ("vllm_atom", "sglang"):
        if nnodes > 1 and server.pp == 1:
            raise ValueError(
                f"atom.driver={atom.driver!r} with nnodes={nnodes} requires server_params.pp>1 "
                f"(got pp={server.pp}) for multinode pipeline parallel"
            )
        if server.pp > 1 and nnodes == 1:
            raise ValueError(
                f"server_params.pp={server.pp} > 1 requires nnodes > 1 (got nnodes={nnodes}) "
                f"for atom.driver={atom.driver!r}"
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
    def model_id(self):
        return self.server_params.model

    def expected_cells(self):
        return list(self.runs)

    def cell_key(self, isl, osl, concurrency, **_unused):
        return f"ISL={isl},OSL={osl},TP={self.server_params.tp},PP={self.server_params.pp},CONC={concurrency}"


AtomConfig = create_model(
    "AtomConfig",
    __base__=_AtomVariant,
    __validators__={
        "_normalize_ib_netdev": field_validator("ib_netdev", mode="after")(_normalize_ib_netdev),
        "_check_atom": model_validator(mode="after")(_check_atom),
    },
    server_params=(ServingServerParams, ...),
    atom=(AtomBlock, Field(default_factory=AtomBlock)),
    # "auto" discovers the devices at run time; an explicit list is checked at preflight.
    ib_hca_devices=(Union[Literal["auto"], List[str], None], "auto"),
    ib_netdev=(Optional[str], None),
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
    # Every driver's job takes the head host, so master_addr needs no field.
    "server_params.master_addr": OLD_KEY_DROPPED,
    "server_params.ib_hca_devices": "ib_hca_devices",
    "server_params.ib_netdev": "ib_netdev",
    "accuracy.tasks": "accuracy.lm_eval.tasks",
    "mtp_quality": "accuracy.mtp_quality",
    "thresholds.quant_parity": "thresholds.accuracy.quant_parity",
    # The architecture comes from the file name, so no field holds it.
    "gpu_arch": OLD_KEY_DROPPED,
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
# The old key that carried each driver's native server flags.
_OLD_FLAG_KEYS = {"serve_args": "vllm_atom", "add_flags": "sglang", "atom_args": "atom"}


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


def _model_rule(config):
    """``model.id`` is the model name main passed to the server; it wins over ``server_params.model``."""
    model = _section(config, "model")
    rows = {}
    if "id" in model:
        named = isinstance(model["id"], str) and model["id"].strip()
        rows["model.id"] = OldKey("server_params.model", conflict="replace") if named else OLD_KEY_DROPPED
    if "remote" in model:
        rows["model.remote"] = _fixed_value_row(model["remote"], 0)
    return rows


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


_NEGATIVE_NUMBER = re.compile(r"-\d")


def _is_value(token):
    return not token.startswith("-") or bool(_NEGATIVE_NUMBER.match(token))


def _parse_flags(tokens, where):
    """Command-line tokens as a snake_case flag map; a flag with no value is true."""
    flags = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if _is_value(token):
            raise ValueError(f"{where}: token {index + 1} is not a flag; write each value after its flag")
        name, has_equals, value = token.lstrip("-").partition("=")
        if not has_equals:
            if index + 1 < len(tokens) and _is_value(tokens[index + 1]):
                index += 1
                value = tokens[index]
            else:
                value = True
        name = name.replace("-", "_")
        if name in flags:
            raise ValueError(f"{where}: --{name} given twice")
        flags[name] = value
        index += 1
    return flags


def _flags_rule(config):
    """The native server flags of each driver become ``server_params.engine_args``.

    ``serve_args`` is already a flag map; ``add_flags`` and ``atom_args`` are
    command-line tokens. ATOM's ``-tp`` is ``server_params.tp``, so it must
    agree and leaves the map.
    """
    server = _section(config, "server_params")
    present = [name for name in _OLD_FLAG_KEYS if name in server]
    if not present:
        return {}
    rows = {}
    context_given = False
    driver = _old_driver(config)
    for name in present:
        where = f"server_params.{name}"
        value = server[name]
        if not value:
            rows[where] = OLD_KEY_DROPPED
            continue
        if driver != _OLD_FLAG_KEYS[name]:
            raise ValueError(f"{where} is only read by the {_OLD_FLAG_KEYS[name]} driver")
        if name == "serve_args":
            if not isinstance(value, dict):
                raise ValueError(f"{where} must be an object of flags")
            flags = {str(flag).replace("-", "_"): flag_value for flag, flag_value in value.items()}
        else:
            if not isinstance(value, list):
                raise ValueError(f"{where} must be a list of command-line tokens")
            flags = _parse_flags([str(item) for item in value], where)
        if name == "atom_args" and "tp" in flags:
            tp = str(server.get("tensor_parallelism", "8")).strip()
            if str(flags.pop("tp")) != tp:
                raise ValueError(f"{where}: -tp must equal server_params.tensor_parallelism")
        # sglang's --context-length went to the server as written; max_model_length bounds only its client.
        context = [key for key in _CONTEXT_FLAGS if key in flags] if name != "add_flags" else []
        if context:
            if context_given or len(context) > 1:
                raise ValueError(f"{where}: give the context length once, as server_params.max_model_length")
            context_given = True
            flag = context[0]
            old_flag = ("server_params", f"{name} --{flag.replace('_', '-')}")
            rows[old_flag] = OldKey("server_params.max_model_length", value=flags.pop(flag))
        rows[where] = OldKey("server_params.engine_args", value=flags)
    return rows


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


def _env_rule(file_gpu_arch):
    """Both old env blocks move to ``container.env``, with the MXFP4 defaults main added.

    Main added the Triton variables when ``model.precision`` was mxfp4 on a
    gfx942 GPU, read from the config's ``gpu_arch`` or else the file name. No
    field holds either now, so they are written into ``container.env`` and an
    existing value of the same name wins.
    """

    def rule(config):
        server = _section(config, "server_params")
        args = _section(_section(_section(config, "container"), "runtime"), "args")
        model = _section(config, "model")
        existing = _section(_section(config, "container"), "env")
        env = _merged_old_env(server, args)
        arch = str(config.get("gpu_arch") or file_gpu_arch or "")
        final = merge_mxfp4_triton_env(model.get("precision"), {**existing, **env}, gpu_arch=arch)
        rows = _env_rows(server, args, final)
        added = [name for name in final if name not in env and name not in existing]
        if "precision" in model and added:
            first = added.pop(0)
            rows["model.precision"] = OldKey(("container", "env", first), value=final[first])
        elif "precision" in model:
            rows["model.precision"] = OLD_KEY_DROPPED
        for name in added:
            rows[("container", "env", name)] = OldKey(("container", "env", name), value=final[name])
        return rows

    return rule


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


def _fixed_value_row(value, expected):
    return OLD_KEY_DROPPED if value == expected else OLD_KEY_UNMAPPED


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
    # Called only for its both-names check; the rows below do the rename in place.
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
        # Called only for its both-names check; the rows below do the rename in place.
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


def _dead_default_rule(config):
    rows = {}
    for (section, name), default in _DEAD_KEY_DEFAULTS.items():
        if name in _section(config, section):
            value = str(_section(config, section)[name]).replace(" ", "")
            rows[f"{section}.{name}"] = _fixed_value_row(value, default)
    return rows


def _sets_context_length(server):
    if "context_length" in server:
        return True
    for name in ("serve_args", "atom_args"):
        value = server.get(name)
        if isinstance(value, dict):
            flags = {str(flag).replace("-", "_") for flag in value}
        elif isinstance(value, list):
            flags = set(_parse_flags([str(item) for item in value], f"server_params.{name}"))
        else:
            continue
        if flags.intersection(_CONTEXT_FLAGS):
            return True
    return False


def _serving_defaults_rule(legacy):
    """The values main's serving converter wrote for keys an old serving file leaves out.

    A file that already sets ``tp`` is in the new shape and takes the shared
    defaults. A ``legacy``-layout file carries its own values and gates as main
    did, so it gets only its empty ``runs`` filled.
    """

    def rule(config):
        server, bench = _section(config, "server_params"), _section(config, "benchmark_params")
        if "tp" in server:
            return {}
        rows = {}
        if not config.get("runs") and isinstance(config.get("sweeps"), dict):
            rows["runs"] = OldKey("runs", value=list(config["sweeps"]), conflict="replace")
        if legacy:
            return rows
        if "tensor_parallelism" not in server:
            rows["server_params.tp"] = OldKey("server_params.tp", value=8)
        if not any(name in server for name in ("port_no", "proxy_router_serv_port")):
            rows["server_params.port"] = OldKey("server_params.port", value=8000)
        if "max_model_length" not in bench and not _sets_context_length(server):
            rows["server_params.max_model_length"] = OldKey("server_params.max_model_length", value=8192)
        if "num_prompts" not in bench:
            rows["benchmark_params.num_prompts"] = OldKey("benchmark_params.num_prompts", value=1000)
        if "random_range_ratio" not in bench:
            rows["benchmark_params.random_range_ratio"] = OldKey("benchmark_params.random_range_ratio", value=0.8)
        if "enforce_thresholds" not in config:
            rows["enforce_thresholds"] = OldKey("enforce_thresholds", value=False)
        return rows

    return rule


def _always_on_rule(config):
    """Platform and functional checks main ran as switches; the job now always runs them.

    ``dmesg_scan`` drops at either value, since the job always scans the kernel
    log. The other switches drop only at the value that always ran, and an empty
    ``platform`` or ``functional`` block drops with them.
    """
    rows = {}
    platform = _section(config, "platform")
    if "gpu_metrics_poll" in platform:
        rows["platform.gpu_metrics_poll"] = _fixed_value_row(platform["gpu_metrics_poll"], True)
    if "dmesg_scan" in platform:
        rows["platform.dmesg_scan"] = OLD_KEY_DROPPED
    functional = _section(config, "functional")
    for name in ("api_smoke", "health_check"):
        if name in functional:
            rows[f"functional.{name}"] = _fixed_value_row(functional[name], True)
    for block in ("platform", "functional"):
        if config.get(block) == {}:
            rows[block] = OLD_KEY_DROPPED
    if "run_card" in config:
        rows["run_card"] = _fixed_value_row(config["run_card"], {})
    return rows


def _reuse_rule(config):
    """The job reuses a server whose settings match, so ``reuse_server_across_sweep`` drops at true only."""
    bench = _section(config, "benchmark_params")
    if "reuse_server_across_sweep" not in bench:
        return {}
    reuse = str(bench["reuse_server_across_sweep"]).strip().lower() in ("true", "1", "yes")
    return {"benchmark_params.reuse_server_across_sweep": _fixed_value_row(reuse, True)}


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
    "benchmark_params and sweeps; the old layout will be removed in a future release."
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
    "port_no": "8000",
    "num_prompts": "1000",
    "random_range_ratio": "0.8",
    "max_model_length": "8192",
    "client_poll_count": "50",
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
    "atom_args": "server_params.atom_args",
    "sglang_args": "server_params.add_flags",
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
    return _parse_flags(shlex.split(extra), "params.bench_extra_args")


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
    profile option: a ``profiles`` config runs its ``default_profile``.
    ``file_gpu_arch`` is the architecture in the config file name, used for the
    MXFP4 environment defaults. Returns the converted config and one warning
    message, or the input and ``None`` when it holds no old key.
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
            _model_rule,
            _ports_rule,
            _flags_rule,
            _env_rule(file_gpu_arch),
            _client_rule,
            _serving_defaults_rule(layout is not None),
            _always_on_rule,
            _reuse_rule,
            _server_timeout_rule,
            _client_timeout_rule,
            _accuracy_rule,
            _accuracy_threshold_rule,
            _dead_default_rule,
            old_cell_kind_rule(_OLD_THRESHOLD_KINDS, names=_OLD_METRIC_NAMES),
            old_accuracy_rule(_OLD_THRESHOLD_KINDS),
        ),
        message="Deprecated ATOM config keys: {keys}. Use the new names; old keys will be removed in a future release.",
        label="ATOM config",
    )
    return converted, " ".join(part for part in (layout, message) if part) or None


def load_variant(config_path, cluster_dict, warn=True):
    """Load and validate one ATOM config against its resolved cluster dict.

    Runs the shared inference load path with `AtomConfig` and ATOM's old-key
    tables: placeholders, the threshold file it names (none records every
    metric without gating), one warning naming each old key unless ``warn`` is
    false, then validation. A config that does not validate raises
    `ConfigError` naming each field, never a value.
    """
    file_gpu_arch = _file_gpu_arch(config_path)
    return load_inference_variant(
        config_path,
        cluster_dict,
        AtomConfig,
        "ATOM",
        resolve_old=lambda raw: resolve_old_atom_keys(raw, file_gpu_arch),
        gated=UNIFIED_GATED_METRICS,
        required=REQUIRED_METRICS,
        unreported=UNFILLED_METRICS,
        warn=warn,
    )
