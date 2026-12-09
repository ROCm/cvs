'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

ATOM config model and loader.

``AtomConfig`` and ``load_variant`` are the ATOM config on the shared inference
load path, with the old-key tables that map 0.3.0 ATOM configs to it.
``AtomVariantConfig`` and ``load_legacy_variant`` are the 0.3.0 loader the ATOM
suite still reads until it moves to ``AtomConfig``.

Generic paths/model/container/threshold plumbing lives in
:mod:`cvs.lib.utils.config_loader`. Sweep selector types are shared with
:mod:`cvs.lib.inference.utils.inferencing_config_loader`.
'''

from __future__ import annotations

import re
import shlex
import warnings
from pathlib import Path
from typing import Any, List, Optional, Union

from pydantic import Field, create_model, field_validator, model_validator
from typing_extensions import Literal

from cvs.lib import globals
from cvs.lib.inference.atom.atom_parsing import GATED_METRICS
from cvs.lib.inference.atom.atom_serving_config import (
    is_serving_config,
    materialize_atom_sweep,
    serving_to_atom_variant_raw,
)
from cvs.lib.inference.utils.serving_flags import refuse_false
from cvs.lib.inference.utils.functional_config import FunctionalConfig
from cvs.lib.inference.utils.inferencing_config_loader import (
    RoleServer,
    Sweep,
    validate_sweep_selector,
    validate_thresholds_cover_sweep,
)
from cvs.lib.inference.utils.long_context_accuracy_config import LongContextAccuracyConfig
from cvs.lib.inference.utils.platform_config import PlatformConfig
from cvs.lib.utils.config_loader import BaseVariantConfig, _Forbid, substitute_config
from cvs.lib.utils.config_loader import ConfigError  # noqa: F401 - re-exported for ATOM callers
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    LmEval,
    OldKey,
    ServingServerParams,
    check_flags,
    check_not_implemented,
    not_implemented_names,
    old_accuracy_rule,
    old_cell_kind_rule,
    old_timeout_rule,
    poll_schedule,
    resolve_old_keys,
)

ATOM_DRIVERS = ("atom", "vllm", "vllm_atom", "sglang")
ATOM_PP_DRIVERS = ("vllm", "vllm_atom", "sglang")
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


log = globals.log

# Written by test_discover_topology / resolve_multinode_fabric — not user env.
_IB_HCA_NETDEV_RE = re.compile(r"^mlx5_\d+$", re.IGNORECASE)


class AtomRoleServer(RoleServer):
    # Extra CLI tokens for ``python -m atom.entrypoints.openai_server`` after
    # ``--model`` / ``--server-port`` (e.g. ``-tp``, ``--kv_cache_dtype``).
    atom_args: list[str] = []
    # Extra CLI tokens appended to ``python3 -m sglang.launch_server`` (driver=sglang).
    sglang_args: list[str] = []
    # IB HCA devices for NCCL_IB_HCA (multinode only).
    # absent or "auto" -> use whatever ibv_devinfo -l reports (test_discover_topology).
    # explicit list -> validated at preflight against ibv_devinfo output.
    ib_hca_devices: Literal["auto"] | list[str] | None = None
    # Linux netdev for NCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME on multinode PP runs.
    # absent or "auto" -> resolved at runtime by test_discover_topology from cluster IPs.
    ib_netdev: Literal["auto"] | str | None = None

    @field_validator("ib_netdev", mode="after")
    @classmethod
    def _normalize_ib_netdev(cls, v):
        raw = (v or "").strip()
        if raw and raw.lower() != "auto" and _IB_HCA_NETDEV_RE.match(raw):
            log.warning(
                "roles.server.ib_netdev=%r looks like an IB HCA name; coercing to 'auto' "
                "(socket netdev is discovered from cluster IPs at runtime)",
                raw,
            )
            return "auto"
        return v


class AtomRoles(_Forbid):
    server: AtomRoleServer = AtomRoleServer()


class AtomParams(_Forbid):
    # ``atom`` = standalone ATOM openai_server + benchmark_serving.
    # ``vllm_atom`` = vLLM coordinator + ATOM local kernels (true multinode PP).
    # ``vllm`` = interim ROCm vLLM uplift (vllm serve + vllm bench serve).
    # ``sglang`` = SGLang coordinator (launch_server + bench_serving) for PP runs.
    driver: Literal["atom", "vllm", "vllm_atom", "sglang"] = "vllm"
    backend: str = "vllm"
    base_url: str = "http://0.0.0.0"
    port_no: str = "8000"
    dataset_name: str = "random"
    burstiness: str = "1.0"
    seed: str = "0"
    request_rate: str = "inf"
    random_range_ratio: str = "0.8"
    random_prefix_len: str = "0"
    tensor_parallelism: str = "8"
    tokenizer_mode: str = "auto"
    percentile_metrics: str = "ttft,tpot,itl,e2el"
    metric_percentiles: str = "95,99"
    num_prompts: str = "1000"
    max_model_length: str = "8192"
    client_poll_count: str = "50"
    client_poll_wait_time: str = "60"
    client_initial_wait_s: str = "120"
    server_precheck_wait_s: str = "30"
    server_warmup_wait_s: str = "330"
    server_poll_count: str = "60"
    server_poll_wait_time: str = "60"
    reuse_server_across_sweep: str = "false"
    bench_max_failed_requests: str = "0"
    bench_extra_args: str = ""
    result_filename: str = "results"
    # Multinode (M5): omit or set nnodes=1 for single-node runs. When nnodes>1,
    # cluster node_dict must list the same number of hosts and test_setup_sshd runs.
    nnodes: str = "1"
    pipeline_parallel_size: str = "1"
    master_addr: str = ""
    master_port: str = "29501"
    # Optional single-node reference output_throughput for scaling.efficiency_pct.
    scaling_baseline_output_throughput: str = ""


class AtomRunCard(_Forbid):
    upstream_run_url: str = ""
    atom_image_pin: str = ""
    notes: str = ""


def resolved_atom_image_pin(variant):
    rc = getattr(variant, "run_card", None)
    pin = (getattr(rc, "atom_image_pin", None) or "").strip() if rc is not None else ""
    if pin:
        return pin
    container = getattr(variant, "container", None)
    return str(getattr(container, "image", "") or "").strip()


class MtpQualityConfig(_Forbid):
    enabled: bool = False
    chat_template_prompt: str = "Say hello in one short sentence."
    chat_template_expected_sha256: str = ""


class QuantParityConfig(_Forbid):
    enabled: bool = False
    probe_prompt: str = "The capital of France is"
    reference_config_stem: str = ""


ATOM_FRAMEWORKS = ("atom",)


class AtomVariantConfig(BaseVariantConfig):
    framework: Literal["atom"]

    gpu_arch: str
    run_card: AtomRunCard = AtomRunCard()
    roles: AtomRoles = AtomRoles()
    params: AtomParams
    sweep: Sweep
    accuracy: LmEval = Field(default_factory=LmEval)
    mtp_quality: MtpQualityConfig = Field(default_factory=MtpQualityConfig)
    quant_parity: QuantParityConfig = Field(default_factory=QuantParityConfig)
    functional: FunctionalConfig = Field(default_factory=FunctionalConfig)
    long_context_accuracy: LongContextAccuracyConfig = Field(default_factory=LongContextAccuracyConfig)
    platform: PlatformConfig = Field(default_factory=PlatformConfig)

    def lm_eval_tasks(self):
        """The lm-eval tasks to run, in config order."""
        return list(self.accuracy.tasks)

    def lm_eval_thresholds(self, task_id):
        """One lm-eval task's threshold specs from ``thresholds["accuracy"]``; ``{}`` when it has none."""
        return dict(self.thresholds.get("accuracy", {}).get(task_id, {}))

    def cell_key(self, isl, osl, concurrency):
        p = self.params
        return f"ISL={isl},OSL={osl},TP={p.tensor_parallelism},PP={p.pipeline_parallel_size},CONC={concurrency}"

    def expected_cells(self) -> list[str]:
        by_name = {c.name: c for c in self.sweep.sequence_combinations}
        return [self.cell_key(by_name[r.combo].isl, by_name[r.combo].osl, r.concurrency) for r in self.sweep.runs]

    @model_validator(mode="after")
    def _apply_mxfp4_triton_env_defaults(self):
        self.roles.server.env = merge_mxfp4_triton_env(
            self.model.precision, self.roles.server.env, gpu_arch=self.gpu_arch
        )
        return self

    @model_validator(mode="after")
    def _check_thresholds_cover_sweep(self):
        validate_thresholds_cover_sweep(
            expected_cells=self.expected_cells(),
            thresholds=self.thresholds,
            enforce_thresholds=self.enforce_thresholds,
            gated_metrics=GATED_METRICS,
            gated_metric_prefix="",
        )
        if int(self.params.nnodes) > 1 and (self.params.scaling_baseline_output_throughput or "").strip():
            missing = []
            for cell in self.expected_cells():
                specs = self.thresholds.get(cell) or {}
                if "scaling.efficiency_pct" not in specs:
                    missing.append(cell)
            if missing:
                msg = (
                    "multinode variant with scaling_baseline_output_throughput requires "
                    f"scaling.efficiency_pct in every cell; missing: {missing}"
                )
                if self.enforce_thresholds:
                    raise ValueError(msg)
                import warnings

                warnings.warn(f"{msg} (enforce_thresholds=false -> record-only)", stacklevel=2)
        return self

    @model_validator(mode="after")
    def _atom_multinode_uses_dp_not_pp(self):
        if self.params.driver == "atom" and int(self.params.nnodes) > 1:
            if int(self.params.pipeline_parallel_size) > 1:
                raise ValueError(
                    "params.driver='atom' with nnodes>1 uses ATOM SPMD data parallel (-dp); "
                    "standalone ATOM cannot execute pipeline parallel. For true PP>1 use "
                    "params.driver='vllm_atom' or 'sglang'."
                )
        return self

    @model_validator(mode="after")
    def _pp_driver_distributed_consistency(self):
        driver = self.params.driver
        if driver not in ATOM_PP_DRIVERS:
            return self
        nn = int(self.params.nnodes)
        pp = int(self.params.pipeline_parallel_size)
        is_ray = self.roles.server.serve_args.get("distributed-executor-backend") == "ray"
        if nn > 1 and pp == 1 and not is_ray:
            raise ValueError(
                f"params.driver={driver!r} with nnodes={nn} requires pipeline_parallel_size>1 "
                f"(got pp={pp}) for multinode pipeline parallel"
            )
        if pp > 1 and nn == 1:
            raise ValueError(
                f"pipeline_parallel_size={pp} > 1 requires nnodes > 1 (got nnodes={nn}) for params.driver={driver!r}"
            )
        return self

    @model_validator(mode="after")
    def _atom_driver_requires_inline_server_args(self):
        if self.params.driver == "atom" and not self.roles.server.atom_args:
            raise ValueError(
                "params.driver='atom' requires roles.server.atom_args "
                "(inline ATOM openai_server CLI tokens, vLLM-style)"
            )
        return self


def expand_sweep(sweep):
    """Expand a sweep into ``(cases, ids)`` for pytest parametrization."""
    if hasattr(sweep, "sequence_combinations"):
        combos = [c.model_dump() for c in sweep.sequence_combinations]
        runs = [r.model_dump() for r in sweep.runs]
    else:
        combos = sweep.get("sequence_combinations", [])
        runs = sweep.get("runs", [])
    validate_sweep_selector([c["name"] for c in combos], [r["combo"] for r in runs])
    by_name = {c["name"]: c for c in combos}
    cases = []
    ids = []
    for run in runs:
        combo = by_name[run["combo"]]
        conc = run["concurrency"]
        cases.append((combo, conc))
        ids.append(f"{run['combo']}-conc{conc}")
    return cases, ids


def reuse_server_flag(params) -> bool:
    """Return True when ``params.reuse_server_across_sweep`` is a truthy string."""
    raw = str(getattr(params, "reuse_server_across_sweep", "false")).strip().lower()
    return raw in ("true", "1", "yes")


def server_session_key(variant_config, isl, osl):
    """Stable key for server reuse across sweep cells with identical model/shape."""
    p = variant_config.params
    roles = variant_config.roles.server
    if p.driver == "atom":
        server_tokens = tuple(roles.atom_args)
    elif p.driver == "sglang":
        server_tokens = tuple(roles.sglang_args)
    else:
        server_tokens = tuple(sorted(roles.serve_args.items()))
    return (
        variant_config.model.id,
        p.driver,
        str(isl),
        str(osl),
        server_tokens,
        p.tensor_parallelism,
        p.nnodes,
        p.pipeline_parallel_size,
        p.master_addr,
        p.master_port,
    )


def expand_sweep_parametrize(sweep, fixturenames):
    """Build pytest parametrize args for inference or metric-tier collection."""
    from cvs.lib.inference.atom.atom_parsing import METRIC_TIER_ORDER

    cases, ids = expand_sweep(sweep)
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


_PROFILE_SHARED_KEYS = frozenset(
    {
        "schema_version",
        "framework",
        "gpu_arch",
        "paths",
        "model",
        "threshold_json",
    }
)


def _strip_profile_meta(raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k not in _PROFILE_SHARED_KEYS and k != "profiles"}


def resolve_atom_profile(
    raw: dict[str, Any],
    thresholds: dict[str, Any],
    profile: str | None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Flatten a schema_version 2 multi-profile config into one variant dict."""
    profiles = raw.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        threshold_profiles = thresholds.get("profiles") if isinstance(thresholds.get("profiles"), dict) else None
        if threshold_profiles is not None:
            selected = (profile or "perf").strip()
            if selected not in threshold_profiles:
                known = ", ".join(sorted(threshold_profiles))
                raise ValueError(
                    f"profiled threshold file requires --config_profile or CVS_CONFIG_PROFILE "
                    f"(requested {selected!r}; known: {known})"
                )
            return raw, dict(threshold_profiles[selected]), selected
        return raw, thresholds, profile or "perf"

    selected = (profile or raw.get("default_profile") or "").strip()
    if not selected:
        known = ", ".join(sorted(profiles))
        raise ValueError(f"multi-profile config requires --config_profile or default_profile (known: {known})")
    if selected not in profiles:
        known = ", ".join(sorted(profiles))
        raise ValueError(f"unknown config profile {selected!r} (known: {known})")

    profile_body_raw = dict(profiles[selected])
    threshold_profile = (profile_body_raw.pop("threshold_profile", None) or selected).strip()

    shared = {k: raw[k] for k in _PROFILE_SHARED_KEYS if k in raw}
    merged = {**shared, **profile_body_raw}
    merged["schema_version"] = 1

    threshold_profiles = thresholds.get("profiles") if isinstance(thresholds.get("profiles"), dict) else None
    if threshold_profiles is not None:
        if threshold_profile not in threshold_profiles:
            known = ", ".join(sorted(threshold_profiles))
            raise ValueError(
                f"threshold file missing profile {threshold_profile!r} referenced by config (known: {known})"
            )
        merged_thresholds = dict(threshold_profiles[threshold_profile])
    else:
        merged_thresholds = dict(thresholds)

    return merged, merged_thresholds, selected


def _expected_cells_from_raw(raw: dict[str, Any]) -> list[str]:
    """Compute sweep cell keys from a resolved flat config dict (pre-pydantic)."""
    params = raw["params"]
    sweep = raw["sweep"]
    by_name = {c["name"]: c for c in sweep["sequence_combinations"]}
    tp = params["tensor_parallelism"]
    pp = params.get("pipeline_parallel_size", "1")
    cells = []
    for run in sweep["runs"]:
        combo = by_name[run["combo"]]
        isl, osl, conc = combo["isl"], combo["osl"], run["concurrency"]
        cells.append(f"ISL={isl},OSL={osl},TP={tp},PP={pp},CONC={conc}")
    return cells


def _prune_orphan_sweep_thresholds(thresholds: dict[str, Any], expected_cells: list[str]) -> dict[str, Any]:
    """Drop sweep-cell threshold keys that belong to another topology/profile."""
    expected = set(expected_cells)
    pruned: dict[str, Any] = {}
    for key, value in thresholds.items():
        if key.startswith("ISL=") and key not in expected:
            continue
        pruned[key] = value
    return pruned


_CONFIG_STEM_GPU_ARCH = re.compile(r"^([^_]+)_atom_")


def gpu_arch_from_config_path(config_path) -> str:
    """Infer ``gpu_arch`` from ``{gpu}_atom_*.json`` config stems."""
    stem = Path(config_path).stem
    match = _CONFIG_STEM_GPU_ARCH.match(stem)
    if not match:
        raise ValueError(
            f"config filename must be {{gpu}}_atom_*.json to infer gpu_arch (got {Path(config_path).name})"
        )
    return match.group(1)


def load_legacy_variant(config_path, cluster_dict, profile: str | None = None) -> AtomVariantConfig:
    raw, thresholds = substitute_config(config_path, cluster_dict)
    if is_serving_config(raw):
        if profile:
            raise ValueError("serving-schema atom configs do not support --config_profile")
        if not str(raw.get("gpu_arch") or "").strip():
            raw["gpu_arch"] = gpu_arch_from_config_path(config_path)
        raw = serving_to_atom_variant_raw(raw, thresholds)
    else:
        if not str(raw.get("gpu_arch") or "").strip():
            raw["gpu_arch"] = gpu_arch_from_config_path(config_path)
        raw, thresholds, _ = resolve_atom_profile(raw, thresholds, profile)
        raw = materialize_atom_sweep(raw, thresholds)
        raw.setdefault("schema_version", 1)
        raw.setdefault("framework", "atom")
        thresholds = _prune_orphan_sweep_thresholds(thresholds, _expected_cells_from_raw(raw))
        raw["thresholds"] = thresholds
    return AtomVariantConfig(**raw)


def placeholder_gated_threshold_cell(
    *,
    output_throughput_min: float = 0,
    total_token_throughput_min: float = 0,
    per_gpu_throughput_min: float = 0,
    output_tput_per_gpu_min: float = 0,
    mean_ttft_max_ms: float = 1_000_000,
    p99_ttft_max_ms: float = 1_000_000,
    mean_tpot_max_ms: float = 1_000_000,
    p95_tpot_max_ms: float = 1_000_000,
    failed_max: int = 1_000_000_000,
    success_rate_min: float = 0,
) -> dict[str, Any]:
    """Return one sweep cell's bare-metric specs covering every ``GATED_METRICS`` member."""
    loose_ms = {"kind": "max_ms", "value": 1_000_000}
    return {
        "total_token_throughput": {"kind": "min_tok_s", "value": total_token_throughput_min},
        "output_throughput": {"kind": "min_tok_s", "value": output_throughput_min},
        "per_gpu_throughput": {"kind": "min_tok_s", "value": per_gpu_throughput_min},
        "output_tput_per_gpu": {"kind": "min_tok_s", "value": output_tput_per_gpu_min},
        "mean_ttft_ms": {"kind": "max_ms", "value": mean_ttft_max_ms},
        "median_ttft_ms": loose_ms,
        "p90_ttft_ms": loose_ms,
        "p95_ttft_ms": loose_ms,
        "p99_ttft_ms": {"kind": "max_ms", "value": p99_ttft_max_ms},
        "mean_tpot_ms": {"kind": "max_ms", "value": mean_tpot_max_ms},
        "median_tpot_ms": loose_ms,
        "p90_tpot_ms": loose_ms,
        "p95_tpot_ms": {"kind": "max_ms", "value": p95_tpot_max_ms},
        "p99_tpot_ms": loose_ms,
        "mean_itl_ms": loose_ms,
        "median_itl_ms": loose_ms,
        "p95_itl_ms": loose_ms,
        "p99_itl_ms": loose_ms,
        "mean_e2el_ms": loose_ms,
        "median_e2el_ms": loose_ms,
        "p90_e2el_ms": loose_ms,
        "p95_e2el_ms": loose_ms,
        "p99_e2el_ms": loose_ms,
        "success_rate": {"kind": "min", "value": success_rate_min},
        "failed": {"kind": "max", "value": failed_max},
    }


CONTAINER_HF_TOKEN_PATH = "/run/secrets/hf_token"
SECRET_ENV_KEYS = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"})


def _without_secret_env(env):
    if not isinstance(env, dict):
        return env
    return {key: value for key, value in env.items() if key not in SECRET_ENV_KEYS}


def _deep_merge(base, override):
    """Merge ``override`` onto ``base``. Dicts merge key-wise; lists are replaced."""
    if not (isinstance(base, dict) and isinstance(override, dict)):
        return override
    out = dict(base)
    for key, value in override.items():
        out[key] = _deep_merge(base[key], value) if key in base else value
    return out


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


def orchestrator_container_from_variant(variant: AtomVariantConfig) -> dict[str, Any]:
    """``container`` block for :class:`OrchestratorConfig` (includes server env)."""
    block = variant.container.model_dump()
    server_env = variant.roles.server.env
    if server_env:
        block = {**block, "env": dict(server_env)}
    if isinstance(block.get("env"), dict):
        block["env"] = _without_secret_env(block["env"])
    return block


def atom_container_block(cluster_container, variant):
    """Merge cluster and variant container config, then bind the token file.

    Secret env keys are removed after the merge. Stripping the variant first
    would leave a token set in the cluster ``container.env`` or in
    ``runtime.args.env``, and both of those become ``docker -e`` flags.
    The token volume is appended after the merge. Putting it on the variant
    block first would replace cluster fallback volumes, because list values
    are replaced rather than concatenated.
    """
    merged = _deep_merge(cluster_container or {}, orchestrator_container_from_variant(variant))
    blocks = [merged]
    runtime = merged.get("runtime") if isinstance(merged, dict) else None
    args = runtime.get("args") if isinstance(runtime, dict) else None
    if isinstance(args, dict):
        blocks.append(args)
    for block in blocks:
        if isinstance(block, dict) and isinstance(block.get("env"), dict):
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
        lacking = [key for key in self.runs if "scaling.efficiency_pct" not in cells.get(key, {})]
        if lacking:
            message = (
                "multinode config with scaling_baseline_output_throughput requires "
                f"scaling.efficiency_pct in every run cell; missing: {lacking}"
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
    "thresholds.mtp_quality": "thresholds.accuracy.mtp_quality",
    "thresholds.long_context_accuracy": "thresholds.accuracy.custom_eval",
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
            _dead_default_rule,
            old_cell_kind_rule(_OLD_THRESHOLD_KINDS),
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
