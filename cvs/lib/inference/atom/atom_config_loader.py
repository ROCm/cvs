'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

ATOM helpers shared by the config model, the job and the suite: the run card,
the MXFP4 Triton env defaults, ``gpu_arch`` from the config file name, the
pytest cell parametrization, the server reuse key, and the container block
with its read-only Hugging Face token mount.
'''

import re
from pathlib import Path

from cvs.lib.utils.config_loader import _Forbid
from cvs.parsers.schemas import parse_cell_key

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
    atom = variant.atom
    server = variant.server_params
    if atom.driver == "atom":
        server_tokens = tuple(atom.atom_args)
    elif atom.driver == "sglang":
        server_tokens = tuple(atom.sglang_args)
    else:
        server_tokens = tuple(sorted(server.engine_args.items()))
    return (
        variant.model.id,
        atom.driver,
        str(isl),
        str(osl),
        server_tokens,
        str(server.tp),
        str(server.nnodes or 1),
        str(server.pp),
        atom.master_addr,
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


def gpu_arch_from_config_path(config_path) -> str:
    """Infer ``gpu_arch`` from ``{gpu}_atom_*.json`` config stems."""
    stem = Path(config_path).stem
    match = _CONFIG_STEM_GPU_ARCH.match(stem)
    if not match:
        raise ValueError(
            f"config filename must be {{gpu}}_atom_*.json to infer gpu_arch (got {Path(config_path).name})"
        )
    return match.group(1)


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


def atom_container_block(cluster_container, variant):
    """Merge cluster and variant container config, then bind the token file.

    The cluster block is the fallback for every ``runtime.args`` key the variant
    leaves unset. A non-empty ``atom.env`` replaces the variant's container
    ``env``, so the server variables are also ``docker -e`` flags.

    Secret env keys are removed after the merge. Stripping the variant first
    would leave a token set in the cluster ``container.env`` or in
    ``runtime.args.env``, and both of those become ``docker -e`` flags.
    The token volume is appended after the merge. Putting it on the variant
    block first would replace cluster fallback volumes, because list values
    are replaced rather than concatenated.
    """
    block = variant.container.model_dump()
    block["runtime"]["args"] = variant.container.runtime.args.model_dump(exclude_unset=True)
    if variant.atom.env:
        block["env"] = dict(variant.atom.env)
    merged = _deep_merge(cluster_container or {}, block)
    blocks = [merged]
    runtime = merged.get("runtime") if isinstance(merged, dict) else None
    args = runtime.get("args") if isinstance(runtime, dict) else None
    if isinstance(args, dict):
        blocks.append(args)
    for block in blocks:
        if isinstance(block, dict) and isinstance(block.get("env"), dict):
            block["env"] = _without_secret_env(block["env"])
    return bind_hf_token_volume(merged, variant.paths.hf_token_file)
