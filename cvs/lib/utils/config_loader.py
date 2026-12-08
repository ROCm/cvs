'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Framework-agnostic config machinery shared by every CVS suite.

Holds the 3-pass placeholder substitution, the `enforce_thresholds` gate
carried on `BaseVariantConfig`, and the `substitute_config` helper that reads
a variant `config.json` + sibling `*threshold.json` and resolves placeholders.
The schema blocks live in `cvs.parsers.schemas` and are re-exported here;
`load_variant` below, the shared inference load path, builds on
`substitute_placeholders` and `attach_threshold_file`.
A per-framework module subclasses `BaseVariantConfig` or composes the blocks
directly and adds its own params, sweep and `cell_key`.

3-pass placeholder substitution:
  1. cluster placeholders (`{user-id}`, or with `all_placeholders` the full
     `resolve_test_config_placeholders` set) anywhere
  2. self-reference within `paths` (e.g. `{shared_fs}`)
  3. cross-block (`{paths.models_dir}`, etc.) into the rest of the doc

A loaded variant's `container` field (`lifetime`, `name`, `image`, `runtime`)
matches the dict shape that `cvs.core.orchestrators.factory.OrchestratorConfig`
already understands. `runtime` is a nested `RuntimeSpec`, not a flat dict;
`container.model_dump()` serialises it to the `runtime: {name, args}` shape the
factory consumes; a suite loader merges that dump onto the cluster file's
container block. The loaded variant also carries a `thresholds` field with the
parsed threshold contents.

`model.remote=1` raises NotImplementedError for suites other than xDiT.
xDiT uses it as an opt-in for runtime Hugging Face snapshot download.

'''

from __future__ import annotations

import getpass
import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict

from pydantic import Field, ValidationError, model_validator
from typing_extensions import Literal

from cvs.lib import globals
from cvs.lib.utils_lib import config_placeholder_map
from cvs.lib.utils.placeholders import is_placeholder
from cvs.parsers.schemas import (  # noqa: F401 - re-exported for suite loaders
    ContainerSpec,
    ModelSpec,
    Paths,
    RuntimeSpec,
    _Allow,
    _Forbid,
    fill_info_specs,
    keep_sweep_cells,
    validation_problem_lines,
    warn_old_keys,
)

log = globals.log


# ---------- pydantic models (generic) ----------


class BaseVariantConfig(_Forbid):
    """The framework-agnostic skeleton of a variant config.

    Carries the fields every suite shares (schema/paths/model/image/container/
    thresholds + the enforce gate) and the remote-not-implemented guard.
    Per-framework subclasses add their own `framework`/`Params`/`Sweep` and the
    `cell_key`/coverage-check pair that depend on them.
    """

    schema_version: Literal[1]
    # When false, the threshold-coverage gate warns instead of raising and the
    # test records metrics without asserting pass/fail (record-only). Use for
    # un-calibrated shapes (e.g. a throughput characterization whose published
    # numbers are curves, not tabulated values). Default true keeps the gate
    # strict for calibrated configs -- no regression to the remediation work.
    enforce_thresholds: bool = True
    threshold_json: str = ""
    paths: Paths
    model: ModelSpec
    # The container image is declared once, on container.image (ContainerSpec).
    # There is no separate top-level image block.
    container: ContainerSpec
    thresholds: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # pydantic runs @model_validator(mode="after") hooks in definition order,
    # parent-class hooks before subclass hooks. This remote check is intentionally
    # the first to run: an unimplemented remote config fails fast
    # (NotImplementedError) before any subclass's threshold-coverage check runs,
    # which is meaningless for a config we are going to reject anyway.
    @model_validator(mode="after")
    def _check_remote_not_implemented(self):
        if self.model.remote == 1 and getattr(self, "framework", None) != "xdit":
            raise NotImplementedError(
                "model.remote=1 (remote model download) is not implemented in the PoC. "
                "Port from cvs-dtni-v1/resource_resolver.py before enabling."
            )
        return self


# ---------- placeholder substitution ----------

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.\-]+)\}")


def _walk_substitute(node, mapping):
    if isinstance(node, str):

        def repl(m):
            key = m.group(1)
            if key in mapping:
                return str(mapping[key])
            return m.group(0)

        return _PLACEHOLDER_RE.sub(repl, node)
    if isinstance(node, list):
        return [_walk_substitute(x, mapping) for x in node]
    if isinstance(node, dict):
        return {k: _walk_substitute(v, mapping) for k, v in node.items()}
    return node


def _flatten_paths(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_paths(v, key))
        elif isinstance(v, (str, int, float)):
            out[key] = str(v)
    return out


def _without_blank_username(cluster_dict):
    """The cluster without a blank or null ``username``, which then falls back as a missing one does.

    `resolve_test_config_placeholders` keeps a blank username as is, so the
    shared `config_placeholder_map` is left unchanged and only this path drops it.
    """
    if cluster_dict.get("username"):
        return cluster_dict
    return {k: v for k, v in cluster_dict.items() if k != "username"}


def _resolve_cluster_mapping(cluster_dict):
    raw = cluster_dict.get("username") or "{user-id}"
    user = getpass.getuser() if raw == "{user-id}" else raw
    return {"user-id": user}


# ---------- public API (generic) ----------


def _find_packaged_threshold(name):
    """Locate a threshold file by name in the packaged ``input/config_file`` tree.

    Fallback for when a config is run from a copied location that no longer has
    its sibling threshold file: the shipped threshold still lives under the cvs
    package's ``input/config_file/**`` (config_loader.py is at
    ``cvs/lib/utils/``, so ``parents[2]`` is the package root). Returns the path,
    or ``None`` when there is no packaged match.
    """
    try:
        pkg_config_root = Path(__file__).resolve().parents[2] / "input" / "config_file"
    except IndexError:
        return None
    if not pkg_config_root.is_dir():
        return None
    matches = sorted(pkg_config_root.rglob(name))
    return matches[0] if matches else None


def exempt_unused_checkpoint(raw):
    """Drop the unused checkpoint settings of a training config when checkpoint testing is off.

    ``checkpoint.checkpoint_dir`` and the container volume that mounts it are unused
    then, so a template can run without filling them in. Only the volume whose
    container path is ``checkpoint_dir`` and that still holds a placeholder goes; any
    other unfilled volume, such as a model mount, is kept for the placeholder check.
    """
    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, dict) or checkpoint.get("enforce", False):
        return
    target = checkpoint.pop("checkpoint_dir", None)
    if target is None:
        return
    try:
        args = raw["container"]["runtime"]["args"]
        args["volumes"] = [v for v in args["volumes"] if not (is_placeholder(v) and _mount_target(v) == target)]
    except (KeyError, TypeError):
        pass


def _mount_target(volume):
    """The container path of a ``host:container[:mode]`` volume, or None."""
    parts = str(volume).split(":")
    return parts[1] if len(parts) > 1 else None


def _find_threshold_file(raw, config_path):
    """Return the threshold file a variant config names or sits next to.

    Supports both layouts:
    - ``threshold_json`` in the config (literal path; vllm_single style), or
    - a sole ``*threshold.json`` sibling next to the config (atom style).
    """
    threshold_json = (raw.get("threshold_json") or "").strip()
    if is_placeholder(threshold_json):
        raise ValueError(
            f"threshold_json is still a placeholder ('{threshold_json}'). Set it to the correct "
            "threshold file for your setup (e.g. the GPU-specific *_threshold.json) before running."
        )
    if threshold_json:
        threshold_path = Path(threshold_json)
        if not threshold_path.is_absolute():
            threshold_path = (config_path.parent / threshold_path).resolve()
        if not threshold_path.is_file():
            # The config may be run from a copied location that lacks its sibling
            # threshold file; fall back to the shipped copy under the packaged
            # input/config_file tree (matched by filename).
            packaged = _find_packaged_threshold(threshold_path.name)
            if packaged is None:
                raise FileNotFoundError(
                    f"threshold_json not found: {threshold_path} "
                    f"(and no packaged fallback named '{threshold_path.name}')"
                )
            warnings.warn(
                f"threshold_json '{threshold_path.name}' not found next to the config "
                f"({config_path.parent}); using the packaged copy at {packaged}",
                stacklevel=3,
            )
            threshold_path = packaged
    else:
        threshold_candidates = sorted(config_path.parent.glob("*threshold.json"))
        if not threshold_candidates:
            raise FileNotFoundError(f"no *threshold.json next to config: {config_path.parent}")
        if len(threshold_candidates) > 1:
            raise ValueError(f"multiple *threshold.json files next to config (ambiguous): {threshold_candidates}")
        threshold_path = threshold_candidates[0]
    return threshold_path


def _read_thresholds(threshold_path):
    thresholds = json.loads(threshold_path.read_text())
    return {k: v for k, v in thresholds.items() if not k.startswith("_")}


def attach_threshold_file(data, context):
    """Add ``thresholds`` from the config's threshold file to a substituted config dict.

    For a schema with ``thresholds`` and ``enforce_thresholds`` fields. Applies
    only when ``context`` holds the ``config_path``, as the shared
    ``load_variant`` passes. Only a named ``threshold_json`` is read; no sibling
    file is looked for, and any ``thresholds`` in the config itself is
    replaced. A config that names none gets ``{}`` and ``enforce_thresholds``
    false, so it runs record-only.
    """
    config_path = (context or {}).get("config_path")
    if config_path is None or not isinstance(data, dict):
        return data
    if not (data.get("threshold_json") or "").strip():
        log.warning("%s names no threshold_json; metrics are recorded without gating", config_path)
        return {**data, "thresholds": {}, "enforce_thresholds": False}
    return {**data, "thresholds": _read_thresholds(_find_threshold_file(data, Path(config_path)))}


def _read_config(config_path):
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"variant config not found: {config_path}")
    return json.loads(config_path.read_text())


def substitute_placeholders(config_path, cluster_dict, all_placeholders=False):
    """Read a config file and resolve its placeholders, without any threshold file.

    Pass 1 expands only `{user-id}` unless `all_placeholders` is true; then it
    expands the `utils_lib.config_placeholder_map` set that
    `resolve_test_config_placeholders` uses, without its `<changeme>` exit.
    Top-level `_` keys are dropped. The result is not validated.
    """
    return _substitute(_read_config(config_path), cluster_dict, all_placeholders)


def substitute_config(config_path, cluster_dict, all_placeholders=False):
    """Read a variant config + sibling threshold file and resolve placeholders.

    Returns `(raw_dict, thresholds)`: `substitute_placeholders` of the config
    (NOT yet validated -- the caller's per-framework `VariantConfig(**raw)` does
    that) and the parsed, comment-stripped threshold dict. The threshold file
    is required.

    This is the framework-neutral body of the old `load_variant`: file read +
    3-pass substitution + threshold read. Per-framework loaders call it, attach
    ``thresholds``, then build their typed config.
    """
    config_path = Path(config_path)
    raw = _read_config(config_path)
    threshold_path = _find_threshold_file(raw, config_path)
    return _substitute(raw, cluster_dict, all_placeholders), _read_thresholds(threshold_path)


def _substitute(raw, cluster_dict, all_placeholders):
    # Pass 1: cluster placeholders ({user-id}, or the full test-config set) everywhere.
    if all_placeholders:
        cluster_map = config_placeholder_map(raw, _without_blank_username(cluster_dict))
    else:
        cluster_map = _resolve_cluster_mapping(cluster_dict)
    raw = _walk_substitute(raw, cluster_map)

    # Pass 2: self-reference within paths ({shared_fs} inside paths.*).
    paths_block = raw.get("paths")
    if isinstance(paths_block, dict):
        for _ in range(len(paths_block) + 1):
            new = {
                k: _walk_substitute(v, {pk: pv for pk, pv in paths_block.items() if isinstance(pv, str)})
                for k, v in paths_block.items()
            }
            if new == paths_block:
                break
            paths_block = new
        raw["paths"] = paths_block

    # Pass 3: cross-block ({paths.models_dir} -> anywhere else).
    flat_map = _flatten_paths({"paths": raw.get("paths", {})})
    raw = _walk_substitute(raw, flat_map)

    # Drop comment keys (e.g. "_comment") before framework/threshold validation.
    return {k: v for k, v in raw.items() if not k.startswith("_")}


# ---------- inference suite loading ----------

_THRESHOLD_COMMENT_PREFIXES = ("_comment", "_example")


class ConfigError(ValueError):
    """A config file that does not match its schema.

    The message has one ``location: problem`` line per error and never the
    offending values, which can be credentials.
    """

    def __init__(self, config_path, problems):
        self.problems = problems
        super().__init__(f"{config_path} is not a valid config:\n" + "\n".join(f"  {p}" for p in problems))


def _reject_underscore_metric_keys(thresholds, suite, config_path):
    # A misspelled metric such as _output_throughput would otherwise be dropped
    # as a comment, and enforcement only checks that the cell exists.
    for cell_key, cell in thresholds.items():
        if cell_key == "accuracy" or cell_key.startswith("_") or not isinstance(cell, dict):
            continue
        for metric, spec in cell.items():
            if metric.startswith(_THRESHOLD_COMMENT_PREFIXES):
                continue
            if metric.startswith("_"):
                problem = f"threshold file: a {suite} metric name starts with _ but is not _comment or _example"
                raise ConfigError(config_path, [problem])
            if isinstance(spec, dict) and any(key.startswith("_") for key in spec):
                raise ConfigError(
                    config_path, [f"threshold file: a {suite} threshold spec has a field starting with _"]
                )


def load_variant(
    config_path,
    cluster_dict,
    model,
    suite,
    resolve_old=None,
    gated=None,
    required=frozenset(),
    unreported=frozenset(),
    warn=True,
):
    """Load and validate one inference suite config against its resolved cluster dict.

    Substitutes the config's placeholders and attaches the threshold file it
    names (none records every metric without gating). ``resolve_old`` maps the
    suite's old keys and returns the config and one warning message, raised
    unless ``warn`` is false; a sweep cell it empties is kept. With a ``gated`` metric set, every threshold
    cell gains an ``info`` spec for each gated metric it lacks, except the
    ``required`` and ``unreported`` ones. Then ``model`` validates it. A
    config that does not validate, or a threshold key starting with ``_`` that
    is not a comment, raises `ConfigError` naming each field, never a value. An
    old key with no new place raises `ValueError`.
    """
    config_path = Path(config_path)
    raw = substitute_placeholders(config_path, cluster_dict, all_placeholders=True)
    raw = attach_threshold_file(raw, {"config_path": config_path})
    _reject_underscore_metric_keys(raw["thresholds"], suite, config_path)
    message = None
    if resolve_old is not None:
        converted, message = resolve_old(raw)
        raw = keep_sweep_cells(raw, converted)
    if warn:
        warn_old_keys(message)
    if gated is not None:
        raw = {**raw, "thresholds": fill_info_specs(raw["thresholds"], gated, required, unreported)}
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(config_path, validation_problem_lines(exc)) from None
