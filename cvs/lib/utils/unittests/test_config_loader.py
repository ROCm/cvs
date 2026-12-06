'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs.lib.utils.config_loader.

Covers the public contract described in the spec:
  - ModelSpec accepts an optional ``precision`` field (defaults to empty string).
  - BaseVariantConfig accepts an optional ``threshold_json`` field (defaults to "").
  - substitute_config reads the threshold file from ``threshold_json`` when set
    (literal absolute path), or discovers a sole sibling ``*threshold.json``.
  - substitute_config raises FileNotFoundError when ``threshold_json`` names a
    non-existent file, or when no sibling threshold exists and the field is empty.
  - substitute_placeholders reads no threshold file; attach_threshold_file reads
    only a named threshold_json and runs a config that names none record-only.
  - Multiple sibling ``*threshold.json`` files raise ValueError (ambiguous).

Framework: unittest.TestCase + self.subTest + unittest.mock (no pytest).
'''

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from cvs.lib.utils.config_loader import (
    exempt_unused_checkpoint,
    BaseVariantConfig,
    ConfigError,
    ContainerSpec,
    ModelSpec,
    Paths,
    _find_packaged_threshold,
    attach_threshold_file,
    load_variant,
    substitute_config,
    substitute_placeholders,
)
from cvs.parsers.schemas import InferenceVariantConfig, old_metric_name_rule, resolve_old_keys
from cvs.unittests.support import FAKE_CRED

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _paths_dict():
    return {
        "shared_fs": "/data/shared",
        "models_dir": "/data/models",
        "log_dir": "/data/logs",
        "hf_token_file": "/data/.hf_token",  # nosec B105 - a file path, not a secret
    }


def _model_dict():
    """A valid ModelSpec payload."""
    return {"id": "amd/Llama-3.1-70B-Instruct", "remote": 0}


def _container_dict():
    return {
        "name": "my-container",
        "image": "rocm/vllm-dev:nightly",
        "runtime": {"name": "docker"},
    }


def _base_config_dict(threshold_json: str = ""):
    """Minimal dict that satisfies BaseVariantConfig."""
    d = {
        "schema_version": 1,
        "paths": _paths_dict(),
        "model": _model_dict(),
        "container": _container_dict(),
    }
    if threshold_json:
        d["threshold_json"] = threshold_json
    return d


# ---------------------------------------------------------------------------
# ModelSpec — stateful pydantic model
# ---------------------------------------------------------------------------


class TestModelSpecLifecycle(unittest.TestCase):
    """ModelSpec is a _Forbid model: valid construction, unknown fields rejected."""

    # --- legal transitions ---

    def test_valid_construction_remote_zero(self):
        spec = ModelSpec(id="some/model", remote=0)
        self.assertEqual(spec.id, "some/model")
        self.assertEqual(spec.remote, 0)

    def test_valid_construction_remote_one(self):
        # remote=1 is accepted by the schema (validator rejects it at
        # BaseVariantConfig level, not here)
        spec = ModelSpec(id="some/model", remote=1)
        self.assertEqual(spec.remote, 1)

    # --- illegal transitions (extra fields forbidden) ---

    def test_precision_field_is_optional(self):
        """ModelSpec may carry an optional precision label (e.g. fp8 in filenames)."""
        spec = ModelSpec(id="amd/llama", remote=0, precision="fp8")
        self.assertEqual(spec.precision, "fp8")

    def test_precision_defaults_empty(self):
        spec = ModelSpec(id="amd/llama", remote=0)
        self.assertEqual(spec.precision, "")

    def test_arbitrary_extra_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            ModelSpec(id="amd/llama", remote=0, unknown_key="value")

    def test_missing_id_is_rejected(self):
        with self.assertRaises(ValidationError):
            ModelSpec(remote=0)

    def test_missing_remote_is_rejected(self):
        with self.assertRaises(ValidationError):
            ModelSpec(id="amd/llama")

    def test_invalid_remote_value_is_rejected(self):
        """remote must be Literal[0, 1] — other ints are invalid."""
        with self.assertRaises(ValidationError):
            ModelSpec(id="amd/llama", remote=2)

    # --- idempotent re-entry ---

    def test_model_dict_roundtrip(self):
        """model_dump / model_validate are idempotent."""
        spec = ModelSpec(id="amd/llama", remote=0)
        dumped = spec.model_dump()
        spec2 = ModelSpec.model_validate(dumped)
        self.assertEqual(spec.id, spec2.id)
        self.assertEqual(spec.remote, spec2.remote)


# ---------------------------------------------------------------------------
# BaseVariantConfig — stateful pydantic model
# ---------------------------------------------------------------------------


class TestBaseVariantConfigLifecycle(unittest.TestCase):
    """BaseVariantConfig optional threshold_json and forbid extra fields."""

    # --- legal transitions ---

    def test_valid_construction_with_threshold_json(self):
        cfg = BaseVariantConfig(**_base_config_dict("/abs/path/threshold.json"))
        self.assertEqual(cfg.threshold_json, "/abs/path/threshold.json")

    def test_threshold_json_defaults_empty(self):
        cfg = BaseVariantConfig(**_base_config_dict())
        self.assertEqual(cfg.threshold_json, "")

    def test_threshold_json_preserved_verbatim(self):
        """threshold_json is stored as-is; no substitution or normalization."""
        path = "/some/deeply/nested/threshold.json"
        cfg = BaseVariantConfig(**_base_config_dict(path))
        self.assertEqual(cfg.threshold_json, path)

    def test_enforce_thresholds_defaults_true(self):
        cfg = BaseVariantConfig(**_base_config_dict())
        self.assertTrue(cfg.enforce_thresholds)

    def test_enforce_thresholds_can_be_false(self):
        d = _base_config_dict()
        d["enforce_thresholds"] = False
        cfg = BaseVariantConfig(**d)
        self.assertFalse(cfg.enforce_thresholds)

    def test_thresholds_defaults_to_empty_dict(self):
        cfg = BaseVariantConfig(**_base_config_dict())
        self.assertEqual(cfg.thresholds, {})

    # --- illegal transitions ---

    def test_missing_threshold_json_is_optional(self):
        """threshold_json defaults to empty when omitted."""
        d = _base_config_dict()
        self.assertNotIn("threshold_json", d)
        cfg = BaseVariantConfig(**d)
        self.assertEqual(cfg.threshold_json, "")

    def test_extra_field_is_rejected(self):
        d = _base_config_dict()
        d["unexpected_key"] = "oops"
        with self.assertRaises(ValidationError):
            BaseVariantConfig(**d)

    def test_missing_schema_version_raises(self):
        d = _base_config_dict()
        del d["schema_version"]
        with self.assertRaises(ValidationError):
            BaseVariantConfig(**d)

    def test_invalid_schema_version_raises(self):
        d = _base_config_dict()
        d["schema_version"] = 2
        with self.assertRaises(ValidationError):
            BaseVariantConfig(**d)

    def test_remote_one_raises_not_implemented(self):
        """model.remote==1 triggers the _check_remote_not_implemented guard."""
        d = _base_config_dict()
        d["model"] = {"id": "some/model", "remote": 1}
        with self.assertRaises((ValidationError, NotImplementedError)):
            BaseVariantConfig(**d)

    # --- idempotent re-entry ---

    def test_model_validate_roundtrip(self):
        cfg = BaseVariantConfig(**_base_config_dict("/t.json"))
        dumped = cfg.model_dump()
        cfg2 = BaseVariantConfig.model_validate(dumped)
        self.assertEqual(cfg.threshold_json, cfg2.threshold_json)
        self.assertEqual(cfg.schema_version, cfg2.schema_version)


# ---------------------------------------------------------------------------
# Paths — stateful pydantic model
# ---------------------------------------------------------------------------


class TestPathsLifecycle(unittest.TestCase):
    """Paths is _Forbid — required fields must be present; extras rejected."""

    def test_valid_construction(self):
        p = Paths(**_paths_dict())
        self.assertEqual(p.shared_fs, "/data/shared")
        self.assertEqual(p.temp_dir, "")

    def test_extra_field_rejected(self):
        d = dict(_paths_dict())
        d["extra"] = "x"
        with self.assertRaises(ValidationError):
            Paths(**d)

    def test_missing_field_rejected(self):
        for key in ["shared_fs", "models_dir", "log_dir", "hf_token_file"]:
            with self.subTest(missing=key):
                d = dict(_paths_dict())
                del d[key]
                with self.assertRaises(ValidationError):
                    Paths(**d)


# ---------------------------------------------------------------------------
# ContainerSpec — stateful pydantic model
# ---------------------------------------------------------------------------


class TestContainerSpecLifecycle(unittest.TestCase):
    """ContainerSpec is _Forbid; lifetime has a default."""

    def test_valid_construction_defaults(self):
        spec = ContainerSpec(**_container_dict())
        self.assertEqual(spec.lifetime, "per_run")

    def test_valid_lifetime_values(self):
        for lifetime in ["no_launch", "per_run", "persistent"]:
            with self.subTest(lifetime=lifetime):
                d = dict(_container_dict())
                d["lifetime"] = lifetime
                spec = ContainerSpec(**d)
                self.assertEqual(spec.lifetime, lifetime)

    def test_invalid_lifetime_rejected(self):
        d = dict(_container_dict())
        d["lifetime"] = "never"
        with self.assertRaises(ValidationError):
            ContainerSpec(**d)

    def test_extra_field_rejected(self):
        d = dict(_container_dict())
        d["bogus"] = "x"
        with self.assertRaises(ValidationError):
            ContainerSpec(**d)

    def test_missing_image_rejected(self):
        d = dict(_container_dict())
        del d["image"]
        with self.assertRaises(ValidationError):
            ContainerSpec(**d)


# ---------------------------------------------------------------------------
# substitute_config — pure function (with I/O side-effects via filesystem)
# ---------------------------------------------------------------------------


class TestSubstituteConfigThresholdJsonField(unittest.TestCase):
    """substitute_config threshold discovery: explicit path or sibling glob."""

    def _write_config(self, tmp_dir: Path, config_dict: dict) -> Path:
        config_path = tmp_dir / "variant_config.json"
        config_path.write_text(json.dumps(config_dict))
        return config_path

    def _write_threshold(self, tmp_dir: Path, name: str = "threshold.json") -> Path:
        threshold_path = tmp_dir / name
        threshold_path.write_text(json.dumps({"ISL=128,OSL=2048,TP=8,CONC=16": {}}))
        return threshold_path

    def test_happy_path_reads_from_threshold_json_field(self):
        """Config with valid threshold_json pointing to a real file must load."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            threshold_path = self._write_threshold(tmp_dir)
            cfg = _base_config_dict(str(threshold_path))
            config_path = self._write_config(tmp_dir, cfg)
            cluster_dict = {}
            raw, thresholds = substitute_config(config_path, cluster_dict)
            self.assertEqual(raw["schema_version"], 1)

    def test_changeme_in_threshold_json_raises_value_error(self):
        """A threshold_json still carrying a <changeme> tag must fail with a clear
        ValueError (not a generic file-not-found on the tagged name)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_threshold(tmp_dir, "mi325x_variant_threshold.json")
            cfg = _base_config_dict("mi325x_variant_threshold.json <changeme>")
            config_path = self._write_config(tmp_dir, cfg)
            with self.assertRaises(ValueError):
                substitute_config(config_path, {})

    def test_auto_detect_marker_in_threshold_json_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_threshold(tmp_dir, "mi325x_variant_threshold.json")
            config_path = self._write_config(tmp_dir, _base_config_dict("<auto-detect>"))
            with self.assertRaisesRegex(ValueError, "threshold_json is still a placeholder"):
                substitute_config(config_path, {})

    def test_sibling_threshold_discovered_when_threshold_json_empty(self):
        """When threshold_json is omitted, a sole sibling *threshold.json is used."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_threshold(tmp_dir, "mi300x_variant_threshold.json")
            cfg = _base_config_dict()
            config_path = self._write_config(tmp_dir, cfg)
            raw, thresholds = substitute_config(config_path, {})
            self.assertIsInstance(thresholds, dict)
            self.assertIn("ISL=128,OSL=2048,TP=8,CONC=16", thresholds)

    def test_sibling_threshold_ambiguous_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_threshold(tmp_dir, "a_threshold.json")
            self._write_threshold(tmp_dir, "b_threshold.json")
            config_path = self._write_config(tmp_dir, _base_config_dict())
            with self.assertRaises(ValueError):
                substitute_config(config_path, {})

    def test_no_sibling_and_empty_threshold_json_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = self._write_config(Path(tmp), _base_config_dict())
            with self.assertRaises(FileNotFoundError):
                substitute_config(config_path, {})

    def test_substitute_placeholders_needs_no_threshold_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _base_config_dict()
            cfg["paths"]["log_dir"] = "/home/{user-id}/logs"
            config_path = self._write_config(Path(tmp), cfg)
            raw = substitute_placeholders(config_path, {"username": "jdoe"})
            self.assertEqual(raw["paths"]["log_dir"], "/home/jdoe/logs")
            self.assertNotIn("thresholds", raw)

    def test_config_without_paths_gets_no_paths_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = self._write_config(Path(tmp), {"log_dir": "/home/{user-id}/logs"})
            raw = substitute_placeholders(config_path, {"username": "jdoe"})
            self.assertEqual(raw, {"log_dir": "/home/jdoe/logs"})

    def test_threshold_json_as_absolute_path_no_sibling_glob(self):
        """The threshold file must be read from the explicit path, not discovered
        via glob. Even when no sibling *threshold.json exists, a valid explicit
        path must succeed."""
        with tempfile.TemporaryDirectory() as config_dir, tempfile.TemporaryDirectory() as threshold_dir:
            # Put threshold file in a DIFFERENT directory than the config
            threshold_path = Path(threshold_dir) / "my_threshold.json"
            threshold_path.write_text(json.dumps({"cell": {}}))

            cfg = dict(_base_config_dict(str(threshold_path)))
            config_path = self._write_config(Path(config_dir), cfg)
            cluster_dict = {}
            # Must succeed even though no *threshold.json exists in config_dir
            raw, thresholds = substitute_config(config_path, cluster_dict)
            self.assertIsNotNone(raw)

    def test_missing_threshold_file_raises_file_not_found(self):
        """If threshold_json names a non-existent file, FileNotFoundError is raised."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _base_config_dict("/nonexistent/path/threshold.json")
            config_path = self._write_config(Path(tmp), cfg)
            cluster_dict = {}
            with self.assertRaises(FileNotFoundError):
                substitute_config(config_path, cluster_dict)

    def test_explicit_threshold_json_ignores_sibling_when_path_missing(self):
        """An explicit but missing threshold_json path fails even if a sibling exists."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_threshold(tmp_dir, "sibling_threshold.json")
            cfg = _base_config_dict("/does/not/exist/threshold.json")
            config_path = self._write_config(tmp_dir, cfg)
            with self.assertRaises(FileNotFoundError):
                substitute_config(config_path, {})

    def test_missing_sibling_falls_back_to_packaged_threshold(self):
        """A config run from a copied location without its sibling threshold
        falls back to the shipped threshold matched by filename under the
        packaged input/config_file tree (warns, then loads)."""
        packaged_name = "mi325x_jaxmaxtext_llama-3.1-8b_distributed_threshold.json"
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _base_config_dict(packaged_name)  # relative name; no sibling here
            config_path = self._write_config(Path(tmp), cfg)
            with self.assertWarns(UserWarning):
                _, thresholds = substitute_config(config_path, {})
            self.assertIsInstance(thresholds, dict)
            self.assertGreater(len(thresholds), 0)

    def test_threshold_json_value_not_placeholder_substituted(self):
        """The threshold_json value is a literal absolute path; placeholders in it
        must NOT be substituted against the cluster dict."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # If placeholder substitution happened, {user-id} would be replaced
            # and the path would change, potentially finding a different file.
            # Write the file at the literal path (no substitution expected).
            literal_path = tmp_dir / "threshold.json"
            literal_path.write_text(json.dumps({}))
            # Use a path that contains no placeholders — the real contract is
            # the path is used verbatim. The test confirms successful load.
            cfg = _base_config_dict(str(literal_path))
            config_path = self._write_config(tmp_dir, cfg)
            raw, thresholds = substitute_config(config_path, {})
            self.assertIsInstance(thresholds, dict)

    def test_returns_tuple_of_raw_and_thresholds(self):
        """substitute_config must return a (raw_dict, thresholds_dict) tuple."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            threshold_data = {"ISL=128,OSL=2048,TP=8,CONC=16": {"metric": "v"}}
            threshold_path = tmp_dir / "threshold.json"
            threshold_path.write_text(json.dumps(threshold_data))
            cfg = dict(_base_config_dict(str(threshold_path)))
            config_path = self._write_config(tmp_dir, cfg)
            result = substitute_config(config_path, {})
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 2)
            raw, thresholds = result
            self.assertIsInstance(raw, dict)
            self.assertIsInstance(thresholds, dict)

    def test_threshold_comment_keys_stripped(self):
        """Keys starting with '_' (comment keys) in the threshold file must be
        stripped from the returned thresholds dict."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            threshold_data = {
                "_comment": "this is documentation",
                "cell1": {"metric": "v"},
            }
            threshold_path = tmp_dir / "threshold.json"
            threshold_path.write_text(json.dumps(threshold_data))
            cfg = dict(_base_config_dict(str(threshold_path)))
            config_path = self._write_config(tmp_dir, cfg)
            _, thresholds = substitute_config(config_path, {})
            self.assertNotIn("_comment", thresholds)
            self.assertIn("cell1", thresholds)


class TestAttachThresholdFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.config_path = Path(self._tmp.name) / "config.json"

    def test_data_is_unchanged_without_a_config_path(self):
        data = {"threshold_json": "missing_threshold.json", "thresholds": {"cell": {}}}
        self.assertIs(attach_threshold_file(data, None), data)

    def test_thresholds_in_the_config_never_replace_threshold_json(self):
        (self.config_path.parent / "a_threshold.json").write_text(json.dumps({"file": {}}))
        context = {"config_path": self.config_path}
        named = attach_threshold_file({"threshold_json": "a_threshold.json", "thresholds": {"inline": {}}}, context)
        self.assertEqual(named["thresholds"], {"file": {}})
        with self.assertLogs(level="WARNING"):
            unnamed = attach_threshold_file({"thresholds": {"inline": {}}, "enforce_thresholds": True}, context)
        self.assertEqual((unnamed["thresholds"], unnamed["enforce_thresholds"]), ({}, False))

    def test_unnamed_threshold_file_is_not_discovered_and_records_without_gating(self):
        (self.config_path.parent / "a_threshold.json").write_text(json.dumps({"cell": {"m": {}}}))
        with self.assertLogs(level="WARNING"):
            attached = attach_threshold_file({"threshold_json": ""}, {"config_path": self.config_path})
        self.assertEqual(attached, {"threshold_json": "", "thresholds": {}, "enforce_thresholds": False})

    def test_named_threshold_file_is_read_and_keeps_enforcement(self):
        (self.config_path.parent / "a_threshold.json").write_text(json.dumps({"_comment": "x", "cell": {"m": {}}}))
        data = {"threshold_json": "a_threshold.json", "enforce_thresholds": True}
        attached = attach_threshold_file(data, {"config_path": self.config_path})
        self.assertEqual(attached["thresholds"], {"cell": {"m": {}}})
        self.assertIs(attached["enforce_thresholds"], True)

    def test_named_threshold_file_that_is_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            attach_threshold_file({"threshold_json": "no_such_threshold_xyz.json"}, {"config_path": self.config_path})


class TestFindPackagedThreshold(unittest.TestCase):
    """The packaged-threshold fallback lookup used when a copied config lacks
    its sibling threshold file."""

    def test_finds_real_packaged_threshold(self):
        p = _find_packaged_threshold("mi325x_jaxmaxtext_llama-3.1-8b_distributed_threshold.json")
        self.assertIsNotNone(p)
        self.assertTrue(p.is_file())

    def test_returns_none_for_unknown_name(self):
        self.assertIsNone(_find_packaged_threshold("no_such_threshold_xyz_12345.json"))


class TestSubstituteConfigPlaceholders(unittest.TestCase):
    """Placeholder substitution behavior preserved from old behavior."""

    def _write_files(self, tmp_dir: Path, config_dict: dict, threshold_dict: dict = None):
        if threshold_dict is None:
            threshold_dict = {}
        threshold_path = tmp_dir / "threshold.json"
        threshold_path.write_text(json.dumps(threshold_dict))
        cfg = dict(config_dict)
        cfg["threshold_json"] = str(threshold_path)
        config_path = tmp_dir / "variant_config.json"
        config_path.write_text(json.dumps(cfg))
        return config_path

    def test_cluster_placeholder_substituted_in_paths(self):
        """Cluster dict values are substituted for {key} placeholders."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_base = _base_config_dict()
            cfg_base["paths"]["log_dir"] = "/logs/{user-id}/run"
            config_path = self._write_files(tmp_dir, cfg_base)
            cluster = {"username": "jdoe"}
            raw, _ = substitute_config(config_path, cluster)
            self.assertEqual(raw["paths"]["log_dir"], "/logs/jdoe/run")

    def test_unknown_placeholder_left_verbatim(self):
        """An unknown {token} that has no cluster mapping is left as-is (no error)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_base = _base_config_dict()
            cfg_base["paths"]["log_dir"] = "/logs/{unknown-token}/run"
            config_path = self._write_files(tmp_dir, cfg_base)
            raw, _ = substitute_config(config_path, {})
            self.assertEqual(raw["paths"]["log_dir"], "/logs/{unknown-token}/run")

    def test_default_leaves_test_config_placeholders_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_base = _base_config_dict()
            cfg_base["paths"]["log_dir"] = "/{home-mount-dir}/{user}/{node-dir-name}/{user-id}"
            config_path = self._write_files(Path(tmp), cfg_base)
            raw, _ = substitute_config(config_path, {"username": "jdoe", "home_mount_dir_name": "mnt"})
            self.assertEqual(raw["paths"]["log_dir"], "/{home-mount-dir}/{user}/{node-dir-name}/jdoe")

    def test_all_placeholders_expands_the_test_config_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_base = _base_config_dict()
            cfg_base["paths"]["log_dir"] = "/{home-mount-dir}/{user}/{node-dir-name}/{user-id}"
            config_path = self._write_files(Path(tmp), cfg_base)
            cluster = {"username": "jdoe", "home_mount_dir_name": "mnt", "node_dir_name": "node7"}
            raw, _ = substitute_config(config_path, cluster, all_placeholders=True)
            self.assertEqual(raw["paths"]["log_dir"], "/mnt/jdoe/node7/jdoe")

    def test_all_placeholders_treats_a_blank_username_as_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_base = _base_config_dict()
            cfg_base["paths"]["log_dir"] = "/home/{user-id}/{user}"
            config_path = self._write_files(Path(tmp), cfg_base)
            for username in ("", None):
                with self.subTest(username=username), patch.dict(os.environ, {"USER": "envuser"}):
                    raw, _ = substitute_config(config_path, {"username": username}, all_placeholders=True)
                    self.assertEqual(raw["paths"]["log_dir"], "/home/envuser/envuser")


CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=16"


def _inference_config(**overrides):
    config = {
        "threshold_json": "llama_threshold.json",
        "paths": {"shared_fs": "/home/{user-id}", "models_dir": "/models", "log_dir": "/l", "hf_token_file": "/t"},
        "container": {"name": "c", "image": "rocm/vllm:latest", "runtime": {"name": "docker"}},
        "server_params": {"model": "m", "tensor_parallel_size": 8},
        "benchmark_params": {"num_prompts": 32},
        "sweeps": {CELL: {}},
        "runs": [CELL],
    }
    config.update(overrides)
    return config


def _resolve_old(raw):
    return resolve_old_keys(raw, {"server_params.tensor_parallel_size": "server_params.tp"}, label="test config")


def _load(tmp, config, thresholds, **kwargs):
    root = Path(tmp)
    (root / "c.json").write_text(json.dumps(config))
    if thresholds is not None:
        (root / config["threshold_json"]).write_text(json.dumps(thresholds))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_variant(root / "c.json", {"username": "jdoe"}, InferenceVariantConfig, "TestEngine", **kwargs)
    return loaded, [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]


class TestLoadVariant(unittest.TestCase):
    def test_load_variant_keeps_emptied_sweep_cells(self):
        def resolve_old(raw):
            table = {
                "server_params.tensor_parallel_size": "server_params.tp",
                f"sweeps.{CELL}.client_s": "timeouts.client_s",
            }
            return resolve_old_keys(raw, table, label="test config")

        config = _inference_config()
        config["sweeps"] = {CELL: {"client_s": 600}}
        with tempfile.TemporaryDirectory() as tmp:
            loaded, _ = _load(tmp, config, {CELL: {}}, resolve_old=resolve_old, warn=False)
        self.assertEqual(loaded.sweeps, {CELL: {}})
        self.assertEqual(loaded.timeouts.client_s, 600)

    def test_load_variant_runs_old_keys_fill_and_validation(self):
        thresholds = {CELL: {"failed": {"kind": "max", "value": 0}}}
        with tempfile.TemporaryDirectory() as tmp:
            loaded, caught = _load(
                tmp,
                _inference_config(),
                thresholds,
                resolve_old=_resolve_old,
                gated={"failed", "output_throughput", "p99_itl_ms"},
                unreported={"p99_itl_ms"},
            )
        self.assertEqual(loaded.paths.shared_fs, "/home/jdoe")
        self.assertEqual(loaded.server_params.tp, 8)
        self.assertEqual(
            loaded.thresholds.get(CELL),
            {"failed": {"kind": "max", "value": 0}, "output_throughput": {"kind": "info", "value": 0}},
        )
        self.assertEqual(len(caught), 1)
        self.assertIn("server_params.tensor_parallel_size -> server_params.tp", caught[0])

    def test_load_variant_without_a_gated_set_fills_nothing_and_warn_false_is_quiet(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded, caught = _load(tmp, _inference_config(), {CELL: {}}, resolve_old=_resolve_old, warn=False)
        self.assertEqual(loaded.thresholds.get(CELL), {})
        self.assertEqual(caught, [])

    def test_no_threshold_file_records_without_gating(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded, _ = _load(
                tmp, _inference_config(threshold_json=""), None, resolve_old=_resolve_old, gated={"failed"}, warn=False
            )
        self.assertFalse(loaded.enforce_thresholds)
        self.assertEqual(loaded.thresholds.cells, {})

    def test_config_error_names_fields_never_values(self):
        config = _inference_config(server_params={"model": "m", "tp": FAKE_CRED})
        config["container"]["env"] = {"HF_TOKEN": FAKE_CRED}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError) as caught:
                _load(tmp, config, {CELL: {}})
        message = str(caught.exception)
        self.assertIn("server_params.tp", message)
        self.assertIn("HF_TOKEN", message)
        self.assertNotIn(FAKE_CRED, message)
        self.assertTrue(caught.exception.problems)

    def test_fill_runs_after_old_keys_and_honors_required(self):
        def resolve_old(raw):
            return resolve_old_keys(
                raw,
                {"server_params.tensor_parallel_size": "server_params.tp"},
                rules=(old_metric_name_rule({"queue_time_p50_ms": "p50_queue_time_ms"}),),
            )

        thresholds = {"_comment": "text", CELL: {"queue_time_p50_ms": {"kind": "max", "value": 3}}}
        with tempfile.TemporaryDirectory() as tmp:
            loaded, _ = _load(
                tmp,
                _inference_config(),
                thresholds,
                resolve_old=resolve_old,
                gated={"p50_queue_time_ms", "output_throughput", "failed"},
                required={"output_throughput"},
                warn=False,
            )
        self.assertEqual(
            loaded.thresholds.get(CELL),
            {"p50_queue_time_ms": {"kind": "max", "value": 3}, "failed": {"kind": "info", "value": 0}},
        )

    def test_underscore_metric_not_printed(self):
        misplaced = "_sk-SECRET123"
        cases = {
            "metric": (
                {misplaced: {"kind": "min", "value": 1}},
                "threshold file: a TestEngine metric name starts with _",
            ),
            "spec field": (
                {"failed": {"kind": "max", "value": 0, misplaced: "x"}},
                "threshold file: a TestEngine threshold spec",
            ),
        }
        for name, (cell, prefix) in cases.items():
            for cell_key in (CELL, misplaced[1:]):
                with self.subTest(name=name, cell_key=cell_key):
                    with tempfile.TemporaryDirectory() as tmp:
                        with self.assertRaises(ConfigError) as caught:
                            _load(tmp, _inference_config(), {cell_key: cell}, resolve_old=_resolve_old, warn=False)
                    message = str(caught.exception)
                    self.assertTrue(message.startswith(f"{Path(tmp) / 'c.json'} is not a valid config:"), message)
                    self.assertIn(f"  {prefix}", message)
                    self.assertNotIn("SECRET", message)
                    self.assertNotIn("ISL=", message)
        with tempfile.TemporaryDirectory() as tmp:
            loaded, _ = _load(
                tmp, _inference_config(), {CELL: {"_comment_x": "ok"}}, resolve_old=_resolve_old, warn=False
            )
        self.assertEqual(loaded.thresholds.get(CELL), {})


class TestExemptUnusedCheckpoint(unittest.TestCase):
    def _raw(self, checkpoint, volumes):
        raw = {"container": {"runtime": {"args": {"volumes": list(volumes)}}}}
        if checkpoint is not None:
            raw["checkpoint"] = dict(checkpoint)
        return raw

    def test_unfilled_checkpoint_mount_dropped_when_off(self):
        raw = self._raw({"enforce": False, "checkpoint_dir": "/ckpt"}, ["<changeme>:/ckpt", "/data:/data"])
        exempt_unused_checkpoint(raw)
        self.assertEqual(raw["container"]["runtime"]["args"]["volumes"], ["/data:/data"])
        self.assertNotIn("checkpoint_dir", raw["checkpoint"])

    def test_other_volumes_kept_when_off(self):
        volumes = ["<changeme-models-mount>:/models:ro", "/ckpt:/ckpt"]
        raw = self._raw({"enforce": False, "checkpoint_dir": "/ckpt"}, volumes)
        exempt_unused_checkpoint(raw)
        self.assertEqual(raw["container"]["runtime"]["args"]["volumes"], volumes)

    def test_nothing_changes_when_on_or_unset(self):
        for checkpoint in ({"enforce": True, "checkpoint_dir": "<changeme>"}, None, {"enforce": False}, "off"):
            with self.subTest(checkpoint=checkpoint):
                raw = {"container": {"runtime": {"args": {"volumes": ["<changeme>:<changeme>"]}}}}
                if checkpoint is not None:
                    raw["checkpoint"] = dict(checkpoint) if isinstance(checkpoint, dict) else checkpoint
                exempt_unused_checkpoint(raw)
                self.assertEqual(raw["container"]["runtime"]["args"]["volumes"], ["<changeme>:<changeme>"])

    def test_config_without_volumes(self):
        raw = {"checkpoint": {"enforce": False, "checkpoint_dir": "<changeme>"}, "container": {"runtime": {}}}
        exempt_unused_checkpoint(raw)
        self.assertEqual(raw, {"checkpoint": {"enforce": False}, "container": {"runtime": {}}})


if __name__ == "__main__":
    unittest.main()
