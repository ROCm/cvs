"""Unit tests for the ANC exe_path validator."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from unittest import mock


def _load_validator():
    script = os.path.join(os.path.dirname(__file__), "..", "resources", "validate_exe_paths.py")
    spec = importlib.util.spec_from_file_location("validate_exe_paths", os.path.abspath(script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VALIDATOR = _load_validator()


def _write_yaml(content_dir, tool, filename, exe_path):
    exe_dir = os.path.join(content_dir, tool, "exe")
    os.makedirs(exe_dir, exist_ok=True)
    text = VALIDATOR.yaml.safe_dump({"exe_path": exe_path})
    with open(os.path.join(exe_dir, filename), "w", encoding="utf-8") as handle:
        handle.write(text)


def _run(content_dir):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = VALIDATOR.validate(content_dir)
    return code, buf.getvalue().splitlines()


def _lines(output, prefix):
    return [line for line in output if line.startswith(prefix)]


class TestValidateExePaths(unittest.TestCase):
    def assert_passed(self, code, output):
        self.assertEqual(code, 0)
        self.assertIn("VALIDATION_SUCCESS", output)
        self.assertNotIn("VALIDATION_FAILED", output)

    def assert_failed(self, code, output):
        self.assertEqual(code, 1)
        self.assertIn("VALIDATION_FAILED", output)
        self.assertNotIn("VALIDATION_SUCCESS", output)

    def test_existing_directory_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            present = os.path.join(tmp, "sbin")
            os.makedirs(present)
            _write_yaml(tmp, "ainic-nda", "ethtool.yml", present)
            code, output = _run(tmp)
        self.assert_passed(code, output)
        self.assertEqual(_lines(output, "OK:"), [f"OK: {present} (from ethtool.yml)"])

    def test_missing_directory_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "no-such-dir")
            _write_yaml(tmp, "ainic-nda", "ethtool.yml", missing)
            code, output = _run(tmp)
        self.assert_failed(code, output)
        self.assertEqual(_lines(output, "MISSING:"), [f"MISSING: {missing} (from ethtool.yml)"])

    def test_list_is_ok_when_any_directory_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            absent = os.path.join(tmp, "bin")
            present = os.path.join(tmp, "sbin")
            os.makedirs(present)
            _write_yaml(tmp, "ainic-nda", "lspci.yml", [absent, present])
            code, output = _run(tmp)
        self.assert_passed(code, output)
        self.assertEqual(_lines(output, "OK:"), [f"OK: {present} (from lspci.yml)"])

    def test_list_is_missing_when_no_directory_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "bin")
            second = os.path.join(tmp, "sbin")
            _write_yaml(tmp, "ainic-nda", "lspci.yml", [first, second])
            code, output = _run(tmp)
        self.assert_failed(code, output)
        self.assertEqual(_lines(output, "MISSING:"), [f"MISSING: {first}, {second} (from lspci.yml)"])

    def test_null_exe_path_is_invalid_and_scan_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            present = os.path.join(tmp, "sbin")
            os.makedirs(present)
            _write_yaml(tmp, "ainic-nda", "ethtool.yml", present)
            _write_yaml(tmp, "ainic-nda", "lspci.yml", None)
            code, output = _run(tmp)
        self.assert_failed(code, output)
        self.assertEqual(_lines(output, "OK:"), [f"OK: {present} (from ethtool.yml)"])
        self.assertEqual(
            _lines(output, "INVALID:"),
            ["INVALID: exe_path is NoneType, expected a path string or list of paths: None (from lspci.yml)"],
        )

    def test_no_exe_directory_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, output = _run(tmp)
        self.assertEqual(code, 2)
        self.assertEqual(output, [f"ERROR: No exe directories found under {tmp}"])


class TestExpandExePath(unittest.TestCase):
    def test_variables_default_to_the_install_prefix_and_rocm(self):
        with tempfile.TemporaryDirectory() as tmp:
            content = os.path.join(tmp, "anc", "content")
            self.assertEqual(
                VALIDATOR.expand_exe_path("${AMDTOOLS_PATH}/rvs/bin", content, env={}), os.path.join(tmp, "rvs", "bin")
            )
        self.assertEqual(VALIDATOR.expand_exe_path("${ROCM_PATH}/bin", "/c", env={}), "/opt/rocm/bin")

    def test_environment_overrides_rocm_path_only(self):
        self.assertEqual(VALIDATOR.expand_exe_path("$ROCM_PATH/bin", "/c", env={"ROCM_PATH": "/x"}), "/x/bin")
        self.assertEqual(
            VALIDATOR.expand_exe_path("$AMDTOOLS_PATH/rvs", "/p/anc/content", env={"AMDTOOLS_PATH": "/opt/amdtools"}),
            "/p/rvs",
        )

    def test_unset_variable_is_left_in_place(self):
        self.assertEqual(VALIDATOR.expand_exe_path("${UNSET_TOOL_VAR}/bin", "/c", env={}), "${UNSET_TOOL_VAR}/bin")

    def test_list_entries_expand_before_the_directory_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            present = os.path.join(tmp, "rvs", "bin")
            os.makedirs(present)
            content = os.path.join(tmp, "anc", "content")
            _write_yaml(content, "rvs", "rvs.yml", ["${UNSET_TOOL_VAR}/bin", "${AMDTOOLS_PATH}/rvs/bin"])
            _write_yaml(content, "rvs", "rocm.yml", "${UNSET_TOOL_VAR}/bin")
            with mock.patch.dict(os.environ, {}, clear=True):
                code, output = _run(content)
        self.assertEqual(code, 1)
        self.assertEqual(_lines(output, "OK:"), [f"OK: {present} (from rvs.yml)"])
        self.assertEqual(_lines(output, "MISSING:"), ["MISSING: ${UNSET_TOOL_VAR}/bin (from rocm.yml)"])
