'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for inference_suite_lifecycle helpers.
'''

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cvs.lib.inference.utils.cache_probe import du_bytes
from cvs.lib.inference.utils import inference_suite_lifecycle as lifecycle_mod
from cvs.lib.inference.utils.inference_suite_lifecycle import (
    InferenceLifecycle,
    _format_lifecycle_cell_value,
)
from cvs.lib.inference.unittests.fake_orch import FakeOrch


class TestFormatLifecycleCellValue(unittest.TestCase):
    def test_formats_float_with_one_decimal(self):
        self.assertEqual(_format_lifecycle_cell_value(1.234), "1.2")

    def test_formats_int_and_str_without_float_spec(self):
        self.assertEqual(_format_lifecycle_cell_value(15736427790659), "15736427790659")
        self.assertEqual(
            _format_lifecycle_cell_value("/it-share-prj2-1/models/Qwen3.5-397B-A17B-FP8"),
            "/it-share-prj2-1/models/Qwen3.5-397B-A17B-FP8",
        )

    def test_none_renders_dash(self):
        self.assertEqual(_format_lifecycle_cell_value(None), "-")


class TestSetupSshd(unittest.TestCase):
    def _request(self):
        return SimpleNamespace(node=SimpleNamespace(nodeid="test_setup_sshd"))

    def test_managed_multinode_does_not_probe_listen_port(self):
        orch = FakeOrch(hosts=["node0", "node1"])
        orch.setup_sshd = lambda: True
        lifecycle = InferenceLifecycle()
        with patch("cvs.core.scheduler.is_managed_compute", return_value=True):
            lifecycle_mod.test_setup_sshd(orch, lifecycle, self._request())
        self.assertFalse(lifecycle.failed)
        self.assertEqual(orch.commands, [])

    def test_baremetal_multinode_still_requires_listen_port(self):
        orch = FakeOrch(exec_return={"node0": "NO", "node1": "NO"}, hosts=["node0", "node1"])
        orch.setup_sshd = lambda: True
        lifecycle = InferenceLifecycle()
        with patch("cvs.core.scheduler.is_managed_compute", return_value=False):
            with self.assertRaises(pytest.fail.Exception):
                lifecycle_mod.test_setup_sshd(orch, lifecycle, self._request())
        self.assertTrue(lifecycle.failed)
        self.assertTrue(orch.commands)


class TestAccuracyEvalModelNames(unittest.TestCase):
    """The served alias is what the server answers to; the tokenizer still loads from the model path."""

    def _variant(self, served_model_name=None):
        options = {"served_model_name": served_model_name} if served_model_name else {}
        return SimpleNamespace(
            lm_eval_tasks=lambda: [SimpleNamespace(id="gsm8k")],
            server_params=SimpleNamespace(port=8000, model="/models/m", engine_args=options),
            paths=SimpleNamespace(log_dir="/logs"),
            enforce_thresholds=False,
        )

    def _accuracy_kwargs(self, variant):
        request = SimpleNamespace(node=SimpleNamespace(nodeid="test_accuracy_eval"))
        with patch.object(lifecycle_mod, "run_accuracy_tasks", return_value={}) as run:
            lifecycle_mod.test_accuracy_eval(FakeOrch(), variant, "gsm8k", InferenceLifecycle(), request)
        return run.call_args.kwargs

    def test_served_name_is_the_model_id_and_the_path_stays_the_tokenizer(self):
        kwargs = self._accuracy_kwargs(self._variant("llama70b"))
        self.assertEqual((kwargs["model_id"], kwargs["model_path"]), ("llama70b", "/models/m"))

    def test_without_a_served_name_both_are_the_model_path(self):
        kwargs = self._accuracy_kwargs(self._variant())
        self.assertEqual((kwargs["model_id"], kwargs["model_path"]), ("/models/m", "/models/m"))


class TestDuBytes(unittest.TestCase):
    def test_sums_bytes_across_hosts(self):
        orch = FakeOrch(exec_return={"node0": "1000", "node1": "2000"})
        self.assertEqual(du_bytes(orch, "/models"), 3000)

    def test_missing_path_returns_zero(self):
        orch = FakeOrch(exec_return={"node0": "__MISSING__"})
        self.assertEqual(du_bytes(orch, "/models"), 0)

    def test_du_error_returns_none(self):
        orch = FakeOrch(exec_return={"node0": "__DU_ERROR__"})
        self.assertIsNone(du_bytes(orch, "/models"))


if __name__ == "__main__":
    unittest.main()
