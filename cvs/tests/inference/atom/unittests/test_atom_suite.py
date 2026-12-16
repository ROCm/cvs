'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for the ATOM suite's topology stage and config fixture.
'''

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib.inference.atom.unittests.atom_variants import make_variant
from cvs.lib.inference.atom.unittests.shipped_configs import load_shipped
from cvs.lib.inference.utils.inference_suite_lifecycle import InferenceLifecycle
from cvs.tests.inference.atom import atom as atom_suite
from cvs.tests.inference.atom import conftest as atom_conftest

RESOLVE = "cvs.lib.utils.ib_discovery.resolve_multinode_fabric"


def _request():
    return SimpleNamespace(node=SimpleNamespace(nodeid="test_discover_topology"))


class TestDiscoverTopology(unittest.TestCase):
    def test_a_single_node_run_discovers_nothing(self):
        lifecycle = InferenceLifecycle()
        with mock.patch(RESOLVE) as resolve:
            atom_suite.test_discover_topology(
                SimpleNamespace(hosts=["h0"]), make_variant(nnodes=1), lifecycle, _request()
            )
        resolve.assert_not_called()
        self.assertEqual((lifecycle.ib_hcas, lifecycle.ib_netdev), ([], ""))

    def test_a_multinode_run_resolves_the_fabric_from_the_top_level_fields(self):
        lifecycle = InferenceLifecycle()
        orch = SimpleNamespace(hosts=["10.0.0.1", "10.0.0.2"])
        variant = make_variant(
            driver="vllm_atom",
            nnodes=2,
            pp=2,
            ib_hca_devices=["mlx5_0"],
            ib_netdev="ens1",
        )
        with mock.patch(RESOLVE, return_value=(["mlx5_0"], "ens1")) as resolve:
            atom_suite.test_discover_topology(orch, variant, lifecycle, _request())
        resolve.assert_called_once_with(orch, ib_hca_devices=["mlx5_0"], ib_netdev="ens1", master_addr="10.0.0.1")
        self.assertEqual((lifecycle.ib_hcas, lifecycle.ib_netdev), (["mlx5_0"], "ens1"))

    def test_the_master_address_defaults_to_the_first_host(self):
        orch = SimpleNamespace(hosts=["10.0.0.1", "10.0.0.2"])
        variant = make_variant(driver="vllm_atom", nnodes=2, pp=2, ib_hca_devices="auto", ib_netdev="auto")
        with mock.patch(RESOLVE, return_value=(["mlx5_0"], "eth0")) as resolve:
            atom_suite.test_discover_topology(orch, variant, InferenceLifecycle(), _request())
        self.assertEqual(resolve.call_args.kwargs["master_addr"], "10.0.0.1")

    def test_a_discovery_error_fails_the_stage_and_the_lifecycle(self):
        lifecycle = InferenceLifecycle()
        variant = make_variant(driver="vllm_atom", nnodes=2, pp=2)
        with mock.patch(RESOLVE, side_effect=RuntimeError("no IB")):
            with self.assertRaises(pytest.fail.Exception):
                atom_suite.test_discover_topology(SimpleNamespace(hosts=["h0", "h1"]), variant, lifecycle, _request())
        self.assertTrue(lifecycle.failed)

    def test_a_failed_earlier_stage_skips_the_discovery(self):
        lifecycle = InferenceLifecycle()
        lifecycle.failed = True
        with self.assertRaises(pytest.skip.Exception):
            atom_suite.test_discover_topology(SimpleNamespace(hosts=["h0"]), make_variant(), lifecycle, _request())


class TestAlwaysOnChecks(unittest.TestCase):
    """A shipped config has no switches, so the smoke, health, kernel-log and GPU checks run for it."""

    def _run_dmesg_fixture(self, stage, lifecycle):
        request = SimpleNamespace(node=SimpleNamespace(originalname=stage))
        steps = atom_conftest._capture_dmesg_start.__wrapped__(request, SimpleNamespace(), lifecycle)
        with mock.patch.object(atom_conftest, "capture_dmesg_timestamp", return_value="Dec 8 10:00:00") as stamp:
            next(steps)
            stamp.assert_not_called()
            self.assertEqual(list(steps), [])
        return stamp

    def test_the_kernel_log_window_opens_once_the_container_is_launched(self):
        lifecycle = InferenceLifecycle()
        stamp = self._run_dmesg_fixture("test_launch_container", lifecycle)
        stamp.assert_called_once()
        self.assertEqual(lifecycle.dmesg_start, "Dec 8 10:00:00")

    def test_a_failed_launch_opens_no_kernel_log_window(self):
        lifecycle = InferenceLifecycle()
        lifecycle.failed = True
        stamp = self._run_dmesg_fixture("test_launch_container", lifecycle)
        stamp.assert_not_called()
        self.assertFalse(hasattr(lifecycle, "dmesg_start"))

    def test_the_other_stages_leave_the_kernel_log_window_alone(self):
        lifecycle = InferenceLifecycle()
        stamp = self._run_dmesg_fixture("test_server_health", lifecycle)
        stamp.assert_not_called()
        self.assertFalse(hasattr(lifecycle, "dmesg_start"))

    def test_the_kernel_log_scan_runs_for_a_shipped_config(self):
        lifecycle = InferenceLifecycle()
        lifecycle.dmesg_start = "Dec 8 10:00:00"
        orch = SimpleNamespace(exec=mock.Mock(return_value={"h0": "Dec 8 10:05:00"}))
        with mock.patch.object(atom_suite, "verify_dmesg_window") as scan:
            atom_suite.test_verify_dmesg(orch, lifecycle, _request())
        scan.assert_called_once_with(orch, "Dec 8 10:00:00", {"h0": "Dec 8 10:05:00"})

    def test_the_api_smoke_and_health_probe_run_for_a_shipped_config(self):
        variant = load_shipped("mi3xx_atom_vllm_glm-5.1_fp8_single.json")
        for stage, probe in (
            (atom_suite.test_openai_compatible_smoke, "probe_openai_endpoints"),
            (atom_suite.test_server_health, "probe_server_health"),
        ):
            with mock.patch.object(atom_suite, "AtomJob") as job_class:
                job = job_class.from_variant.return_value
                getattr(job, probe).return_value = ["ok"]
                stage(SimpleNamespace(), variant, InferenceLifecycle(), _request())
            getattr(job, probe).assert_called_once_with()


class TestLoadVariantConfig(unittest.TestCase):
    def test_a_config_file_is_required(self):
        with self.assertRaises(pytest.fail.Exception):
            atom_conftest.load_variant_config(None, {})

    def test_a_leftover_profile_variable_fails_the_run(self):
        with mock.patch.dict(os.environ, {"CVS_CONFIG_PROFILE": "mtp3"}):
            with self.assertRaisesRegex(pytest.fail.Exception, "CVS_CONFIG_PROFILE is no longer read"):
                atom_conftest.load_variant_config("mi355x_atom_x.json", {})

    def test_the_config_loads_without_the_profile_variable(self):
        cell = "ISL=128,OSL=32,TP=8,PP=1,CONC=1"
        config = {
            "paths": {"shared_fs": "/fs", "models_dir": "/m", "log_dir": "/l", "hf_token_file": "/t"},
            "container": {"name": "c", "image": "img"},
            "server_params": {"model": "m", "tp": 8},
            "benchmark_params": {"num_prompts": 4},
            "sweeps": {cell: {}},
            "runs": [cell],
            "enforce_thresholds": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mi355x_atom_x.json"
            path.write_text(json.dumps(config))
            with mock.patch.dict(os.environ, clear=False) as env:
                env.pop("CVS_CONFIG_PROFILE", None)
                loaded = atom_conftest.load_variant_config(str(path), {"username": "u"})
        self.assertEqual(loaded.model_id, "m")


class TestAtomConftestHfToken(unittest.TestCase):
    def _run_orch_fixture(self, variant):
        fake_orch = mock.MagicMock()
        fake_orch.exec_on_host.return_value = {"10.0.0.1": {"exit_code": 0}}
        lifecycle = InferenceLifecycle()
        lifecycle.torn_down = True
        with (
            mock.patch.object(atom_conftest.OrchestratorConfig, "from_configs", return_value=mock.MagicMock()),
            mock.patch.object(atom_conftest.OrchestratorFactory, "create_orchestrator", return_value=fake_orch),
        ):
            gen = atom_conftest.orch.__wrapped__({}, variant, lifecycle)
            yielded = next(gen)
            try:
                next(gen)
            except StopIteration:
                pass
        return fake_orch, yielded

    def test_orch_skips_node_token_check_for_local_checkpoint_without_token_file(self):
        variant = make_variant(model="/models/local-ckpt", hf_token_file="")
        fake_orch, yielded = self._run_orch_fixture(variant)
        self.assertIs(yielded, fake_orch)
        fake_orch.exec_on_host.assert_not_called()

    def test_orch_checks_node_token_when_explicit_path_set_on_local_checkpoint(self):
        variant = make_variant(model="/models/local-ckpt", hf_token_file="/shared/.hf_token")
        fake_orch, _ = self._run_orch_fixture(variant)
        fake_orch.exec_on_host.assert_called_once()
        self.assertIn("/shared/.hf_token", fake_orch.exec_on_host.call_args[0][0])

    def test_orch_fails_cleanly_for_hub_model_with_empty_token_file(self):
        variant = make_variant(model="openai/gpt-oss-120b", hf_token_file="")
        fake_orch = mock.MagicMock()
        lifecycle = InferenceLifecycle()
        with (
            mock.patch.object(atom_conftest.OrchestratorConfig, "from_configs", return_value=mock.MagicMock()),
            mock.patch.object(atom_conftest.OrchestratorFactory, "create_orchestrator", return_value=fake_orch),
        ):
            gen = atom_conftest.orch.__wrapped__({}, variant, lifecycle)
            with self.assertRaisesRegex(pytest.fail.Exception, "paths.hf_token_file must be set"):
                next(gen)
        fake_orch.exec_on_host.assert_not_called()
        fake_orch.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
