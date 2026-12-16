'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cvs.core.feature import run_gate
from cvs.core.feature.suite_metadata import SuiteMetadata

ROOT = os.path.join(run_gate._PACKAGE_PARENT, "cvs", "tests", "_metadata_defaults.yaml")
SUITE = os.path.join(run_gate._PACKAGE_PARENT, "cvs", "tests", "rccl", "_metadata.yaml")


def _metadata(mi300x="supported", mi45xx="beta", bare_metal="supported"):
    parts = {
        "rccl_perf": {
            "platforms": {"mi300x": (mi300x, ROOT), "mi45xx": (mi45xx, SUITE)},
            "schedulers": {"bare_metal": (bare_metal, ROOT)},
        }
    }
    return SuiteMetadata({"mi300x": "supported", "mi45xx": "beta"}, {"bare_metal": "supported"}, parts, [], {})


class TestGateEnabled(unittest.TestCase):
    def test_on_unless_switched_off(self):
        for value, expected in (("", True), ("1", True), ("OFF", False), ("off", False), ("0", False), ("no", False)):
            with self.subTest(value=value), patch.dict(os.environ, {run_gate.GATE_SWITCH: value}):
                self.assertEqual(run_gate.gate_enabled(), expected)

    def test_on_when_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(run_gate.gate_enabled())


class TestRefusal(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_supported_suite_may_run(self):
        self.assertIsNone(run_gate.refusal(_metadata(), "rccl_perf", "node0", "mi300x", "bare_metal"))

    def test_beta_needs_its_switch(self):
        reason = run_gate.refusal(_metadata(), "rccl_perf", "node0", "mi45xx", "bare_metal")
        self.assertEqual(
            reason,
            "rccl_perf is beta on mi45xx (cvs/tests/rccl/_metadata.yaml) and supported on bare_metal "
            "(cvs/tests/_metadata_defaults.yaml); set CVS_BETA=1 to run it",
        )

    def test_beta_runs_with_its_switch(self):
        with patch.dict(os.environ, {"CVS_BETA": "1"}):
            self.assertIsNone(run_gate.refusal(_metadata(), "rccl_perf", "node0", "mi45xx", "bare_metal"))

    def test_unsupported_does_not_run_even_with_switches(self):
        with patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            reason = run_gate.refusal(_metadata(mi45xx="unsupported"), "rccl_perf", "node0", "mi45xx", "bare_metal")
        self.assertTrue(reason.endswith("; it does not run there"))

    def test_scheduler_status_counts_too(self):
        reason = run_gate.refusal(_metadata(bare_metal="preview"), "rccl_perf", "node0", "mi300x", "bare_metal")
        self.assertTrue(reason.endswith("; set CVS_PREVIEW=1 to run it"))

    def test_unidentified_gpu(self):
        ids = {"device_id": "0x75c9", "subsystem_id": "0x75c1"}
        self.assertEqual(
            run_gate.refusal(_metadata(), "rccl_perf", "node0", None, "bare_metal", ids),
            "cannot identify the GPU on node0 (device 0x75c9, subsystem 0x75c1)",
        )
        self.assertEqual(
            run_gate.refusal(_metadata(), "rccl_perf", None, None, "bare_metal"),
            "cannot identify the GPU on the first node (amd-smi reported no device ID)",
        )

    def test_platform_missing_from_metadata(self):
        reason = run_gate.refusal(_metadata(), "rccl_perf", "node0", "mi355x", "bare_metal")
        self.assertEqual(reason, "mi355x on node0 is not a known platform; known: mi300x, mi45xx")


class TestCheckRun(unittest.TestCase):
    def setUp(self):
        for target, value in (
            ("detect_scheduler", MagicMock(return_value=MagicMock(value="bare_metal"))),
            ("probe_platform", MagicMock(return_value=("node0", "mi45xx", {}))),
        ):
            patcher = patch.object(run_gate, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.log = MagicMock()

    def test_allowed_prints_why(self):
        with patch.dict(os.environ, {"CVS_BETA": "1"}), patch("builtins.print") as printed:
            self.assertIsNone(run_gate.check_run(_metadata(), "rccl_perf", "/c.json", self.log))
        printed.assert_called_once_with("Suite gate: rccl_perf may run on mi45xx with bare_metal")
        run_gate.probe_platform.assert_called_once_with("/c.json", self.log)

    def test_refused_names_the_off_switch(self):
        error = run_gate.check_run(_metadata(), "rccl_perf", "/c.json", self.log)
        self.assertTrue(error.endswith("; set CVS_BETA=1 to run it. Set CVS_SUITE_GATE=OFF to run it anyway."))

    def test_gate_off_warns_and_allows(self):
        with patch.dict(os.environ, {"CVS_SUITE_GATE": "OFF"}), patch("builtins.print") as printed:
            self.assertIsNone(run_gate.check_run(_metadata(), "rccl_perf", "/c.json", self.log))
        self.assertTrue(printed.call_args.args[0].startswith("Warning: suite gate off (CVS_SUITE_GATE): rccl_perf"))

    def test_failed_probe_is_an_unidentified_gpu(self):
        run_gate.probe_platform.side_effect = OSError("ssh refused")
        error = run_gate.check_run(_metadata(), "rccl_perf", "/c.json", self.log)
        self.assertTrue(error.startswith("cannot identify the GPU on the first node (amd-smi reported no device ID)."))
        self.log.warning.assert_called_once()


class TestEmptyNodeSet(unittest.TestCase):
    '''An empty node_dict must reach check_run as a refusal, not as a traceback.'''

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cluster_file = os.path.join(self.tmp.name, "cluster.json")
        with open(self.cluster_file, "w") as handle:
            json.dump({"node_dict": {}, "username": "u", "priv_key_file": "/dev/null"}, handle)

    def test_the_probe_raises_a_type_check_run_catches(self):
        with self.assertRaises(ValueError):
            run_gate._first_node_handle(self.cluster_file, MagicMock())

    def test_check_run_turns_it_into_a_refusal_and_warns(self):
        log = MagicMock()
        error = run_gate.check_run(_metadata(), "rccl_perf", self.cluster_file, log)
        self.assertTrue(error.startswith("cannot identify the GPU"), error)
        log.warning.assert_called_once()


class TestProbePlatform(unittest.TestCase):
    def test_scheduler_job_step_reads_the_local_gpu(self):
        with (
            patch.object(run_gate, "is_managed_compute", return_value=True),
            patch.object(run_gate, "_first_node_handle") as first_node,
            patch.object(
                run_gate.gpu_sku,
                "identify_local",
                return_value={"rank3": {"sku": "mi355x", "device_id": "0x75a3", "subsystem_id": "0x75a3"}},
            ),
        ):
            self.assertEqual(
                run_gate.probe_platform("/c.json", MagicMock()),
                ("rank3", "mi355x", {"device_id": "0x75a3", "subsystem_id": "0x75a3"}),
            )
        first_node.assert_not_called()

    def test_bare_metal_probes_only_the_first_node(self):
        config = MagicMock(node_dict={"10.0.0.1": {}, "10.0.0.2": {}})
        config.get.side_effect = {"username": "u", "password": None, "priv_key_file": "/k"}.get
        with (
            patch.object(run_gate, "is_managed_compute", return_value=False),
            patch.object(run_gate.OrchestratorConfig, "from_configs", return_value=config),
            patch.object(run_gate, "MultiProcessParallelHandle") as handle_cls,
            patch.object(run_gate.gpu_sku, "identify", return_value={"10.0.0.1": {"sku": None}}),
        ):
            self.assertEqual(
                run_gate.probe_platform("/c.json", "log"),
                ("10.0.0.1", None, {"device_id": None, "subsystem_id": None}),
            )
        handle_cls.assert_called_once_with(
            "log", ["10.0.0.1"], user="u", password=None, pkey="/k", host_key_check=False
        )
        handle_cls.return_value.destroy_clients.assert_called_once()

    def test_no_answer_is_unidentified(self):
        with (
            patch.object(run_gate, "is_managed_compute", return_value=True),
            patch.object(run_gate.gpu_sku, "identify_local", return_value={}),
        ):
            self.assertEqual(
                run_gate.probe_platform("/c.json", MagicMock()),
                (None, None, {"device_id": None, "subsystem_id": None}),
            )


if __name__ == "__main__":
    unittest.main()
