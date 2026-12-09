'''Unit tests for vLLM pytest-html metric hooks.'''

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib.inference.utils.vllm_config_loader import load_variant
from cvs.lib.inference.vllm_topology import EffectiveDisaggTopology, EffectiveVllmTopology
from cvs.lib.report import benchmark_metric_registry as registry
from cvs.lib.report.render.perf_metric_table import is_benchmark_metrics_extra
from cvs.tests.inference.vllm import conftest as vllm_conftest
from cvs.unittests.support import write_filled_config


class _FakeStash(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _Outcome:
    def __init__(self, report):
        self.report = report

    def get_result(self):
        return self.report


class TestVllmMetricReportHook(unittest.TestCase):
    def setUp(self):
        registry._ROWS_BY_NODEID.clear()
        registry._COLUMNS_BY_NODEID.clear()

    def test_lifecycle_starts_without_live_server_state(self):
        lifecycle = vllm_conftest._Lifecycle()

        self.assertIsNone(lifecycle.live_server_sig)
        self.assertIsNone(lifecycle.live_server_job)
        self.assertIsNone(lifecycle.model_load_s)
        self.assertIsNone(lifecycle.model_load_memory_mb)

    def test_single_target_records_scoped_execution_host(self):
        variant = SimpleNamespace(
            server_params=SimpleNamespace(pp=1),
            bind_effective_topology=mock.Mock(),
        )
        orch = SimpleNamespace(hosts=["node-a"])
        with mock.patch.object(vllm_conftest, "bind_runtime_provenance") as bind:
            targets = vllm_conftest.vllm_targets.__wrapped__(orch, variant, "single")
        self.assertEqual(targets, (("node-a",),))
        bind.assert_called_once_with(run_nodes="node-a")

    def test_disaggregated_targets_record_the_prefill_and_decode_nodes(self):
        topology = EffectiveDisaggTopology(
            prefill=EffectiveVllmTopology("distributed", ("node-a",), 1),
            decode=EffectiveVllmTopology("distributed", ("node-b", "node-c"), 1),
        )
        variant = SimpleNamespace(bind_effective_topology=mock.Mock(), check_disaggregation_connector=mock.Mock())
        with (
            mock.patch.object(vllm_conftest, "resolve_vllm_topology", return_value=topology),
            mock.patch.object(vllm_conftest, "bind_runtime_provenance") as bind,
        ):
            targets = vllm_conftest.vllm_targets.__wrapped__(SimpleNamespace(hosts=[]), variant, "disaggregated")
        self.assertEqual(targets, (("node-a",), ("node-b", "node-c")))
        bind.assert_called_once_with(
            run_nodes="node-a,node-b,node-c", prefill_nodes="node-a", decode_nodes="node-b,node-c"
        )

    def test_collection_order_keeps_teardown_last(self):
        names = [
            "test_teardown",
            "test_accuracy_eval",
            "test_vllm_inference",
            "test_launch_container",
        ]
        items = [SimpleNamespace(originalname=name, name=name) for name in names]

        with mock.patch.object(vllm_conftest, "validate_vllm_execution_mode"):
            vllm_conftest.pytest_collection_modifyitems(SimpleNamespace(), items)

        self.assertEqual(
            [item.originalname for item in items],
            [
                "test_launch_container",
                "test_vllm_inference",
                "test_accuracy_eval",
                "test_teardown",
            ],
        )

    def test_wide_ep_mori_runs_after_launch_and_before_teardown(self):
        names = ["test_teardown", "test_wide_ep_mori", "test_discover_topology", "test_launch_container"]
        items = [SimpleNamespace(originalname=name, name=name) for name in names]

        with mock.patch.object(vllm_conftest, "validate_vllm_execution_mode"):
            vllm_conftest.pytest_collection_modifyitems(SimpleNamespace(), items)

        self.assertEqual(
            [item.originalname for item in items],
            ["test_launch_container", "test_wide_ep_mori", "test_discover_topology", "test_teardown"],
        )

    def test_makereport_attaches_and_stamps_metric_panel(self):
        nodeid = 'cvs/tests/inference/vllm/vllm_single.py::test_vllm_inference[cell]'
        item = SimpleNamespace(nodeid=nodeid, stash=_FakeStash())
        rows = [
            {
                'node': 'head',
                'metric': 'output_throughput',
                'status': 'record',
                'actual': 99,
                'spec': {'kind': 'min', 'value': 100},
                'enforced': False,
            }
        ]
        registry.record_benchmark_metric_rows(item, rows)
        full_log = {'format_type': 'url', 'name': 'Full Log', 'content': 'test_html/full.html'}
        report = SimpleNamespace(
            nodeid=nodeid,
            when='call',
            extras=[full_log, dict(full_log)],
            user_properties=[],
        )

        hook = vllm_conftest.pytest_runtest_makereport(item, None)
        next(hook)
        with self.assertRaises(StopIteration):
            hook.send(_Outcome(report))

        self.assertEqual(sum(is_benchmark_metrics_extra(extra) for extra in report.extras), 1)
        self.assertEqual(sum(extra.get('name') == 'Full Log' for extra in report.extras), 1)
        self.assertEqual(
            dict(report.user_properties)[registry.BENCHMARK_METRIC_ROWS_USER_PROPERTY],
            rows,
        )


SHIPPED_DISAGGREGATED = (
    Path(__file__).resolve().parents[4]
    / "input"
    / "config_file"
    / "inference"
    / "vllm"
    / "mi3xx_vllm_deepseek-r1-0528_fp8_disaggregated.json"
)


def disaggregated_variant(kv_transfer_backend):
    with tempfile.TemporaryDirectory() as tmp:
        variant = load_variant(write_filled_config(SHIPPED_DISAGGREGATED, tmp), {"username": "u"}, warn=False)
    variant.server_params.kv_transfer_backend = kv_transfer_backend
    return variant


class TestDisaggregatedConnectorCheck(unittest.TestCase):
    """The fixture runs the variant's own connector check, so these tests keep it real."""

    def targets(self, kv_transfer_backend, decode_hosts):
        topology = EffectiveDisaggTopology(
            prefill=EffectiveVllmTopology("distributed", ("node-a",), 1),
            decode=EffectiveVllmTopology("distributed", decode_hosts, 1),
        )
        with (
            mock.patch.object(vllm_conftest, "resolve_vllm_topology", return_value=topology),
            mock.patch.object(vllm_conftest, "bind_runtime_provenance"),
        ):
            return vllm_conftest.vllm_targets.__wrapped__(
                SimpleNamespace(hosts=[]), disaggregated_variant(kv_transfer_backend), "disaggregated"
            )

    def test_moriio_with_a_role_on_several_hosts_stops_the_run(self):
        with self.assertRaisesRegex(
            pytest.fail.Exception, "the CVS proxy registers one MoRIIOConnector host per role.*decode role"
        ):
            self.targets("mori", ("node-b", "node-c"))

    def test_moriio_with_one_host_per_role_passes(self):
        self.assertEqual(self.targets("mori", ("node-b",)), (("node-a",), ("node-b",)))

    def test_nixl_serves_roles_on_several_hosts(self):
        self.assertEqual(self.targets("nixl", ("node-b", "node-c")), (("node-a",), ("node-b", "node-c")))


if __name__ == '__main__':
    unittest.main()
