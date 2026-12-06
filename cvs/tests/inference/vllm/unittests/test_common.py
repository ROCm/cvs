'''Unit tests for shared vLLM metric verification stages.'''

import json
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib.report import benchmark_metric_registry as registry
from cvs.tests.inference.vllm import _common


class _FakeStash(dict):
    pass


# Records only pytest.fail(); an AssertionError escapes, since bare asserts are stripped under python -O.
class _CapturingSubtests:
    def __init__(self):
        self.calls = []
        self.failures = []

    @contextmanager
    def test(self, **kwargs):
        self.calls.append(kwargs)
        try:
            yield
        except pytest.fail.Exception as exc:
            self.failures.append(str(exc))


class TestInferenceCellMetrics(unittest.TestCase):
    def setUp(self):
        registry._ROWS_BY_NODEID.clear()
        registry._COLUMNS_BY_NODEID.clear()

    def test_record_only_cell_registers_rows_without_running_assertions(self):
        cell = SimpleNamespace(
            key='ISL=1024,OSL=1024,TP=8,PP=1,CONC=16',
            isl=1024,
            osl=1024,
            concurrency=16,
        )
        run = SimpleNamespace(cell=cell)
        variant = SimpleNamespace(
            model_id='org/model',
            thresholds={
                cell.key: {
                    'output_throughput': {'kind': 'min', 'value': 100},
                }
            },
            enforce_thresholds=False,
        )
        host_dict = {
            'head': {
                'output_throughput': 99,
                'mean_ttft_ms': 40,
                'p50_queue_time_ms': None,
            }
        }
        node = SimpleNamespace(
            nodeid='cvs/tests/inference/vllm/vllm_single.py::test_vllm_inference[cell]',
            stash=_FakeStash(),
        )
        lifecycle = SimpleNamespace(record=mock.Mock())
        subtests = SimpleNamespace(test=mock.Mock())

        _common._verify_cell_metrics(
            host_dict,
            run,
            variant,
            lifecycle,
            SimpleNamespace(node=node),
            subtests,
        )

        rows = registry.benchmark_metric_rows_for_nodeid(node.nodeid)
        self.assertEqual(
            [(row['metric'], row['status']) for row in rows],
            [('output_throughput', 'pass'), ('mean_ttft_ms', 'pass')],
        )
        subtests.test.assert_not_called()
        lifecycle.record.assert_called_once()
        properties = [value for key, value in node.user_properties if key == _common.VLLM_JUNIT_PROPERTY]
        self.assertEqual(len(properties), 1)
        payload = json.loads(properties[0])
        self.assertEqual(payload["metric_contract"], {"id": "vllm-bare", "version": 1})
        self.assertEqual(
            payload["actuals_by_host"]["head"],
            {
                "mean_ttft_ms": 40,
                "output_throughput": 99,
                "p50_queue_time_ms": None,
            },
        )

    def test_mixed_pass_fail_siblings_and_multiple_hosts_all_run(self):
        cell = SimpleNamespace(
            key='ISL=1024,OSL=1024,TP=8,PP=1,CONC=16',
            isl=1024,
            osl=1024,
            concurrency=16,
        )
        run = SimpleNamespace(cell=cell)
        variant = SimpleNamespace(
            model_id='org/model',
            thresholds={
                cell.key: {
                    'output_throughput': {'kind': 'min', 'value': 100},
                    'mean_ttft_ms': {'kind': 'max', 'value': 50},
                }
            },
            enforce_thresholds=True,
        )
        host_dict = {
            'head': {'output_throughput': 99, 'mean_ttft_ms': 40},
            'worker': {'output_throughput': 101, 'mean_ttft_ms': 60},
        }
        node = SimpleNamespace(
            nodeid='cvs/tests/inference/vllm/vllm_single.py::test_vllm_inference[cell]',
            stash=_FakeStash(),
            user_properties=[],
        )
        lifecycle = SimpleNamespace(record=mock.Mock())
        subtests = _CapturingSubtests()

        _common._verify_cell_metrics(
            host_dict,
            run,
            variant,
            lifecycle,
            SimpleNamespace(node=node),
            subtests,
        )

        self.assertEqual(
            subtests.calls,
            [
                {'node': 'head', 'metric': 'output_throughput'},
                {'node': 'head', 'metric': 'mean_ttft_ms'},
                {'node': 'worker', 'metric': 'output_throughput'},
                {'node': 'worker', 'metric': 'mean_ttft_ms'},
            ],
        )
        self.assertEqual(
            subtests.failures,
            ['output_throughput: actual 99 < min 100', 'mean_ttft_ms: actual 60 > max 50'],
        )
        keys = [key for key, _value in node.user_properties]
        self.assertEqual(keys.count(_common.VLLM_JUNIT_PROPERTY), 1)


class TestPytestGenerateTests(unittest.TestCase):
    def _metafunc(self, config_file):
        metafunc = mock.Mock()
        metafunc.config.getoption.return_value = config_file
        metafunc.fixturenames = ['run']
        return metafunc

    def test_no_config_file_skips_parametrization(self):
        metafunc = self._metafunc(None)
        with mock.patch.object(_common, 'load_variant') as load_variant:
            _common.pytest_generate_tests(metafunc)

        load_variant.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_nonexistent_config_file_skips_parametrization(self):
        metafunc = self._metafunc('dummy')
        with mock.patch.object(_common, 'load_variant') as load_variant:
            _common.pytest_generate_tests(metafunc)

        load_variant.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_existing_config_file_parametrizes_runs(self):
        run = SimpleNamespace(cell=SimpleNamespace(key='ISL=1024,OSL=1024,TP=8,PP=1,CONC=16'))
        variant = mock.Mock()
        variant.resolved_runs.return_value = [run]
        with tempfile.NamedTemporaryFile(suffix='.json') as config:
            metafunc = self._metafunc(config.name)
            with mock.patch.object(_common, 'load_variant', return_value=variant) as load_variant:
                _common.pytest_generate_tests(metafunc)

        load_variant.assert_called_once_with(config.name, {}, warn=False)
        metafunc.parametrize.assert_called_once_with('run', [run], ids=[run.cell.key])


if __name__ == '__main__':
    unittest.main()
