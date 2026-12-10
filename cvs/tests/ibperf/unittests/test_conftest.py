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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cvs.lib import ibperf_lib
from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.payload import build_rundeck_payload
from cvs.tests.ibperf import conftest


def _cluster(nodes):
    return {
        'username': 'user',
        'priv_key_file': '/keys/id',
        'node_dict': {n: {'vpc_ip': n} for n in nodes},
    }


class TestOrchFixture(unittest.TestCase):
    def _start(self, nodes):
        orch = MagicMock()
        patcher = patch.object(conftest.OrchestratorFactory, 'create_orchestrator', return_value=orch)
        create = patcher.start()
        self.addCleanup(patcher.stop)
        gen = conftest.orch.__wrapped__(_cluster(nodes), conftest.lifecycle.__wrapped__())
        self.assertIs(next(gen).exec, orch.exec)
        return gen, orch, create.call_args.args[1]

    def test_install_orch_covers_nodes_used_by_vpod_pairs_with_odd_count(self):
        cluster_nodes = ['A', 'B', 'C']
        install_gen, install_orch, cfg = self._start(cluster_nodes)
        install_nodes = set(cfg.node_dict)
        pairings = (
            ('inter_vpod', {'A': '1', 'B': '1', 'C': '2'}),
            ('intra_vpod', {'A': '1', 'B': '2', 'C': '2'}),
        )
        for mode, vpod_map in pairings:
            with self.subTest(mode=mode):
                pairs, _ = ibperf_lib.build_ibperf_node_pairs(cluster_nodes, mode, vpod_map)
                paired_nodes = {node for pair in pairs for node in pair}
                self.assertLessEqual(paired_nodes, install_nodes)
                self.assertIn('C', paired_nodes)
        self.assertEqual(install_nodes, set(cluster_nodes))
        with self.assertRaises(StopIteration):
            next(install_gen)
        install_orch.close.assert_called_once_with()

    def test_teardown_closes_the_orchestrator(self):
        gen, orch, _ = self._start(['n1', 'n2'])
        orch.close.assert_not_called()
        with self.assertRaises(StopIteration):
            next(gen)
        orch.close.assert_called_once_with()

    @patch('cvs.core.orchestrators.container.RuntimeFactory')
    @patch('cvs.core.orchestrators.baremetal.MultiProcessParallelHandle')
    def test_container_mode_launch_runs_inside_then_teardown(self, _pssh, runtime_factory):
        runtime = runtime_factory.create.return_value
        cluster = {**_cluster(['n1', 'n2']), 'orchestrator': 'container', 'container': {'image': 'img', 'name': 'ct'}}
        lifecycle = conftest.lifecycle.__wrapped__()
        gen = conftest.orch.__wrapped__(cluster, lifecycle)

        orch = next(gen)
        runtime.setup_containers.assert_not_called()
        conftest.launch_containers(orch, lifecycle)
        runtime.setup_containers.assert_called_once()
        orch.exec('rdma link')
        self.assertEqual(runtime.exec.call_args.args[:2], ('ct', 'rdma link'))
        orch.exec_cmd_list(['a', 'b'])
        self.assertEqual(runtime.exec_cmd_list.call_args.args[:2], ('ct', ['a', 'b']))
        orch.exec_on_head('make')
        self.assertEqual(runtime.exec_on_head.call_args.args[:2], ('ct', 'make'))
        conftest.teardown_containers(orch, lifecycle)
        with self.assertRaises(StopIteration):
            next(gen)
        runtime.teardown_containers.assert_called_once_with('ct')

    def test_failed_launch_skips_later_tests_and_leak_guard_tears_down(self):
        orch = MagicMock(orchestrator_type='container')
        orch.setup_containers.return_value = False
        patcher = patch.object(conftest.OrchestratorFactory, 'create_orchestrator', return_value=orch)
        patcher.start()
        self.addCleanup(patcher.stop)
        lifecycle = conftest.lifecycle.__wrapped__()
        gen = conftest.orch.__wrapped__(_cluster(['n1', 'n2']), lifecycle)

        with self.assertRaises(pytest.fail.Exception):
            conftest.launch_containers(next(gen), lifecycle)
        with self.assertRaises(pytest.skip.Exception):
            conftest.skip_after_failed_launch.__wrapped__(
                SimpleNamespace(node=SimpleNamespace(name='test_install_ib_perf')), lifecycle
            )
        conftest.skip_after_failed_launch.__wrapped__(
            SimpleNamespace(node=SimpleNamespace(name='test_teardown_containers')), lifecycle
        )
        with self.assertRaises(StopIteration):
            next(gen)
        orch.teardown_containers.assert_called_once_with()
        orch.close.assert_called_once_with()

    @patch('cvs.core.orchestrators.baremetal.MultiProcessParallelHandle')
    def test_baremetal_mode_skips_launch_and_runs_cmd_lists_on_the_host_handle(self, pssh):
        lifecycle = conftest.lifecycle.__wrapped__()
        orch = next(conftest.orch.__wrapped__(_cluster(['n1', 'n2']), lifecycle))
        with self.assertRaises(pytest.skip.Exception):
            conftest.launch_containers(orch, lifecycle)
        orch.exec_cmd_list(['a', 'b'])
        pssh.return_value.exec_cmd_list.assert_called_once_with(['a', 'b'], timeout=None, print_console=True)


class TestConfigDictPathSurface(unittest.TestCase):
    def _load(self, **overrides):
        ibperf = {'install_dir': '/opt', 'rocm_dir': '/opt/rocm', 'msg_size_list': [2], 'qp_count_list': ['1']}
        ibperf.update(overrides)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'ibperf.json')
            with open(path, 'w') as fp:
                json.dump({'ibperf': ibperf}, fp)
            pytestconfig = SimpleNamespace(getoption=lambda name: path)
            return conftest.config_dict.__wrapped__(pytestconfig, _cluster(['n1', 'n2']))

    def test_config_without_path_keys_loads(self):
        self.assertEqual(self._load()['msg_size_list'], [2])

    def test_valid_path_surface_loads(self):
        config = self._load(
            path_type_list=['loopback'], nic_link_speed='400000', path_bars={'loopback': {'400000': '390'}}
        )
        self.assertEqual(config['path_type_list'], ['loopback'])

    def test_invalid_path_type_fails_at_load(self):
        with self.assertRaisesRegex(ValueError, 'unsupported path types'):
            self._load(path_type_list=['bogus'])

    def test_invalid_nic_link_speed_fails_at_load(self):
        with self.assertRaisesRegex(ValueError, 'nic_link_speed'):
            self._load(nic_link_speed='400G')

    def test_shipped_bars_for_other_paths_do_not_warn_without_path_type_list(self):
        with self.assertNoLogs(conftest.log, level='WARNING'):
            self._load(path_bars={'loopback': {'400000': '390'}, 'gpu_switch_gpu': {'400000': '770'}})

    def test_invalid_sweep_mode_fails_at_load(self):
        with self.assertRaisesRegex(ValueError, 'sweep_mode'):
            self._load(sweep_mode='everything')

    def test_invalid_path_bar_fails_at_load(self):
        with self.assertRaisesRegex(ValueError, 'positive number of Gbps'):
            self._load(path_bars={'loopback': {'400000': 'nan'}})

    def test_bar_for_path_not_run_warns(self):
        with self.assertLogs(conftest.log, level='WARNING') as logs:
            self._load(path_type_list=['gpu_switch_gpu'], path_bars={'loopback': {'400000': '390'}})
        self.assertTrue(any('path_bars.loopback' in line for line in logs.output))

    def test_acceptance_profile_pins_guide_values_at_load(self):
        config = self._load(profile='acceptance')
        self.assertEqual(config['path_type_list'], ['loopback', 'nic_switch_nic', 'gpu_switch_gpu'])
        self.assertEqual((config['sweep_mode'], config['qp_count_list']), ('all', ['1']))

    def test_acceptance_profile_conflict_fails_at_load(self):
        with self.assertRaises(pytest.fail.Exception) as ctx:
            self._load(profile='acceptance', qp_count_list=['8'])
        self.assertIn('qp_count_list', str(ctx.exception))


class TestRunDeckFixtures(unittest.TestCase):
    def test_variant_reads_config_and_orch(self):
        config = {
            'ib_bw_test_list': ['ib_write_bw'],
            'msg_size_list': [2, 8192],
            'qp_count_list': ['8'],
            'duration': '10',
            'expected_results': {'ib_write_bw': {}},
            'verify_bw': 'True',
        }
        variant = conftest.ibperf_variant_config.__wrapped__(config, SimpleNamespace(hosts=['n1', 'n2']))
        self.assertEqual(variant['hosts'], ['n1', 'n2'])
        self.assertEqual(variant['node_count'], 2)
        self.assertEqual(variant['ib_bw_test_list'], ['ib_write_bw'])
        self.assertEqual(variant['ib_lat_test_list'], ibperf_lib.configured_lat_tests({}))
        self.assertEqual(variant['verify_bw'], 'True')


class TestFailedTestHook(unittest.TestCase):
    def _report(self, config, name, outcome, when='call', message=None):
        item = SimpleNamespace(config=config, name=name)
        call = SimpleNamespace(excinfo=SimpleNamespace(exconly=lambda: message) if message else None)
        report = SimpleNamespace(failed=outcome == 'failed', outcome=outcome, when=when)
        hook = conftest.pytest_runtest_makereport(item, call)
        next(hook)
        with self.assertRaises(StopIteration):
            hook.send(SimpleNamespace(get_result=lambda: report))

    def test_failures_before_the_results_fixture_exists_still_fail_the_deck(self):
        # A setup error in the first test (e.g. its orch fixture) comes before cvs_results_dict is created.
        config = SimpleNamespace(stash=pytest.Stash())
        self._report(config, 'test_ib_bw_perf[ib_write_bw]', 'failed', when='setup', message='KeyError: rocm_dir')
        results = conftest.cvs_results_dict.__wrapped__(SimpleNamespace(config=config))
        self._report(config, 'test_ib_lat_perf[ib_read_lat]', 'passed')
        self._report(config, 'test_build_ib_lat_perf_chart', 'failed', message='Failed: No latency results')
        self.assertEqual(
            results['_meta']['failed_tests']['rows'],
            [
                ['test_ib_bw_perf[ib_write_bw]', 'setup', 'KeyError: rocm_dir'],
                ['test_build_ib_lat_perf_chart', 'call', 'Failed: No latency results'],
            ],
        )
        payload = build_rundeck_payload(
            profile=load_json_profile('ib_perf_bw_test'), store={'cvs_results_dict': results}, cvs_version='1.0.0'
        )
        self.assertEqual(payload['overall_status'], 'fail')


if __name__ == '__main__':
    unittest.main()
