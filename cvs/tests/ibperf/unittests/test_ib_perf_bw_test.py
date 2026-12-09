"""Unit tests for ibperf test collection."""

import json
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from cvs.lib import ibperf_lib
from cvs.lib import globals
from cvs.tests.ibperf import ib_perf_bw_test

_CONFIG = {
    'install_dir': '/opt/ibperf',
    'msg_size_list': [65536],
    'qp_count_list': [8],
    'gid_index': '3',
    'port_no': '1',
    'duration': '10',
    'verify_bw': 'False',
}
_PAIRING = {'pairs': [('n1', 'n2')], 'errors': []}


class TestIbPerfCollection(unittest.TestCase):
    def test_perf_tests_take_node_pairing(self):
        for test_function in (ib_perf_bw_test.test_ib_bw_perf, ib_perf_bw_test.test_ib_lat_perf):
            self.assertIn('node_pairing', inspect.signature(test_function).parameters)
        self.assertFalse(hasattr(ib_perf_bw_test, 'vpc_node_list'))

    def test_shipped_sample_config_pairing_defaults(self):
        config_path = Path(__file__).resolve().parents[3] / 'input' / 'config_file' / 'ibperf' / 'ibperf_config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))['ibperf']
        self.assertEqual(config['pairing_mode'], 'sequential')
        self.assertEqual(config['vpod_source'], 'afm')
        self.assertEqual(config['afmctl_path'], 'afmctl')
        self.assertEqual(ibperf_lib.resolve_ibperf_node_pairing(['a', 'b'], config, {})['pairs'], [('a', 'b')])

    def _metafunc(self, config_path, fixturenames):
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda _name: config_path),
            fixturenames=fixturenames,
            parametrize=Mock(),
        )

    def test_latency_chart_fails_cleanly_when_test_has_no_rows(self):
        results = {'ib_read_lat': {'gpu_switch_gpu': {8192: {'server': {}, 'client': {}}}}}
        with (
            patch.object(ib_perf_bw_test, 'ib_lat_dict', results),
            patch.object(globals, 'error_list', []),
        ):
            with self.assertRaisesRegex(BaseException, 'No latency results for ib_read_lat'):
                ib_perf_bw_test.test_build_ib_lat_perf_chart()

    def test_bw_and_lat_parametrize_from_config(self):
        config = {
            'ibperf': {
                'ib_bw_test_list': ['ib_write_bw'],
                'ib_lat_test_list': ['ib_write_lat', 'ib_read_lat'],
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'ibperf.json'
            config_path.write_text(json.dumps(config), encoding='utf-8')

            bw_metafunc = self._metafunc(str(config_path), ['shdl', 'phdl', 'bw_test', 'config_dict'])
            ib_perf_bw_test.pytest_generate_tests(bw_metafunc)
            self.assertEqual(bw_metafunc.parametrize.call_args_list, [call('bw_test', ['ib_write_bw'])])

            lat_metafunc = self._metafunc(str(config_path), ['shdl', 'phdl', 'lat_test', 'config_dict'])
            ib_perf_bw_test.pytest_generate_tests(lat_metafunc)
            self.assertEqual(
                lat_metafunc.parametrize.call_args_list, [call('lat_test', ['ib_write_lat', 'ib_read_lat'])]
            )

    def test_missing_keys_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'ibperf.json'
            config_path.write_text(json.dumps({'ibperf': {}}), encoding='utf-8')
            for fixture_name, expected in (
                ('bw_test', ibperf_lib.DEFAULT_BW_TESTS),
                ('lat_test', ibperf_lib.DEFAULT_LAT_TESTS),
            ):
                with self.subTest(fixture_name=fixture_name):
                    metafunc = self._metafunc(str(config_path), [fixture_name])
                    ib_perf_bw_test.pytest_generate_tests(metafunc)
                    self.assertEqual(metafunc.parametrize.call_args_list, [call(fixture_name, expected)])

    def test_missing_config_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = str(Path(temp_dir) / 'missing.json')
            for fixture_name, expected in (
                ('bw_test', ibperf_lib.DEFAULT_BW_TESTS),
                ('lat_test', ibperf_lib.DEFAULT_LAT_TESTS),
            ):
                with self.subTest(fixture_name=fixture_name):
                    metafunc = self._metafunc(config_path, [fixture_name])
                    ib_perf_bw_test.pytest_generate_tests(metafunc)
                    self.assertEqual(metafunc.parametrize.call_args_list, [call(fixture_name, expected)])

    def test_unrelated_tests_not_parametrized(self):
        metafunc = self._metafunc(None, ['phdl'])
        ib_perf_bw_test.pytest_generate_tests(metafunc)
        metafunc.parametrize.assert_not_called()

    def test_invalid_name_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'ibperf.json'
            config_path.write_text(json.dumps({'ibperf': {'ib_bw_test_list': ['ib_bogus_bw']}}), encoding='utf-8')
            metafunc = self._metafunc(str(config_path), ['bw_test'])
            with self.assertRaisesRegex(ValueError, 'ib_bw_test_list.*ib_bogus_bw'):
                ib_perf_bw_test.pytest_generate_tests(metafunc)

    def test_shipped_sample_config_is_honored(self):
        config_path = Path(__file__).resolve().parents[3] / 'input' / 'config_file' / 'ibperf' / 'ibperf_config.json'
        ibperf_config = json.loads(config_path.read_text(encoding='utf-8'))['ibperf']

        bw_metafunc = self._metafunc(str(config_path), ['bw_test'])
        ib_perf_bw_test.pytest_generate_tests(bw_metafunc)
        self.assertEqual(bw_metafunc.parametrize.call_args_list, [call('bw_test', ibperf_config['ib_bw_test_list'])])
        self.assertNotIn('ib_read_bw', ibperf_config['ib_bw_test_list'])

        lat_metafunc = self._metafunc(str(config_path), ['lat_test'])
        ib_perf_bw_test.pytest_generate_tests(lat_metafunc)
        self.assertEqual(lat_metafunc.parametrize.call_args_list, [call('lat_test', ibperf_config['ib_lat_test_list'])])

    def test_no_hardcoded_parametrize_marks(self):
        for test_function in (ib_perf_bw_test.test_ib_bw_perf, ib_perf_bw_test.test_ib_lat_perf):
            with self.subTest(test_function=test_function.__name__):
                marks = [mark.name for mark in getattr(test_function, 'pytestmark', [])]
                self.assertNotIn('parametrize', marks)


class TestIbBwPerf(unittest.TestCase):
    @patch.object(ib_perf_bw_test, 'update_test_result')
    @patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
    @patch.object(ib_perf_bw_test, 'ibperf_lib')
    @patch.object(ib_perf_bw_test, 'linux_utils')
    def test_runs_through_orch(self, linux_utils, ibperf_lib, verify_dmesg, _update):
        orch = MagicMock()
        linux_utils.get_active_rdma_nic_dict.return_value = {}
        ib_perf_bw_test.test_ib_bw_perf(orch, 'ib_write_bw', _CONFIG, MagicMock(), {}, {}, _PAIRING, 'gpu_switch_gpu')
        linux_utils.get_gpu_nic_mapping_dict.assert_called_once_with(orch, use_sudo=False)
        linux_utils.get_gpu_numa_dict.assert_called_once_with(orch, use_sudo=False)
        linux_utils.get_backend_nic_dict.assert_called_once_with(orch, use_sudo=False)
        self.assertIs(ibperf_lib.run_ib_perf_bw_test.call_args.args[0], orch)
        self.assertEqual(ibperf_lib.run_ib_perf_bw_test.call_args.kwargs['node_pairs'], _PAIRING['pairs'])
        self.assertIs(verify_dmesg.call_args.args[0], orch.all)

    @patch.object(ib_perf_bw_test, 'update_test_result')
    @patch.object(ib_perf_bw_test, 'get_passwordless_sudo_status', return_value={'n1': True, 'n2': True})
    @patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
    @patch.object(ib_perf_bw_test, 'ibperf_lib')
    @patch.object(ib_perf_bw_test, 'linux_utils')
    def test_perftest_runs_through_orch_and_dmesg_window_on_the_host(
        self, linux_utils, ibperf_lib, verify_dmesg, sudo, _
    ):
        linux_utils.get_active_rdma_nic_dict.return_value = {}
        orch = MagicMock()
        ib_perf_bw_test.test_ib_bw_perf(orch, 'ib_write_bw', _CONFIG, MagicMock(), {}, {}, _PAIRING, 'gpu_switch_gpu')
        self.assertIs(ibperf_lib.run_ib_perf_bw_test.call_args.args[0], orch)
        sudo.assert_called_once_with(orch.all)
        host_cmds = [c.args[0] for c in orch.all.exec.call_args_list]
        self.assertEqual(sum(c.startswith('date ') for c in host_cmds), 2)
        self.assertTrue(any('/dev/kmsg' in c for c in host_cmds))

    @patch.object(ib_perf_bw_test, 'update_test_result')
    @patch.object(ib_perf_bw_test, 'get_passwordless_sudo_status', return_value={'n1': True, 'n2': False})
    @patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
    @patch.object(ib_perf_bw_test, 'ibperf_lib')
    @patch.object(ib_perf_bw_test, 'linux_utils')
    def test_skips_dmesg_check_with_warning_without_sudo(self, linux_utils, _ibperf_lib, verify_dmesg, *_):
        linux_utils.get_active_rdma_nic_dict.return_value = {}
        orch = MagicMock()
        with self.assertLogs(ib_perf_bw_test.log, 'WARNING') as logs:
            ib_perf_bw_test.test_ib_bw_perf(
                orch, 'ib_write_bw', _CONFIG, MagicMock(), {}, {}, _PAIRING, 'gpu_switch_gpu'
            )
        verify_dmesg.assert_not_called()
        self.assertFalse(any('/dev/kmsg' in c.args[0] for c in orch.all.exec.call_args_list))
        self.assertIn("SKIPPING the dmesg error check", logs.output[0])

    @patch.object(ib_perf_bw_test, 'update_test_result')
    @patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
    @patch.object(ib_perf_bw_test, 'ibperf_lib')
    @patch.object(ib_perf_bw_test, 'linux_utils')
    def test_records_each_run_for_the_run_deck(self, linux_utils, ibperf_lib, *_):
        linux_utils.get_active_rdma_nic_dict.return_value = {}
        linux_utils.get_gpu_nic_mapping_dict.return_value = {'n1': {'card0': {}, 'card1': {}}}
        ibperf_lib.check_perftest_dmabuf.return_value = True
        ibperf_lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '390.5', 'pps': '0.7'}}}
        results, variant = {}, {}
        ib_perf_bw_test.test_ib_bw_perf(
            MagicMock(), 'ib_write_bw', _CONFIG, MagicMock(), results, variant, _PAIRING, 'gpu_switch_gpu'
        )
        self.assertEqual(results['_ibperf']['bw'], {'ib_write_bw|gpu_switch_gpu|8|65536': {'n1': {'0': {'bw': 390.5}}}})
        self.assertEqual(variant, {'dmabuf': True, 'nic_count': 2})


class TestUnmappedGpuGuard(unittest.TestCase):
    @patch.object(ib_perf_bw_test, 'get_passwordless_sudo_status', return_value={'n1': True})
    @patch.object(ib_perf_bw_test, 'ibperf_lib')
    @patch.object(ib_perf_bw_test, 'linux_utils')
    def test_unmapped_card_fails_before_perftest(self, linux_utils, ibperf_lib, _sudo):
        ibperf_lib.check_perftest_dmabuf.return_value = True
        linux_utils.get_gpu_nic_mapping_dict.return_value = {
            'n1': {
                'card0': {'gpu_bdf': '0001:01:00.0', 'rdma_dev': 'rdma0'},
                'card1': {'gpu_bdf': '0002:01:00.0'},
            }
        }
        for test_function, test_name in (
            (ib_perf_bw_test.test_ib_bw_perf, 'ib_write_bw'),
            (ib_perf_bw_test.test_ib_lat_perf, 'ib_write_lat'),
        ):
            with self.subTest(test=test_name):
                orch = MagicMock()
                with self.assertRaisesRegex(BaseException, r'card1 \(GPU 0002:01:00.0\) on node n1'):
                    test_function(orch, test_name, _CONFIG, MagicMock(), {}, {}, _PAIRING, 'gpu_switch_gpu')
                linux_utils.get_gpu_nic_mapping_dict.assert_called_with(orch, use_sudo=False)
        ibperf_lib.get_hip_device_dict.assert_not_called()
        ibperf_lib.run_ib_perf_bw_test.assert_not_called()
        ibperf_lib.run_ib_perf_lat_test.assert_not_called()


class TestPairingFixtures(unittest.TestCase):
    _CLUSTER = {'username': 'user', 'priv_key_file': '/keys/id', 'node_dict': {n: {} for n in ('n1', 'n2', 'n3')}}

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_orch_covers_only_paired_nodes(self, create):
        gen = ib_perf_bw_test.orch.__wrapped__(
            self._CLUSTER, {'pairs': [('n3', 'n1')], 'errors': []}, SimpleNamespace(torn_down=False), {}
        )
        self.assertIs(next(gen).exec, create.return_value.exec)
        self.assertEqual(list(create.call_args.args[1].node_dict), ['n3', 'n1'])
        with self.assertRaises(StopIteration):
            next(gen)
        create.return_value.close.assert_called_once_with()

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_node_pairing_discovers_on_a_closed_orch_handle(self, create):
        def resolve(node_list, _config, _cluster, phdl_factory, **_):
            self.assertIs(phdl_factory(node_list), create.return_value.all)
            raise ValueError('no pairs')

        with patch.object(ib_perf_bw_test.ibperf_lib, 'resolve_ibperf_node_pairing', side_effect=resolve):
            with self.assertRaises(ValueError):
                ib_perf_bw_test.node_pairing.__wrapped__(self._CLUSTER, {})
        self.assertEqual(list(create.call_args.args[1].node_dict), ['n1', 'n2', 'n3'])
        create.return_value.sudo_prefix.assert_called_once_with()
        create.return_value.close.assert_called_once_with()

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_node_pairing_reports_missing_passwordless_sudo_before_discovery(self, create):
        create.return_value.sudo_prefix.return_value = ''

        def resolve(node_list, _config, _cluster, phdl_factory, **_):
            phdl_factory(node_list)

        with patch.object(ib_perf_bw_test.ibperf_lib, 'resolve_ibperf_node_pairing', side_effect=resolve):
            with self.assertRaisesRegex(ValueError, 'ibperf.vpod_source afm needs passwordless sudo for afmctl'):
                ib_perf_bw_test.node_pairing.__wrapped__(self._CLUSTER, {})
        create.return_value.sudo_prefix.assert_called_once_with()
        create.return_value.all.exec.assert_not_called()
        create.return_value.close.assert_called_once_with()


class TestPathTypeCollection(TestIbPerfCollection):
    def _config_path(self, temp_dir, ibperf):
        config_path = Path(temp_dir) / 'ibperf.json'
        config_path.write_text(json.dumps({'ibperf': ibperf}), encoding='utf-8')
        return str(config_path)

    def test_path_types_parametrize_when_configured(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._config_path(
                temp_dir,
                {'ib_bw_test_list': ['ib_write_bw'], 'path_type_list': ['loopback', 'nic_switch_nic']},
            )
            metafunc = self._metafunc(path, ['bw_test', 'path_type'])
            ib_perf_bw_test.pytest_generate_tests(metafunc)
            self.assertEqual(
                metafunc.parametrize.call_args_list,
                [call('bw_test', ['ib_write_bw']), call('path_type', ['loopback', 'nic_switch_nic'])],
            )

    def test_path_types_not_parametrized_without_the_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._config_path(temp_dir, {'ib_bw_test_list': ['ib_write_bw']})
            metafunc = self._metafunc(path, ['bw_test', 'path_type'])
            ib_perf_bw_test.pytest_generate_tests(metafunc)
            self.assertEqual(metafunc.parametrize.call_args_list, [call('bw_test', ['ib_write_bw'])])

    def test_invalid_path_type_raises_at_collection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._config_path(temp_dir, {'path_type_list': ['wire']})
            with self.assertRaisesRegex(ValueError, 'unsupported path types'):
                ib_perf_bw_test.pytest_generate_tests(self._metafunc(path, ['lat_test', 'path_type']))

    def test_default_path_fixture(self):
        self.assertEqual(ib_perf_bw_test.path_type.__wrapped__(), 'gpu_switch_gpu')


class TestPathFixtures(unittest.TestCase):
    _CLUSTER = {'username': 'user', 'priv_key_file': '/keys/id', 'node_dict': {n: {} for n in ('n1', 'n2', 'n3')}}

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_orch_with_loopback_covers_every_cluster_node(self, create):
        gen = ib_perf_bw_test.orch.__wrapped__(
            self._CLUSTER,
            {'pairs': [('n3', 'n1')], 'errors': []},
            SimpleNamespace(torn_down=False),
            {'path_type_list': ['gpu_switch_gpu', 'loopback']},
        )
        next(gen)
        self.assertEqual(list(create.call_args.args[1].node_dict), ['n1', 'n2', 'n3'])

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_orch_without_loopback_covers_only_paired_nodes(self, create):
        gen = ib_perf_bw_test.orch.__wrapped__(
            self._CLUSTER,
            {'pairs': [('n3', 'n1')], 'errors': []},
            SimpleNamespace(torn_down=False),
            {'path_type_list': ['nic_switch_nic']},
        )
        next(gen)
        self.assertEqual(list(create.call_args.args[1].node_dict), ['n3', 'n1'])

    @patch.object(ib_perf_bw_test.OrchestratorFactory, 'create_orchestrator')
    def test_pairs_are_required_unless_every_path_is_loopback(self, create):
        for config, expected in (
            ({}, True),
            ({'path_type_list': ['loopback']}, False),
            ({'path_type_list': ['loopback', 'nic_switch_nic']}, True),
        ):
            with self.subTest(config=config):
                with patch.object(ib_perf_bw_test.ibperf_lib, 'resolve_ibperf_node_pairing') as resolve:
                    ib_perf_bw_test.node_pairing.__wrapped__(self._CLUSTER, config)
                self.assertIs(resolve.call_args.kwargs['require_pairs'], expected)

    def test_loopback_nodes_are_not_limited_to_pairs(self):
        nics = {'n1': {'rdma0': {}}, 'n2': {'rdma0': {}}, 'n3': {'rdma0': {}}}
        pairing = {'pairs': [('n1', 'n2')], 'errors': []}
        self.assertEqual(set(ib_perf_bw_test._path_nodes(nics, 'loopback', pairing)), {'n1', 'n2', 'n3'})
        for path in ('nic_switch_nic', 'gpu_switch_gpu'):
            self.assertEqual(set(ib_perf_bw_test._path_nodes(nics, path, pairing)), {'n1', 'n2'})

    def test_loopback_only_pairing_needs_no_pairs_or_discovery(self):
        result = ibperf_lib.resolve_ibperf_node_pairing(
            ['n1'], {'pairing_mode': 'inter_vpod'}, {}, phdl_factory=None, require_pairs=False
        )
        self.assertEqual(result['pairs'], [])
        self.assertEqual(result['unpaired'], ['n1'])
        with self.assertRaisesRegex(ValueError, 'No ibperf node pairs'):
            ibperf_lib.resolve_ibperf_node_pairing(['n1'], {}, {})


def _real_lib():
    """A mocked ibperf_lib that keeps the real config and gating helpers."""
    lib = MagicMock()
    for name in (
        'configured_sweep_mode',
        'configured_path_types',
        'configured_nic_link_speed',
        'resolve_path_bars',
        'verify_path_peak_bw',
        'DEFAULT_PATH_TYPES',
    ):
        setattr(lib, name, getattr(ibperf_lib, name))
    lib.check_perftest_dmabuf.return_value = True
    return lib


_NICS = {n: {'rdma0': {'eth_device': 'eth0'}} for n in ('n1', 'n2', 'n3')}


@patch.object(ib_perf_bw_test, 'update_test_result')
@patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
@patch.object(ib_perf_bw_test, 'linux_utils')
class TestPathAwareBwTest(unittest.TestCase):
    def setUp(self):
        globals.error_list = []
        ib_perf_bw_test.ib_bw_dict.clear()
        self.lib = _real_lib()
        patcher = patch.object(ib_perf_bw_test, 'ibperf_lib', self.lib)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _linux(self, linux_utils):
        linux_utils.get_active_rdma_nic_dict.return_value = _NICS
        linux_utils.get_backend_nic_dict.return_value = {n: ['eth0'] for n in _NICS}
        linux_utils.get_gpu_nic_mapping_dict.return_value = {n: {'card0': {'rdma_dev': 'rdma0'}} for n in _NICS}

    def _call(self, config, path_type, results=None, variant=None):
        full = {**_CONFIG, 'qp_count_list': [8, 16], 'msg_size_list': [2, 65536], **config}
        return ib_perf_bw_test.test_ib_bw_perf(
            MagicMock(),
            'ib_write_bw',
            full,
            MagicMock(),
            results if results is not None else {},
            variant or {},
            _PAIRING,
            path_type,
        )

    def test_runner_gets_path_type_and_sweep_mode(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {}
        self._call({}, 'nic_switch_nic')
        kwargs = self.lib.run_ib_perf_bw_test.call_args.kwargs
        self.assertEqual((kwargs['path_type'], kwargs['sweep_mode']), ('nic_switch_nic', 'list'))
        self.assertEqual(self.lib.run_ib_perf_bw_test.call_count, 4)

    def test_loopback_runs_on_every_node_and_paired_paths_only_on_pairs(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {}
        self._call({}, 'loopback')
        self.assertEqual(set(self.lib.run_ib_perf_bw_test.call_args.args[4]), {'n1', 'n2', 'n3'})
        self._call({}, 'gpu_switch_gpu')
        self.assertEqual(set(self.lib.run_ib_perf_bw_test.call_args.args[4]), {'n1', 'n2'})

    def test_results_are_kept_and_recorded_per_path(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '390.5', 'pps': '1'}}}
        results = {}
        self._call({}, 'loopback', results)
        self._call({}, 'nic_switch_nic', results)
        self.assertEqual(set(ib_perf_bw_test.ib_bw_dict['ib_write_bw']), {'loopback', 'nic_switch_nic'})
        self.assertEqual(set(ib_perf_bw_test.ib_bw_dict['ib_write_bw']['loopback']), {2, 65536})
        self.assertEqual(set(ib_perf_bw_test.ib_bw_dict['ib_write_bw']['loopback'][2]), {8, 16})
        self.assertIn('ib_write_bw|loopback|8|2', results['_ibperf']['bw'])
        self.assertIn('ib_write_bw|nic_switch_nic|16|65536', results['_ibperf']['bw'])

    def test_all_sizes_mode_runs_once_per_qp_and_records_every_size(self, linux_utils, *_):
        self._linux(linux_utils)
        row = {'n1': {0: {'bw': '1.0', 'pps': '2.0'}}}
        self.lib.run_ib_perf_bw_test.return_value = {2: row, 8388608: row}
        results = {}
        self._call({'sweep_mode': 'all'}, 'gpu_switch_gpu', results)
        self.assertEqual(self.lib.run_ib_perf_bw_test.call_count, 2)
        self.assertEqual(self.lib.run_ib_perf_bw_test.call_args.kwargs['sweep_mode'], 'all')
        self.assertIsNone(self.lib.run_ib_perf_bw_test.call_args.args[6])
        self.assertEqual(set(ib_perf_bw_test.ib_bw_dict['ib_write_bw']['gpu_switch_gpu']), {2, 8388608})
        self.assertIn('ib_write_bw|gpu_switch_gpu|16|8388608', results['_ibperf']['bw'])
        self.assertIsNone(self.lib.run_ib_perf_bw_test.call_args.args[10])

    def test_acceptance_profile_gates_on_the_peak_across_sweeps(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.get_instance_link_speeds.return_value = {'n1': {0: 400000}}
        clock = [0.0]
        bw = iter(['800', '700'])

        def run(*_a, **_k):
            clock[0] += 400.0
            return {8388608: {'n1': {0: {'bw': next(bw), 'pps': '1'}}}}

        self.lib.run_ib_perf_bw_test.side_effect = run
        results = {}
        config = {
            'profile': 'acceptance',
            'sweep_mode': 'all',
            'verify_bw': 'True',
            'qp_count_list': ['1'],
            'path_type_list': ['loopback', 'nic_switch_nic', 'gpu_switch_gpu'],
            'path_bars': {'nic_switch_nic': {'400000': '770'}},
            'acceptance': {'test_duration_s': '2400'},
        }
        with patch.object(ib_perf_bw_test.time, 'monotonic', side_effect=lambda: clock[0]):
            self._call(config, 'nic_switch_nic', results)
        # 2400 s over 3 paths gives 800 s: two 400 s sweeps, the second with roles swapped.
        self.assertEqual(self.lib.run_ib_perf_bw_test.call_count, 2)
        pairs = [c.kwargs['node_pairs'] for c in self.lib.run_ib_perf_bw_test.call_args_list]
        self.assertEqual(pairs[1], [(client, server) for server, client in pairs[0]])
        self.assertEqual(globals.error_list, [])
        self.assertEqual(
            ib_perf_bw_test.ib_bw_dict['ib_write_bw']['nic_switch_nic'][8388608]['1']['n1'][0]['bw'], '800'
        )
        self.assertEqual([v['ok'] for gate in results['_ibperf']['gates'].values() for v in gate], [True])

    def test_logs_each_sweep_and_the_peak_range(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {8388608: {'n1': {0: {'bw': '381.5', 'pps': '1'}}}}
        with self.assertLogs(ib_perf_bw_test.log, level='INFO') as logs:
            self._call({'sweep_mode': 'all', 'qp_count_list': ['1']}, 'loopback')
        self.assertIn('ib_write_bw on loopback: sweep 0', '\n'.join(logs.output))
        self.assertIn(
            'ib_write_bw on loopback qp=1: peak 381.50 to 381.50 Gbps across 1 GPU instances', '\n'.join(logs.output)
        )

    def test_path_bar_gates_ib_write_bw_on_the_peak_across_sizes(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.get_instance_link_speeds.return_value = {'n1': {0: 400000}}
        bw = iter(['100', '100', '800', '800'])
        self.lib.run_ib_perf_bw_test.side_effect = lambda *a, **k: {'n1': {0: {'bw': next(bw), 'pps': '1'}}}
        results = {}
        self._call({'verify_bw': 'True', 'path_bars': {'nic_switch_nic': {'400000': '770'}}}, 'nic_switch_nic', results)
        self.assertEqual(globals.error_list, [])
        self.assertEqual([v['ok'] for gate in results['_ibperf']['gates'].values() for v in gate], [True, True])

    def test_nic_link_speed_mismatch_fails_the_instance(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.get_instance_link_speeds.return_value = {'n1': {0: 200000}}
        self.lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '999', 'pps': '1'}}}
        results = {}
        self._call(
            {
                'verify_bw': 'True',
                'nic_link_speed': '400000',
                'path_bars': {'loopback': {'400000': '390', '200000': '190'}},
            },
            'loopback',
            results,
        )
        self.assertTrue(any('does not match nic_link_speed 400000 Mb/s' in err for err in globals.error_list))
        self.assertEqual(results['_meta']['path_gates']['rows'][0][-1], 'fail')

    def test_path_bar_failure_is_reported(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.get_instance_link_speeds.return_value = {'n1': {0: 400000}}
        self.lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '380', 'pps': '1'}}}
        results = {}
        self._call({'verify_bw': 'True', 'path_bars': {'loopback': {'400000': '390'}}}, 'loopback', results)
        self.assertTrue(any('below the 390 Gbps bar' in err for err in globals.error_list))
        self.assertEqual(results['_meta']['path_gates']['rows'][0][-1], 'fail')

    def test_no_bar_for_the_path_means_no_gate_and_no_speed_probe(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '1', 'pps': '1'}}}
        results = {}
        self._call({'verify_bw': 'True', 'path_bars': {'loopback': {'400000': '390'}}}, 'gpu_switch_gpu', results)
        self.lib.get_instance_link_speeds.assert_not_called()
        self.assertNotIn('gates', results['_ibperf'])

    def test_bars_apply_to_ib_write_bw_only_and_only_with_verify_bw(self, linux_utils, *_):
        self._linux(linux_utils)
        self.lib.run_ib_perf_bw_test.return_value = {'n1': {0: {'bw': '1', 'pps': '1'}}}
        bars = {'path_bars': {'loopback': {'400000': '390'}}}
        self._call({**bars, 'verify_bw': 'False'}, 'loopback')
        self.lib.get_instance_link_speeds.assert_not_called()
        ib_perf_bw_test.test_ib_bw_perf(
            MagicMock(),
            'ib_send_bw',
            {**_CONFIG, **bars, 'verify_bw': 'True'},
            MagicMock(),
            {},
            {},
            _PAIRING,
            'loopback',
        )
        self.lib.get_instance_link_speeds.assert_not_called()


@patch.object(ib_perf_bw_test, 'update_test_result')
@patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors')
@patch.object(ib_perf_bw_test, 'linux_utils')
class TestPathAwareLatTest(unittest.TestCase):
    def setUp(self):
        globals.error_list = []
        ib_perf_bw_test.ib_lat_dict.clear()
        self.lib = _real_lib()
        patcher = patch.object(ib_perf_bw_test, 'ibperf_lib', self.lib)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _linux(self, linux_utils):
        linux_utils.get_active_rdma_nic_dict.return_value = _NICS
        linux_utils.get_backend_nic_dict.return_value = {n: ['eth0'] for n in _NICS}
        linux_utils.get_gpu_nic_mapping_dict.return_value = {n: {'card0': {'rdma_dev': 'rdma0'}} for n in _NICS}

    def test_latency_runs_per_path_and_size(self, linux_utils, *_):
        self._linux(linux_utils)
        lat = {'t_avg': '1', 't_typical': '1', 't_99_pct': '1'}
        self.lib.run_ib_perf_lat_test.return_value = {'n1': {0: lat}}
        results = {}
        for path in ('loopback', 'gpu_switch_gpu'):
            ib_perf_bw_test.test_ib_lat_perf(
                MagicMock(),
                'ib_read_lat',
                {**_CONFIG, 'msg_size_list': [2, 4]},
                MagicMock(),
                results,
                {},
                _PAIRING,
                path,
            )
        self.assertEqual(self.lib.run_ib_perf_lat_test.call_count, 4)
        self.assertEqual(set(ib_perf_bw_test.ib_lat_dict['ib_read_lat']), {'loopback', 'gpu_switch_gpu'})
        self.assertEqual(
            set(results['_ibperf']['lat']),
            {
                'ib_read_lat|loopback|2',
                'ib_read_lat|loopback|4',
                'ib_read_lat|gpu_switch_gpu|2',
                'ib_read_lat|gpu_switch_gpu|4',
            },
        )

    def test_latency_all_sizes_runs_once_and_records_each_size(self, linux_utils, *_):
        self._linux(linux_utils)
        lat = {'t_avg': '1', 't_typical': '1', 't_99_pct': '1'}
        self.lib.run_ib_perf_lat_test.return_value = {2: {'n1': {0: lat}}, 4: {'n1': {0: lat}}}
        results = {}
        ib_perf_bw_test.test_ib_lat_perf(
            MagicMock(),
            'ib_write_lat',
            {**_CONFIG, 'sweep_mode': 'all'},
            MagicMock(),
            results,
            {},
            _PAIRING,
            'nic_switch_nic',
        )
        self.assertEqual(self.lib.run_ib_perf_lat_test.call_count, 1)
        self.assertEqual(self.lib.run_ib_perf_lat_test.call_args.kwargs['sweep_mode'], 'all')
        self.assertEqual(set(ib_perf_bw_test.ib_lat_dict['ib_write_lat']['nic_switch_nic']), {2, 4})


class TestRunPerfSweep(unittest.TestCase):
    def _sweep(self, config, qp_counts, scan_dmesg=True, run_result=None, pairs=(('n1', 'n2'),), run=None):
        orch = MagicMock()
        calls = []
        if run is None:
            run = MagicMock(return_value=run_result if run_result is not None else {'n1': {0: {}}})
        full = {'msg_size_list': [2, 4], 'verify_bw': 'False', **config}
        setup = SimpleNamespace(scan_dmesg=scan_dmesg)
        with patch.object(ib_perf_bw_test, 'verify_dmesg_for_errors') as dmesg:
            ib_perf_bw_test._run_perf_sweep(
                orch,
                'ib_write_bw',
                'loopback',
                full,
                setup,
                qp_counts,
                list(pairs),
                run,
                lambda *a: calls.append(('store', *a[:2])) or ('stored', *a[:2]),
                lambda *a: calls.append(('record', *a)),
                lambda *a: calls.append(('verify', *a[:2])),
            )
        return orch, run, calls, dmesg

    def test_list_mode_runs_every_size_for_every_qp_count_in_order(self):
        _orch, run, calls, _dmesg = self._sweep({}, [8, 16])
        self.assertEqual(
            [c.args[:3] for c in run.call_args_list],
            [(2, 8, 'list'), (2, 16, 'list'), (4, 8, 'list'), (4, 16, 'list')],
        )
        self.assertEqual([c[0] for c in calls], ['store', 'record'] * 4)
        self.assertTrue(all(c.args[3] == [('n1', 'n2')] for c in run.call_args_list))

    def test_all_mode_runs_once_per_qp_count_and_stores_each_returned_size(self):
        _orch, run, calls, _dmesg = self._sweep({'sweep_mode': 'all'}, [1], run_result={2: 'a', 8388608: 'b'})
        self.assertEqual([c.args[:3] for c in run.call_args_list], [(None, 1, 'all')])
        self.assertEqual(
            calls,
            [
                ('store', 2, 1),
                ('record', 2, 1, ('stored', 2, 1)),
                ('store', 8388608, 1),
                ('record', 8388608, 1, ('stored', 8388608, 1)),
            ],
        )

    def test_verify_runs_only_when_verify_bw_is_on(self):
        self.assertNotIn('verify', [c[0] for c in self._sweep({}, [8])[2]])
        calls = self._sweep({'verify_bw': 'True'}, [8])[2]
        self.assertEqual([c for c in calls if c[0] == 'verify'], [('verify', 2, 8), ('verify', 4, 8)])

    def test_dmesg_marker_names_the_path_size_and_qp_count(self):
        orch, _run, _calls, dmesg = self._sweep({}, [8])
        markers = [c.args[0] for c in orch.all.exec.call_args_list if 'kmsg' in c.args[0]]
        self.assertEqual(
            markers[0], 'echo "Starting Test ib_write_bw loopback for 2 and QP count 8 sweep 0" | sudo -n tee /dev/kmsg'
        )
        self.assertEqual(dmesg.call_count, 2)

    def test_latency_without_qp_counts_has_no_qp_label_and_all_sizes_label(self):
        orch, run, _calls, _dmesg = self._sweep({'sweep_mode': 'all'}, [None], run_result={2: 'a'})
        markers = [c.args[0] for c in orch.all.exec.call_args_list if 'kmsg' in c.args[0]]
        self.assertEqual(
            markers, ['echo "Starting Test ib_write_bw loopback for all message sizes sweep 0" | sudo -n tee /dev/kmsg']
        )
        self.assertEqual(run.call_args.args[:3], (None, None, 'all'))

    def test_acceptance_profile_repeats_sweeps_and_swaps_roles_halfway(self):
        clock = [0.0]
        run = MagicMock(side_effect=lambda *a: clock.__setitem__(0, clock[0] + 100.0) or {2: {'n1': {0: {}}}})
        config = {
            'profile': 'acceptance',
            'sweep_mode': 'all',
            'path_type_list': ['loopback', 'nic_switch_nic', 'gpu_switch_gpu'],
            'acceptance': {'test_duration_s': '900'},
        }
        with patch.object(ib_perf_bw_test.time, 'monotonic', side_effect=lambda: clock[0]):
            orch, run, calls, dmesg = self._sweep(config, ['1'], pairs=[('s', 'c')], run=run)
        # 900 s over 3 paths gives 300 s here: sweeps start at 0, 100 and 200 s; the one at 200 s swaps roles.
        self.assertEqual([c.args[3] for c in run.call_args_list], [[('s', 'c')], [('s', 'c')], [('c', 's')]])
        markers = [c.args[0] for c in orch.all.exec.call_args_list if 'kmsg' in c.args[0]]
        self.assertIn('sweep 2 roles swapped', markers[-1])
        self.assertEqual(dmesg.call_count, 3)
        self.assertEqual([c[0] for c in calls], ['store', 'record'] * 3)

    def test_without_profile_runs_one_sweep(self):
        _orch, run, _calls, _dmesg = self._sweep(
            {'sweep_mode': 'all', 'acceptance': {'test_duration_s': '900'}}, ['1'], run_result={2: {}}
        )
        self.assertEqual(run.call_count, 1)

    def test_no_dmesg_work_without_dmesg_access(self):
        orch, _run, _calls, dmesg = self._sweep({}, [8], scan_dmesg=False)
        self.assertFalse(any('kmsg' in c.args[0] for c in orch.all.exec.call_args_list))
        dmesg.assert_not_called()


if __name__ == '__main__':
    unittest.main()
