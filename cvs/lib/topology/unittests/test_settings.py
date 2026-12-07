"""Unit tests for topology config and resolved settings."""

import json
import unittest
from pathlib import Path

from cvs.lib.topology import settings


class TestTopologySettings(unittest.TestCase):
    def test_shipped_config_and_defaults(self):
        path = Path(__file__).resolve().parents[3] / 'input/config_file/topology/topology_config.json'
        section = json.loads(path.read_text())['topology_validation']
        self.assertEqual(settings.load_topology_config(section), section)
        self.assertEqual(settings.load_topology_config({}), section)
        self.assertEqual(settings.load_topology_config({'_comment': 'ignored'}), section)

    def test_invalid_fields_name_path(self):
        # traceroute stays unknown until the proximity check needs it.
        for key, value in {'unknown': 1, 'traceroute': True}.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.load_topology_config({key: value})
        for key, value in {'coverage': 'sideways', 'flag_below_pct_of_median': 0, 'traffic_class': 256}.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.load_topology_config({key: value})
        for key, value in {'message_size': '6', 'queue_pairs': 0, 'warmup_iterations': -1, 'timeout': 0}.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.load_topology_config({'advanced': {key: value}})
        with self.assertRaisesRegex(settings.TopologySettingsError, 'advanced must be a mapping'):
            settings.load_topology_config({'advanced': 3})

    def test_transferbench_env_allowlist_and_rejection(self):
        self.assertEqual(
            set(settings.validate_transferbench_env({k: 2 for k in settings.TB_ENV_ALLOWLIST})),
            set(settings.TB_ENV_ALLOWLIST),
        )
        self.assertEqual(settings.validate_transferbench_env({'_comment': 'ignored'}), {})
        for key in ('TB_NIC_FILTER', 'NUM_ITERATIONS', 'OTHER'):
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, 'allowed'):
                settings.validate_transferbench_env({key: 1})
        with self.assertRaisesRegex(settings.TopologySettingsError, 'NUM_CPU_DEVICES'):
            settings.validate_transferbench_env({'NUM_CPU_DEVICES': 0})

    def test_env_overrides(self):
        valid = {
            'CVS_TOPO_NICS': 'ionic_0, ionic_1',
            'CVS_TOPO_TB_BIN': '/opt/tb/TransferBench',
            'CVS_TOPO_ROCM_PATH': '/opt/rocm',
            'CVS_TOPO_EXPECTED_GPUS': '8',
            'CVS_TOPO_EXPECTED_NICS': ' 4 ',
        }
        out = settings.read_env_overrides(valid)
        self.assertEqual(out['NICS'], ['ionic_0', 'ionic_1'])
        self.assertEqual(out['EXPECTED_GPUS'], 8)
        self.assertEqual(out['EXPECTED_NICS'], 4)
        for key, value in {
            'CVS_TOPO_NICS': 'bad;name',
            'CVS_TOPO_TB_BIN': 'relative',
            'CVS_TOPO_ROCM_PATH': '/bad path',
            'CVS_TOPO_EXPECTED_GPUS': '0',
            'CVS_TOPO_EXPECTED_NICS': 'abc',
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.read_env_overrides({key: value})
        for bad in ('-1', '1.5', '08x', 'four'):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(settings.TopologySettingsError, 'CVS_TOPO_EXPECTED_GPUS'),
            ):
                settings.read_env_overrides({'CVS_TOPO_EXPECTED_GPUS': bad})
        self.assertEqual(settings.read_env_overrides({'CVS_TOPO_NICS': '  '}), {})
        self.assertEqual(settings.read_env_overrides({'CVS_TOPO_TB_PORT': '1251'}), {'TB_PORT': 1251})
        self.assertEqual(settings.read_env_overrides({'CVS_TOPO_LAT_PORT': '1252'}), {'LAT_PORT': 1252})
        # Kept as the string the sysfs path is built from, not an int: the
        # index is interpolated into a path and passed to perftest as text.
        self.assertEqual(settings.read_env_overrides({'CVS_TOPO_GID_INDEX': '3'}), {'GID_INDEX': '3'})
        for var in ('CVS_TOPO_TB_PORT', 'CVS_TOPO_LAT_PORT'):
            for bad in ('0', '65536', 'x'):
                with self.subTest(var=var, bad=bad), self.assertRaisesRegex(settings.TopologySettingsError, var):
                    settings.read_env_overrides({var: bad})
        for bad in ('-1', '1.5', 'auto', 'three', '٣'):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(settings.TopologySettingsError, 'CVS_TOPO_GID_INDEX'),
            ):
                settings.read_env_overrides({'CVS_TOPO_GID_INDEX': bad})

    def test_resolved_settings(self):
        rows = settings.ResolvedSettings()
        rows.add('x', 1, 'config')
        self.assertEqual(
            rows.table(), {'headers': ['Setting', 'Value', 'Source', 'Override'], 'rows': [['x', '1', 'config', '']]}
        )
        with self.assertRaises(ValueError):
            rows.add('x', 1, 'unknown')
        self.assertEqual(settings.summarize_per_node({'a': '2', 'b': '2'}), '2')
        self.assertEqual(settings.summarize_per_node({'a': '2', 'b': '3'}), 'a: 2; b: 3')
        self.assertEqual(settings.summarize_per_node({}), 'not resolved')

    def test_resolve_settings_sources(self):
        config = settings.load_topology_config({})
        rows = {row['name']: row for row in settings.resolve_settings(config, {}).rows()}
        self.assertIn('not resolved', rows['Backend NICs']['value'])
        for name in ('Expected GPUs per node', 'Expected backend NICs per node'):
            self.assertEqual(rows[name]['source'], 'auto (detected)')
        for gone in ('TransferBench port', 'Latency port', 'GID index', 'NIC netdev / IPv4', 'TB_NIC_FILTER'):
            self.assertNotIn(gone, rows)
        inventory = {
            'rocm_path': '/opt/rocm',
            'num_cpu_devices': '2',
            'nodes': {
                'a': {
                    'tb_binary': '/tb',
                    'backend_nics': ['ionic_0'],
                    'pairing_nics': [{'name': 'ionic_0'}],
                    'topology': {'gpu_count': 8},
                    'excluded_nics': [],
                }
            },
        }
        rows = {
            row['name']: row
            for row in settings.resolve_settings(
                config, {'TB_BIN': '/override', 'ROCM_PATH': '/other'}, inventory
            ).rows()
        }
        self.assertEqual(rows['TransferBench binary']['source'], 'env')
        self.assertEqual(rows['ROCm path']['value'], '/other')
        self.assertEqual(rows['ROCm path']['source'], 'env')
        self.assertEqual(rows['NUM_CPU_DEVICES']['value'], '2')
        self.assertEqual(rows['Expected GPUs per node']['value'], '8')
        self.assertEqual(rows['Expected GPUs per node']['source'], 'auto (detected)')
        self.assertEqual(rows['Expected backend NICs per node']['value'], '1')
        config['advanced']['transferbench_env']['NUM_CPU_DEVICES'] = '4'
        rows = {
            row['name']: row
            for row in settings.resolve_settings(config, {'EXPECTED_GPUS': 16, 'EXPECTED_NICS': 8}, inventory).rows()
        }
        self.assertEqual(rows['NUM_CPU_DEVICES']['source'], 'config')
        self.assertEqual(rows['Expected GPUs per node']['value'], '16')
        self.assertEqual(rows['Expected GPUs per node']['source'], 'env')
        self.assertEqual(rows['Expected backend NICs per node']['source'], 'env')
        self.assertEqual(rows['Expected backend NICs per node']['override'], 'CVS_TOPO_EXPECTED_NICS')

    def test_paths_may_contain_at_sign(self):
        out = settings.read_env_overrides(
            {'CVS_TOPO_ROCM_PATH': '/opt/rocm@6.4', 'CVS_TOPO_TB_BIN': '/opt/tb@1/TransferBench'}
        )
        self.assertEqual(out['ROCM_PATH'], '/opt/rocm@6.4')
        self.assertEqual(out['TB_BIN'], '/opt/tb@1/TransferBench')
