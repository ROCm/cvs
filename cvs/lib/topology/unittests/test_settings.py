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
        invalid = {
            'coverage': '',
            'flag_below_pct_of_median': True,
            'traceroute': 'yes',
            'traffic_class': 256,
            'unknown': 1,
            'advanced': {'message_size': 'bad'},
        }
        for key, value in invalid.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.load_topology_config({key: value})
        for key, value in {
            'queue_pairs': 0,
            'iterations': -1,
            'warmup_iterations': -1,
            'timeout': 0,
            'other': 3,
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.load_topology_config({'advanced': {key: value}})

    def test_transferbench_env_allowlist_and_owned_keys(self):
        self.assertEqual(
            set(settings.validate_transferbench_env({k: 2 for k in settings.TB_ENV_ALLOWLIST})),
            set(settings.TB_ENV_ALLOWLIST),
        )
        self.assertEqual(settings.validate_transferbench_env({'_comment': 'ignored'}), {})
        for key, replacement in settings.CVS_OWNED_TB_ENV.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, replacement):
                settings.validate_transferbench_env({key: 1})
        with self.assertRaisesRegex(settings.TopologySettingsError, 'cluster file'):
            settings.validate_transferbench_env({'TB_RANK': 1})
        with self.assertRaisesRegex(settings.TopologySettingsError, 'allowed'):
            settings.validate_transferbench_env({'OTHER': 1})
        with self.assertRaisesRegex(settings.TopologySettingsError, 'NUM_CPU_DEVICES'):
            settings.validate_transferbench_env({'NUM_CPU_DEVICES': 0})

    def test_env_overrides(self):
        valid = {
            'CVS_TOPO_NICS': 'ionic_0, ionic_1',
            'CVS_TOPO_GID_INDEX': '3',
            'CVS_TOPO_TB_BIN': '/opt/tb/TransferBench',
            'CVS_TOPO_ROCM_PATH': '/opt/rocm',
            'CVS_TOPO_TB_PORT': '1251',
            'CVS_TOPO_LAT_PORT': '1252',
        }
        out = settings.read_env_overrides(valid)
        self.assertEqual(out['NICS'], ['ionic_0', 'ionic_1'])
        self.assertEqual(out['GID_INDEX'], '3')
        self.assertEqual(out['TB_PORT'], 1251)
        for key, value in {
            'CVS_TOPO_NICS': 'bad;name',
            'CVS_TOPO_GID_INDEX': 'abc',
            'CVS_TOPO_TB_BIN': 'relative',
            'CVS_TOPO_ROCM_PATH': '/bad path',
            'CVS_TOPO_TB_PORT': '0',
            'CVS_TOPO_LAT_PORT': 'abc',
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(settings.TopologySettingsError, key):
                settings.read_env_overrides({key: value})
        self.assertEqual(settings.read_env_overrides({'CVS_TOPO_NICS': '  '}), {})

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
        self.assertEqual(rows['TransferBench port']['source'], 'inferred')
        self.assertEqual(rows['TransferBench port']['value'], str(settings.DEFAULT_TB_PORT))
        inventory = {
            'rocm_path': '/opt/rocm',
            'num_cpu_devices': '2',
            'nodes': {
                'a': {
                    'tb_binary': '/tb',
                    'backend_nics': ['ionic_0'],
                    'nic_filter': '(ionic_0)',
                    'excluded_nics': [],
                    'gid_index': {'ionic_0': '3'},
                    'nic_net': {},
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
        self.assertEqual(rows['GID index']['value'], '3')
        self.assertEqual(rows['NUM_CPU_DEVICES']['value'], '2')
        config['advanced']['transferbench_env']['NUM_CPU_DEVICES'] = '4'
        rows = {row['name']: row for row in settings.resolve_settings(config, {}, inventory).rows()}
        self.assertEqual(rows['NUM_CPU_DEVICES']['source'], 'config')

    def test_message_size_follows_transferbench_rules(self):
        for bad in (0, 6, '0', '6', '0M', -4, '-4', '4.5M', 'abc', True):
            with self.assertRaises(settings.TopologySettingsError, msg=repr(bad)) as ctx:
                settings.load_topology_config({'advanced': {'message_size': bad}})
            self.assertIn('topology_validation.advanced.message_size', str(ctx.exception))
            self.assertIn('multiple of 4', str(ctx.exception))
        for good, size in (('64M', 64 * 1024**2), ('6K', 6144), (4, 4), ('1G', 1024**3), ('8k', 8192)):
            config = settings.load_topology_config({'advanced': {'message_size': good}})
            self.assertEqual(config['advanced']['message_size'], good)
            self.assertEqual(settings.message_size_bytes(good), size)
