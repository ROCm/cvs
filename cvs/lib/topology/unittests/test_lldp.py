"""LLDP parsing and legacy raw-output tests."""

import json
import unittest
from unittest.mock import MagicMock

from cvs.lib.topology import lldp
from cvs.lib.topology.unittests.fixtures import lldp_interface, lldp_json


class TestLldp(unittest.TestCase):
    def test_command_and_json_errors(self):
        command = lldp.build_lldpcli_cmd('sudo -n ')
        self.assertIn('sudo -n "$lldpcli_bin" show neighbors -f json', command)
        self.assertIn(lldp.LLDPCLI_MISSING, command)
        self.assertEqual(lldp.parse_lldpcli_json('warning\n{"lldp": {}}'), {'lldp': {}})
        with self.assertRaisesRegex(lldp.LldpError, 'unable to connect to lldpd'):
            lldp.parse_lldpcli_json('unable to connect to lldpd')
        with self.assertRaisesRegex(lldp.LldpError, 'empty output'):
            lldp.parse_lldpcli_json('')

    def test_single_multi_and_unnamed_neighbors(self):
        a = lldp_interface('benic0', 'leaf-a', 'AA:BB', 'Eth1')
        b = lldp_interface('benic1', 'leaf-b', 'cc:dd', 'Eth2')
        single = lldp.normalize_neighbors(json.loads(lldp_json([a])))
        multi = lldp.normalize_neighbors(json.loads(lldp_json([a, b])))
        self.assertEqual(multi['benic0'], single['benic0'])
        self.assertEqual(multi['benic0']['chassis_id'], 'aa:bb')
        self.assertEqual(multi['benic1']['port_id'], 'Eth2')
        same_object = lldp.normalize_neighbors({'lldp': {'interface': {**a, **b}}})
        self.assertEqual(same_object, multi)
        self.assertEqual(lldp.normalize_neighbors({'lldp': [{}]}), {})
        self.assertEqual(lldp.normalize_neighbors('invalid'), {})
        self.assertEqual(lldp.normalize_neighbors({'lldp': {}}), {})
        unnamed = lldp_interface('benic2', '', 'ee:ff', '3', mgmt_ip=['10.0.0.2', '10.0.0.3'], named=False)
        result = lldp.normalize_neighbors({'lldp': [{'interface': unnamed}]})['benic2']
        self.assertEqual(result['sysname'], '')
        self.assertEqual(result['mgmt_ip'], '10.0.0.2')
        self.assertEqual(result['port_id'], '3')
        b['benic1']['port']['id'] = 'Eth2'
        self.assertEqual(lldp.normalize_neighbors(json.loads(lldp_json([b])))['benic1']['port_id'], 'Eth2')

    def test_duplicate_interface_keeps_first(self):
        first = lldp_interface('benic0', 'leaf-a', 'aa', '1')
        second = lldp_interface('benic0', 'leaf-b', 'bb', '2')
        with self.assertLogs(lldp.log, level='WARNING'):
            result = lldp.normalize_neighbors({'lldp': {'interface': [first, second]}})
        self.assertEqual(result['benic0']['sysname'], 'leaf-a')

    def test_legacy_raw_data_and_missing(self):
        handle = MagicMock()
        raw = json.loads(lldp_json([lldp_interface('benic0', 'leaf-a', 'aa', '1')]))
        handle.exec.side_effect = [{'a': '/usr/bin/lldpcli'}, {'a': json.dumps(raw)}]
        self.assertEqual(lldp.get_lldp_dict(handle), {'a': raw})
        self.assertEqual(
            [call.args[0] for call in handle.exec.call_args_list],
            ['which lldpcli', 'sudo lldpcli show neighbors -f json'],
        )
        handle.exec.side_effect = [{'a': '/usr/bin/lldpcli', 'b': ''}]
        with self.assertLogs(lldp.log, level='WARNING'):
            self.assertEqual(lldp.get_lldp_dict(handle), {})
        handle.exec.side_effect = [{'a': 'lldpcli'}, {'a': 'bad json'}]
        with self.assertRaises(json.JSONDecodeError):
            lldp.get_lldp_dict(handle)
