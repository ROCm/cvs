"""Unit tests for rdma_qos_lib."""

import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from unittest.mock import patch

from cvs.lib.host_configs_rundeck import eval_rdma_qos
from cvs.lib.rdma_qos_lib import (
    check_ainic_rdma_qos,
    check_mellanox_rdma_qos,
    check_rdma_qos,
    check_thor2_rdma_qos,
    detect_rdma_vendor,
    _extract_nic_section,
    _validate_thor2_nic,
)

_NIC_IDX = '3'

_ETS_OUTPUT = (
    f'NIC_BEGIN:{_NIC_IDX}\n'
    '         PRIO_MAP: 0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2\n'
    '         TC Bandwidth: 50% 50% 0%\n'
    '         TSA_MAP: 0:ets 1:ets 2:strict\n'
    '         PFC enabled: 3\n'
    'TC Rate Limit: 100% 100% 100% 0% 0% 0% 0% 0%\n'
    f'NIC_END:{_NIC_IDX}\n'
)

_DSCP2PRIO_OUTPUT = f'NIC_BEGIN:{_NIC_IDX}\npriority:3 dscp:26\npriority:7 dscp:48\nNIC_END:{_NIC_IDX}\n'

_PRI2COS_OUTPUT = (
    f'NIC_BEGIN:{_NIC_IDX}\n3         1\n7         2\nRoCE Bi-Di Optimization : Enabled\nNIC_END:{_NIC_IDX}\n'
)

_NVM_OUTPUT = (
    f'NIC_BEGIN:{_NIC_IDX}\n'
    'NVM_support_rdma:True\n'
    'NVM_performance_profile:RoCE\n'
    'NVM_pcie_relaxed_ordering:Enabled\n'
    'NVM_enable_sriov:\n'
    f'NIC_END:{_NIC_IDX}\n'
)

_THOR2_CONFIG = {
    'enabled': True,
    'nic_indices': [3],
    'qos': {
        'prio_map': '0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2',
        'tc_bandwidth': '50% 50% 0%',
        'tsa_map': '0:ets 1:ets 2:strict',
        'pfc_enabled': '3',
        'tc_rate_limit': '100% 100% 100% 0% 0% 0% 0% 0%',
        'dscp_roce': 'priority:3 dscp:26',
        'dscp_cnp': 'priority:7 dscp:48',
        'pri3_tc1': '3         1',
        'pri7_tc2': '7         2',
        'bidi_optimization': 'RoCE Bi-Di Optimization : Enabled',
    },
    'nvm': {
        'support_rdma': 'True',
        'performance_profile': 'RoCE',
        'pcie_relaxed_ordering': 'Enabled',
        'enable_sriov': None,
    },
}


def _make_thor2_phandle(indices='3', ets=None, dscp2prio=None, pri2cos=None, nvm=None):
    '''Build a mock phandle whose exec calls return the 5 Thor2 step responses in order.'''
    orch = MagicMock()
    orch.exec.side_effect = [
        {'node1': indices},
        {'node1': ets or _ETS_OUTPUT},
        {'node1': dscp2prio or _DSCP2PRIO_OUTPUT},
        {'node1': pri2cos or _PRI2COS_OUTPUT},
        {'node1': nvm or _NVM_OUTPUT},
    ]
    return orch


class TestDetectRdmaVendor(unittest.TestCase):
    def _make_phandle(self, lsmod_output):
        orch = MagicMock()
        orch.exec.return_value = lsmod_output
        return orch

    def test_detects_ainic(self):
        phandle = self._make_phandle({'node1': 'ionic_rdma 12345 0\n'})
        self.assertEqual(detect_rdma_vendor(phandle)['node1'], 'ainic')

    def test_detects_thor2(self):
        phandle = self._make_phandle({'node1': 'bnxt_re 12345 0\n'})
        self.assertEqual(detect_rdma_vendor(phandle)['node1'], 'thor2')

    def test_detects_mellanox(self):
        phandle = self._make_phandle({'node1': 'mlx5_core 12345 0\n'})
        self.assertEqual(detect_rdma_vendor(phandle)['node1'], 'mellanox')

    def test_unknown_when_no_match(self):
        phandle = self._make_phandle({'node1': 'some_other_module 0\n'})
        self.assertEqual(detect_rdma_vendor(phandle)['node1'], 'unknown')


class TestExtractNicSection(unittest.TestCase):
    def test_extracts_between_markers(self):
        output = 'NIC_BEGIN:3\nline_a\nline_b\nNIC_END:3\n'
        self.assertEqual(_extract_nic_section(output, '3'), ['line_a', 'line_b'])

    def test_returns_empty_when_marker_missing(self):
        self.assertEqual(_extract_nic_section('no markers here', '3'), [])

    def test_does_not_bleed_into_next_nic(self):
        output = 'NIC_BEGIN:3\nnic3_line\nNIC_END:3\nNIC_BEGIN:4\nnic4_line\nNIC_END:4\n'
        self.assertEqual(_extract_nic_section(output, '3'), ['nic3_line'])
        self.assertEqual(_extract_nic_section(output, '4'), ['nic4_line'])


class TestCheckMellanoxRdmaQos(unittest.TestCase):
    def test_always_skipped(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': '', 'node2': ''}
        result = check_mellanox_rdma_qos(orch, {})
        self.assertEqual(result['node1']['status'], 'SKIPPED')
        self.assertEqual(result['node1']['vendor'], 'mellanox')


class TestCheckThor2RdmaQos(unittest.TestCase):
    def test_not_thor2_skipped(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'NOT_THOR2'}
        result = check_thor2_rdma_qos(orch, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'SKIPPED')

    def test_no_indices_fails(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'NONE'}
        result = check_thor2_rdma_qos(orch, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')

    def test_no_indices_sentinel_sections_registered_in_rundeck(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'NONE'}
        result = check_thor2_rdma_qos(orch, _THOR2_CONFIG)
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['nic_traffic_class'])
        self.assertEqual(sections_records['nic_traffic_class']['node1']['status'], 'fail')

    def test_unreachable_sentinel_sections_registered_in_rundeck(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'ABORT: Host Unreachable Error'}
        result = check_thor2_rdma_qos(orch, _THOR2_CONFIG)
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['nic_traffic_class'])
        self.assertEqual(sections_records['nic_traffic_class']['node1']['status'], 'fail')

    def test_all_matching_pass(self):
        phandle = _make_thor2_phandle()
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'PASS')
        self.assertEqual(result['node1']['errors'], [])

    def test_prio_map_mismatch_fails(self):
        bad_ets = _ETS_OUTPUT.replace('0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2', '0:0 1:0 2:0 3:0 4:0 5:0 6:0 7:0')
        phandle = _make_thor2_phandle(ets=bad_ets)
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('prio_map' in e for e in result['node1']['errors']))

    def test_dscp_roce_mismatch_fails(self):
        bad_dscp = _DSCP2PRIO_OUTPUT.replace('priority:3 dscp:26', 'priority:0 dscp:26')
        phandle = _make_thor2_phandle(dscp2prio=bad_dscp)
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('dscp_roce' in e for e in result['node1']['errors']))

    def test_dscp_cnp_mismatch_fails(self):
        bad_dscp = _DSCP2PRIO_OUTPUT.replace('priority:7 dscp:48', 'priority:0 dscp:48')
        phandle = _make_thor2_phandle(dscp2prio=bad_dscp)
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('dscp_cnp' in e for e in result['node1']['errors']))

    def test_pri3_tc1_mismatch_fails(self):
        bad_pri2cos = _PRI2COS_OUTPUT.replace('3         1', '3         0')
        phandle = _make_thor2_phandle(pri2cos=bad_pri2cos)
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('pri3_tc1' in e for e in result['node1']['errors']))

    def test_bidi_optimization_mismatch_fails(self):
        bad_pri2cos = _PRI2COS_OUTPUT.replace('RoCE Bi-Di Optimization : Enabled', 'RoCE Bi-Di Optimization : Disabled')
        phandle = _make_thor2_phandle(pri2cos=bad_pri2cos)
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('bidi_optimization' in e for e in result['node1']['errors']))

    def test_five_separate_exec_calls_made(self):
        phandle = _make_thor2_phandle()
        check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(phandle.exec.call_count, 5)

    def test_uses_index_not_pci(self):
        phandle = _make_thor2_phandle()
        check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        for call in phandle.exec.call_args_list:
            cmd = call[0][0]
            self.assertNotIn('--dev', cmd)

    def test_configured_indices_used_in_index_discovery_call(self):
        phandle = _make_thor2_phandle(indices='5')
        config = dict(_THOR2_CONFIG)
        config['nic_indices'] = [5]
        check_thor2_rdma_qos(phandle, config)
        index_cmd = phandle.exec.call_args_list[0][0][0]
        self.assertIn('5', index_cmd)


class TestCheckRdmaQosSudoFastFail(unittest.TestCase):
    def test_only_node_without_sudo_fails(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'some_other_module\n', 'node2': 'some_other_module\n'}
        rdma_qos_config = {'ainic': {'enabled': False}, 'thor2': {'enabled': False}, 'mellanox': {'enabled': False}}
        with patch('cvs.lib.rdma_qos_lib.get_passwordless_sudo_status') as mock_sudo:
            mock_sudo.return_value = {'node1': True, 'node2': False}
            result = check_rdma_qos(orch, rdma_qos_config)
        self.assertEqual(result['node2']['status'], 'FAIL')
        self.assertIn('passwordless sudo', result['node2']['errors'][0])
        self.assertNotEqual(result['node1']['status'], 'FAIL')

    def test_proceeds_when_all_nodes_have_sudo(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'some_other_module\n'}
        rdma_qos_config = {'ainic': {'enabled': False}, 'thor2': {'enabled': False}, 'mellanox': {'enabled': False}}
        with patch('cvs.lib.rdma_qos_lib.get_passwordless_sudo_status') as mock_sudo:
            mock_sudo.return_value = {'node1': True}
            result = check_rdma_qos(orch, rdma_qos_config)
        self.assertEqual(result['node1']['status'], 'SKIPPED')


class TestMissingOutputFails(unittest.TestCase):
    '''Fix 1: absent output lines must produce errors, not silent pass.'''

    def test_thor2_empty_ets_fails_configured_fields(self):
        section_errors = {'traffic_class': [], 'dscp': [], 'pri2cos': [], 'nvm': []}
        _validate_thor2_nic('3', [], [], [], [], _THOR2_CONFIG['qos'], _THOR2_CONFIG['nvm'], section_errors)
        self.assertTrue(any('not found' in e for e in section_errors['traffic_class']))

    def test_thor2_empty_nvm_fails_configured_fields(self):
        section_errors = {'traffic_class': [], 'dscp': [], 'pri2cos': [], 'nvm': []}
        _validate_thor2_nic(
            '3',
            _ETS_OUTPUT.splitlines(),
            _DSCP2PRIO_OUTPUT.splitlines(),
            _PRI2COS_OUTPUT.splitlines(),
            [],
            _THOR2_CONFIG['qos'],
            _THOR2_CONFIG['nvm'],
            section_errors,
        )
        self.assertTrue(any('not found' in e for e in section_errors['nvm']))

    def test_ainic_empty_port_output_fails_configured_pfc_fields(self):
        orch = MagicMock()
        orch.exec.side_effect = [
            {'node1': ''},  # port: empty
            {'node1': ''},  # qos: empty
            {'node1': ''},  # dscp-to-priority: empty
            {'node1': ''},  # dcqcn: empty
        ]
        vendors = {'node1': 'ainic'}
        ainic_config = {
            'pfc': {'pause_type': 'pfc', 'rx_pause': 'enabled', 'tx_pause': 'enabled'},
            'qos': {},
            'dcqcn': {},
        }
        result = check_ainic_rdma_qos(orch, ainic_config, vendors)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('not found' in e for e in result['node1']['errors']))


class TestCheckAinicRdmaQos(unittest.TestCase):
    def _make_phandle(self, port='', qos='', dscp='', dcqcn=''):
        orch = MagicMock()
        orch.exec.side_effect = [
            {'node1': port},
            {'node1': qos},
            {'node1': dscp},
            {'node1': dcqcn},
        ]
        return orch

    def test_non_ainic_vendor_skipped(self):
        orch = self._make_phandle()
        result = check_ainic_rdma_qos(orch, {}, {'node1': 'thor2'})
        self.assertEqual(result['node1']['status'], 'SKIPPED')

    def test_ainic_all_ports_checked_second_port_mismatch_fails(self):
        port_output = (
            'pause_type: pfc\nrx_pause: enabled\ntx_pause: enabled\n'
            'pause_type: pfc\nrx_pause: enabled\ntx_pause: disabled\n'
        )
        orch = self._make_phandle(port=port_output)
        config = {'pfc': {'pause_type': 'pfc', 'rx_pause': 'enabled', 'tx_pause': 'enabled'}, 'qos': {}, 'dcqcn': {}}
        result = check_ainic_rdma_qos(orch, config, {'node1': 'ainic'})
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('tx_pause' in e for e in result['node1']['errors']))


class TestEvalRdmaQos(unittest.TestCase):
    def test_ainic_pass_produces_only_ainic_sections(self):
        result = {
            'node1': {
                'status': 'PASS',
                'vendor': 'ainic',
                'errors': [],
                'sections': {
                    'nic_pfc': {'status': 'PASS', 'errors': []},
                    'nic_qos': {'status': 'PASS', 'errors': []},
                    'nic_dscp': {'status': 'PASS', 'errors': []},
                    'nic_dcqcn': {'status': 'PASS', 'errors': []},
                },
            }
        }
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['nic_pfc'])
        self.assertNotIn('node1', sections_records['nic_traffic_class'])
        self.assertEqual(messages, [])

    def test_thor2_nvm_fail_produces_fail_record(self):
        result = {
            'node1': {
                'status': 'FAIL',
                'vendor': 'thor2',
                'errors': ['nvm err'],
                'sections': {
                    'nic_traffic_class': {'status': 'PASS', 'errors': []},
                    'nic_dscp': {'status': 'PASS', 'errors': []},
                    'nic_pri2cos': {'status': 'PASS', 'errors': []},
                    'nic_nvm': {'status': 'FAIL', 'errors': ['nvm err']},
                },
            }
        }
        sections_records, messages = eval_rdma_qos(result)
        self.assertEqual(sections_records['nic_nvm']['node1']['status'], 'fail')
        self.assertTrue(len(messages) > 0)


class TestEvalRdmaQosNegativeCases(unittest.TestCase):
    '''Covers cases where rdma_qos is enabled but no nic_* section applies.

    Negative cases:
      vendor=unknown   rdma_qos enabled but no RDMA driver in lsmod
      vendor=mellanox  Mellanox detected; not yet implemented
      vendor mismatch  thor2 enabled but node has AINIC (or vice versa)
      sudo fail        node lacks passwordless sudo; check ran but produced FAIL with no sections
    All produce a catch-all rdma_qos record visible in the Run Deck.
    '''

    def test_unknown_vendor_produces_rdma_qos_na(self):
        result = {'node1': {'status': 'SKIPPED', 'vendor': 'unknown', 'errors': [], 'sections': {}}}
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['rdma_qos'])
        self.assertEqual(sections_records['rdma_qos']['node1']['status'], 'na')
        self.assertEqual(messages, [])

    def test_mellanox_vendor_produces_rdma_qos_na(self):
        result = {'node1': {'status': 'SKIPPED', 'vendor': 'mellanox', 'errors': [], 'sections': {}}}
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['rdma_qos'])
        self.assertEqual(sections_records['rdma_qos']['node1']['status'], 'na')

    def test_vendor_mismatch_produces_rdma_qos_na(self):
        # ainic block enabled but node has thor2 vendor (or vice versa): SKIPPED, sections={}
        result = {'node1': {'status': 'SKIPPED', 'vendor': 'ainic', 'errors': [], 'sections': {}}}
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['rdma_qos'])
        self.assertEqual(sections_records['rdma_qos']['node1']['status'], 'na')

    def test_sudo_fail_produces_rdma_qos_fail(self):
        result = {
            'node1': {
                'status': 'FAIL',
                'vendor': 'unknown',
                'errors': ['passwordless sudo required for niccli/nicctl'],
                'sections': {},
            }
        }
        sections_records, messages = eval_rdma_qos(result)
        self.assertIn('node1', sections_records['rdma_qos'])
        self.assertEqual(sections_records['rdma_qos']['node1']['status'], 'fail')
        self.assertTrue(len(messages) > 0)

    def test_normal_ainic_node_does_not_produce_rdma_qos_catchall(self):
        # When nic_* sections are found, rdma_qos catch-all must stay empty
        result = {
            'node1': {
                'status': 'PASS',
                'vendor': 'ainic',
                'errors': [],
                'sections': {
                    'nic_pfc': {'status': 'PASS', 'errors': [], 'summary': 'pause_type=pfc'},
                    'nic_qos': {'status': 'PASS', 'errors': [], 'summary': 'classification=dscp'},
                    'nic_dscp': {'status': 'PASS', 'errors': [], 'summary': ''},
                    'nic_dcqcn': {'status': 'PASS', 'errors': [], 'summary': ''},
                },
            }
        }
        sections_records, messages = eval_rdma_qos(result)
        self.assertNotIn('node1', sections_records['rdma_qos'])


class TestCheckRdmaQosSudoPerNode(unittest.TestCase):
    def test_only_node_without_sudo_fails(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': 'some_other_module\n', 'node2': 'some_other_module\n'}
        rdma_qos_config = {'ainic': {'enabled': False}, 'thor2': {'enabled': False}, 'mellanox': {'enabled': False}}
        with patch('cvs.lib.rdma_qos_lib.get_passwordless_sudo_status') as mock_sudo:
            mock_sudo.return_value = {'node1': True, 'node2': False}
            result = check_rdma_qos(orch, rdma_qos_config)
        self.assertEqual(result['node2']['status'], 'FAIL')
        self.assertIn('passwordless sudo', result['node2']['errors'][0])
        self.assertNotEqual(result['node1']['status'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
