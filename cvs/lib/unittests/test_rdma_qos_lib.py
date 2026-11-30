"""Unit tests for rdma_qos_lib."""

import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from cvs.lib.rdma_qos_lib import check_mellanox_rdma_qos, check_thor2_rdma_qos, detect_rdma_vendor


def _make_thor2_output(
    nic_idx=3,
    prio_map='0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2',
    tc_bw='50% 50% 0%',
    tsa_map='0:ets 1:ets 2:strict',
    pfc_enabled='3',
    dscp_roce='priority:3 dscp:26',
    dscp_cnp='priority:7 dscp:48',
    pri3_tc1='3         1',
    pri7_tc2='7         2',
    bidi='RoCE Bi-Di Optimization : Enabled',
    support_rdma='True',
    perf='RoCE',
    pcie_ro='Enabled',
):
    return (
        f'NIC_BEGIN:{nic_idx}\n'
        f'         PRIO_MAP: {prio_map}\n'
        f'         TC Bandwidth: {tc_bw}\n'
        f'         TSA_MAP: {tsa_map}\n'
        f'         PFC enabled: {pfc_enabled}\n'
        'DSCP2PRIO_BEGIN\n'
        f'{dscp_roce}\n'
        f'{dscp_cnp}\n'
        'DSCP2PRIO_END\n'
        'PRI2COS_BEGIN\n'
        f'{pri3_tc1}\n'
        f'{pri7_tc2}\n'
        f'{bidi}\n'
        'PRI2COS_END\n'
        f'NVM_support_rdma:{support_rdma}\n'
        f'NVM_performance_profile:{perf}\n'
        f'NVM_pcie_relaxed_ordering:{pcie_ro}\n'
        f'NIC_END:{nic_idx}\n'
    )


_THOR2_CONFIG = {
    'enabled': True,
    'nic_indices': [3],
    'qos': {
        'prio_map': '0:0 1:0 2:0 3:1 4:0 5:0 6:0 7:2',
        'tc_bandwidth': '50% 50% 0%',
        'tsa_map': '0:ets 1:ets 2:strict',
        'pfc_enabled': '3',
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


class TestCheckMellanoxRdmaQos(unittest.TestCase):
    def test_always_skipped(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': '', 'node2': ''}
        result = check_mellanox_rdma_qos(orch, {})
        self.assertEqual(result['node1']['status'], 'SKIPPED')
        self.assertEqual(result['node1']['vendor'], 'mellanox')


class TestCheckThor2RdmaQos(unittest.TestCase):
    def _make_phandle(self, output):
        orch = MagicMock()
        orch.exec.return_value = {'node1': output}
        return orch

    def test_not_thor2_skipped(self):
        phandle = self._make_phandle('VENDOR:NOT_THOR2\n')
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'SKIPPED')

    def test_no_indices_fails(self):
        phandle = self._make_phandle('INDICES:NONE\n')
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')

    def test_all_matching_pass(self):
        phandle = self._make_phandle(_make_thor2_output())
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'PASS')
        self.assertEqual(result['node1']['errors'], [])

    def test_prio_map_mismatch_fails(self):
        phandle = self._make_phandle(_make_thor2_output(prio_map='0:0 1:0 2:0 3:0 4:0 5:0 6:0 7:0'))
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('prio_map' in e for e in result['node1']['errors']))

    def test_dscp_roce_mismatch_fails(self):
        phandle = self._make_phandle(_make_thor2_output(dscp_roce='priority:0 dscp:26'))
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('dscp_roce' in e for e in result['node1']['errors']))

    def test_dscp_cnp_mismatch_fails(self):
        phandle = self._make_phandle(_make_thor2_output(dscp_cnp='priority:0 dscp:48'))
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('dscp_cnp' in e for e in result['node1']['errors']))

    def test_pri3_tc1_mismatch_fails(self):
        phandle = self._make_phandle(_make_thor2_output(pri3_tc1='3         0'))
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('pri3_tc1' in e for e in result['node1']['errors']))

    def test_bidi_optimization_missing_fails(self):
        phandle = self._make_phandle(_make_thor2_output(bidi='RoCE Bi-Di Optimization : Disabled'))
        result = check_thor2_rdma_qos(phandle, _THOR2_CONFIG)
        self.assertEqual(result['node1']['status'], 'FAIL')
        self.assertTrue(any('bidi_optimization' in e for e in result['node1']['errors']))

    def test_configured_indices_embedded_in_command(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': _make_thor2_output(nic_idx=5)}
        config = dict(_THOR2_CONFIG)
        config['nic_indices'] = [5]
        check_thor2_rdma_qos(orch, config)
        cmd = orch.exec.call_args[0][0]
        self.assertIn('niccli -i "$IDX"', cmd)
        self.assertIn('5', cmd)

    def test_uses_index_not_pci(self):
        orch = MagicMock()
        orch.exec.return_value = {'node1': _make_thor2_output()}
        check_thor2_rdma_qos(orch, _THOR2_CONFIG)
        cmd = orch.exec.call_args[0][0]
        self.assertIn('niccli -i "$IDX"', cmd)
        self.assertNotIn('--dev', cmd)


if __name__ == '__main__':
    unittest.main()
