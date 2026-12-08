'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import unittest
from unittest.mock import MagicMock, patch

from _pytest.outcomes import Failed

from cvs.lib import globals
from cvs.tests.platform import host_configs_cvs as suite


def _link(iface, speed='400000'):
    return f'{iface} speed={speed} operstate=up flags=0x1003\n'


def _orch(outputs):
    orch = MagicMock()
    orch.hosts = list(outputs)
    orch.all.exec.return_value = outputs
    return orch


SESSION_START_EPOCHS = {'n1': '1790000000\n', 'n2': '1790000000\n'}


def _journal_entry(message, priority='3', facility='0'):
    return json.dumps(
        {
            'MESSAGE': message,
            'PRIORITY': priority,
            'SYSLOG_FACILITY': facility,
            '__REALTIME_TIMESTAMP': '1790000001000000',
        }
    )


RING_GFX_TIMEOUT = _journal_entry('amdgpu 0000:05:00.0: amdgpu: [drm] *ERROR* ring gfx timeout')
FATAL_GPU_INIT = _journal_entry('amdgpu: Fatal error during GPU init', priority='4', facility='1')
JOURNAL_DENIED = 'CVS_CMD_DENIED sudo: a password is required'
JOURNAL_NOTICE = 'No journal files were opened due to insufficient permissions.'


class TestCheckDmesgDriverErrors(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def _run(self, outputs, start_epochs=SESSION_START_EPOCHS):
        orch = _orch(outputs)
        host_res_dict = {}
        suite.test_check_dmesg_driver_errors(orch, {}, host_res_dict, {}, None, start_epochs)
        return orch

    def test_journal_read_is_bounded_by_session_start_and_tries_without_sudo_first(self):
        orch = self._run({'n1': '\n', 'n2': '\n'})
        orch.all.exec.assert_called_once()
        self.assertIs(orch.all.exec.call_args.kwargs['print_console'], False)
        command = orch.all.exec.call_args.args[0]
        self.assertIn('journalctl -k -o json --no-pager --all --since @1790000000', command)
        self.assertIn('journalctl -k -o json --no-pager -n 1 | grep -q .', command)
        self.assertLess(command.index('journalctl -k'), command.index('sudo -n journalctl -k'))
        self.assertNotIn('dmesg', command)

    def test_kernel_ring_timeout_in_journal_fails(self):
        with self.assertRaises(Failed):
            self._run({'n1': RING_GFX_TIMEOUT + '\n', 'n2': '\n'})
        self.assertTrue(any('n1' in message for message in globals.error_list))

    def test_journal_fatal_error_after_session_start_fails(self):
        with self.assertRaises(Failed):
            self._run({'n1': FATAL_GPU_INIT + '\n', 'n2': '\n'})
        self.assertTrue(any('n1' in message for message in globals.error_list))

    def test_node_without_journal_access_is_reported_as_denied(self):
        with self.assertRaises(Failed):
            self._run({'n1': JOURNAL_DENIED + '\n', 'n2': '\n'})
        self.assertTrue(any('could not run on node n1' in message for message in globals.error_list))
        self.assertFalse(any('n2' in message for message in globals.error_list))

    def test_journalctl_notice_before_a_successful_read_is_not_a_denial(self):
        self._run({'n1': JOURNAL_NOTICE + '\n', 'n2': '\n'})
        self.assertEqual(globals.error_list, [])

    def test_missing_start_time_fails_without_reading_the_log(self):
        orch = _orch({'n1': '\n', 'n2': '\n'})
        with self.assertRaises(Failed):
            suite.test_check_dmesg_driver_errors(orch, {}, {}, {}, None, {'n1': 'garbage\n'})
        orch.all.exec.assert_not_called()
        self.assertTrue(any('start time' in message for message in globals.error_list))


class TestCheckBeNicLinkSpeed(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def _run(self, orch, config):
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_check_be_nic_link_speed(orch, config, host_res_dict, {}, None)
        return host_res_dict['groups']['nic_link']['nodes'], str(ctx.exception)

    def test_invalid_speed_records_fail_for_every_node(self):
        orch = _orch({'n1': '', 'n2': ''})
        nodes, failure = self._run(orch, {'nic_link_speed': '400G'})
        self.assertIn('nic_link_speed must be a positive integer', failure)
        self.assertEqual({node: record['status'] for node, record in nodes.items()}, {'n1': 'fail', 'n2': 'fail'})
        self.assertEqual(nodes['n1']['items_summary'], 'config error')
        orch.all.exec.assert_not_called()

    def test_auto_detect_fails_node_with_fewer_nics(self):
        orch = _orch({'n1': _link('eth0') + _link('eth1'), 'n2': _link('eth0')})
        detected = {'n1': ['eth0', 'eth1'], 'n2': ['eth0']}
        with patch.object(suite.linux_utils, 'get_backend_nic_dict', return_value=detected) as backend:
            nodes, failure = self._run(orch, {'nic_link_interfaces': [], 'backend_nic_count': '2'})
        self.assertEqual(nodes['n1']['status'], 'pass')
        self.assertEqual(nodes['n2']['status'], 'fail')
        self.assertIn('1 backend NIC(s) detected on node n2, expected 2', failure)
        backend.assert_called_once_with(orch.all, exclude_management=True)
        orch.all.exec.assert_called_once()

    def test_uniform_shortfall_fails_every_node(self):
        orch = _orch({'n1': _link('eth0'), 'n2': _link('eth0')})
        with patch.object(suite.linux_utils, 'get_backend_nic_dict', return_value={'n1': ['eth0'], 'n2': ['eth0']}):
            nodes, _ = self._run(orch, {'nic_link_interfaces': [], 'backend_nic_count': '2'})
        self.assertEqual([nodes[node]['status'] for node in ('n1', 'n2')], ['fail', 'fail'])

    def test_missing_count_fails_before_exec(self):
        orch = _orch({'n1': '', 'n2': ''})
        with patch.object(suite.linux_utils, 'get_backend_nic_dict') as backend:
            nodes, _ = self._run(orch, {'nic_link_interfaces': []})
        for record in nodes.values():
            self.assertEqual(record['items_summary'], 'config error')
            self.assertEqual(record['items'][0]['name'], 'backend_nic_count')
        orch.all.exec.assert_not_called()
        backend.assert_not_called()

    def test_count_and_interface_list_mismatch_fails_before_exec(self):
        orch = _orch({'n1': '', 'n2': ''})
        nodes, _ = self._run(orch, {'nic_link_interfaces': ['eth0'], 'backend_nic_count': '2'})
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()

    def test_configured_interfaces_skip_count_comparison(self):
        orch = _orch({'n1': _link('eth0'), 'n2': _link('eth0') + _link('eth1', '200000')})
        suite.test_check_be_nic_link_speed(orch, {'nic_link_interfaces': ['eth0']}, {}, {}, None)
        self.assertEqual(globals.error_list, [])


class TestCheckGpuPcieSpeedWidth(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def test_fails_when_no_tool_reports_a_bus_map(self):
        orch = _orch({'n1': '[]', 'n2': '[]'})
        config = {'gpu_pcie_speed': '32', 'gpu_pcie_width': '16'}
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_check_gpu_pcie_speed_width(orch, config, host_res_dict, {}, None)
        self.assertIn('No GPU PCIe bus ids reported', str(ctx.exception))
        orch.all.exec_cmd_list.assert_not_called()
        nodes = host_res_dict['groups']['gpu_pcie']['nodes']
        self.assertEqual(set(nodes), {'n1', 'n2'})
        for record in nodes.values():
            self.assertEqual(record['status'], 'fail')
            self.assertEqual(record['items_summary'], 'config error')

    def test_passes_when_link_matches_expected_speed_and_width(self):
        orch = _orch({'n1': '{"card0": {"PCI Bus": "0000:05:00.0"}}'})
        orch.all.exec_cmd_list.return_value = {'n1': 'LnkSta: Speed 32GT/s, Width x16'}
        config = {'gpu_pcie_speed': '32', 'gpu_pcie_width': '16'}
        suite.test_check_gpu_pcie_speed_width(orch, config, {}, {}, None)
        self.assertEqual(globals.error_list, [])

    def test_fails_when_link_is_downgraded(self):
        orch = _orch({'n1': '{"card0": {"PCI Bus": "0000:05:00.0"}}'})
        orch.all.exec_cmd_list.return_value = {'n1': 'LnkSta: Speed 16GT/s (downgraded), Width x16'}
        config = {'gpu_pcie_speed': '32', 'gpu_pcie_width': '16'}
        with self.assertRaises(Failed):
            suite.test_check_gpu_pcie_speed_width(orch, config, {}, {}, None)
        self.assertTrue(any('downgrade' in message for message in globals.error_list))


class TestCheckBeNicPcieSpeedWidth(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def test_maps_nics_in_every_link_state(self):
        orch = MagicMock()
        orch.all.exec_cmd_list.return_value = {'n1': 'LnkSta: Speed 32GT/s, Width x16'}
        mapping = {'n1': {'card0': {'gpu_bdf': '0001:05:00.0', 'nic_bdf': '0001:06:00.0'}}}
        config = {'nic_pcie_speed': '32', 'nic_pcie_width': '16'}
        with patch.object(suite.linux_utils, 'get_gpu_nic_mapping_dict', return_value=mapping) as nic_map:
            suite.test_check_be_nic_pcie_speed_width(orch, config, {}, {}, None)
        nic_map.assert_called_once_with(orch.all, use_sudo=False, active_only=False)
        self.assertIn('0001:06:00.0', orch.all.exec_cmd_list.call_args.args[0][0])
        self.assertEqual(globals.error_list, [])


def _orch_fw_kmod(fw_out, kmod_out):
    '''Orchestrator whose exec returns fw output on the first call, kmod on the second.

    test_check_ifoe_sw_details runs the firmware command then the kmod command.
    '''
    orch = MagicMock()
    orch.hosts = list(fw_out)
    orch.all.exec.side_effect = [fw_out, kmod_out]
    return orch


def _fw_json(version):
    '''One-device ``afmctl show device --json`` payload with the given firmware version.'''
    return json.dumps(
        {'device': [{'bdf': '0001:01:00.1', 'spec': {'accelerator_id': '0'}, 'status': {'firmware_version': version}}]}
    )


class TestCheckIfoeSwDetails(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def test_issues_both_commands(self):
        orch = _orch_fw_kmod({'n1': _fw_json('0.14.15')}, {'n1': 'version:        1.0.0\n'})
        suite.test_check_ifoe_sw_details(orch, {}, {}, {}, None)
        fw_cmd, kmod_cmd = (call.args[0] for call in orch.all.exec.call_args_list)
        self.assertIn('afmctl', fw_cmd)
        # JSON output, parsed by the shared AFM parser (shared with ibperf discovery).
        self.assertIn('show device --json', fw_cmd)
        self.assertIn('modinfo', kmod_cmd)
        # Both gated on the loaded module; firmware routed through the denial marker.
        self.assertIn('/sys/module/ifoe', fw_cmd)
        self.assertIn('/sys/module/ifoe', kmod_cmd)
        self.assertIn('CVS_CMD_DENIED', fw_cmd)
        # afmctl resolved to an absolute path (shared build_afmctl_command) so sudo's
        # secure_path cannot drop a tool on the user PATH but outside secure_path.
        # Both the MI4XX /usr/sbin layout and the /opt install path are probed.
        self.assertIn('command -v afmctl', fw_cmd)
        self.assertIn('sudo -n "$_cvs_afmctl"', fw_cmd)
        self.assertIn('/usr/sbin/afmctl', fw_cmd)
        self.assertIn('/opt/amd/afm/bin/afmctl', fw_cmd)
        self.assertIn('command -v modinfo', kmod_cmd)
        self.assertIn('/usr/sbin/modinfo', kmod_cmd)
        # An unresolved reader on a loaded-module node is a read failure, not the
        # absent-module sentinel that would record NA.
        self.assertIn('CVS_IFOE_READER_MISSING', fw_cmd)
        self.assertIn('CVS_IFOE_READER_MISSING', kmod_cmd)
        self.assertEqual(globals.error_list, [])

    def test_both_rows_pass(self):
        orch = _orch_fw_kmod({'n1': _fw_json('0.14.15')}, {'n1': 'version:        1.0.0\n'})
        host_res_dict = {}
        suite.test_check_ifoe_sw_details(orch, {}, host_res_dict, {}, None)
        self.assertEqual(host_res_dict['groups']['ifoe_fw']['nodes']['n1']['status'], 'pass')
        self.assertEqual(host_res_dict['groups']['ifoe_kmod']['nodes']['n1']['status'], 'pass')
        self.assertEqual(globals.error_list, [])

    def test_absent_node_records_na_for_both(self):
        orch = _orch_fw_kmod({'n1': 'CVS_IFOE_ABSENT\n'}, {'n1': 'CVS_IFOE_ABSENT\n'})
        host_res_dict = {}
        suite.test_check_ifoe_sw_details(orch, {}, host_res_dict, {}, None)
        self.assertEqual(host_res_dict['groups']['ifoe_fw']['nodes']['n1']['status'], 'na')
        self.assertEqual(host_res_dict['groups']['ifoe_kmod']['nodes']['n1']['status'], 'na')
        self.assertEqual(globals.error_list, [])

    def test_denied_firmware_fails_as_denial(self):
        orch = _orch_fw_kmod({'n1': 'CVS_CMD_DENIED sudo: a password is required\n'}, {'n1': 'version:        1.0.0\n'})
        host_res_dict = {}
        with self.assertRaises(Failed):
            suite.test_check_ifoe_sw_details(orch, {}, host_res_dict, {}, None)
        node = host_res_dict['groups']['ifoe_fw']['nodes']['n1']
        self.assertEqual(node['status'], 'fail')
        self.assertEqual(node['items_summary'], 'denied')

    def test_firmware_failure_still_records_kmod_row(self):
        # A firmware mismatch must not stop the kmod row from being captured.
        orch = _orch_fw_kmod({'n1': _fw_json('0.14.15')}, {'n1': 'version:        1.0.0\n'})
        config = {'ifoe_fw_version': '0.14.16'}
        host_res_dict = {}
        with self.assertRaises(Failed):
            suite.test_check_ifoe_sw_details(orch, config, host_res_dict, {}, None)
        self.assertEqual(host_res_dict['groups']['ifoe_fw']['nodes']['n1']['status'], 'fail')
        self.assertEqual(host_res_dict['groups']['ifoe_kmod']['nodes']['n1']['status'], 'pass')
        self.assertTrue(any('n1' in message for message in globals.error_list))

    def test_kmod_mismatch_fails(self):
        orch = _orch_fw_kmod({'n1': _fw_json('0.14.15')}, {'n1': 'version:        1.0.0\n'})
        config = {'ifoe_kmod_version': '2.0.0'}
        host_res_dict = {}
        with self.assertRaises(Failed):
            suite.test_check_ifoe_sw_details(orch, config, host_res_dict, {}, None)
        self.assertEqual(host_res_dict['groups']['ifoe_kmod']['nodes']['n1']['status'], 'fail')
        self.assertTrue(any('n1' in message for message in globals.error_list))


if __name__ == '__main__':
    unittest.main()
