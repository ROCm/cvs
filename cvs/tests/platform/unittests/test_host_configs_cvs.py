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
from pathlib import Path
from unittest.mock import MagicMock, patch

from _pytest.outcomes import Failed, Skipped

from cvs.lib import globals
from cvs.lib.utils.placeholders import is_placeholder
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


_TUNED_CMDLINE = (
    'BOOT_IMAGE=/vmlinuz root=/dev/sda1 ro pci=realloc=off,bfsort iommu=pt numa_balancing=disable '
    'modprobe.blacklist=amdgpu intel_iommu=on'
)


def _kernel_probe(cmdline=_TUNED_CMDLINE):
    return f'CMDLINE={cmdline}\nCPU_VENDOR=GenuineIntel\nNUMA_BALANCING=0\nAMDGPU_INITSTATE=live\n'


_OS_PROBE = 'CPUIDLE_DRIVER=none\n'
_ENV_PROBE = (
    'ENV_LINE=/etc/environment:1:HIP_FORCE_DEV_KERNARG=1\n'
    'ENV_LINE=/etc/environment:2:HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0\n'
    'ENV_SESSION=HIP_FORCE_DEV_KERNARG:set:1\n'
    'ENV_SESSION=HSA_OVERRIDE_CPU_AFFINITY_DEBUG:set:0\n'
)


_EXTRAS_PROBE = (
    'BAR=card1:200:200\nATOMIC=0000:23:00.0|AtomicOpsCtl: ReqEn+\nLIMITS_USER=a\nLIMITS_GROUPS=a\n'
    'LIMITS_LINE=/etc/security/limits.conf:* - memlock unlimited\n'
    'LIMITS_LINE=/etc/security/limits.conf:* - nofile 2000000\n'
    'RDMA_MOD=ib_core:1\nRDMA_MOD=ib_uverbs:1\nRDMA_MOD=rdma_ucm:1\nRDMA_MOD=rdma_cm:1\nRDMA_DEVICES=2\nCWSR=0\n'
)


def _readiness_config(section, **settings):
    return {section: settings}


class TestHostReadinessTests(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def _run(self, orch, config, test=None):
        host_res_dict = {}
        test = test or suite.test_host_kernel_params
        return host_res_dict, lambda: test(orch, config, host_res_dict, {}, None)

    def test_every_documented_test_exists_with_the_suite_signature(self):
        for name in (
            'test_gpu_idle_state',
            'test_host_kernel_params',
            'test_host_os_tuning',
            'test_host_persistent_env',
            'test_host_inventory',
            'test_host_platform_extras',
        ):
            self.assertEqual(
                getattr(suite, name).__code__.co_varnames[:5],
                ('orch', 'config_dict', 'host_res_dict', 'cluster_dict', 'lifecycle'),
            )

    def test_missing_section_skips_and_records_every_node_as_not_applicable(self):
        orch = _orch({'n1': '', 'n2': ''})
        host_res_dict, run = self._run(orch, {})
        with self.assertRaises(Skipped) as ctx:
            run()
        self.assertEqual(str(ctx.exception), 'kernel_params is not configured')
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual({node: record['status'] for node, record in nodes.items()}, {'n1': 'na', 'n2': 'na'})
        self.assertEqual(nodes['n1']['items_summary'], 'kernel_params is not configured')
        orch.all.exec.assert_not_called()

    def test_disabled_section_skips_the_test(self):
        config = {'kernel_params': {'enabled': False}}
        orch = _orch({'n1': ''})
        with self.assertRaises(Skipped) as ctx:
            suite.test_host_kernel_params(orch, config, {}, {}, None)
        self.assertEqual(str(ctx.exception), 'kernel_params is disabled')
        orch.all.exec.assert_not_called()

    def test_null_section_fails_instead_of_skipping(self):
        orch = _orch({'n1': '', 'n2': ''})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, {'kernel_params': None}, host_res_dict, {}, None)
        self.assertIn('kernel_params must be an object', str(ctx.exception))
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()

    def test_malformed_section_fails_and_names_the_key(self):
        config = {'kernel_params': {'requird': []}}
        orch = _orch({'n1': '', 'n2': ''})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, config, host_res_dict, {}, None)
        self.assertIn('Invalid kernel_params: requird: Extra inputs are not permitted', str(ctx.exception))
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()

    def test_tuned_nodes_pass_and_the_probe_goes_through_orch_all(self):
        orch = _orch({'n1': _kernel_probe(), 'n2': _kernel_probe()})
        host_res_dict = {}
        suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), host_res_dict, {}, None)
        orch.all.exec.assert_called_once()
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual({node: record['status'] for node, record in nodes.items()}, {'n1': 'pass', 'n2': 'pass'})
        self.assertEqual(globals.error_list, [])

    def test_failure_names_the_failed_nodes_and_leaves_the_others_passing(self):
        untuned = _kernel_probe(cmdline=_TUNED_CMDLINE.replace('iommu=pt ', ''))
        orch = _orch({'n1': _kernel_probe(), 'n2': untuned, 'n3': _kernel_probe(), 'n4': untuned})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), host_res_dict, {}, None)
        self.assertIn('Check failed on 2 node(s): n2, n4', str(ctx.exception))
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual([nodes[node]['status'] for node in ('n1', 'n2', 'n3', 'n4')], ['pass', 'fail', 'pass', 'fail'])
        self.assertEqual(nodes['n2']['items_summary'], 'Kernel parameter iommu=pt is not set (found: absent)')
        self.assertEqual(
            nodes['n2']['items'],
            [
                {
                    'name': 'host_kernel_params',
                    'status': 'fail',
                    'message': 'Kernel parameter iommu=pt is not set (found: absent)',
                }
            ],
        )

    def test_warn_mode_keeps_the_row_green_and_carries_the_warning(self):
        untuned = _kernel_probe(cmdline=_TUNED_CMDLINE.replace('iommu=pt ', ''))
        orch = _orch({'n1': untuned})
        host_res_dict = {}
        suite.test_host_kernel_params(
            orch, _readiness_config('kernel_params', on_mismatch='warn'), host_res_dict, {}, None
        )
        record = host_res_dict['groups']['host_kernel_params']['nodes']['n1']
        self.assertEqual(record['status'], 'pass')
        self.assertEqual(record['items_summary'], 'warning: Kernel parameter iommu=pt is not set (found: absent)')

    def test_findings_are_logged_per_node_with_the_check_label(self):
        orch = _orch({'n1': _kernel_probe(cmdline=_TUNED_CMDLINE.replace('iommu=pt ', ''))})
        with self.assertLogs(suite.log, level='INFO') as logs:
            with self.assertRaises(Failed):
                suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), {}, {}, None)
        text = '\n'.join(logs.output)
        self.assertIn('Node n1 Host Kernel Parameters: Kernel parameter iommu=pt is not set (found: absent)', text)
        self.assertIn('Host Kernel Parameters results: 0/1 nodes pass', text)

    def test_the_count_line_mentions_warnings(self):
        orch = _orch({'n1': _kernel_probe(cmdline=_TUNED_CMDLINE + ' iommu=off iommu=pt'), 'n2': _kernel_probe()})
        with self.assertLogs(suite.log, level='INFO') as logs:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), {}, {}, None)
        self.assertIn('Host Kernel Parameters results: 2/2 nodes pass (1 with warnings)', '\n'.join(logs.output))

    def test_unreachable_node_fails_and_the_rest_finish(self):
        orch = _orch({'n1': _kernel_probe(), 'n2': 'ABORT: Host Unreachable Error'})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), host_res_dict, {}, None)
        self.assertIn('Check failed on 1 node(s): n2', str(ctx.exception))
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual((nodes['n1']['status'], nodes['n2']['status']), ('pass', 'fail'))
        self.assertEqual(nodes['n2']['items_summary'], 'Node n2 is unreachable')

    def test_timed_out_node_fails_and_the_rest_finish(self):
        orch = _orch({'n1': _kernel_probe(), 'n2': _kernel_probe() + 'ABORT: Timeout Error in Host: n2\n'})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), host_res_dict, {}, None)
        self.assertIn('Check failed on 1 node(s): n2', str(ctx.exception))
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual((nodes['n1']['status'], nodes['n2']['status']), ('pass', 'fail'))
        self.assertIn('probe timed out', nodes['n2']['items_summary'])

    def test_no_output_from_any_node_fails(self):
        orch = _orch({})
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), {}, {}, None)
        self.assertIn('Host Kernel Parameters: no node returned output', str(ctx.exception))

    def test_a_misspelt_section_name_skips_the_test_and_says_it_is_not_configured(self):
        orch = _orch({'n1': _kernel_probe()})
        with self.assertRaises(Skipped) as ctx:
            suite.test_host_kernel_params(orch, {'kernal_params': {}}, {}, {}, None)
        self.assertEqual(str(ctx.exception), 'kernel_params is not configured')
        orch.all.exec.assert_not_called()

    def test_pci_realloc_that_disagrees_with_the_required_token_fails_naming_both_fields(self):
        orch = _orch({'n1': _kernel_probe(), 'n2': _kernel_probe()})
        host_res_dict = {}
        config = {'pci_realloc': 'on', 'kernel_params': {}}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, config, host_res_dict, {}, None)
        self.assertIn(
            'host.pci_realloc is "on" but kernel_params requires pci=realloc=off; set both to the same value',
            str(ctx.exception),
        )
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()

    def test_pci_realloc_that_agrees_with_the_required_token_runs_the_check(self):
        orch = _orch({'n1': _kernel_probe()})
        suite.test_host_kernel_params(orch, {'pci_realloc': 'off', 'kernel_params': {}}, {}, {}, None)
        orch.all.exec.assert_called_once()

    def test_pci_realloc_on_is_accepted_when_the_section_requires_on(self):
        orch = _orch({'n1': _kernel_probe(cmdline=_TUNED_CMDLINE.replace('realloc=off', 'realloc=on'))})
        config = {'pci_realloc': 'on', 'kernel_params': {'required': ['pci=realloc=on']}}
        suite.test_host_kernel_params(orch, config, {}, {}, None)
        orch.all.exec.assert_called_once()

    def test_stage_time_is_recorded_under_the_check_id(self):
        lifecycle = MagicMock()
        orch = _orch({'n1': _kernel_probe()})
        suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), {}, {}, lifecycle)
        self.assertEqual(lifecycle.record.call_args.args[0], 'host_kernel_params')

    def test_cluster_name_reaches_the_deck_meta(self):
        orch = _orch({'n1': _kernel_probe()})
        host_res_dict = {}
        suite.test_host_kernel_params(
            orch, _readiness_config('kernel_params'), host_res_dict, {'cluster_name': 'helios'}, None
        )
        self.assertEqual(host_res_dict['_meta']['cluster'], 'helios')

    def test_every_other_check_runs_from_its_own_section(self):
        idle = (
            'SAMPLE_BEGIN=1\n{"gpu_data": [{"gpu": 0, "usage": {"gfx_activity": {"value": 0}, "umc_activity": {"value": 0}}, '
            '"mem_usage": {"total_vram": {"value": 100}, "used_vram": {"value": 0}}, "temperature": {"hotspot": {"value": 30}}}]}\n'
            'SAMPLE_END=1\nPROCESS_BEGIN=\n[]\nPROCESS_END=\n'
        )
        cases = (
            (suite.test_gpu_idle_state, 'idle_state', idle, 'gpu_idle_state'),
            (suite.test_host_os_tuning, 'os_tuning', _OS_PROBE, 'host_os_tuning'),
            (suite.test_host_persistent_env, 'env', _ENV_PROBE, 'host_persistent_env'),
            (suite.test_host_platform_extras, 'platform_extras', _EXTRAS_PROBE, 'host_platform_extras'),
        )
        for test, section, output, group in cases:
            host_res_dict = {}
            with patch('cvs.lib.platform.host_env.is_managed_compute', return_value=False):
                test(_orch({'n1': output}), _readiness_config(section), host_res_dict, {}, None)
            self.assertEqual(host_res_dict['groups'][group]['nodes']['n1']['status'], 'pass', group)

    def test_a_missing_section_skips_only_its_own_test(self):
        config = {'os_tuning': {'enabled': False}, 'env': {}}
        with self.assertRaises(Skipped) as ctx:
            suite.test_host_os_tuning(_orch({'n1': _OS_PROBE}), config, {}, {}, None)
        self.assertEqual(str(ctx.exception), 'os_tuning is disabled')
        with self.assertRaises(Skipped) as ctx:
            suite.test_host_kernel_params(_orch({'n1': _kernel_probe()}), config, {}, {}, None)
        self.assertEqual(str(ctx.exception), 'kernel_params is not configured')
        with patch('cvs.lib.platform.host_env.is_managed_compute', return_value=False):
            suite.test_host_persistent_env(_orch({'n1': _ENV_PROBE}), config, {}, {}, None)

    def test_a_malformed_section_fails_only_its_own_test_and_names_the_key(self):
        config = {'env': {'optional': {'HIP_FORCE_DEV_KERNARG': '1'}}, 'os_tuning': {}}
        host_res_dict = {}
        orch = _orch({'n1': _ENV_PROBE, 'n2': _ENV_PROBE})
        with self.assertRaises(Failed) as ctx:
            suite.test_host_persistent_env(orch, config, host_res_dict, {}, None)
        self.assertIn('Invalid env', str(ctx.exception))
        self.assertIn('HIP_FORCE_DEV_KERNARG cannot be in both required and optional', str(ctx.exception))
        nodes = host_res_dict['groups']['host_persistent_env']['nodes']
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()
        suite.test_host_os_tuning(_orch({'n1': _OS_PROBE}), config, {}, {}, None)

    def test_env_session_check_is_skipped_under_managed_compute(self):
        orch = _orch({'n1': _ENV_PROBE})
        with patch('cvs.lib.platform.host_env.is_managed_compute', return_value=True):
            suite.test_host_persistent_env(orch, _readiness_config('env'), {}, {}, None)
        self.assertNotIn('printenv', orch.all.exec.call_args.args[0])

    def test_an_untuned_cpu_fails_os_tuning_and_a_warn_setting_keeps_it_green(self):
        untuned = 'CPUIDLE_DRIVER=intel_idle\nIDLE_DISABLE=/sys/devices/system/cpu/cpu0/cpuidle/state2/disable:0\n'
        with self.assertRaises(Failed) as ctx:
            suite.test_host_os_tuning(_orch({'n1': untuned}), _readiness_config('os_tuning'), {}, {}, None)
        self.assertIn('Check failed on 1 node(s): n1', str(ctx.exception))
        host_res_dict = {}
        suite.test_host_os_tuning(
            _orch({'n1': untuned}), _readiness_config('os_tuning', on_mismatch='warn'), host_res_dict, {}, None
        )
        record = host_res_dict['groups']['host_os_tuning']['nodes']['n1']
        self.assertEqual(record['status'], 'pass')
        self.assertIn('CPU idle state 2 is enabled', record['items_summary'])

    def test_a_refused_sudo_fails_platform_extras_and_names_lspci(self):
        denied = _EXTRAS_PROBE.replace(
            'ATOMIC=0000:23:00.0|AtomicOpsCtl: ReqEn+\n', 'CVS_CMD_DENIED sudo -n lspci -vvv -s 23:00.0: password\n'
        )
        host_res_dict = {}
        with self.assertRaises(Failed):
            suite.test_host_platform_extras(
                _orch({'n1': denied}), _readiness_config('platform_extras'), host_res_dict, {}, None
            )
        summary = host_res_dict['groups']['host_platform_extras']['nodes']['n1']['items_summary']
        self.assertIn('sudo -n lspci was refused', summary)
        suite.test_host_platform_extras(
            _orch({'n1': denied}), _readiness_config('platform_extras', atomic_ops=False), {}, {}, None
        )


class TestProfileScopedDrift(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def _outputs(self):
        extra = _TUNED_CMDLINE + ' nosmt'
        return {
            'n1': _kernel_probe() + 'PRODUCT_NAME=Helios 8x\n',
            'n2': _kernel_probe() + 'PRODUCT_NAME=Helios 8x\n',
            'n3': _kernel_probe(extra) + 'PRODUCT_NAME=Helios 4x\n',
        }

    def _run(self, config):
        host_res_dict = {}
        suite.test_host_kernel_params(_orch(self._outputs()), config, host_res_dict, {}, None)
        return host_res_dict['groups']['host_kernel_params']['nodes']

    def test_without_profiles_every_node_is_one_drift_group(self):
        nodes = self._run(_readiness_config('kernel_params'))
        self.assertIn('nosmt', nodes['n3']['items_summary'])

    def test_with_profiles_a_node_is_compared_only_with_its_own_profile(self):
        config = {
            'kernel_params': {},
            'inventory': {
                'enabled': False,
                'sku_profiles': [
                    {'name': 'eight', 'dmi_product_name': 'Helios 8x'},
                    {'name': 'four', 'dmi_product_name': 'Helios 4x'},
                ],
            },
        }
        nodes = self._run(config)
        self.assertEqual({node: record['status'] for node, record in nodes.items()}, dict.fromkeys(nodes, 'pass'))
        self.assertEqual([record['items_summary'] for record in nodes.values()], [''] * 3)

    def test_a_malformed_inventory_section_does_not_stop_the_drift_check(self):
        config = {'kernel_params': {}, 'inventory': {'sku_profiles': [{'nodes': ['n1']}]}}
        self.assertIn('nosmt', self._run(config)['n3']['items_summary'])


def _inventory_probe():
    return (
        'PRODUCT_NAME=Helios 8x\nLSCPU=Socket(s): 2\nLSCPU=Core(s) per socket: 64\nMEM_TOTAL_KB=1048576\n'
        'BLK=NAME="nvme0n1" SIZE="3840000000000" TRAN="nvme" TYPE="disk" MODEL="m"\n'
    )


class TestHostInventoryTest(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def test_inventory_json_is_written_and_named_on_the_deck_cell(self):
        orch = _orch({'n1': _inventory_probe()})
        host_res_dict = {}
        with tempfile.TemporaryDirectory() as root:
            export = os.path.join(root, 'host_inventory_20260101_000000')
            config = _readiness_config(
                'inventory', default_profile='gpu', sku_profiles=[{'name': 'gpu', 'cpu_sockets': 2}]
            )
            with patch.object(suite, '_inventory_export_dir', return_value=export):
                suite.test_host_inventory(orch, config, host_res_dict, {}, None)
            self.assertTrue(os.path.exists(os.path.join(export, 'n1.json')))
            self.assertTrue(os.path.exists(os.path.join(export, 'host_inventory.json')))
            record = host_res_dict['groups']['host_inventory']['nodes']['n1']
            self.assertEqual((record['status'], record['items_summary']), ('pass', export))

    def test_export_json_false_writes_nothing_and_does_not_look_up_the_run_directory(self):
        host_res_dict = {}
        config = _readiness_config('inventory', export_json=False)
        with patch.object(suite, '_inventory_export_dir') as export_dir:
            suite.test_host_inventory(_orch({'n1': _inventory_probe()}), config, host_res_dict, {}, None)
        export_dir.assert_not_called()
        record = host_res_dict['groups']['host_inventory']['nodes']['n1']
        self.assertEqual(record['items_summary'], 'warning: No SKU profiles configured; inventory recorded only')

    def test_no_profiles_is_a_warning_on_the_cell(self):
        host_res_dict = {}
        with patch.object(suite, '_inventory_export_dir', return_value=None):
            suite.test_host_inventory(
                _orch({'n1': _inventory_probe()}), _readiness_config('inventory'), host_res_dict, {}, None
            )
        record = host_res_dict['groups']['host_inventory']['nodes']['n1']
        self.assertEqual(record['status'], 'pass')
        self.assertEqual(record['items_summary'], 'warning: No SKU profiles configured; inventory recorded only')

    def test_profile_mismatch_fails_the_node(self):
        config = _readiness_config('inventory', default_profile='gpu', sku_profiles=[{'name': 'gpu', 'cpu_sockets': 1}])
        host_res_dict = {}
        with patch.object(suite, '_inventory_export_dir', return_value=None):
            with self.assertRaises(Failed) as ctx:
                suite.test_host_inventory(_orch({'n1': _inventory_probe()}), config, host_res_dict, {}, None)
        self.assertIn('Check failed on 1 node(s): n1', str(ctx.exception))
        self.assertEqual(
            host_res_dict['groups']['host_inventory']['nodes']['n1']['items_summary'],
            'CPU sockets is 2, expected 1 (profile gpu)',
        )

    def test_backend_nics_come_from_the_host_config(self):
        probe = _inventory_probe() + 'NIC=eno1|up|25000|bnxt|0|0|1\nNIC=eno2|up|25000|bnxt|0|0|1\n'
        config = {
            'nic_link_interfaces': ['eno1'],
            'inventory': {'default_profile': 'gpu', 'sku_profiles': [{'name': 'gpu', 'frontend_nic_count': 1}]},
        }
        host_res_dict = {}
        with patch.object(suite, '_inventory_export_dir', return_value=None):
            suite.test_host_inventory(_orch({'n1': probe}), config, host_res_dict, {}, None)
        self.assertEqual(host_res_dict['groups']['host_inventory']['nodes']['n1']['status'], 'pass')
        del config['nic_link_interfaces']
        with patch.object(suite, '_inventory_export_dir', return_value=None):
            with self.assertRaises(Failed):
                suite.test_host_inventory(_orch({'n1': probe}), config, {}, {}, None)

    def test_profile_config_error_names_the_problem(self):
        config = _readiness_config('inventory', sku_profiles=[{'name': 'a'}, {'name': 'a'}])
        with self.assertRaises(Failed) as ctx:
            suite.test_host_inventory(_orch({'n1': ''}), config, {}, {}, None)
        self.assertIn('sku_profiles has duplicate profile name(s): a', str(ctx.exception))

    def test_export_directory_is_inside_the_run_directory(self):
        layout = MagicMock()
        layout.run_dir = Path('/ws/cvs_runs/job-1')
        with patch('cvs.core.run_layout.RunLayout.get', return_value=layout):
            directory = suite._inventory_export_dir()
        self.assertRegex(directory, r'^/ws/cvs_runs/job-1/host_inventory_\d{8}_\d{6}$')

    def test_unresolvable_run_layout_means_no_export_and_no_failure(self):
        with patch('cvs.core.run_layout.RunLayout.get', side_effect=RuntimeError('no workspace')):
            self.assertIsNone(suite._inventory_export_dir())


class TestShippedHostConfigSources(unittest.TestCase):
    """Each value the shipped host_config.json asks the user to fill says where to read it."""

    @staticmethod
    def _host():
        path = Path(__file__).resolve().parents[3] / 'input/config_file/platform/host_config.json'
        with path.open(encoding='utf-8') as stream:
            return json.load(stream)['host']

    def test_every_field_to_fill_names_where_to_read_it(self):
        host = self._host()
        missing = [
            key
            for key, value in host.items()
            if not key.startswith('_')
            and not isinstance(value, dict)
            and (is_placeholder(value) or (isinstance(value, list) and any(is_placeholder(v) for v in value)))
            and f'_source_{key}' not in host
        ]
        self.assertEqual(missing, [])

    def test_fw_dict_names_where_to_read_it(self):
        fw_dict = self._host()['fw_dict']
        self.assertIn('amd-smi firmware', fw_dict['_comment'])
        self.assertTrue(any(is_placeholder(v) for k, v in fw_dict.items() if not k.startswith('_')))


if __name__ == '__main__':
    unittest.main()
