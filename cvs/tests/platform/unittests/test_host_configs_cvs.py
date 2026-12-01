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
from cvs.tests.platform import host_configs_cvs as suite


def _link(iface, speed='400000'):
    return f'{iface} speed={speed} operstate=up flags=0x1003\n'


def _orch(outputs):
    orch = MagicMock()
    orch.hosts = list(outputs)
    orch.all.exec.return_value = outputs
    return orch


class TestCheckDmesgDriverErrors(unittest.TestCase):
    def setUp(self):
        globals.error_list = []

    def test_dmesg_reads_disable_console_echo(self):
        orch = _orch({'n1': '\n', 'n2': '\n'})
        suite.test_check_dmesg_driver_errors(orch, {}, None, {}, None)
        orch.all.exec.assert_called_once()
        self.assertIs(orch.all.exec.call_args.kwargs['print_console'], False)
        self.assertIn('--time-format iso -x', orch.all.exec.call_args.args[0])

    def test_dmesg_driver_error_fails(self):
        line = 'kern  :err   : 2026-09-30T16:38:51,000000+00:00 amdgpu 0000:05:00.0: amdgpu: [drm] *ERROR* ring gfx timeout'
        orch = _orch({'n1': line + '\n', 'n2': '\n'})
        host_res_dict = {}
        with self.assertRaises(Failed):
            suite.test_check_dmesg_driver_errors(orch, {}, host_res_dict, {}, None)
        self.assertTrue(any('n1' in message for message in globals.error_list))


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


def _kernel_probe(cmdline=_TUNED_CMDLINE, product='Helios 8x'):
    return (
        f'CMDLINE={cmdline}\nCPU_VENDOR=GenuineIntel\nNUMA_BALANCING=0\nAMDGPU_INITSTATE=live\nPRODUCT_NAME={product}\n'
    )


def _readiness_config(section, **settings):
    return {'host_readiness': {section: settings}}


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

    def test_missing_host_readiness_skips_and_records_every_node_as_not_applicable(self):
        orch = _orch({'n1': '', 'n2': ''})
        host_res_dict, run = self._run(orch, {})
        with self.assertRaises(Skipped) as ctx:
            run()
        self.assertEqual(str(ctx.exception), 'host_readiness is not configured')
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual({node: record['status'] for node, record in nodes.items()}, {'n1': 'na', 'n2': 'na'})
        self.assertEqual(nodes['n1']['items_summary'], 'host_readiness is not configured')
        orch.all.exec.assert_not_called()

    def test_disabled_section_skips_only_that_test(self):
        config = {'host_readiness': {'kernel_params': {'enabled': False}, 'os_tuning': {}}}
        orch = _orch({'n1': ''})
        with self.assertRaises(Skipped) as ctx:
            suite.test_host_kernel_params(orch, config, {}, {}, None)
        self.assertEqual(str(ctx.exception), 'host_readiness.kernel_params is disabled')
        orch.all.exec.return_value = {'n1': 'CPUIDLE_DRIVER=none\nCMDLINE=ro\n'}
        suite.test_host_os_tuning(orch, config, {}, {}, None)

    def test_malformed_section_fails_only_that_test_and_names_the_key(self):
        config = {'host_readiness': {'kernel_params': {'requird': []}, 'os_tuning': {}}}
        orch = _orch({'n1': 'CPUIDLE_DRIVER=none\n', 'n2': 'CPUIDLE_DRIVER=none\n'})
        host_res_dict = {}
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, config, host_res_dict, {}, None)
        self.assertIn(
            'Invalid host_readiness.kernel_params: requird: Extra inputs are not permitted', str(ctx.exception)
        )
        nodes = host_res_dict['groups']['host_kernel_params']['nodes']
        self.assertEqual([record['items_summary'] for record in nodes.values()], ['config error'] * 2)
        orch.all.exec.assert_not_called()
        suite.test_host_os_tuning(orch, config, {}, {}, None)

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

    def test_no_output_from_any_node_fails(self):
        orch = _orch({})
        with self.assertRaises(Failed) as ctx:
            suite.test_host_kernel_params(orch, _readiness_config('kernel_params'), {}, {}, None)
        self.assertIn('Host Kernel Parameters: no node returned output', str(ctx.exception))

    def test_unknown_section_is_reported_and_ignored(self):
        config = {'host_readiness': {'kernel_params': {}, 'kernal_params': {}}}
        orch = _orch({'n1': _kernel_probe()})
        with self.assertLogs(suite.log, level='WARNING') as logs:
            suite.test_host_kernel_params(orch, config, {}, {}, None)
        self.assertIn('unknown section(s) that are ignored: kernal_params', '\n'.join(logs.output))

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

    def test_other_checks_run_with_their_own_sections(self):
        idle = (
            'SAMPLE_BEGIN=1\n{"gpu_data": [{"gpu": 0, "usage": {"gfx_activity": {"value": 0}, "umc_activity": {"value": 0}}, '
            '"mem_usage": {"total_vram": {"value": 100}, "used_vram": {"value": 0}}, "temperature": {"hotspot": {"value": 30}}}]}\n'
            'SAMPLE_END=1\nPROCESS_BEGIN=\n[]\nPROCESS_END=\n'
        )
        cases = (
            (suite.test_gpu_idle_state, 'idle_state', idle, 'gpu_idle_state'),
            (suite.test_host_os_tuning, 'os_tuning', 'CPUIDLE_DRIVER=none\n', 'host_os_tuning'),
            (
                suite.test_host_persistent_env,
                'env',
                'ENV_LINE=/etc/environment:1:HIP_FORCE_DEV_KERNARG=1\nENV_LINE=/etc/environment:2:HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0\n'
                'ENV_SESSION=HIP_FORCE_DEV_KERNARG:set:1\nENV_SESSION=HSA_OVERRIDE_CPU_AFFINITY_DEBUG:set:0\n',
                'host_persistent_env',
            ),
            (
                suite.test_host_platform_extras,
                'platform_extras',
                'BAR=card1:200:200\nATOMIC=0000:23:00.0|AtomicOpsCtl: ReqEn+\nLIMITS_USER=a\nLIMITS_GROUPS=a\n'
                'LIMITS_LINE=/etc/security/limits.conf:* - memlock unlimited\nLIMITS_LINE=/etc/security/limits.conf:* - nofile 2000000\n'
                'RDMA_MOD=ib_core:1\nRDMA_MOD=ib_uverbs:1\nRDMA_MOD=rdma_ucm:1\nRDMA_MOD=rdma_cm:1\nRDMA_DEVICES=2\nCWSR=0\n',
                'host_platform_extras',
            ),
        )
        for test, section, output, group in cases:
            host_res_dict = {}
            with patch('cvs.lib.preflight.host_env.is_managed_compute', return_value=False):
                test(_orch({'n1': output}), _readiness_config(section), host_res_dict, {}, None)
            self.assertEqual(host_res_dict['groups'][group]['nodes']['n1']['status'], 'pass', group)

    def test_env_session_check_is_skipped_under_managed_compute(self):
        output = 'ENV_LINE=/etc/environment:1:HIP_FORCE_DEV_KERNARG=1\nENV_LINE=/etc/environment:2:HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0\n'
        orch = _orch({'n1': output})
        with patch('cvs.lib.preflight.host_env.is_managed_compute', return_value=True):
            suite.test_host_persistent_env(orch, _readiness_config('env'), {}, {}, None)
        self.assertNotIn('printenv', orch.all.exec.call_args.args[0])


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


if __name__ == '__main__':
    unittest.main()
