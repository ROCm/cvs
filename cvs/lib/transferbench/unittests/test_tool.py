"""Unit tests for shared TransferBench tooling."""

import unittest
from unittest.mock import MagicMock, patch

from cvs.lib.transferbench import tool


class TestCpuDeviceCount(unittest.TestCase):
    def test_mems_allowed_list_helios_r(self):
        self.assertEqual(tool.parse_cpu_device_count('0-1'), 2)

    def test_numeric_and_int(self):
        self.assertEqual(tool.parse_cpu_device_count(2), 2)
        self.assertEqual(tool.parse_cpu_device_count('2'), 2)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            tool.count_linux_id_list('')


class TestMovedCommands(unittest.TestCase):
    def test_command_exports_num_cpu_devices_inside_sudo(self):
        cmd = tool.build_transferbench_command(
            '/opt/amdtools/transferbench',
            '/opt/rocm',
            'p2p',
            {'NUM_CPU_DEVICES': '2'},
            sudo_prefix='sudo -n ',
        )
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        self.assertIn('NUM_CPU_DEVICES', cmd)
        self.assertIn('TransferBench p2p', cmd)
        self.assertIn('LD_LIBRARY_PATH', cmd)

    def test_command_omits_sudo_when_prefix_empty(self):
        cmd = tool.build_transferbench_command(
            '/opt/amdtools/transferbench',
            '/opt/rocm',
            'p2p',
            {'NUM_CPU_DEVICES': '2'},
        )
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertNotIn('sudo', cmd.split('bash', 1)[0])

    def test_detect_command_counts_populated_cpulists(self):
        self.assertIn('for f in /sys/devices/system/node/node*/cpulist', tool.DETECT_NUM_CPU_DEVICES_CMD)
        self.assertIn('Mems_allowed_list', tool.DETECT_NUM_CPU_DEVICES_CMD)


MI455_DPX_TOPOLOGY = """TransferBench v1.71.01
8 GPU device(s)
NIC # | Device Name | Active | PCIe Bus ID | NUMA | Closest GPU(s)
0 | ionic_0 | Yes | 1000:01:00.0 | -1 | 0,1
1 | ionic_1 | Yes | 1000:02:00.0 | -1 | 2,3
2 | ionic_2 | Yes | 1000:03:00.0 | -1 | 4,5
3 | ionic_3 | Yes | 1000:04:00.0 | -1 | 6,7
4 | bng_re0 | Yes | 0000:05:00.0 | -1 | 0

GPU | PCIe Bus
GPU 0 | 1000:10:00.0
GPU 1 | 1000:10:00.1
GPU 2 | 1000:11:00.0
GPU 3 | 1000:11:00.1
GPU 4 | 1000:12:00.0
GPU 5 | 1000:12:00.1
GPU 6 | 1000:13:00.0
GPU 7 | 1000:13:00.1
"""


class TestSharedTool(unittest.TestCase):
    def test_binary_command_matches_health_and_has_no_trailing_space(self):
        health = tool.build_transferbench_command('/tb', '/opt/rocm', 'p2p', sudo_prefix='sudo -n ')
        binary = tool.build_transferbench_binary_command(
            '/tb/TransferBench', '/opt/rocm', 'p2p', sudo_prefix='sudo -n '
        )
        self.assertEqual(health, binary)
        self.assertEqual(
            health,
            "sudo -n bash -c 'export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH && echo \"LD_LIBRARY_PATH: $LD_LIBRARY_PATH\" && /tb/TransferBench p2p'",
        )
        self.assertIn(
            '&& /tb/TransferBench\'', tool.build_transferbench_binary_command('/tb/TransferBench', '/opt/rocm')
        )

    def test_detect_num_cpu_devices(self):
        orch = MagicMock()
        for outputs, expected in [({'a': '2', 'b': '2'}, 2), ({'a': '2', 'b': '4'}, None), ({'a': 'garbage'}, None)]:
            orch.exec.return_value = outputs
            self.assertEqual(tool.detect_num_cpu_devices(orch), expected)

    def test_detect_rocm_path(self):
        orch = MagicMock()
        orch.exec.side_effect = [
            {'a': '/opt/rocm/lib/libamdhip64.so'},
        ]
        self.assertEqual(tool.detect_rocm_path(orch, '/opt/rocm'), '/opt/rocm')
        orch.exec.side_effect = [{'a': ''}, {'a': '/opt/rocm/core-7.0'}, {'a': '/opt/rocm/core-7.0/lib/libamdhip64.so'}]
        self.assertEqual(tool.detect_rocm_path(orch, '/bad'), '/opt/rocm/core-7.0')
        orch.exec.side_effect = [{'a': ''}, {'a': '/opt/rocm/lib/libamdhip64.so'}]
        self.assertEqual(tool.detect_rocm_path(orch, ''), '/opt/rocm')
        orch.exec.side_effect = [{'a': ''}, {'a': ''}]
        self.assertEqual(tool.detect_rocm_path(orch, ''), '/opt/rocm')

    def test_sudo_prefix(self):
        orch = MagicMock(orchestrator_type='container')
        self.assertEqual(tool.payload_sudo_prefix(orch), '')
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        self.assertEqual(tool.payload_sudo_prefix(orch), 'sudo -n ')

    def test_discovery(self):
        cmd = tool.build_discover_transferbench_cmd('/opt/rocm')
        self.assertLess(cmd.index('command -v TransferBench'), cmd.index('/opt/rocm/bin/TransferBench'))
        self.assertLess(cmd.index('/opt/rocm/bin/TransferBench'), cmd.index('/opt/amdtools/transferbench'))
        override = tool.build_discover_transferbench_cmd('/opt/rocm', '/tb')
        self.assertIn('c=/tb', override)
        self.assertIn('c="$c/TransferBench"', override)
        self.assertNotIn('command -v TransferBench', override)
        self.assertEqual(tool.parse_discovered_binary('x\nCVS_TB_BIN /tb/TransferBench\n'), '/tb/TransferBench')
        self.assertIsNone(tool.parse_discovered_binary('CVS_TB_BIN_NOT_FOUND'))
        self.assertIsNone(tool.parse_discovered_binary('garbage'))

    def test_installer_default_dir_is_derived_from_the_health_config(self):
        self.assertEqual(tool.installer_transferbench_dir('alice'), '/home/alice/INSTALL/TransferBench')
        self.assertIsNone(tool.installer_transferbench_dir(None))
        with patch(
            'cvs.lib.transferbench.tool.json.load',
            return_value={'transferbench': {'git_install_path': '/x/{user-id}/'}},
        ):
            self.assertEqual(tool.installer_transferbench_dir('bob'), '/x/bob/TransferBench')

    def test_discovery_searches_installer_and_rvs_dirs_in_order(self):
        dirs = tool.transferbench_search_dirs('/opt/rocm/core-7.1', '/home/alice/INSTALL/TransferBench')
        self.assertEqual(
            dirs,
            [
                '/opt/rocm/core-7.1/bin',
                '/opt/rocm/bin',
                '/home/alice/INSTALL/TransferBench',
                '/opt/amdtools/transferbench',
                '/opt/amdtools/rvs/bin',
            ],
        )
        cmd = tool.build_discover_transferbench_cmd('/opt/rocm', None, '/home/alice/INSTALL/TransferBench')
        self.assertIn('/home/alice/INSTALL/TransferBench/TransferBench', cmd)
        self.assertIn('/opt/amdtools/rvs/bin/TransferBench', cmd)
        self.assertEqual(
            tool.search_description('/opt/rocm/core-7.1', None),
            'PATH, /opt/rocm/core-7.1/bin, /opt/rocm/bin, /opt/amdtools/transferbench, /opt/amdtools/rvs/bin',
        )

    def test_parse_mi455_dpx(self):
        topo = tool.parse_topology_table(MI455_DPX_TOPOLOGY)
        self.assertEqual(topo['version'], '1.71.01')
        self.assertEqual(topo['gpu_count'], 8)
        self.assertEqual(len(topo['nics']), 5)
        self.assertEqual(topo['nics'][0]['closest_gpus'], [0, 1])
        self.assertEqual(topo['gpus'][1]['pci_bus'], '1000:10:00.1')

    def test_gpu_pci_bus_with_blank_corner_header(self):
        text = (
            "  8 GPU device(s)\n"
            " NIC | Device Name | Active | PCIe Bus ID  | NUMA | Closest GPU(s) | GID Index\n"
            "-----+-------------+--------+--------------+------+----------------+----------\n"
            " 0   | ionic_0     | Yes    | 0001:03:00.3 | -1   | 0,1            | 1\n"
            "\n"
            "        | gfx1250 | gfx1250 |\n"
            "        | GPU 00 | GPU 01 | PCIe Bus ID  | #CUs | NUMA | NIC\n"
            "--------+--------+--------+--------------+------+------+----\n"
            " GPU 00 |    N/A | XGMI-1 | 0001:04:00.0 | 96   | 0    | 0\n"
            " GPU 01 | XGMI-1 |    N/A | 0001:04:00.1 | 96   | 0    | 0\n"
        )
        topo = tool.parse_topology_table(text)
        self.assertEqual(topo['gpus'][0]['pci_bus'], '0001:04:00.0')
        self.assertEqual(topo['gpus'][1]['pci_bus'], '0001:04:00.1')
        self.assertEqual(topo['nics'][0]['closest_gpus'], [0, 1])

    def test_parser_variations(self):
        text = MI455_DPX_TOPOLOGY.replace('|', '│').replace('0,1', '0-1').replace('Yes', 'No', 1)
        topo = tool.parse_topology_table(text)
        self.assertEqual(topo['nics'][0]['closest_gpus'], [0, 1])
        self.assertFalse(topo['nics'][0]['active'])
        self.assertEqual(tool.parse_topology_table(text.replace('8 GPU device(s)', ''))['gpu_count'], 8)
        text = 'Closest GPU(s) | NUMA | Active | Device Name | PCIe Bus ID | NIC #\nN/A | -1 | Yes | ionic_0 | x | 0\n'
        self.assertEqual(tool.parse_topology_table(text)['nics'][0]['closest_gpus'], [])
        with self.assertRaises(tool.TransferBenchTopologyError):
            tool.parse_topology_table('TransferBench v1.71.01')
        self.assertEqual(tool.parse_transferbench_version('unrelated'), '')

    def test_configured_rocm_path_is_shell_quoted(self):
        orch = MagicMock()
        orch.exec.return_value = {'n1': "/opt/my rocm/lib/libamdhip64.so.6"}
        self.assertEqual(tool.detect_rocm_path(orch, "/opt/my rocm"), "/opt/my rocm")
        cmd = orch.exec.call_args_list[0].args[0]
        self.assertIn("'/opt/my rocm'", cmd.replace("'\"'\"'", "'"))
        self.assertTrue(cmd.startswith('bash -c '))
