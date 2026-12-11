import json
import re
import unittest

from cvs.lib import host_facts

NODE = '10.0.0.11'
NODE_ADDRESS = '10.1.0.11'

OS_RELEASE = 'NAME="Ubuntu"\nVERSION="24.04.1 LTS (Noble Numbat)"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\n'
AMD_SMI_VERSION = (
    'AMDSMI Tool: 26.0.0+1a2b3c | AMDSMI Library version: 26.0.0 | ROCm version: 7.0.2 | amdgpu version: 6.14.14\n'
)
LSMEM = 'RANGE  SIZE  STATE REMOVABLE BLOCK\nMemory block size:       2G\nTotal online memory:     3T\nTotal offline memory:    0B\n'
LSPCI = (
    '05:00.0 Processing accelerators: Advanced Micro Devices, Inc. [AMD/ATI] Device 74a5\n'
    '15:00.0 Processing accelerators: Advanced Micro Devices, Inc. [AMD/ATI] Device 74a5\n'
)
ASIC = (
    'GPU: 0\n    ASIC:\n        MARKET_NAME: AMD Instinct MI325X\n        VENDOR_ID: 0x1002\n'
    'GPU: 1\n    ASIC:\n        MARKET_NAME: AMD Instinct MI325X\n'
)
GPU_BUS = json.dumps({'card0': {'PCI Bus': '0000:05:00.0'}, 'card1': {'PCI Bus': '0000:15:00.0'}})
GPU_LINKS = '/sys/bus/pci/devices/0000:05:00.0|32.0 GT/s PCIe|16\n/sys/bus/pci/devices/0000:15:00.0|32.0 GT/s PCIe|16\n'
LSHW = (
    'Bus info          Device     Class      Description\n'
    '==================================================\n'
    'pci@0000:01:00.0  eno0       network    BCM57416 NetXtreme-E 10G RDMA Ethernet Controller\n'
    'pci@0000:21:00.0  tw-eth0    network    BCM57608 NetXtreme-E 400G RDMA Ethernet Controller\n'
    'pci@0000:31:00.0  tw-eth1    network    BCM57608 NetXtreme-E 400G RDMA Ethernet Controller\n'
)
RDMA_NETDEVS = 'eno0\ntw-eth0\ntw-eth1\n'
MANAGEMENT = 'mgmt eno0\n'
RDMA_LINK = (
    'link bnxt_re0/1 state ACTIVE physical_state LINK_UP netdev eno0\n'
    'link rdma0/1 state ACTIVE physical_state LINK_UP netdev tw-eth0\n'
    'link rdma1/1 state ACTIVE physical_state LINK_UP netdev tw-eth1\n'
)
NIC_LINKS = '/sys/class/net/tw-eth0/device|32.0 GT/s PCIe|16\n/sys/class/net/tw-eth1/device|32.0 GT/s PCIe|16\n'
NIC_SPEEDS = 'tw-eth0 speed=400000 operstate=up flags=0x1003\ntw-eth1 speed=400000 operstate=up flags=0x1003\n'
IPV4_GID = '0000:0000:0000:0000:0000:ffff:c000:0201'
GID_TABLE = (
    'GIDENT|rdma0|1|fe80:0000:0000:0000:0000:0000:0000:0001|RoCE v2|Ethernet\n'
    f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\n'
    f'GIDENT|rdma1|3|{IPV4_GID}|RoCE v2|Ethernet\n'
)
IP_ADDR = (
    '1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever\n'
    '2: eno0    inet 10.1.0.11/22 brd 10.1.3.255 scope global eno0\\       valid_lft forever\n'
    '4: docker0    inet 172.17.0.1/16 brd 172.17.255.255 scope global docker0\\       valid_lft forever\n'
)
CMDLINE = 'BOOT_IMAGE=/vmlinuz-6.8.0-60-generic root=UUID=abc ro pci=realloc=off iommu=pt\n'
FIRMWARE = json.dumps(
    [
        {
            'gpu': 0,
            'fw_list': [
                {'fw_id': 'CP_MEC1', 'fw_version': '32945'},
                {'fw_id': 'PSP_SOSDRV', 'fw_version': '00.36.02.56'},
            ],
        },
        {
            'gpu': 1,
            'fw_list': [
                {'fw_id': 'CP_MEC1', 'fw_version': '32945'},
                {'fw_id': 'PSP_SOSDRV', 'fw_version': '00.36.02.57'},
            ],
        },
    ]
)

# Ordered: the first needle found in a command decides its output.
HEALTHY_NODE = [
    ('/etc/os-release', OS_RELEASE),
    ('uname -r', '6.8.0-60-generic\n'),
    ('amd-smi version', AMD_SMI_VERSION),
    ('bios_version', '20171212\n'),
    ('lsmem', LSMEM),
    ('accelerators', LSPCI),
    ('static --asic', ASIC),
    ('--showbus', GPU_BUS),
    ('/sys/bus/pci/devices/', GPU_LINKS),
    ('lshw', LSHW),
    ('/device/net/', RDMA_NETDEVS),
    ('SSH_CONNECTION', MANAGEMENT),
    ('command -v rdma', RDMA_LINK),
    ('/sys/class/net/tw-eth0/device', NIC_LINKS),
    ('operstate', NIC_SPEEDS),
    ('GIDENT', GID_TABLE),
    ('-o -4 addr show', IP_ADDR),
    ('/proc/cmdline', CMDLINE),
    ('/opt/rocm/bin ]', '/opt/rocm\n'),
    ('firmware --json', FIRMWARE),
    ('/sys/module/ifoe', 'CVS_IFOE_ABSENT\n'),
]


class FakeHandle:
    """An exec handle for one node that answers each command from captured output.

    An exception given as the output is raised instead, like a command that times out.
    """

    def __init__(self, outputs, node=NODE):
        self.outputs = outputs
        self.node = node
        self.calls = []

    def exec(self, cmd, timeout=None, print_console=True, **kwargs):
        self.calls.append(cmd)
        for needle, output in self.outputs:
            if needle in cmd:
                if isinstance(output, Exception):
                    raise output
                return {self.node: output}
        return {self.node: ''}


def reader_for(outputs=None):
    handle = FakeHandle(HEALTHY_NODE if outputs is None else outputs)
    return host_facts.FactReader(handle, NODE, node_address=NODE_ADDRESS), handle


def replaced(needle, output):
    """HEALTHY_NODE with one command's output replaced (failure output, a different node)."""
    return [(n, output if n == needle else o) for n, o in HEALTHY_NODE]


class TestFactReader(unittest.TestCase):
    def test_runs_each_command_once(self):
        reader, handle = reader_for()
        reader.run('uname -r')
        reader.run('uname -r')
        self.assertEqual(handle.calls, ['uname -r'])

    def test_shared_reading_computed_once(self):
        reader, _ = reader_for()
        calls = []
        self.assertEqual(reader.shared('x', lambda r: calls.append(1) or 'v'), 'v')
        self.assertEqual(reader.shared('x', lambda r: calls.append(1) or 'w'), 'v')
        self.assertEqual(calls, [1])

    def test_shared_failure_is_kept(self):
        reader, _ = reader_for()
        calls = []

        def failing(_reader):
            calls.append(1)
            raise TimeoutError('amd-smi timed out')

        for _ in range(2):
            with self.assertRaisesRegex(TimeoutError, 'amd-smi timed out'):
                reader.shared('x', failing)
        self.assertEqual(calls, [1])

    def test_for_node_picks_the_node_or_the_only_entry(self):
        reader, _ = reader_for()
        self.assertEqual(reader.for_node({NODE: 1, 'other': 2}), 1)
        self.assertEqual(reader.for_node({'alias': 3}), 3)
        self.assertIsNone(reader.for_node({'a': 1, 'b': 2}))


class TestHostProbes(unittest.TestCase):
    def test_healthy_node(self):
        reader, _ = reader_for()
        expected = {
            'os_version': ['Ubuntu 24.04.1 LTS'],
            'kernel_version': ['6.8.0-60-generic'],
            'rocm_version': ['7.0.2'],
            'expected_rocm_version': ['7.0.2'],
            'bios_version': ['20171212'],
            'online_memory': ['3T'],
            'gpu_name': ['MI325X'],
            'gpu_count': ['2'],
            'gpu_pcie_speed': ['32'],
            'gpu_pcie_width': ['16'],
            'rocm_dir': ['/opt/rocm'],
            'rvs.path': ['/opt/rocm'],
            'ifoe_fw_version': [],
            'ifoe_kmod_version': [],
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(host_facts.detect(reader, key), value)

    def test_unreadable_outputs_give_no_candidates(self):
        failures = {
            'os_version': ('/etc/os-release', 'cat: /etc/os-release: No such file or directory\n'),
            'kernel_version': ('uname -r', ''),
            'rocm_version': ('amd-smi version', 'bash: amd-smi: command not found\n'),
            'bios_version': ('bios_version', ''),
            'online_memory': ('lsmem', 'lsmem: failed to read\n'),
            'gpu_name': ('static --asic', ''),
            'gpu_count': ('accelerators', ''),
            'gpu_pcie_speed': ('--showbus', '[]'),
            'rocm_dir': ('/opt/rocm/bin ]', ''),
        }
        for key, (needle, output) in failures.items():
            with self.subTest(key=key):
                reader, _ = reader_for(replaced(needle, output))
                self.assertEqual(host_facts.detect(reader, key), [])

    def test_differing_gpus_give_several_candidates(self):
        links = (
            '/sys/bus/pci/devices/0000:05:00.0|32.0 GT/s PCIe|16\n/sys/bus/pci/devices/0000:15:00.0|16.0 GT/s PCIe|16\n'
        )
        reader, _ = reader_for(replaced('/sys/bus/pci/devices/', links))
        self.assertEqual(host_facts.detect(reader, 'gpu_pcie_speed'), ['32', '16'])
        self.assertEqual(host_facts.detect(reader, 'gpu_pcie_width'), ['16'])

    def test_one_unreadable_gpu_link_gives_no_value(self):
        links = '/sys/bus/pci/devices/0000:05:00.0|32.0 GT/s PCIe|16\n/sys/bus/pci/devices/0000:15:00.0||\n'
        reader, _ = reader_for(replaced('/sys/bus/pci/devices/', links))
        self.assertEqual(host_facts.detect(reader, 'gpu_pcie_speed'), [])
        self.assertEqual(host_facts.detect(reader, 'gpu_pcie_width'), [])

    def test_firmware_per_id(self):
        reader, _ = reader_for()
        self.assertEqual(host_facts.detect(reader, 'fw_dict.CP_MEC1'), ['32945'])
        self.assertEqual(host_facts.detect(reader, 'fw_dict.PSP_SOSDRV'), ['00.36.02.56', '00.36.02.57'])
        self.assertEqual(host_facts.detect(reader, 'fw_dict.VCN'), [])

    def test_firmware_id_missing_on_one_gpu_gives_no_value(self):
        gpus = json.loads(FIRMWARE)
        gpus[1]['fw_list'] = [{'fw_id': 'CP_MEC1', 'fw_version': '32945'}]
        reader, _ = reader_for(replaced('firmware --json', json.dumps(gpus)))
        self.assertEqual(host_facts.detect(reader, 'fw_dict.CP_MEC1'), ['32945'])
        self.assertEqual(host_facts.detect(reader, 'fw_dict.PSP_SOSDRV'), [])

    def test_firmware_read_failure_is_an_error_not_a_missing_id(self):
        reader, _ = reader_for(replaced('firmware --json', 'amd-smi: error: unable to open device\n'))
        with self.assertRaisesRegex(RuntimeError, 'amd-smi firmware gave no GPU entries'):
            host_facts.detect(reader, 'fw_dict.CP_MEC1')

    def test_no_gpu_reading_counts_as_complete_when_lspci_lists_none(self):
        reader, _ = reader_for(replaced('accelerators', ''))
        for key in ('gpu_name', 'gpu_pcie_speed', 'fw_dict.CP_MEC1'):
            with self.subTest(key=key):
                self.assertEqual(host_facts.detect(reader, key), [])

    def test_a_missing_pcie_row_gives_no_value(self):
        for needle, key in (
            ('/sys/bus/pci/devices/', 'gpu_pcie_speed'),
            ('/sys/class/net/tw-eth0/device', 'nic_pcie_speed'),
        ):
            with self.subTest(key=key):
                one_row = dict(HEALTHY_NODE)[needle].splitlines()[0] + '\n'
                reader, _ = reader_for(replaced(needle, one_row))
                self.assertEqual(host_facts.detect(reader, key), [])

    def test_gpu_missing_from_amd_smi_gives_no_value(self):
        lspci = LSPCI + '25:00.0 Processing accelerators: Advanced Micro Devices, Inc. [AMD/ATI] Device 74a5\n'
        reader, _ = reader_for(replaced('accelerators', lspci))
        self.assertEqual(host_facts.detect(reader, 'gpu_count'), ['3'])
        for key in ('gpu_name', 'gpu_pcie_speed', 'gpu_pcie_width', 'fw_dict.CP_MEC1'):
            with self.subTest(key=key):
                self.assertEqual(host_facts.detect(reader, key), [])

    def test_partitioned_gpus_are_still_read(self):
        reader, _ = reader_for(
            replaced('static --asic', ASIC + ASIC.replace('GPU: 0', 'GPU: 2').replace('GPU: 1', 'GPU: 3'))
        )
        self.assertEqual(host_facts.detect(reader, 'gpu_name'), ['MI325X'])

    def test_firmware_command_failure_is_not_retried_per_id(self):
        reader, handle = reader_for(replaced('firmware --json', TimeoutError('amd-smi timed out')))
        for key in ('fw_dict.CP_MEC1', 'fw_dict.PSP_SOSDRV'):
            with self.assertRaises(TimeoutError):
                host_facts.detect(reader, key)
        self.assertEqual(len([cmd for cmd in handle.calls if 'firmware --json' in cmd]), 1)

    def test_firmware_read_once_and_without_sudo_by_default(self):
        reader, handle = reader_for()
        host_facts.detect(reader, 'fw_dict.CP_MEC1')
        host_facts.detect(reader, 'fw_dict.PSP_SOSDRV')
        firmware_calls = [cmd for cmd in handle.calls if 'firmware --json' in cmd]
        self.assertEqual(len(firmware_calls), 1)
        self.assertFalse(firmware_calls[0].startswith('sudo '))

    def test_no_command_resets_counters_or_uses_sudo(self):
        reader, handle = reader_for()
        for key in host_facts.PROBES:
            host_facts.detect(reader, key)
        host_facts.detect(reader, 'fw_dict.CP_MEC1')
        self.assertFalse([cmd for cmd in handle.calls if 'amd-smi metric' in cmd or cmd.strip().endswith('amd-smi')])
        prompting = [cmd for cmd in handle.calls if re.search(r'(^|[\s;(])sudo\s+(?!-n\b)', cmd)]
        self.assertEqual(prompting, [])

    def test_ifoe_versions_on_an_ifoe_node(self):
        devices = [
            {'bdf': f'000{n}:01:00.1', 'status': {'firmware_version': '0.14.15', 'lib_version': '0.1.0'}}
            for n in (1, 2)
        ]
        reader, _ = reader_for(
            [
                ('show device --json', json.dumps({'device': devices})),
                ('modinfo', 'version:        1.0.0\nsrcversion:     ABC\n'),
            ]
        )
        self.assertEqual(host_facts.detect(reader, 'ifoe_fw_version'), ['0.14.15'])
        self.assertEqual(host_facts.detect(reader, 'ifoe_kmod_version'), ['1.0.0'])

    def test_ifoe_device_without_a_version_gives_no_value(self):
        devices = [
            {'bdf': '0001:01:00.1', 'status': {'firmware_version': '0.14.15'}},
            {'bdf': '0002:01:00.1', 'status': {}},
        ]
        reader, _ = reader_for([('show device --json', json.dumps({'device': devices}))])
        self.assertEqual(host_facts.detect(reader, 'ifoe_fw_version'), [])

    def test_ifoe_denied_or_missing_reader_gives_no_candidates(self):
        for output in ('CVS_CMD_DENIED sudo: a password is required\n', 'CVS_IFOE_READER_MISSING\n'):
            with self.subTest(output=output):
                reader, _ = reader_for([('/sys/module/ifoe', output)])
                self.assertEqual(host_facts.detect(reader, 'ifoe_fw_version'), [])
                self.assertEqual(host_facts.detect(reader, 'ifoe_kmod_version'), [])


class TestNetworkProbes(unittest.TestCase):
    def test_backend_nics_leave_out_management(self):
        reader, _ = reader_for()
        self.assertEqual(host_facts.detect(reader, 'nic_link_interfaces'), [['tw-eth0', 'tw-eth1']])
        self.assertEqual(host_facts.detect(reader, 'backend_nic_count'), ['2'])
        self.assertEqual(host_facts.detect(reader, 'nic_pcie_speed'), ['32'])
        self.assertEqual(host_facts.detect(reader, 'nic_pcie_width'), ['16'])
        self.assertEqual(host_facts.detect(reader, 'nic_link_speed'), ['400000'])

    def test_rdma_devices_follow_the_backend_nics(self):
        reader, _ = reader_for()
        self.assertEqual(
            host_facts.detect(reader, 'preflight.connectivity_check.rdma.interfaces'), [['rdma0', 'rdma1']]
        )
        self.assertEqual(host_facts.detect(reader, 'NCCL_IB_HCA'), ['rdma0,rdma1'])
        self.assertEqual(host_facts.detect(reader, 'MORI_RDMA_DEVICES'), ['rdma0,rdma1'])
        self.assertEqual(host_facts.detect(reader, 'expected_nic_count'), ['2'])

    def test_tied_nic_models_give_two_candidates(self):
        tied_lshw = (
            'pci@0000:21:00.0  tw-eth0    network    BCM57608 400G RDMA Ethernet Controller\n'
            'pci@0000:31:00.0  tw-eth1    network    CX7 400G RDMA Ethernet Controller\n'
        )
        reader, _ = reader_for(replaced('lshw', tied_lshw))
        self.assertEqual(host_facts.detect(reader, 'nic_link_interfaces'), [['tw-eth0'], ['tw-eth1']])
        self.assertEqual(host_facts.detect(reader, 'NCCL_IB_HCA'), ['rdma0', 'rdma1'])
        self.assertEqual(host_facts.detect(reader, 'backend_nic_count'), ['1'])

    def test_gid_index_is_found_per_candidate_list(self):
        tied_lshw = (
            'pci@0000:21:00.0  tw-eth0    network    BCM57608 400G RDMA Ethernet Controller\n'
            'pci@0000:31:00.0  tw-eth1    network    CX7 400G RDMA Ethernet Controller\n'
        )
        table = f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\nGIDENT|rdma1|5|{IPV4_GID}|RoCE v2|Ethernet\n'
        outputs = [(n, tied_lshw if n == 'lshw' else table if n == 'GIDENT' else o) for n, o in HEALTHY_NODE]
        reader, _ = reader_for(outputs)
        self.assertEqual(host_facts.detect(reader, 'NCCL_IB_GID_INDEX'), ['3', '5'])

    def test_backend_nic_without_an_rdma_device_is_an_error(self):
        rdma_link = RDMA_LINK.replace('link rdma1/1 state ACTIVE physical_state LINK_UP netdev tw-eth1\n', '')
        reader, _ = reader_for(replaced('command -v rdma', rdma_link))
        self.assertEqual(host_facts.detect(reader, 'nic_link_interfaces'), [['tw-eth0', 'tw-eth1']])
        for key in ('NCCL_IB_HCA', 'expected_nic_count', 'NCCL_IB_GID_INDEX'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'tw-eth1 to no RDMA device'):
                host_facts.detect(reader, key)

    def test_a_tie_is_not_settled_by_a_missing_mapping(self):
        tied_lshw = (
            'pci@0000:21:00.0  tw-eth0    network    BCM57608 400G RDMA Ethernet Controller\n'
            'pci@0000:31:00.0  tw-eth1    network    CX7 400G RDMA Ethernet Controller\n'
        )
        rdma_link = RDMA_LINK.replace('link rdma1/1 state ACTIVE physical_state LINK_UP netdev tw-eth1\n', '')
        outputs = [
            (n, tied_lshw if n == 'lshw' else rdma_link if n == 'command -v rdma' else o) for n, o in HEALTHY_NODE
        ]
        reader, _ = reader_for(outputs)
        with self.assertRaisesRegex(ValueError, 'tw-eth1'):
            host_facts.detect(reader, 'NCCL_IB_HCA')

    def test_rdma_netdev_that_lshw_does_not_list_is_an_error(self):
        reader, _ = reader_for(replaced('lshw', LSHW.replace(LSHW.splitlines()[-1] + '\n', '')))
        for key in ('nic_link_interfaces', 'NCCL_IB_HCA', 'nic_link_speed'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'lshw does not list RDMA netdevs tw-eth1'):
                host_facts.detect(reader, key)

    def test_one_unreadable_nic_speed_gives_no_value(self):
        speeds = 'tw-eth0 speed=400000 operstate=up flags=0x1003\ntw-eth1 speed=-1 operstate=down flags=0x1002\n'
        reader, _ = reader_for(replaced('operstate', speeds))
        self.assertEqual(host_facts.detect(reader, 'nic_link_speed'), [])

    def test_no_rdma_nics(self):
        reader, _ = reader_for(replaced('/device/net/', ''))
        for key in ('nic_link_interfaces', 'NCCL_IB_HCA', 'NCCL_IB_GID_INDEX', 'nic_link_speed', 'nic_pcie_speed'):
            with self.subTest(key=key):
                self.assertEqual(host_facts.detect(reader, key), [])

    def test_gid_index_common_to_every_backend_device(self):
        reader, _ = reader_for()
        self.assertEqual(host_facts.detect(reader, 'NCCL_IB_GID_INDEX'), ['3'])

    def test_gid_index_without_a_common_index(self):
        table = f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\nGIDENT|rdma1|5|{IPV4_GID}|RoCE v2|Ethernet\n'
        reader, _ = reader_for(replaced('GIDENT', table))
        self.assertEqual(host_facts.detect(reader, 'gid_index'), [])

    def test_gid_index_with_a_device_the_read_dropped_is_an_error(self):
        reader, _ = reader_for(replaced('GIDENT', f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\n'))
        with self.assertRaisesRegex(ValueError, 'GID table read returned no entries for rdma1'):
            host_facts.detect(reader, 'gid_index')

    def test_gid_index_with_a_device_without_a_usable_gid_is_an_error(self):
        table = (
            f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\n'
            'GIDENT|rdma1|1|fe80:0000:0000:0000:0000:0000:0000:0001|RoCE v2|Ethernet\n'
        )
        reader, _ = reader_for(replaced('GIDENT', table))
        with self.assertRaisesRegex(
            ValueError, r'NIC rdma1: no RoCE v2 GID with an IPv4-mapped address \(found: idx=1'
        ):
            host_facts.detect(reader, 'gid_index')

    def test_a_dropped_device_never_leaves_another_list_looking_certain(self):
        tied_lshw = (
            'pci@0000:21:00.0  tw-eth0    network    BCM57608 400G RDMA Ethernet Controller\n'
            'pci@0000:31:00.0  tw-eth1    network    CX7 400G RDMA Ethernet Controller\n'
        )
        table = f'GIDENT|rdma0|3|{IPV4_GID}|RoCE v2|Ethernet\n'
        outputs = [(n, tied_lshw if n == 'lshw' else table if n == 'GIDENT' else o) for n, o in HEALTHY_NODE]
        reader, _ = reader_for(outputs)
        with self.assertRaisesRegex(ValueError, 'rdma1'):
            host_facts.detect(reader, 'NCCL_IB_GID_INDEX')

    def test_socket_interface_owns_the_node_address(self):
        reader, _ = reader_for()
        self.assertEqual(host_facts.detect(reader, 'NCCL_SOCKET_IFNAME'), ['eno0'])

    def test_socket_interface_candidates_when_the_address_is_elsewhere(self):
        ip_addr = IP_ADDR + '5: ens3    inet 192.168.10.5/24 scope global ens3\\       valid_lft forever\n'
        reader, _ = reader_for(replaced('-o -4 addr show', ip_addr))
        reader.node_address = '172.30.0.9'
        self.assertEqual(host_facts.detect(reader, 'GLOO_SOCKET_IFNAME'), ['eno0', 'ens3'])


class TestParsers(unittest.TestCase):
    def test_parse_pcie_links(self):
        output = 'a|32.0 GT/s PCIe|16\nb|2.5 GT/s PCIe|8\nc||\ngarbage\n'
        self.assertEqual(host_facts.parse_pcie_links(output), [('32', '16'), ('2.5', '8'), (None, None)])

    def test_parse_ipv4_addresses(self):
        self.assertEqual(
            host_facts.parse_ipv4_addresses(IP_ADDR),
            [('lo', '127.0.0.1', 'host'), ('eno0', '10.1.0.11', 'global'), ('docker0', '172.17.0.1', 'global')],
        )

    def test_has_probe(self):
        self.assertTrue(host_facts.has_probe('os_version'))
        self.assertTrue(host_facts.has_probe('fw_dict.CP_MEC1'))
        self.assertFalse(host_facts.has_probe('image'))


class TestLocalHandle(unittest.TestCase):
    def test_output_is_keyed_by_node_stdout_then_stderr(self):
        handle = host_facts.LocalHandle('n1')
        self.assertEqual(handle.exec("printf 'a\\tb\\n'; echo err >&2", timeout=10), {'n1': 'a   b\nerr\n'})

    def test_failure_and_detailed(self):
        handle = host_facts.LocalHandle('n1')
        self.assertEqual(
            handle.exec('echo no; exit 3', timeout=10, detailed=True), {'n1': {'output': 'no\n', 'exit_code': 3}}
        )

    def test_timeout_is_marked_as_over_ssh(self):
        out = host_facts.LocalHandle('n1').exec('echo started; sleep 5', timeout=0.5)['n1']
        self.assertIn('ABORT: Timeout Error in Host: n1', out)

    def test_a_reader_runs_probes_through_it(self):
        reader = host_facts.FactReader(host_facts.LocalHandle('n1'), 'n1')
        self.assertEqual(reader.run('echo 6.4.1'), '6.4.1\n')


if __name__ == '__main__':
    unittest.main()
