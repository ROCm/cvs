'''Unit tests for the host inventory check: parsing, SKU profiles, drift and JSON export.'''

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cvs.lib.platform.host_inventory import (
    HostInventoryCheck,
    export_inventory,
    frontend_nics,
    nvme_devices,
    parse_block_devices,
    parse_dimms,
    parse_lscpu,
    parse_nics,
    parse_size_gb,
)
from cvs.lib.platform.host_readiness_base import parse_markers
from cvs.lib.platform.host_sku_profiles import make_group_resolver
from cvs.parsers.schemas import HostInventoryConfig

PROFILE = {
    'name': 'gpu-a',
    'nodes': [],
    'dmi_product_name': None,
    'cpu_sockets': 2,
    'min_cpu_cores': 128,
    'dimm_count': 24,
    'dimm_size_gb': 64,
    'nvme_count': 8,
    'nvme_min_size_gb': 3000,
    'frontend_nic_count': 1,
    'frontend_nic_interfaces': None,
    'min_ram_gb': 1400,
}

EDAC = '/sys/devices/system/edac/mc'


def _dmidecode(sizes):
    lines = []
    for index, size in enumerate(sizes):
        lines.append('DMI=Memory Device')
        lines.append(f'DMI=\tLocator: DIMM_{index}')
        lines.append(f'DMI=\tSize: {size}')
        lines.append('DMI=\tType: DDR5')
        lines.append('DMI=\tSpeed: 4800 MT/s')
    return lines


def _probe(
    product='Helios 8x',
    sockets=2,
    cores=64,
    mem_kb=1560 * 1048576,
    dimms=('64 GB',) * 24,
    denied=False,
    edac=(),
    nvme=((3840 * 10**9,),) * 8,
    nics=(('eno1', 'up', 25000, 'bnxt', 0, 0, 1), ('rdma0', 'up', 400000, 'ionic', 1, 0, 1)),
):
    lines = [
        f'PRODUCT_NAME={product}',
        'LSCPU=Model name:                       AMD EPYC 9754',
        f'LSCPU=Socket(s):                        {sockets}',
        f'LSCPU=Core(s) per socket:               {cores}',
        f'MEM_TOTAL_KB={mem_kb}',
    ]
    if denied:
        lines.append('CVS_CMD_DENIED sudo -n dmidecode -t 17: sudo: a password is required')
        lines += [f'EDAC={path}:{size}' for path, size in edac]
    else:
        lines += _dmidecode(list(dimms) + ['No Module Installed'])
    for index, entry in enumerate(nvme):
        lines.append(f'BLK=NAME="nvme{index}n1" SIZE="{entry[0]}" TRAN="nvme" TYPE="disk" MODEL="Micron 7450 "')
    lines.append('BLK=NAME="sda" SIZE="480000000000" TRAN="sata" TYPE="disk" MODEL="boot"')
    for nic in nics:
        lines.append('NIC=' + '|'.join(str(part) for part in nic))
    return '\n'.join(lines) + '\n'


def _check(profiles=(), default=None, **settings):
    """Build the check from schema settings; like the suite, group nodes by the profiles."""
    section = HostInventoryConfig.model_validate(
        {'sku_profiles': list(profiles), 'default_profile': default, **settings}
    )
    check = HostInventoryCheck(MagicMock(), section)
    check.validate_host_config({'nic_link_interfaces': ['rdma0']})
    check.group_of = make_group_resolver([profile.model_dump() for profile in section.sku_profiles], default)
    return check


def _evaluate(output, profiles=(PROFILE,), default='gpu-a', node='n1', **settings):
    return _check(profiles, default, **settings).evaluate_node(node, output)


class TestParsers(unittest.TestCase):
    def test_parse_size_gb(self):
        self.assertEqual(parse_size_gb('64 GB'), 64)
        self.assertEqual(parse_size_gb('65536 MB'), 64)
        self.assertEqual(parse_size_gb('1 TB'), 1024)
        self.assertIsNone(parse_size_gb('No Module Installed'))
        self.assertIsNone(parse_size_gb(None))

    def test_parse_lscpu(self):
        cpu = parse_lscpu(parse_markers(_probe(sockets=2, cores=64)))
        self.assertEqual(
            (cpu['model'], cpu['sockets'], cpu['cores_per_socket'], cpu['cores']), ('AMD EPYC 9754', 2, 64, 128)
        )

    def test_parse_lscpu_without_topology_gives_none(self):
        cpu = parse_lscpu(parse_markers('LSCPU=Model name: x\n'))
        self.assertIsNone(cpu['cores'])

    def test_dmidecode_keeps_only_populated_devices(self):
        output = _probe(dimms=('64 GB', '64 GB'))
        dimms, source = parse_dimms(parse_markers(output), output)
        self.assertEqual(source, 'dmidecode')
        self.assertEqual(
            [(dimm['locator'], dimm['size_gb'], dimm['type'], dimm['speed']) for dimm in dimms],
            [('DIMM_0', 64, 'DDR5', '4800 MT/s'), ('DIMM_1', 64, 'DDR5', '4800 MT/s')],
        )

    def test_dmidecode_with_no_memory_devices_is_readable_and_empty(self):
        output = _probe(dimms=())
        self.assertEqual(parse_dimms(parse_markers(output), output), ([], 'dmidecode'))

    def test_denied_dmidecode_falls_back_to_edac_dimm_sizes_in_mb(self):
        edac = [(f'{EDAC}/mc0/dimm{index}/size', 65536) for index in range(3)]
        output = _probe(denied=True, edac=edac)
        dimms, source = parse_dimms(parse_markers(output), output)
        self.assertEqual(source, 'edac')
        self.assertEqual([dimm['size_gb'] for dimm in dimms], [64, 64, 64])
        self.assertEqual(dimms[0]['locator'], f'{EDAC}/mc0/dimm0')

    def test_edac_rank_entries_are_not_dimms(self):
        edac = [(f'{EDAC}/mc0/rank{index}/size', 16384) for index in range(32)]
        output = _probe(denied=True, edac=edac)
        self.assertEqual(parse_dimms(parse_markers(output), output), ([], None))

    def test_edac_ignores_empty_slots(self):
        edac = [(f'{EDAC}/mc0/dimm0/size', 65536), (f'{EDAC}/mc0/dimm1/size', 0)]
        output = _probe(denied=True, edac=edac)
        self.assertEqual(len(parse_dimms(parse_markers(output), output)[0]), 1)

    def test_block_devices_and_nvme_filter(self):
        devices = parse_block_devices(parse_markers(_probe(nvme=((3840 * 10**9,),) * 2)))
        self.assertEqual([device['name'] for device in nvme_devices(devices)], ['nvme0n1', 'nvme1n1'])
        self.assertEqual(devices[0]['model'], 'Micron 7450')
        self.assertAlmostEqual(devices[0]['size_gb'], 3840)

    def test_nics_and_frontend_selection(self):
        nics = parse_nics(parse_markers(_probe()))
        self.assertEqual([nic['name'] for nic in nics], ['eno1', 'rdma0'])
        self.assertEqual([nic['name'] for nic in frontend_nics(nics, ['rdma0'])], ['eno1'])

    def test_a_listed_backend_interface_is_excluded_and_others_are_frontend(self):
        nics = parse_nics(parse_markers(_probe(nics=(('a', 'up', 1, 'x', 0, 0, 1), ('b', 'up', 1, 'x', 1, 0, 1)))))
        self.assertEqual([nic['name'] for nic in frontend_nics(nics, ['a'])], ['b'])

    def test_virtual_functions_and_virtual_interfaces_are_never_frontend(self):
        nics = parse_nics(
            parse_markers(
                _probe(
                    nics=(
                        ('vf0', 'up', 1, 'x', 0, 1, 1),
                        ('docker0', 'up', 1, '', 0, 0, 0),
                        ('lo', 'unknown', '', '', 0, 0, 0),
                    )
                )
            )
        )
        self.assertEqual(frontend_nics(nics, []), [])

    def test_short_nic_lines_are_ignored(self):
        self.assertEqual(parse_nics(parse_markers('NIC=eth0|up\n')), [])


class TestProfileComparison(unittest.TestCase):
    def test_matching_node_has_no_findings(self):
        found = _evaluate(_probe())
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))
        self.assertEqual(found['details']['profile'], 'gpu-a')
        self.assertEqual(found['details']['inventory']['dimm_source'], 'dmidecode')

    def test_each_field_names_the_value_found_and_the_value_expected(self):
        output = _probe(sockets=1, cores=32, dimms=('64 GB',) * 22, nvme=((3840 * 10**9,),) * 7, mem_kb=1000 * 1048576)
        output += 'NIC=eno2|up|25000|bnxt|0|0|1\n'
        found = _evaluate(output)
        self.assertEqual(
            found['mismatches'],
            [
                'CPU sockets is 1, expected 2 (profile gpu-a)',
                'CPU cores is 32, expected at least 128 (profile gpu-a)',
                'RAM is 1000.0 GiB, expected at least 1400 GiB (profile gpu-a)',
                'DIMM count is 22, expected 24 (profile gpu-a)',
                'NVMe drive count of at least 3000 GB is 7, expected 8 (profile gpu-a)',
                'Frontend NIC count is 2, expected 1 (profile gpu-a)',
            ],
        )

    def test_wrong_dimm_size(self):
        found = _evaluate(_probe(dimms=('64 GB',) * 23 + ('32 GB',)))
        self.assertEqual(
            found['mismatches'], ['DIMM size is 32 GB on some DIMMs, expected 64 GB on every DIMM (profile gpu-a)']
        )

    def test_dimm_size_allows_half_a_gigabyte(self):
        profile = dict(PROFILE, dimm_size_gb=64.4)
        self.assertEqual(_evaluate(_probe(), profiles=[profile])['mismatches'], [])

    def test_drives_below_the_size_floor_do_not_count(self):
        small = ((960 * 10**9,),) * 2
        found = _evaluate(_probe(nvme=((3840 * 10**9,),) * 6 + small))
        self.assertEqual(found['mismatches'], ['NVMe drive count of at least 3000 GB is 6, expected 8 (profile gpu-a)'])

    def test_missing_and_null_fields_are_not_checked(self):
        found = _evaluate(_probe(sockets=1, dimms=()), profiles=[{'name': 'gpu-a'}])
        self.assertEqual((found['mismatches'], found['errors']), ([], []))
        self.assertEqual(found['details']['inventory']['cpu']['sockets'], 1)

    def test_frontend_interfaces_must_exist_and_be_up(self):
        profile = dict(PROFILE, frontend_nic_count=None, frontend_nic_interfaces=['eno1', 'eno9', 'rdma0'])
        output = _probe(nics=(('eno1', 'down', 25000, 'bnxt', 0, 0, 1), ('rdma0', 'up', 400000, 'ionic', 1, 0, 1)))
        found = _evaluate(output, profiles=[profile])
        self.assertEqual(
            found['mismatches'],
            [
                'Frontend NIC eno1 is down, expected up (profile gpu-a)',
                'Frontend NIC eno9 does not exist (profile gpu-a)',
            ],
        )

    def test_unreadable_topology_is_an_error(self):
        output = _probe().replace('LSCPU=Socket(s):                        2\n', '')
        found = _evaluate(output)
        self.assertEqual(found['errors'], ['CPU topology is unreadable: lscpu did not report sockets and cores'])

    def test_unreadable_memtotal_is_an_error(self):
        found = _evaluate(_probe(mem_kb=''))
        self.assertEqual(found['errors'], ['MemTotal is unreadable in /proc/meminfo'])


class TestSkuResolution(unittest.TestCase):
    def test_no_profiles_warns_and_still_records_the_inventory(self):
        found = _check().evaluate_node('n1', _probe())
        self.assertEqual(found['warnings'], ['No SKU profiles configured; inventory recorded only'])
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(found['details']['inventory']['product_name'], 'Helios 8x')

    def test_no_match_without_a_default_fails_naming_node_and_product(self):
        found = _evaluate(_probe(product='Mystery'), default=None, node='n9')
        self.assertEqual(
            found['errors'], ['No SKU profile matches node n9 (product Mystery) and no default_profile is set']
        )

    def test_nodes_list_then_product_name_then_default(self):
        gpu_b = dict(PROFILE, name='gpu-b', dmi_product_name='Helios 4x', dimm_count=12)
        storage = dict(PROFILE, name='storage', nodes=['stor-01'], dimm_count=12)
        profiles = [PROFILE, gpu_b, storage]
        self.assertEqual(_evaluate(_probe(), profiles=profiles, node='stor-01')['details']['profile'], 'storage')
        self.assertEqual(_evaluate(_probe(product='helios 4x'), profiles=profiles)['details']['profile'], 'gpu-b')
        self.assertEqual(_evaluate(_probe(product='other'), profiles=profiles)['details']['profile'], 'gpu-a')


class TestDimmSources(unittest.TestCase):
    def _edac(self, count, mb=65536):
        return [(f'{EDAC}/mc0/dimm{index}/size', mb) for index in range(count)]

    def test_denied_dmidecode_warns_and_uses_edac(self):
        found = _evaluate(_probe(denied=True, edac=self._edac(24)))
        self.assertEqual(
            found['warnings'], ['sudo -n dmidecode was refused on this node; DIMM details come from EDAC sysfs']
        )
        self.assertEqual((found['mismatches'], found['errors']), ([], []))

    def test_edac_can_still_fail_the_profile(self):
        found = _evaluate(_probe(denied=True, edac=self._edac(22)))
        self.assertEqual(found['mismatches'], ['DIMM count is 22, expected 24 (profile gpu-a)'])

    def test_denied_with_empty_edac_fails_a_profile_that_asks_for_dimms(self):
        found = _evaluate(_probe(denied=True))
        self.assertEqual(
            found['errors'], ['DIMM inventory is unreadable: sudo -n dmidecode was refused and EDAC lists no DIMMs']
        )
        self.assertEqual(
            found['warnings'], ['sudo -n dmidecode was refused on this node; EDAC sysfs lists no DIMMs either']
        )

    def test_denied_with_empty_edac_passes_a_profile_without_dimm_fields(self):
        profile = dict(PROFILE, dimm_count=None, dimm_size_gb=None)
        found = _evaluate(_probe(denied=True), profiles=[profile])
        self.assertEqual(found['errors'], [])
        self.assertEqual(found['details']['inventory']['dimms'], [])


class TestDrift(unittest.TestCase):
    def _run(self, outputs, drift='warn', profiles=(PROFILE,)):
        check = _check(profiles, 'gpu-a' if profiles else None, drift=drift)
        check.orch.all.exec.return_value = outputs
        return check.run()

    def test_a_node_off_its_group_gets_the_majority_value(self):
        outputs = {f'n{i}': _probe() for i in range(1, 4)}
        outputs['n3'] = _probe(dimms=('64 GB',) * 22)
        results = self._run(outputs, profiles=[dict(PROFILE, dimm_count=None)])
        self.assertEqual(results['n3']['status'], 'PASS')
        self.assertEqual(results['n3']['warnings'], ['DIMM count 22 differs from 2/3 nodes in profile gpu-a (24)'])
        self.assertEqual(results['n1']['warnings'], [])

    def test_drift_runs_with_no_profiles_as_one_group(self):
        outputs = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(sockets=1)}
        results = self._run(outputs, profiles=())
        self.assertIn('CPU sockets 1 differs from 2/3 nodes in the cluster (2)', results['n3']['warnings'])

    def test_memtotal_uses_a_one_percent_tolerance(self):
        outputs = {'n1': _probe(), 'n2': _probe(mem_kb=1560 * 1048576 - 4000000), 'n3': _probe()}
        self.assertEqual(
            self._run(outputs, profiles=())['n2']['warnings'], ['No SKU profiles configured; inventory recorded only']
        )
        outputs['n2'] = _probe(mem_kb=1400 * 1048576)
        self.assertTrue(
            any('MemTotal (GiB)' in warning for warning in self._run(outputs, profiles=())['n2']['warnings'])
        )

    def test_drift_fail_fails_the_node(self):
        outputs = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(sockets=1)}
        self.assertEqual(self._run(outputs, drift='fail', profiles=())['n3']['status'], 'FAIL')

    def test_drift_off(self):
        outputs = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(sockets=1)}
        warnings = self._run(outputs, drift='off', profiles=())['n3']['warnings']
        self.assertEqual(warnings, ['No SKU profiles configured; inventory recorded only'])

    def test_nodes_in_different_profiles_are_not_compared(self):
        storage = dict(
            PROFILE,
            name='storage',
            nodes=['stor-01'],
            dimm_count=None,
            cpu_sockets=None,
            min_cpu_cores=None,
            nvme_count=None,
            frontend_nic_count=None,
            min_ram_gb=None,
            dimm_size_gb=None,
        )
        gpu = dict(
            PROFILE,
            nodes=[],
            dimm_count=None,
            cpu_sockets=None,
            min_cpu_cores=None,
            nvme_count=None,
            frontend_nic_count=None,
            min_ram_gb=None,
            dimm_size_gb=None,
        )
        outputs = {'gpu-1': _probe(), 'gpu-2': _probe(), 'stor-01': _probe(sockets=1)}
        results = self._run(outputs, profiles=[gpu, storage])
        self.assertEqual(results['stor-01']['warnings'], [])
        self.assertEqual(
            results['stor-01']['details']['drift'], 'Drift not checked: stor-01 is the only node in profile storage'
        )


class TestExport(unittest.TestCase):
    def _results(self):
        check = _check([PROFILE], 'gpu-a')
        check.orch.all.exec.return_value = {'n1': _probe(), 'host/two': _probe(sockets=1)}
        return check.run()

    def test_one_file_per_node_and_a_combined_file_carry_the_schema_version(self):
        results = self._results()
        with tempfile.TemporaryDirectory() as root:
            directory = os.path.join(root, 'host_inventory_20260101_000000')
            self.assertTrue(export_inventory(results, directory))
            self.assertEqual(sorted(os.listdir(directory)), ['host_inventory.json', 'host_two.json', 'n1.json'])
            with open(os.path.join(directory, 'n1.json')) as handle:
                record = json.load(handle)
            with open(os.path.join(directory, 'host_inventory.json')) as handle:
                combined = json.load(handle)
        self.assertEqual(record['schema_version'], 1)
        self.assertEqual(
            sorted(record), ['errors', 'inventory', 'node', 'profile', 'schema_version', 'status', 'warnings']
        )
        self.assertEqual((record['node'], record['status'], record['profile']), ('n1', 'PASS', 'gpu-a'))
        self.assertEqual(record['inventory']['cpu']['sockets'], 2)
        self.assertEqual(combined['schema_version'], 1)
        self.assertEqual(sorted(combined['nodes']), ['host/two', 'n1'])
        self.assertEqual(combined['nodes']['host/two']['status'], 'FAIL')

    def test_a_write_failure_is_not_an_error(self):
        with tempfile.NamedTemporaryFile() as blocker:
            self.assertFalse(export_inventory(self._results(), os.path.join(blocker.name, 'inside')))

    def test_run_exports_when_a_directory_is_given_and_records_that_it_did(self):
        with tempfile.TemporaryDirectory() as root:
            directory = os.path.join(root, 'out')
            check = _check()
            check.export_dir = directory
            check.orch.all.exec.return_value = {'n1': _probe()}
            check.run()
            self.assertTrue(check.exported)
            self.assertTrue(os.path.exists(os.path.join(directory, 'n1.json')))

    def test_run_writes_nothing_without_a_directory(self):
        check = _check()
        check.orch.all.exec.return_value = {'n1': _probe()}
        check.run()
        self.assertFalse(check.exported)

    def test_a_failed_export_does_not_change_the_result(self):
        with tempfile.NamedTemporaryFile() as blocker:
            check = _check()
            check.export_dir = os.path.join(blocker.name, 'x')
            check.orch.all.exec.return_value = {'n1': _probe()}
            self.assertEqual(check.run()['n1']['status'], 'PASS')
            self.assertFalse(check.exported)


class TestBackendInterfaces(unittest.TestCase):
    NICS = (('eno1', 'up', 25000, 'bnxt', 0, 0, 1), ('rdma0', 'up', 400000, 'ionic', 1, 0, 1))
    DETECT = 'cvs.lib.platform.host_inventory.linux_utils.get_backend_nic_dict'

    def _frontend(self, config_dict):
        check = _check()
        check.validate_host_config(config_dict)
        return check.evaluate_node('n1', _probe(nics=self.NICS))['details']['inventory']['frontend_nics']

    def _run(self, detected, config_dict, nics, profiles=()):
        check = _check(profiles, 'gpu-a' if profiles else None)
        check.validate_host_config(config_dict)
        check.orch.all.exec.return_value = {'n1': _probe(nics=nics)}
        with patch(self.DETECT, return_value=detected) as detect:
            result = check.run()['n1']
        return check, detect, result

    def test_a_listed_nic_is_backend_and_the_rest_are_frontend(self):
        self.assertEqual(self._frontend({'nic_link_interfaces': ['eno1']}), ['rdma0'])

    def test_entries_that_are_not_names_are_ignored(self):
        self.assertEqual(self._frontend({'nic_link_interfaces': [None, 7, 'eno1']}), ['rdma0'])

    def test_without_a_list_the_detected_backend_nics_are_used(self):
        nics = self.NICS + (('mlx0', 'up', 200000, 'mlx5_core', 1, 0, 1),)
        check, detect, result = self._run({'n1': ['rdma0']}, {'nic_link_interfaces': []}, nics)
        detect.assert_called_once_with(check.orch.all, exclude_management=True)
        self.assertEqual(result['details']['inventory']['backend_nics'], ['rdma0'])
        self.assertEqual(result['details']['inventory']['frontend_nics'], ['eno1', 'mlx0'])

    def test_a_list_skips_the_detection(self):
        _, detect, result = self._run({}, {'nic_link_interfaces': ['rdma0']}, self.NICS)
        detect.assert_not_called()
        self.assertEqual(result['details']['inventory']['frontend_nics'], ['eno1'])

    def test_no_backend_nic_found_is_an_error_when_the_profile_counts_frontend_nics(self):
        profile = {'name': 'gpu-a', 'frontend_nic_count': 1}
        _, _, result = self._run({}, {}, self.NICS, profiles=[profile])
        self.assertEqual(
            result['errors'],
            ['Front-end NICs cannot be counted: no backend NIC was found; set host.nic_link_interfaces'],
        )
        self.assertEqual(result['status'], 'FAIL')


class TestCommand(unittest.TestCase):
    def test_probe_reads_the_documented_sources(self):
        command = _check().build_command()
        for fragment in (
            'lscpu',
            '/proc/meminfo',
            'sudo -n dmidecode -t 17',
            '/sys/devices/system/edac/mc/mc*/dimm*/size',
            'lsblk -d -e 7 -b -n -P -o NAME,SIZE,TRAN,TYPE,MODEL',
            '/sys/class/net/*',
            'device/physfn',
            'device/vendor',
            'device/infiniband',
        ):
            self.assertIn(fragment, command)


if __name__ == '__main__':
    unittest.main()
