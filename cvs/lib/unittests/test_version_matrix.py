'''Unit tests for version drift and version-matrix compliance.'''

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cvs.lib import version_matrix as vm

_SAMPLE_DIR = Path(vm.__file__).resolve().parents[1] / 'input' / 'config_file' / 'version_matrix'


def _key_paths(value, prefix=()):
    paths = set()
    if isinstance(value, dict):
        for key, item in value.items():
            paths.add(prefix + (key,))
            paths |= _key_paths(item, prefix + (key,))
    elif isinstance(value, list):
        for item in value:
            paths |= _key_paths(item, prefix)
    return paths


_SKU = {'MI325X': {'match': {'market_name': ['AMD Instinct MI325X'], 'device_id': ['0x74a5']}}}
_SKU_B = {
    'MI325X': {'match': {'market_name': ['AMD Instinct MI325X'], 'device_id': ['0x74a5']}},
    'MI300X': {'match': {'market_name': ['AMD Instinct MI300X'], 'device_id': ['0x74a1']}},
}


def _matrix(rows, skus=None):
    data = {'schema_version': 1, 'platform': 'mi3xx', 'skus': skus or _SKU, 'bkcs': rows}
    return vm.validate_matrix(data, 'fixture')


def _row(bkc_id, status='approved', components=None, required=None, unset=None, skus=None):
    return {
        'bkc_id': bkc_id,
        'status': status,
        'reference': 'fixture',
        'skus': skus or ['MI325X'],
        'components': components if components is not None else {'bios': ['2.0a'], 'rocm': ['7.14.1']},
        'required_env': required if required is not None else {'ROCM_PATH': '/opt/rocm'},
        'unset_env': unset if unset is not None else ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'],
    }


def _flat(bkc_id, status='approved', **stack):
    entry = {'bkc_id': bkc_id, 'status': status, 'skus': ['MI325X']}
    entry.update(stack)
    return entry


def _node(**overrides):
    inventory = {
        'os': 'Ubuntu 22.04.5 LTS',
        'kernel': '6.8.0-124-generic',
        'bios': '2.0a',
        'bmc': '1.11',
        'rocm': '7.14.1',
        'amdgpu': '6.19.14.31400100',
        'amdsmi': '26.5.0',
        'ifoe_fw': vm.UNAVAILABLE,
        'ifoe_kmod': vm.UNAVAILABLE,
        'sku': {'0': {'market_name': 'AMD Instinct MI325X', 'device_id': '0x74a5'}},
        'gpu_ifwi': {'0': '00192194', '1': '00192194'},
        'gpu_fw': {
            '0': {'PLDM_BUNDLE': '01.26.01.03', 'PM': '07.85.22.02', 'NEW': '9'},
            '1': {'PLDM_BUNDLE': '01.26.01.03', 'PM': '07.85.22.02', 'NEW': '9'},
        },
        'nic': {'eth0': {'driver': 'bnxt_en', 'version': '1.10.3', 'firmware': '237.1.148.0'}},
        'transceiver': {'eth0': {'vendor': 'Vendor', 'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'}},
        'nvme': {'nvme0': {'model': 'Micron_7450', 'firmware': 'E2MU200'}},
        'env': {'ROCM_PATH': '/opt/rocm', 'HIP_VISIBLE_DEVICES': None, 'ROCR_VISIBLE_DEVICES': None},
    }
    inventory.update(overrides)
    return inventory


def _approved_components():
    return {
        'os': ['Ubuntu 22.04.5 LTS'],
        'kernel': ['6.8.0-124-generic'],
        'bios': ['2.0a'],
        'bmc': ['1.11'],
        'rocm': ['7.14.1'],
        'amdgpu': ['6.19.14.31400100'],
        'amdsmi': ['26.5.0'],
        'gpu_ifwi': ['00192194'],
        'gpu_fw': {'PLDM_BUNDLE': ['01.26.01.03'], 'PM': ['07.85.22.02']},
        'nic': {'bnxt_en': {'version': ['1.10.3'], 'firmware': ['237.1.148.0']}},
        'transceiver': {'PN1': {'firmware': ['4.1'], 'revision': ['A0']}},
        'nvme': {'Micron_7450': {'firmware': ['E2MU200']}},
    }


def _hex_dump(data):
    lines = []
    for offset in range(0, len(data), 16):
        chunk = data[offset : offset + 16]
        tokens = ' '.join(f'{byte:02x}' for byte in chunk)
        lines.append(f'0x{offset:04x}: {tokens}')
    return '\n'.join(lines)


def _put(data, start, text):
    for index, char in enumerate(text):
        data[start + index] = ord(char)


class TestInventoryParse(unittest.TestCase):
    def test_version_json_accepts_a_list(self):
        payload = json.dumps(
            [
                {
                    'version': '27.2.0+49b03b41',
                    'rocm_version': '10.2.0',
                    'amdgpu_version': '6.19.14.31400100',
                }
            ]
        )
        parsed = vm._parse_version(payload)
        self.assertEqual(parsed['rocm'], '10.2.0')
        self.assertEqual(parsed['amdgpu'], '6.19.14.31400100')
        self.assertEqual(parsed['amdsmi'], '27.2.0+49b03b41')

    def test_firmware_list_and_gpu_data_wrapper(self):
        listed = [{'gpu': 0, 'fw_list': [{'fw_id': 'PLDM_BUNDLE', 'fw_version': '01.26.01.03'}]}]
        wrapped = {'gpu_data': [{'gpu': 1, 'fw_list': [{'fw_id': 'PM', 'fw_version': '07.85.22.02'}]}]}
        self.assertEqual(vm._parse_firmware(json.dumps(listed))['0']['PLDM_BUNDLE'], '01.26.01.03')
        self.assertEqual(vm._parse_firmware(json.dumps(wrapped))['1']['PM'], '07.85.22.02')

    def test_empty_and_na_firmware_list(self):
        empty = vm._parse_firmware(json.dumps([{'gpu': 0, 'fw_list': []}]))
        named = vm._parse_firmware(json.dumps([{'gpu': 2, 'FW_LIST': 'N/A'}]))
        self.assertEqual(empty['0'], vm.UNAVAILABLE)
        self.assertEqual(named['2'], vm.NA)

    def test_denied_bmc_and_na_scalar(self):
        text = '\n'.join(
            [
                'CVS_VM_SECTION sudo',
                'no',
                'CVS_VM_SECTION bmc',
                'CVS_CMD_DENIED sudo: a password is required',
                'CVS_VM_SECTION bios',
                'N/A',
                'CVS_VM_SECTION os',
                '',
            ]
        )
        inventory, sudo = vm.parse_inventory(text)
        self.assertFalse(sudo)
        self.assertEqual(inventory['bmc'], vm.DENIED)
        self.assertEqual(inventory['bios'], vm.NA)
        self.assertEqual(inventory['os'], vm.UNAVAILABLE)

    def test_only_a_refusal_is_denied(self):
        denied = (
            'sudo: a password is required',
            'sudo: a terminal is required to read the password',
            'sudo: sorry, you must have a tty to run sudo',
            'admin is not in the sudoers file',
            'netlink error: Operation not permitted',
            'ethtool: Permission denied',
        )
        unavailable = (
            'Operation not supported',
            'Input/output error',
            'Cannot get module EEPROM information: No such device',
            'sudo: afmctl: command not found',
            'ipmitool: no such file or directory',
            '',
        )
        for text in denied:
            with self.subTest(text=text):
                self.assertEqual(vm._section_sentinel(f'CVS_CMD_DENIED {text}'), vm.DENIED)
        for text in unavailable:
            with self.subTest(text=text):
                self.assertEqual(vm._section_sentinel(f'CVS_CMD_DENIED {text}'), vm.UNAVAILABLE)

    def test_a_list_is_not_a_sentinel(self):
        self.assertFalse(vm.is_sentinel(['0.14.15', '0.14.16']))
        self.assertFalse(vm.is_sentinel(None))
        self.assertTrue(vm.is_sentinel(vm.DENIED))

    def test_os_release_is_read_in_a_subshell(self):
        script = vm.build_inventory_script([])
        self.assertIn('( . /etc/os-release;', script)
        self.assertNotIn('\n  . /etc/os-release\n', script)

    def test_bmc_firmware_revision(self):
        text = 'Firmware Revision         : 1.11\nManufacturer Name         : Supermicro\n'
        self.assertEqual(vm._parse_bmc(text), '1.11')
        self.assertEqual(vm._parse_bmc_vendor(text), 'Supermicro')
        self.assertEqual(vm._parse_bmc_vendor('Firmware Revision : 1.11\n'), vm.UNAVAILABLE)
        self.assertEqual(vm._parse_bmc_vendor('CVS_CMD_DENIED sudo: a password is required'), vm.DENIED)

    def test_dmi_vendor_and_board_strings(self):
        text = '\n'.join(
            [
                'CVS_VM_SECTION system_vendor',
                'Supermicro',
                'CVS_VM_SECTION product_name',
                'AS -8125GS-TNMR2 ',
                'CVS_VM_SECTION board_vendor',
                'CVS_SECTION_UNAVAILABLE cat: /sys/class/dmi/id/board_vendor: No such file or directory',
                'CVS_VM_SECTION board_name',
                'N/A',
                'CVS_VM_SECTION bmc',
                'Firmware Revision : 1.11',
                'Manufacturer Name : Supermicro',
            ]
        )
        inventory, _sudo = vm.parse_inventory(text)
        self.assertEqual(inventory['system_vendor'], 'Supermicro')
        self.assertEqual(inventory['product_name'], 'AS -8125GS-TNMR2')
        self.assertEqual(inventory['board_vendor'], vm.UNAVAILABLE)
        self.assertEqual(inventory['board_name'], vm.NA)
        self.assertEqual(inventory['bmc_vendor'], 'Supermicro')
        self.assertEqual(inventory['bmc'], '1.11')
        self.assertEqual(vm.parse_inventory('')[0]['system_vendor'], vm.UNAVAILABLE)

    def test_missing_output_is_unavailable(self):
        inventory, sudo = vm.parse_inventory('')
        self.assertFalse(sudo)
        self.assertEqual(inventory['rocm'], vm.UNAVAILABLE)
        self.assertTrue(vm.is_sentinel(inventory['gpu_fw']))

    def test_env_rules_and_scheduler_names_dropped(self):
        text = '\n'.join(
            [
                'CVS_VM_SECTION env',
                'ROCM_PATH=/opt/rocm',
                'HIP_PATH=/opt/rocm',
                'ROCR_VISIBLE_DEVICES=CVS_ENV_UNSET',
                'SLURM_JOB_ID=9',
                'SPUR_JOB_ID=9',
                'HSA_OVERRIDE_GFX_VERSION=10.3.0',
                'PATH=/usr/bin',
            ]
        )
        env = vm.parse_inventory(text, ['ROCM_PATH', 'ROCR_VISIBLE_DEVICES'])[0]['env']
        self.assertEqual(env['ROCM_PATH'], '/opt/rocm')
        self.assertEqual(env['HIP_PATH'], '/opt/rocm')
        self.assertIsNone(env['ROCR_VISIBLE_DEVICES'])
        self.assertEqual(env['HSA_OVERRIDE_GFX_VERSION'], '10.3.0')
        self.assertNotIn('SLURM_JOB_ID', env)
        self.assertNotIn('SPUR_JOB_ID', env)
        self.assertNotIn('PATH', env)
        published = vm.parse_inventory(text, ['ROCR_VISIBLE_DEVICES'])[0]['env']
        self.assertNotIn('ROCM_PATH', published)

    def test_script_is_valid_bash_and_uses_passwordless_sudo(self):
        script = vm.build_inventory_script(['ROCM_PATH', 'ROCR_VISIBLE_DEVICES'])
        result = subprocess.run(['bash', '-n'], input=script, text=True, check=False)
        self.assertEqual(result.returncode, 0, script)
        self.assertIn('sudo -n', script)
        for name in ('sys_vendor', 'product_name', 'board_vendor', 'board_name'):
            self.assertIn(f'cat /sys/class/dmi/id/{name}', script)
            self.assertNotIn(f'sudo -n cat /sys/class/dmi/id/{name}', script)
        self.assertIn('printenv', script)
        self.assertIn('ROCM_PATH|SLURM_*|SPUR_*) continue', script)
        self.assertIn('SLURM_*|SPUR_*', script)
        self.assertNotIn('sudo ethtool', script)
        empty = vm.build_inventory_script([])
        self.assertEqual(subprocess.run(['bash', '-n'], input=empty, text=True, check=False).returncode, 0)


class TestTransceiver(unittest.TestCase):
    def test_sff_and_cmis(self):
        sff = bytearray(256)
        sff[0] = 0x0D
        _put(sff, 148, 'Acme')
        _put(sff, 168, 'QSFP-100')
        _put(sff, 184, 'B1')
        decoded = vm.decode_transceiver(_hex_dump(sff))
        self.assertEqual(decoded['vendor'], 'Acme')
        self.assertEqual(decoded['part'], 'QSFP-100')
        self.assertEqual(decoded['revision'], 'B1')
        self.assertEqual(decoded['firmware'], vm.NA)

        cmis = bytearray(256)
        cmis[0] = 0x18
        cmis[39] = 4
        cmis[40] = 1
        _put(cmis, 129, 'Broadcom')
        _put(cmis, 148, 'OSFP-800')
        _put(cmis, 164, 'C2')
        decoded = vm.decode_transceiver(_hex_dump(cmis))
        self.assertEqual(decoded['firmware'], '4.1')
        self.assertEqual(decoded['part'], 'OSFP-800')
        self.assertEqual(decoded['revision'], 'C2')

    def test_unknown_identifier_and_short_dump(self):
        unknown = bytearray(256)
        unknown[0] = 0x01
        self.assertEqual(vm.decode_transceiver(_hex_dump(unknown)), vm.UNAVAILABLE)
        short = bytearray(16)
        short[0] = 0x18
        self.assertEqual(vm.decode_transceiver(_hex_dump(short)), vm.UNAVAILABLE)
        self.assertEqual(vm.decode_transceiver('CVS_CMD_DENIED sudo: a password is required'), vm.DENIED)


class TestDrift(unittest.TestCase):
    def test_differs_from_reference(self):
        other = _node(bios='1.9c')
        result = vm.evaluate_drift({'n1': _node(), 'n2': other}, 'n1')
        self.assertEqual(result['nodes']['n1']['status'], 'pass')
        self.assertEqual(result['nodes']['n2']['status'], 'fail')
        self.assertIn('bios: 1.9c (reference n1: 2.0a)', result['nodes']['n2']['items'][0]['message'])

    def test_configured_reference_must_be_in_the_run(self):
        self.assertEqual(vm.resolve_reference(['n1', 'n2'], 'n1', 'n2'), 'n2')
        self.assertEqual(vm.resolve_reference(['n1', 'n2'], 'n1', ''), 'n1')
        with self.assertRaises(vm.SetupError) as caught:
            vm.resolve_reference(['n1', 'n2'], 'n1', 'missing')
        self.assertIn('node_dict', str(caught.exception))
        self.assertIn("'missing'", str(caught.exception))

    def test_sentinel_is_its_own_value_and_disagreement_has_no_reference(self):
        denied_reference = vm.evaluate_drift(
            {'n1': _node(bmc=vm.DENIED), 'n2': _node(bmc='1.11'), 'n3': _node(bmc='1.12')},
            'n1',
        )
        self.assertEqual(denied_reference['nodes']['n1']['status'], 'pass')
        self.assertEqual(denied_reference['nodes']['n2']['status'], 'fail')
        self.assertEqual(denied_reference['nodes']['n3']['status'], 'fail')
        all_denied = vm.evaluate_drift({'n1': _node(bmc=vm.DENIED), 'n2': _node(bmc=vm.DENIED)}, 'n1')
        self.assertEqual(all_denied['nodes']['n1']['status'], 'pass')
        self.assertEqual(all_denied['nodes']['n2']['status'], 'pass')
        split = {
            '0': {'PLDM_BUNDLE': '01.26.01.03'},
            '1': {'PLDM_BUNDLE': '01.25.06.08'},
        }
        grouped = vm.evaluate_drift(
            {
                'n1': _node(gpu_fw=split),
                'n2': _node(gpu_fw={'0': {'PLDM_BUNDLE': '01.26.01.03'}, '1': {'PLDM_BUNDLE': '01.26.01.03'}}),
                'n3': _node(gpu_fw={'0': {'PLDM_BUNDLE': '01.25.06.08'}, '1': {'PLDM_BUNDLE': '01.25.06.08'}}),
            },
            'n1',
        )
        self.assertEqual(grouped['nodes']['n1']['status'], 'fail')
        self.assertEqual(grouped['nodes']['n2']['status'], 'fail')
        self.assertEqual(grouped['nodes']['n3']['status'], 'fail')

    def test_devices_that_are_all_unreadable_for_one_reason_do_not_drift(self):
        for kind in ('transceiver', 'nic'):
            with self.subTest(kind=kind):
                denied = {'eth0': vm.DENIED, 'eth1': vm.DENIED}
                result = vm.evaluate_drift({'n1': _node(**{kind: denied}), 'n2': _node(**{kind: denied})}, 'n1')
                self.assertEqual({info['status'] for info in result['nodes'].values()}, {'pass'})
                self.assertEqual(result['messages'], [])

    def test_unreadable_devices_that_differ_or_sit_beside_readable_ones_drift(self):
        nic = _node()['nic']['eth0']
        transceiver = _node()['transceiver']['eth0']
        cases = {
            'transceiver': (
                {'eth0': vm.DENIED, 'eth1': vm.UNAVAILABLE},
                {'eth0': transceiver, 'eth1': vm.DENIED},
            ),
            'nic': (
                {'eth0': vm.UNAVAILABLE, 'eth1': vm.DENIED},
                {'eth0': nic, 'eth1': vm.UNAVAILABLE},
            ),
        }
        for kind, (mixed_reasons, partial) in cases.items():
            for label, group in (('mixed reasons', mixed_reasons), ('partly readable', partial)):
                with self.subTest(kind=kind, case=label):
                    result = vm.evaluate_drift({'n1': _node(**{kind: group})}, 'n1')
                    self.assertEqual(result['nodes']['n1']['status'], 'fail')
                    self.assertIn(f'{kind} differs across devices', result['messages'][0])

    def test_a_node_whose_devices_are_all_denied_still_differs_from_one_that_is_readable(self):
        result = vm.evaluate_drift(
            {'n1': _node(transceiver={'eth0': vm.DENIED}), 'n2': _node()},
            'n1',
        )
        self.assertEqual(result['nodes']['n1']['status'], 'pass')
        self.assertEqual(result['nodes']['n2']['status'], 'fail')

    def test_ifoe_firmware_that_differs_between_devices_drifts_without_raising(self):
        result = vm.evaluate_drift({'n1': _node(ifoe_fw=['0.14.15', '0.14.16'])}, 'n1')
        self.assertEqual(result['nodes']['n1']['status'], 'fail')
        self.assertIn('ifoe_fw differs across devices (0.14.15, 0.14.16)', result['messages'][0])

    def test_devices_on_one_node_must_agree(self):
        firmware = {
            '0': {'PLDM_BUNDLE': '01.26.01.03'},
            '1': {'PLDM_BUNDLE': '01.25.06.08'},
        }
        result = vm.evaluate_drift({'n1': _node(gpu_fw=firmware)}, 'n1')
        self.assertEqual(result['nodes']['n1']['status'], 'fail')
        self.assertIn('gpu_fw.PLDM_BUNDLE differs across devices', result['messages'][0])

    def test_extra_nvme_model_is_reported_not_failed(self):
        extra = _node(
            nvme={
                'nvme0': {'model': 'Micron_7450', 'firmware': 'E2MU200'},
                'nvme1': {'model': 'Other', 'firmware': 'ZZ'},
            }
        )
        result = vm.evaluate_drift({'n1': _node(), 'n2': extra}, 'n1')
        self.assertEqual(result['nodes']['n2']['status'], 'pass')
        self.assertTrue(any('nvme.Other.firmware' in note for note in result['nodes']['n2']['reported']))

    def test_mixed_vendors_across_nodes_drift(self):
        result = vm.evaluate_drift(
            {'n1': _node(system_vendor='Supermicro'), 'n2': _node(system_vendor='Dell Inc.')}, 'n1'
        )
        self.assertEqual(result['nodes']['n1']['status'], 'pass')
        self.assertEqual(result['nodes']['n2']['status'], 'fail')
        self.assertTrue(any(item['name'] == 'system_vendor' for item in result['nodes']['n2']['items']))

    def test_published_env_drift(self):
        other = _node(env={'HIP_PATH': '/opt/rocm-old', 'HIP_VISIBLE_DEVICES': None, 'ROCR_VISIBLE_DEVICES': None})
        result = vm.evaluate_drift({'n1': _node(env={'HIP_PATH': '/opt/rocm'}), 'n2': other}, 'n1')
        self.assertEqual(result['nodes']['n2']['status'], 'fail')
        self.assertTrue(any(item['name'] == 'env.HIP_PATH' for item in result['nodes']['n2']['items']))

    def test_rocm_path_is_not_compared_by_drift(self):
        other = _node(env={'ROCM_PATH': '/other/install', 'HIP_VISIBLE_DEVICES': None, 'ROCR_VISIBLE_DEVICES': None})
        result = vm.evaluate_drift({'n1': _node(), 'n2': other}, 'n1')
        self.assertEqual(result['nodes']['n2']['status'], 'pass')
        self.assertFalse(any('ROCM_PATH' in item['name'] for item in result['nodes']['n2']['items']))


class TestCompliance(unittest.TestCase):
    def setUp(self):
        self.matrix = _matrix([_row('BKC-A', components=_approved_components())])

    def test_full_match_is_compliant_and_unlisted_firmware_is_info(self):
        result = vm.evaluate_compliance({'n1': _node()}, self.matrix)
        verdict = result['nodes']['n1']
        self.assertEqual(verdict['verdict'], 'Compliant')
        self.assertFalse(verdict['fails'])
        self.assertEqual(verdict['bkc_id'], 'BKC-A')
        self.assertTrue(any(item['kind'] == 'info' and 'NEW' in item['message'] for item in verdict['items']))

    def test_partial_match_names_the_score(self):
        result = vm.evaluate_compliance({'n1': _node(bios='1.9c')}, self.matrix)
        verdict = result['nodes']['n1']
        self.assertEqual(verdict['verdict'], 'Not compliant')
        self.assertEqual(verdict['score'], verdict['total'] - 1)
        self.assertIn('bios: 1.9c (approved: 2.0a)', verdict['items'][0]['message'])

    def test_denied_component_is_unreadable(self):
        result = vm.evaluate_compliance({'n1': _node(bmc=vm.DENIED)}, self.matrix)
        self.assertEqual(result['nodes']['n1']['verdict'], 'Unreadable')

    def test_sku_sentinel_unsupported_and_mixed(self):
        sentinel = _node(sku={'0': {'market_name': vm.UNAVAILABLE, 'device_id': '0x74a5'}})
        unknown = _node(sku={'0': {'market_name': 'AMD Instinct MI999', 'device_id': '0x9999'}})
        mixed = _node(
            sku={
                '0': {'market_name': 'AMD Instinct MI325X', 'device_id': '0x74a5'},
                '1': {'market_name': 'AMD Instinct MI300X', 'device_id': '0x74a1'},
            }
        )
        matrix = _matrix([_row('BKC-A', components=_approved_components())], skus=_SKU_B)
        self.assertEqual(vm.evaluate_compliance({'n1': sentinel}, matrix)['nodes']['n1']['verdict'], 'Unreadable')
        self.assertEqual(
            vm.evaluate_compliance({'n1': unknown}, matrix)['nodes']['n1']['items'][0]['message'], 'unsupported SKU'
        )
        self.assertEqual(
            vm.evaluate_compliance({'n1': mixed}, matrix)['nodes']['n1']['items'][0]['message'], 'mixed SKU'
        )

    def test_no_row_for_sku(self):
        matrix = _matrix([_row('BKC-A', skus=['MI300X'], components={'bios': ['2.0a']})], skus=_SKU_B)
        verdict = vm.evaluate_compliance({'n1': _node()}, matrix)['nodes']['n1']
        self.assertEqual(verdict['verdict'], 'Unsupported')
        self.assertIn('no BKC row for MI325X', verdict['summary'])

    def test_deprecated_only_match_warns(self):
        matrix = _matrix([_row('BKC-B', status='deprecated', components=_approved_components())])
        verdict = vm.evaluate_compliance({'n1': _node()}, matrix)['nodes']['n1']
        self.assertEqual(verdict['verdict'], 'Compliant, deprecated')
        self.assertFalse(verdict['fails'])

    def _warn_items(self, row):
        compliance = vm.evaluate_compliance({'n1': _node()}, _matrix([row]))
        record = vm.compliance_records(compliance, ['n1'])['n1']
        return record['status'], [item for item in record['items'] if item['status'] == 'warn']

    def test_deprecated_match_record_carries_a_warn_item(self):
        status, warns = self._warn_items(_row('BKC-B', status='deprecated', components=_approved_components()))
        self.assertEqual(status, 'pass')
        self.assertEqual(warns, [{'name': 'bkc', 'status': 'warn', 'message': 'matches deprecated BKC BKC-B'}])

    def test_approved_match_record_has_no_warn_item(self):
        status, warns = self._warn_items(_row('BKC-A', components=_approved_components()))
        self.assertEqual((status, warns), ('pass', []))

    def test_tie_break_prefers_score_then_approved_then_file_order(self):
        low = _row('LOW', components={'bios': ['9.9']})
        deprecated = _row('DEP', status='deprecated', components={'bios': ['2.0a'], 'rocm': ['7.14.1']})
        approved = _row('APP', components={'bios': ['2.0a'], 'rocm': ['7.14.1']})
        earlier = _row('EARLY', components={'bios': ['2.0a']})
        later = _row('LATER', components={'bios': ['2.0a']})
        by_score = _matrix([low, approved])
        self.assertEqual(vm.evaluate_compliance({'n1': _node()}, by_score)['nodes']['n1']['bkc_id'], 'APP')
        by_status = _matrix([deprecated, approved])
        self.assertEqual(vm.evaluate_compliance({'n1': _node()}, by_status)['nodes']['n1']['bkc_id'], 'APP')
        by_order = _matrix([earlier, later])
        self.assertEqual(vm.evaluate_compliance({'n1': _node()}, by_order)['nodes']['n1']['bkc_id'], 'EARLY')

    def test_a_full_match_beats_a_larger_row_the_node_only_nearly_matches(self):
        nearly = _approved_components()
        nearly['bios'] = ['9.9']
        big = _row('BIG', components=nearly)
        small = _row('SMALL', components={'bios': ['2.0a']})
        for rows in ([big, small], [small, big]):
            verdict = vm.evaluate_compliance({'n1': _node()}, _matrix(rows))['nodes']['n1']
            self.assertEqual(verdict['verdict'], 'Compliant')
            self.assertEqual(verdict['bkc_id'], 'SMALL')
            self.assertFalse(verdict['fails'])

    def test_a_smaller_approved_full_match_beats_a_larger_deprecated_one(self):
        deprecated = _row('DEP', status='deprecated', components=_approved_components())
        approved = _row('APP', components={'bios': ['2.0a']})
        for rows in ([deprecated, approved], [approved, deprecated]):
            verdict = vm.evaluate_compliance({'n1': _node()}, _matrix(rows))['nodes']['n1']
            self.assertEqual(verdict['verdict'], 'Compliant')
            self.assertEqual(verdict['bkc_id'], 'APP')

    def test_without_a_full_match_the_row_with_fewest_misses_is_the_closest(self):
        one_miss = _row('ONE', components={'bios': ['9.9'], 'rocm': ['7.14.1'], 'os': ['Ubuntu 22.04.5 LTS']})
        two_misses = _row('TWO', components={**_approved_components(), 'bios': ['9.9'], 'rocm': ['9.9.9']})
        for rows in ([one_miss, two_misses], [two_misses, one_miss]):
            verdict = vm.evaluate_compliance({'n1': _node()}, _matrix(rows))['nodes']['n1']
            self.assertEqual(verdict['verdict'], 'Not compliant')
            self.assertEqual(verdict['bkc_id'], 'ONE')

    def test_ifoe_firmware_from_several_devices_is_scored_without_raising(self):
        both = _matrix([_row('BKC-A', components={'ifoe_fw': ['0.14.15', '0.14.16']})])
        one = _matrix([_row('BKC-A', components={'ifoe_fw': ['0.14.15']})])
        node = _node(ifoe_fw=['0.14.15', '0.14.16'])
        listed = vm.evaluate_compliance({'n1': node}, both)['nodes']['n1']
        self.assertEqual(listed['verdict'], 'Compliant')
        self.assertTrue(any(item['kind'] == 'warn' and 'ifoe_fw' in item['message'] for item in listed['items']))
        unlisted = vm.evaluate_compliance({'n1': node}, one)['nodes']['n1']
        self.assertEqual(unlisted['verdict'], 'Not compliant')
        self.assertIn('ifoe_fw: 0.14.16 (approved: 0.14.15)', unlisted['items'][0]['message'])

    def test_bios_and_bmc_are_scoped_to_the_vendor_and_board(self):
        supermicro = _flat(
            'SMC',
            system_vendor=['Supermicro'],
            product_name=['AS -8125GS-TNMR2'],
            bios=['2.0a'],
            bmc_vendor=['Supermicro'],
            bmc=['1.11'],
        )
        dell = _flat('DELL', system_vendor=['Dell Inc.'], board_name=['0XYZ'], bios=['2.0a'], bmc=['7.10'])
        matrix = _matrix([supermicro, dell])
        on_smc = self._verdict(
            matrix, system_vendor='Supermicro', product_name='AS -8125GS-TNMR2', bmc_vendor='Supermicro'
        )
        self.assertEqual((on_smc['verdict'], on_smc['bkc_id']), ('Compliant', 'SMC'))
        on_dell = self._verdict(matrix, system_vendor='Dell Inc.', board_name='0XYZ', bmc='7.10')
        self.assertEqual((on_dell['verdict'], on_dell['bkc_id']), ('Compliant', 'DELL'))
        other = self._verdict(matrix, system_vendor='HPE', product_name='DL385', board_name='ABC', bmc_vendor='HPE')
        self.assertEqual(other['verdict'], 'Not compliant')
        self.assertTrue(any(item['name'] == 'system_vendor' for item in other['items']))
        unreadable = self._verdict(_matrix([supermicro]), system_vendor=vm.UNAVAILABLE)
        self.assertEqual(unreadable['verdict'], 'Unreadable')
        self.assertEqual(unreadable['cells']['system_vendor'], 'denied')

    def test_node_must_match_one_whole_stack_not_a_mix(self):
        current = _flat('CURRENT', rocm=['7.14.1'], amdgpu=['6.19'])
        prior = _flat('PRIOR', status='deprecated', rocm=['7.13.0'], amdgpu=['6.18'])
        matrix = _matrix([current, prior])

        def verdict(rocm, amdgpu):
            return vm.evaluate_compliance({'n1': _node(rocm=rocm, amdgpu=amdgpu)}, matrix)['nodes']['n1']

        on_current = verdict('7.14.1', '6.19')
        self.assertEqual((on_current['verdict'], on_current['bkc_id']), ('Compliant', 'CURRENT'))
        on_prior = verdict('7.13.0', '6.18')
        self.assertEqual((on_prior['verdict'], on_prior['bkc_id']), ('Compliant, deprecated', 'PRIOR'))
        self.assertFalse(on_prior['fails'])
        mixed = verdict('7.14.1', '6.18')
        self.assertEqual(mixed['verdict'], 'Not compliant')
        self.assertTrue(mixed['fails'])

    def _verdict(self, matrix, **overrides):
        return vm.evaluate_compliance({'n1': _node(**overrides)}, matrix)['nodes']['n1']

    def test_listed_device_that_is_not_installed_is_not_required(self):
        components = _approved_components()
        components['nic']['ionic'] = {'firmware': ['1.2']}
        components['transceiver']['PN2'] = {'firmware': ['9.9']}
        components['nvme']['Other_Model'] = {'firmware': ['X1']}
        verdict = self._verdict(_matrix([_row('BKC-A', components=components)]))
        self.assertEqual(verdict['verdict'], 'Compliant')
        self.assertEqual(verdict['score'], verdict['total'])

    def test_present_device_that_is_not_listed_fails(self):
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        extra_nic = {
            'eth0': {'driver': 'bnxt_en', 'version': '1.10.3', 'firmware': '237.1.148.0'},
            'eth1': {'driver': 'ionic', 'version': '1', 'firmware': '1.2'},
        }
        extra_part = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN9', 'revision': 'A0', 'firmware': '4.1'},
        }
        extra_model = {
            'nvme0': {'model': 'Micron_7450', 'firmware': 'E2MU200'},
            'nvme1': {'model': 'Other', 'firmware': 'E2MU200'},
        }
        for field, value, text in (
            ('nic', extra_nic, 'nic.driver: ionic (approved: bnxt_en)'),
            ('transceiver', extra_part, 'transceiver.part: PN9 (approved: PN1)'),
            ('nvme', extra_model, 'nvme.model: Other (approved: Micron_7450)'),
        ):
            verdict = self._verdict(matrix, **{field: value})
            self.assertEqual(verdict['verdict'], 'Not compliant', field)
            self.assertTrue(verdict['fails'])
            self.assertIn(text, [item['message'] for item in verdict['items']])

    def test_listed_class_with_no_devices_fails(self):
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        for field in ('nic', 'transceiver', 'nvme'):
            verdict = self._verdict(matrix, **{field: {}})
            self.assertEqual(verdict['verdict'], 'Not compliant', field)
            self.assertTrue(any('not reported' in item['message'] for item in verdict['items']))

    def test_class_the_row_omits_is_not_constrained(self):
        components = {'bios': ['2.0a']}
        extra = {'eth1': {'driver': 'ionic', 'version': '1', 'firmware': '1.2'}}
        self.assertEqual(
            self._verdict(_matrix([_row('BKC-A', components=components)]), nic=extra)['verdict'], 'Compliant'
        )

    def test_mixed_allowed_values_on_one_node_warn_without_failing(self):
        components = _approved_components()
        components['transceiver']['PN1']['firmware'] = ['4.1', '4.0']
        components['gpu_fw']['PM'] = ['07.85.22.02', '07.85.22.01']
        matrix = _matrix([_row('BKC-A', components=components)])
        mixed_ports = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.0'},
        }
        mixed_gpus = {
            '0': {'PLDM_BUNDLE': '01.26.01.03', 'PM': '07.85.22.02'},
            '1': {'PLDM_BUNDLE': '01.26.01.03', 'PM': '07.85.22.01'},
        }
        verdict = self._verdict(matrix, transceiver=mixed_ports, gpu_fw=mixed_gpus)
        self.assertEqual(verdict['verdict'], 'Compliant')
        self.assertFalse(verdict['fails'])
        self.assertEqual(verdict['summary'], 'WARN BKC-A mixed gpu_fw.PM, transceiver.PN1.firmware')
        self.assertEqual(len(verdict['warnings']), 2)
        self.assertIn('transceiver.PN1.firmware: 4.1, 4.0 on one node (all allowed)', verdict['warnings'])
        self.assertEqual(verdict['cells']['transceiver'], 'mixed')
        self.assertEqual(verdict['cells']['gpu_fw'], 'mixed')
        self.assertEqual(verdict['cells']['nic'], 'pass')
        record = vm.compliance_records({'skipped': '', 'nodes': {'n1': verdict}}, ['n1'])['n1']
        self.assertEqual(record['status'], 'pass')
        self.assertTrue(all(item['status'] == 'warn' for item in record['items']))

    def test_one_value_everywhere_or_a_single_allowed_value_does_not_warn(self):
        components = _approved_components()
        components['transceiver']['PN1']['firmware'] = ['4.1', '4.0']
        uniform = self._verdict(_matrix([_row('BKC-A', components=components)]))
        self.assertEqual(uniform['warnings'], [])
        self.assertEqual(uniform['summary'], 'BKC-A')
        mixed_ports = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.0'},
        }
        single = _matrix([_row('BKC-A', components=_approved_components())])
        verdict = self._verdict(single, transceiver=mixed_ports)
        self.assertEqual(verdict['verdict'], 'Not compliant')
        self.assertEqual(verdict['warnings'], [])

    def test_deprecated_row_keeps_both_warnings_in_the_summary(self):
        components = _approved_components()
        components['transceiver']['PN1']['firmware'] = ['4.1', '4.0']
        mixed_ports = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.0'},
        }
        matrix = _matrix([_row('BKC-OLD', status='deprecated', components=components)])
        verdict = self._verdict(matrix, transceiver=mixed_ports)
        self.assertEqual(verdict['verdict'], 'Compliant, deprecated')
        self.assertEqual(verdict['summary'], 'WARN BKC-OLD deprecated, mixed transceiver.PN1.firmware')

    def test_golden_pin_still_requires_its_device_and_ignores_others(self):
        document = vm.validate_golden(
            {'expected': {'nic': {'driver': 'bnxt_en', 'firmware_version': '237.1.148.0'}}}, 'fixture'
        )
        checks = vm.golden_checks(document)
        extra = {
            'eth0': {'driver': 'bnxt_en', 'version': '1.10.3', 'firmware': '237.1.148.0'},
            'eth1': {'driver': 'ionic', 'version': '1', 'firmware': '1.2'},
        }
        absent = {'eth1': {'driver': 'ionic', 'version': '1', 'firmware': '1.2'}}
        self.assertEqual(vm.evaluate_golden({'n1': _node(nic=extra)}, checks)['nodes']['n1']['status'], 'pass')
        result = vm.evaluate_golden({'n1': _node(nic=absent)}, checks)
        self.assertEqual(result['nodes']['n1']['status'], 'fail')
        self.assertIn('not reported', result['messages'][0])

    def test_no_rows_skips_compliance(self):
        result = vm.evaluate_compliance({'n1': _node()}, _matrix([]))
        self.assertEqual(result['skipped'], 'no version matrix')
        self.assertEqual(result['nodes'], {})

    def test_missing_firmware_id_and_empty_list(self):
        missing = _node(gpu_fw={'0': {'PM': '07.85.22.02'}})
        empty = _node(gpu_fw={'0': vm.UNAVAILABLE})
        matrix = _matrix([_row('BKC-A', components={'gpu_fw': {'PLDM_BUNDLE': ['01.26.01.03']}})])
        missing_items = vm.evaluate_compliance({'n1': missing}, matrix)['nodes']['n1']['items']
        self.assertTrue(any('not reported' in item['message'] for item in missing_items))
        empty_verdict = vm.evaluate_compliance({'n1': empty}, matrix)['nodes']['n1']
        self.assertIn('firmware list unavailable gpu 0', empty_verdict['items'][0]['message'])

    def test_env_required_value_presence_and_unset(self):
        matrix = _matrix(
            [_row('BKC-A', components={'bios': ['2.0a']}, required={'ROCM_PATH': '/opt/rocm', 'HIP_PATH': None})]
        )
        wrong = _node(
            env={
                'ROCM_PATH': '/wrong',
                'HIP_PATH': '/opt/rocm',
                'HIP_VISIBLE_DEVICES': None,
                'ROCR_VISIBLE_DEVICES': None,
            }
        )
        unset = _node(env={'ROCM_PATH': None, 'HIP_VISIBLE_DEVICES': None, 'ROCR_VISIBLE_DEVICES': None})
        set_hidden = _node(
            env={
                'ROCM_PATH': '/opt/rocm',
                'HIP_PATH': '/opt/rocm',
                'HIP_VISIBLE_DEVICES': '0',
                'ROCR_VISIBLE_DEVICES': None,
            }
        )
        self.assertEqual(vm.evaluate_compliance({'n1': wrong}, matrix)['nodes']['n1']['verdict'], 'Not compliant')
        self.assertEqual(vm.evaluate_compliance({'n1': unset}, matrix)['nodes']['n1']['verdict'], 'Not compliant')
        hidden = vm.evaluate_compliance({'n1': set_hidden}, matrix)['nodes']['n1']
        self.assertEqual(hidden['verdict'], 'Not compliant')
        self.assertTrue(any('HIP_VISIBLE_DEVICES' in item['message'] for item in hidden['items']))
        present = _node(
            env={
                'ROCM_PATH': '/opt/rocm',
                'HIP_PATH': '/anywhere',
                'HIP_VISIBLE_DEVICES': None,
                'ROCR_VISIBLE_DEVICES': None,
            }
        )
        self.assertEqual(vm.evaluate_compliance({'n1': present}, matrix)['nodes']['n1']['verdict'], 'Compliant')


class TestUnreachable(unittest.TestCase):
    def _orch(self, outputs):
        orch = MagicMock()
        orch.hosts = list(outputs)
        orch.all.exec.return_value = outputs
        return orch

    def test_a_host_without_a_section_marker_is_unreachable(self):
        failure = "('Authentication error while connecting to %s:%s', 'n2', 22, SocketSendError(), 3, 3)\nABORT: Host Unreachable Error\n"
        reached = 'CVS_VM_SECTION sudo\nyes\nCVS_VM_SECTION os\nUbuntu 22.04.5 LTS\n'
        inventories, sudo, unreachable = vm.collect_inventory(
            self._orch({'n1': reached, 'n2': failure, 'n3': '', 'n4': None}), []
        )
        self.assertEqual(sorted(unreachable), ['n2', 'n3', 'n4'])
        self.assertIn('Authentication error', unreachable['n2'])
        self.assertEqual(unreachable['n3'], 'no output')
        self.assertEqual(inventories['n1']['os'], 'Ubuntu 22.04.5 LTS')
        self.assertEqual(inventories['n2']['os'], vm.UNAVAILABLE)
        self.assertFalse(sudo['n2'])

    def test_messages_and_records_name_each_unreachable_node(self):
        unreachable = {'n2': 'connection refused'}
        self.assertEqual(vm.unreachable_messages(unreachable), ['n2 unreachable: connection refused'])
        record = vm.unreachable_records(unreachable)['n2']
        self.assertEqual(record['status'], 'fail')
        self.assertEqual(record['items_summary'], 'unreachable: connection refused')
        self.assertEqual(record['items'][0]['name'], 'connection')
        self.assertEqual(vm.unreachable_messages({}), [])
        self.assertEqual(vm.unreachable_records({}), {})

    def test_drift_without_a_readable_reference_fails_every_node(self):
        result = vm.drift_without_reference(['n2', 'n3'], 'n1')
        self.assertEqual(result['reference'], 'n1')
        self.assertEqual({info['status'] for info in result['nodes'].values()}, {'fail'})
        self.assertEqual(
            result['messages'],
            [
                'n2 drift not evaluated: reference n1 is unreachable',
                'n3 drift not evaluated: reference n1 is unreachable',
            ],
        )
        self.assertEqual(result['groups'], {'drifted': [], 'consistent': [], 'reported': []})

    def test_version_page_lists_unreachable_nodes(self):
        page = vm.render_version_page(
            {
                'drift': vm.evaluate_drift({'n1': _node()}, 'n1'),
                'compliance': vm.evaluate_compliance({'n1': _node()}, _matrix([])),
                'inventories': {'n1': _node(), 'n2': {}},
                'unreachable': {'n2': 'connection refused'},
                'sudo': {'n1': True, 'n2': False},
            }
        )
        self.assertIn('Could not read 1 node(s)', page)
        self.assertIn('n2: connection refused', page)


class TestMatrixValidation(unittest.TestCase):
    def test_sample_matrices_are_blank_templates(self):
        mi3 = json.loads((_SAMPLE_DIR / 'mi3xx.json').read_text())
        mi4 = json.loads((_SAMPLE_DIR / 'mi4xx.json').read_text())
        mi3_keys = {path for path in _key_paths(mi3) if path[0] != 'skus'}
        mi4_keys = {path for path in _key_paths(mi4) if path[0] != 'skus'}
        ifoe_keys = {
            ('bkcs', name)
            for component in ('ifoe_fw', 'ifoe_kmod')
            for name in (component, f'_example_{component}', f'_comment_{component}')
        }
        self.assertEqual(mi4_keys - mi3_keys, ifoe_keys)
        self.assertEqual(mi3_keys - mi4_keys, set())
        self.assertEqual(list(mi4['skus']), ['MI455X'])
        self.assertEqual(mi4['bkcs'][0]['ifoe_fw'], [])
        self.assertEqual(mi4['bkcs'][0]['ifoe_kmod'], [])
        self.assertNotIn('mi325', json.dumps(mi4).lower())
        with self.assertRaises(vm.MatrixError):
            vm.load_matrix(_SAMPLE_DIR / 'mi4xx.json')
        self.assertEqual(mi3['schema_version'], '')
        self.assertEqual(mi3['platform'], '')
        self.assertEqual(mi3['bkcs'][0]['bkc_id'], '')
        self.assertEqual(mi3['bkcs'][0]['status'], '')
        self.assertEqual(mi3['bkcs'][0]['bios'], [])
        self.assertEqual(mi3['bkcs'][0]['gpu_fw']['PM'], [])
        self.assertEqual(mi3['bkcs'][0]['transceiver']['EOLQ134HG5HMSL4']['firmware'], [])
        with self.assertRaises(vm.MatrixError) as caught:
            vm.load_matrix(_SAMPLE_DIR / 'mi3xx.json')
        self.assertIn('schema_version', str(caught.exception))

    def test_underscore_keys_are_examples_and_are_ignored(self):
        entry = _flat(
            'BKC-A',
            _comment='ignored',
            _example_rocm=['9.9.9'],
            rocm=['7.14.1'],
            gpu_fw={'_example_PM': ['0'], 'PM': ['1']},
            nic={'bnxt_en': {'_comment': 'ethtool -i', 'version': ['1.0']}},
        )
        matrix = vm.validate_matrix(
            {
                '_comment': 'ignored',
                'schema_version': 1,
                'platform': 'mi3xx',
                'skus': {'MI325X': {'_example_match': {'market_name': ['AMD Instinct MI325X']}}},
                'bkcs': [entry],
            },
            'fixture',
        )
        self.assertNotIn('_comment', matrix)
        self.assertNotIn('_example_match', matrix['skus']['MI325X'])
        row = matrix['bkcs'][0]
        self.assertNotIn('_example_rocm', row)
        self.assertEqual(row['components']['rocm'], ['7.14.1'])
        self.assertEqual(row['components']['gpu_fw'], {'PM': ['1']})
        self.assertEqual(row['components']['nic'], {'bnxt_en': {'version': ['1.0']}})

    def test_blank_matrix_path_loads_nothing(self):
        self.assertEqual(vm.load_configured_matrix({'version_matrix_file': '  '}), (None, ''))
        self.assertEqual(vm.load_configured_matrix({}), (None, ''))

    def test_configured_matrix_path_loads_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'site_matrix.json')
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump(
                    {'schema_version': 1, 'platform': 'mi325', 'skus': _SKU, 'bkcs': [_flat('BKC-A', rocm=['7.14.1'])]},
                    handle,
                )
            matrix, label = vm.load_configured_matrix({'version_matrix_file': path})
        self.assertEqual(matrix['bkcs'][0]['bkc_id'], 'BKC-A')
        self.assertEqual(label, path)

    def test_a_home_relative_path_is_expanded(self):
        with tempfile.TemporaryDirectory() as home:
            with open(os.path.join(home, 'site_matrix.json'), 'w', encoding='utf-8') as handle:
                json.dump(
                    {'schema_version': 1, 'platform': 'mi325', 'skus': _SKU, 'bkcs': [_flat('BKC-A', rocm=['7.14.1'])]},
                    handle,
                )
            with open(os.path.join(home, 'expected.json'), 'w', encoding='utf-8') as handle:
                json.dump({'expected': {'bios_version': '2.0a'}}, handle)
            with patch.dict(os.environ, {'HOME': home}):
                matrix, _label = vm.load_configured_matrix({'version_matrix_file': '~/site_matrix.json'})
                document, _path = vm.load_golden_config({'expected_values_file': '~/expected.json'})
        self.assertEqual(matrix['bkcs'][0]['bkc_id'], 'BKC-A')
        self.assertEqual([item['key'] for item in vm.golden_checks(document)], ['bios'])

    def test_a_missing_file_is_named_as_given(self):
        with self.assertRaises(vm.MatrixError) as caught:
            vm.load_matrix('/nonexistent/matrix.json')
        self.assertIn('file not found', str(caught.exception))

    def test_blank_golden_path_loads_nothing(self):
        document, path = vm.load_golden_config({'expected_values_file': '  '})
        self.assertIsNone(document)
        self.assertEqual(path, '')
        self.assertEqual(vm.golden_checks(document), [])
        self.assertEqual(vm.golden_env_names(document), [])
        self.assertEqual(vm.evaluate_golden({'n1': _node()}, [])['skipped'], 'no expected values set')

    def test_packaged_golden_template_is_blank_and_checks_nothing(self):
        path = _SAMPLE_DIR / 'expected_values.json'
        document, _path = vm.load_golden_config({'expected_values_file': str(path)})
        self.assertEqual(vm.golden_checks(document), [])
        self.assertEqual(vm.golden_env_names(document), [])
        self.assertEqual(vm.evaluate_golden({'n1': _node()}, [])['skipped'], 'no expected values set')

        def filled(value):
            if isinstance(value, dict):
                return any(filled(item) for key, item in value.items() if not key.startswith('_'))
            return value not in ('', None)

        self.assertFalse(filled(json.loads(path.read_text())['expected']))

    def test_packaged_golden_template_has_an_example_for_every_value(self):
        expected = json.loads((_SAMPLE_DIR / 'expected_values.json').read_text())['expected']

        def missing(section, prefix=''):
            for key, value in section.items():
                if key.startswith('_'):
                    continue
                if isinstance(value, dict):
                    yield from missing(value, f'{prefix}{key}.')
                elif f'_example_{key}' not in section and key not in ('required_env',):
                    yield f'{prefix}{key}'

        self.assertEqual(list(missing(expected)), [])

    def test_mi4xx_example_sku_match_is_valid_once_uncommented(self):
        mi4 = json.loads((_SAMPLE_DIR / 'mi4xx.json').read_text())
        match = mi4['skus']['MI455X']['_example_match']
        document = {'schema_version': 1, 'platform': 'mi455', 'skus': {'MI455X': {'match': match}}, 'bkcs': []}
        self.assertEqual(vm.validate_matrix(document, 'fixture')['skus']['MI455X']['match'], match)

    def test_set_golden_value_fails_only_that_key(self):
        document = vm.validate_golden(
            {'expected': {'bios_version': '2.0a', 'kernel_version': '', 'gpu_fw': {'PM': ''}}},
            'fixture',
        )
        checks = vm.golden_checks(document)
        self.assertEqual([item['key'] for item in checks], ['bios'])
        result = vm.evaluate_golden({'n1': _node(bios='1.9c')}, checks)
        self.assertIn('bios: 1.9c (expected: 2.0a)', result['messages'][0])

    def test_golden_vendor_values_are_checked_only_when_set(self):
        document = vm.validate_golden(
            {'expected': {'system_vendor': 'Supermicro', 'board_name': '', 'bmc_vendor': ' '}}, 'fixture'
        )
        checks = vm.golden_checks(document)
        self.assertEqual([item['key'] for item in checks], ['system_vendor'])
        result = vm.evaluate_golden({'n1': _node(system_vendor='Dell Inc.')}, checks)
        self.assertIn('system_vendor: Dell Inc. (expected: Supermicro)', result['messages'][0])
        self.assertEqual(vm.evaluate_golden({'n1': _node(system_vendor='Supermicro')}, checks)['messages'], [])

    def test_nic_version_without_driver_is_rejected(self):
        with self.assertRaises(vm.MatrixError) as caught:
            vm.validate_golden({'expected': {'nic': {'driver': '', 'driver_version': '1.0'}}}, 'fixture')
        self.assertIn('nic.driver', str(caught.exception))

    def test_each_validation_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'bad.json')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write('{')
            with self.assertRaises(vm.MatrixError) as caught:
                vm.load_matrix(path)
            self.assertIn('json', str(caught.exception))

        def reject(data, key):
            with self.assertRaises(vm.MatrixError) as caught:
                vm.validate_matrix(data, 'fixture')
            self.assertIn(key, str(caught.exception))

        base = _matrix([_row('BKC-A')])
        reject({**base, 'schema_version': 2}, 'schema_version')
        reject({**base, 'bkcs': [_row('BKC-A'), _row('BKC-A')]}, 'bkc_id')
        empty_skus = _row('BKC-A')
        empty_skus['skus'] = []
        reject({**base, 'bkcs': [empty_skus]}, 'skus')
        reject({**base, 'bkcs': [_row('BKC-A', skus=['NO-SUCH'])]}, 'skus')
        reject({**base, 'bkcs': [_row('BKC-A', components={'bios': '2.0a'})]}, 'bios')
        reject({**base, 'bkcs': [_row('BKC-A', status='draft')]}, 'status')
        reject({**base, 'bkcs': [_row('BKC-A', components={'not_a_component': ['x']})]}, 'not_a_component')
        reject({**base, 'bkcs': [_row('BKC-A', required={'SLURM_JOB_ID': '1'})]}, 'SLURM_JOB_ID')

    def test_flat_entry_folds_into_components(self):
        entry = _flat(
            'BKC-A',
            comments='note',
            PLDM_BUNDLE={'bundle': ['01.26.01.03'], 'ifwi': ['00192194']},
            gpu_fw={'PM': ['07.85.22.02']},
            rocm=['7.14.1'],
            nic={'bnxt_en': {'version': ['1.10.3']}},
        )
        row = _matrix([entry])['bkcs'][0]
        self.assertEqual(row['reference'], 'note')
        self.assertEqual(row['unset_env'], [])
        self.assertEqual(row['components']['gpu_fw'], {'PM': ['07.85.22.02'], 'PLDM_BUNDLE': ['01.26.01.03']})
        self.assertEqual(row['components']['gpu_ifwi'], ['00192194'])
        self.assertEqual(row['components']['rocm'], ['7.14.1'])
        self.assertEqual(row['components']['nic'], {'bnxt_en': {'version': ['1.10.3']}})

    def test_sku_without_match_is_found_by_name_in_market_name(self):
        matrix = _matrix([_flat('BKC-A', rocm=['7.14.1'])], skus={'MI325X': {}})
        self.assertEqual(vm._match_sku(matrix, 'AMD Instinct MI325X', '0x74a5'), 'MI325X')
        self.assertIsNone(vm._match_sku(matrix, 'AMD Instinct MI300X', '0x74a1'))

    def test_flat_entry_validation_rules(self):
        def reject(rows, key, skus=None):
            data = {'schema_version': 1, 'platform': 'mi3xx', 'skus': skus or {'MI325X': {}}, 'bkcs': rows}
            with self.assertRaises(vm.MatrixError) as caught:
                vm.validate_matrix(data, 'fixture')
            self.assertIn(key, str(caught.exception))

        reject([_flat('A', rocm='7.14.1')], 'rocm')
        reject([_flat('A', gpu_firmware={'PM': ['1']})], 'gpu_firmware')
        reject([_flat('A', comments='x', reference='y', rocm=['7'])], 'reference')
        reject([_flat('A', comments=3, rocm=['7'])], 'comments')
        reject([_flat('A', components={'rocm': ['7']}, bios=['2.0a'])], 'bios')
        reject([_flat('A', PLDM_BUNDLE={'bundle': ['1'], 'extra': ['2']})], 'extra')
        reject([_flat('A', PLDM_BUNDLE={'bundle': ['1']}, gpu_fw={'PLDM_BUNDLE': ['2']})], 'PLDM_BUNDLE')
        reject([_flat('A', PLDM_BUNDLE={'ifwi': ['1']}, gpu_ifwi=['2'])], 'gpu_ifwi')
        reject([_flat('A', rocm=['7'])], 'rocm', skus={'MI325X': {'rocm': ['7']}})

    def test_enforce_flag(self):
        self.assertTrue(vm.parse_enforce('True'))
        self.assertFalse(vm.parse_enforce('False'))
        with self.assertRaises(vm.SetupError):
            vm.parse_enforce('maybe')


class TestReport(unittest.TestCase):
    def test_page_marks_mixed_allowed_values(self):
        components = _approved_components()
        components['transceiver']['PN1']['firmware'] = ['4.1', '4.0']
        matrix = _matrix([_row('BKC-A', components=components)])
        mixed_ports = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.0'},
        }
        inventories = {'n1': _node(transceiver=mixed_ports)}
        page = vm.render_version_page(
            {
                'inventories': inventories,
                'sudo': {'n1': True},
                'matrix': matrix,
                'drift': vm.evaluate_drift(inventories, 'n1'),
                'compliance': vm.evaluate_compliance(inventories, matrix),
            }
        )
        self.assertIn('class="mixed">≈', page)
        self.assertIn('n1: transceiver.PN1.firmware: 4.1, 4.0 on one node (all allowed)', page)

    def test_summary_lines_count_passing_nodes(self):
        inventories = {'n1': _node(), 'n2': _node(bios='1.9c')}
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        drift = vm.evaluate_drift(inventories, 'n1')
        self.assertEqual(vm.drift_summary(drift), 'Version drift: 1/2 nodes pass (reference n1)')
        compliance = vm.evaluate_compliance(inventories, matrix)
        self.assertEqual(vm.compliance_summary(compliance, True), 'Version matrix: 1/2 nodes compliant (enforced)')
        self.assertEqual(vm.compliance_summary(compliance, False), 'Version matrix: 1/2 nodes compliant (not enforced)')
        golden = vm.evaluate_golden(inventories, [{'key': 'bios', 'kind': 'scalar', 'approved': ['2.0a']}])
        self.assertEqual(vm.golden_summary(golden), 'Expected values: 1/2 nodes match')

    def test_terminal_summary_lines_cover_every_check(self):
        inventories = {'n1': _node(), 'n2': _node(bios='1.9c')}
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        checks = [{'key': 'bios', 'kind': 'scalar', 'approved': ['2.0a']}]

        def run_for(nodes, matrix_doc, golden_checks, enforce=True, unreachable=None):
            return {
                'drift': vm.evaluate_drift(nodes, 'n1'),
                'compliance': vm.evaluate_compliance(nodes, matrix_doc),
                'golden': vm.evaluate_golden(nodes, golden_checks),
                'enforce': enforce,
                'unreachable': unreachable or {},
            }

        lines = vm.terminal_summary_lines(run_for(inventories, matrix, checks))
        self.assertEqual(
            lines,
            [
                ('FAIL', 'Version drift: 1/2 nodes pass (reference n1)'),
                ('FAIL', 'Version matrix: 1/2 nodes compliant (enforced)'),
                ('FAIL', 'Expected values: 1/2 nodes match'),
            ],
        )
        warned = vm.terminal_summary_lines(run_for(inventories, matrix, checks, enforce=False))
        self.assertEqual(warned[1], ('WARN', 'Version matrix: 1/2 nodes compliant (not enforced)'))
        same = {'n1': _node(), 'n2': _node()}
        passing = vm.terminal_summary_lines(run_for(same, matrix, checks))
        self.assertEqual([status for status, _text in passing], ['PASS', 'PASS', 'PASS'])
        skipped = vm.terminal_summary_lines(run_for(same, _matrix([]), [], unreachable={'n3': 'refused'}))
        self.assertEqual(
            skipped,
            [
                ('PASS', 'Version drift: 2/2 nodes pass (reference n1)'),
                ('SKIP', 'Version matrix: skipped (no version matrix)'),
                ('SKIP', 'Expected values: skipped (no expected values set)'),
                ('FAIL', 'Unreachable: 1 node(s) not compared: n3'),
            ],
        )

    def test_nothing_reachable_is_a_failure_not_a_pass(self):
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        checks = [{'key': 'bios', 'kind': 'scalar', 'approved': ['2.0a']}]
        run = {
            'inventories': {'n1': {}, 'n2': {}},
            'sudo': {'n1': False, 'n2': False},
            'matrix': matrix,
            'drift': vm.drift_without_reference([], 'n1'),
            'compliance': vm.evaluate_compliance({}, matrix),
            'golden': vm.evaluate_golden({}, checks),
            'enforce': False,
            'unreachable': {'n1': 'refused', 'n2': 'refused'},
        }
        lines = vm.terminal_summary_lines(run)
        self.assertEqual(
            lines,
            [
                ('FAIL', 'Version drift: no reachable node to compare (reference n1)'),
                ('FAIL', 'Version matrix: no reachable node to compare'),
                ('FAIL', 'Expected values: no reachable node to compare'),
                ('FAIL', 'Unreachable: 2 node(s) not compared: n1, n2'),
            ],
        )
        page = vm.render_version_page(run)
        self.assertNotIn('class="pass"', page)
        self.assertNotIn('0 node(s)', page)
        for title in ('Drift', 'Version matrix', 'Expected values'):
            self.assertIn(f'<strong>{title}: FAIL</strong> · no reachable node to compare', page)

    def test_ifoe_firmware_from_several_devices_does_not_break_the_page(self):
        node = _node(ifoe_fw=['0.14.15', '0.14.16'])
        matrix = _matrix([_row('BKC-A', components={'bios': ['2.0a']})])
        page = vm.render_version_page(
            {
                'inventories': {'n1': node},
                'sudo': {'n1': True},
                'matrix': matrix,
                'drift': vm.evaluate_drift({'n1': node}, 'n1'),
                'compliance': vm.evaluate_compliance({'n1': node}, matrix),
                'golden': {'skipped': 'expected_values_file not set', 'nodes': {}, 'messages': []},
                'enforce': True,
            }
        )
        self.assertIn('0.14.15, 0.14.16', page)

    def test_page_states_the_drift_verdict(self):
        def page_for(inventories):
            matrix = _matrix([])
            return vm.render_version_page(
                {
                    'inventories': inventories,
                    'sudo': {node: True for node in inventories},
                    'matrix': matrix,
                    'drift': vm.evaluate_drift(inventories, 'n1'),
                    'compliance': vm.evaluate_compliance(inventories, matrix),
                }
            )

        failing = page_for({'n1': _node(), 'n2': _node(bios='1.9c')})
        self.assertIn('Drift: FAIL', failing)
        self.assertIn('1 of 2 node(s) differ from reference n1: n2', failing)
        passing = page_for({'n1': _node(), 'n2': _node()})
        self.assertIn('Drift: PASS', passing)
        self.assertIn('all 2 node(s) match reference n1', passing)

    def test_page_explains_a_reference_node_that_fails_on_its_own(self):
        mixed = {
            'eth0': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.1'},
            'eth1': {'part': 'PN1', 'revision': 'A0', 'firmware': '4.0'},
        }
        inventories = {'n1': _node(transceiver=mixed), 'n2': _node(transceiver=mixed)}
        matrix = _matrix([])
        page = vm.render_version_page(
            {
                'inventories': inventories,
                'sudo': {'n1': True, 'n2': True},
                'matrix': matrix,
                'drift': vm.evaluate_drift(inventories, 'n1'),
                'compliance': vm.evaluate_compliance(inventories, matrix),
            }
        )
        self.assertIn('2 of 2 node(s) failed: n1 (reference), n2', page)
        self.assertIn('the reference node failed on its own', page)
        self.assertIn('differs across devices (4.1, 4.0)', page)
        self.assertNotIn('failed against reference', page)

    def test_page_states_matrix_and_expected_verdicts(self):
        inventories = {'n1': _node(), 'n2': _node(bios='1.9c')}
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        checks = [{'key': 'bios', 'kind': 'scalar', 'approved': ['2.0a']}]

        def page_for(nodes, matrix_doc, golden_checks, enforce=True):
            return vm.render_version_page(
                {
                    'inventories': nodes,
                    'sudo': {node: True for node in nodes},
                    'matrix': matrix_doc,
                    'drift': vm.evaluate_drift(nodes, 'n1'),
                    'compliance': vm.evaluate_compliance(nodes, matrix_doc),
                    'golden': vm.evaluate_golden(nodes, golden_checks),
                    'enforce': enforce,
                }
            )

        failing = page_for(inventories, matrix, checks)
        self.assertIn('Version matrix: FAIL', failing)
        self.assertIn('1 of 2 node(s) not compliant: n2', failing)
        self.assertNotIn('enforcement is off', failing)
        self.assertIn('Expected values: FAIL', failing)
        self.assertIn('1 of 2 node(s) differ: n2', failing)
        self.assertIn('n2 bios: 1.9c (expected: 2.0a)', failing)
        recorded = page_for(inventories, matrix, checks, enforce=False)
        self.assertIn('enforcement is off, so the test still passes', recorded)
        passing = page_for({'n1': _node(), 'n2': _node()}, matrix, checks)
        self.assertIn('Version matrix: PASS', passing)
        self.assertIn('all 2 node(s) compliant', passing)
        self.assertIn('Expected values: PASS', passing)
        self.assertIn('all 2 node(s) match', passing)
        skipped = vm.render_version_page(
            {
                'inventories': inventories,
                'sudo': {'n1': True, 'n2': True},
                'matrix': _matrix([]),
                'drift': vm.evaluate_drift(inventories, 'n1'),
                'compliance': vm.evaluate_compliance(inventories, _matrix([])),
                'golden': {'skipped': 'expected_values_file not set', 'nodes': {}, 'messages': []},
            }
        )
        self.assertIn('Version matrix: skipped', skipped)
        self.assertIn('no version matrix', skipped)
        self.assertIn('Expected values: skipped', skipped)
        self.assertIn('expected_values_file not set', skipped)

    def test_page_and_records(self):
        matrix = _matrix([_row('BKC-A', components=_approved_components())])
        inventories = {'n1': _node(), 'n2': _node(bios='1.9c')}
        drift = vm.evaluate_drift(inventories, 'n1')
        compliance = vm.evaluate_compliance(inventories, matrix)
        run = {
            'inventories': inventories,
            'sudo': {'n1': True, 'n2': False},
            'matrix': matrix,
            'matrix_label': 'mi3xx.json',
            'drift': drift,
            'compliance': compliance,
            'mode': 'SSH',
            'shell': 'non-interactive SSH shell',
            'reference_source': 'head node',
        }
        page = vm.render_version_page(run)
        self.assertIn('Not compliant', page)
        self.assertIn('n2', page)
        self.assertIn('BKC-A', page)
        records = vm.drift_records(drift)
        self.assertEqual(records['n1']['status'], 'pass')
        self.assertEqual(records['n2']['status'], 'fail')
        compliance_records = vm.compliance_records(compliance, inventories)
        self.assertEqual(compliance_records['n2']['status'], 'fail')
        document = json.loads(vm.render_inventory_json(run))
        self.assertEqual(document['nodes']['n1']['bios'], '2.0a')
        skipped = vm.compliance_records(vm.evaluate_compliance(inventories, _matrix([])), inventories)
        self.assertEqual(skipped['n1']['status'], 'na')

    def test_checked_versions_are_logged_per_node(self):
        inventories = {
            'n1': _node(),
            'n2': _node(
                gpu_fw={
                    '0': {'PLDM_BUNDLE': '01.26.01.03'},
                    '1': {'PLDM_BUNDLE': '01.25.06.08'},
                }
            ),
        }
        compliance = {
            'skipped': '',
            'nodes': {
                'n1': {'bkc_id': 'BKC-A', 'summary': 'BKC-A'},
                'n2': {'bkc_id': 'BKC-A', 'summary': '1/1 closest BKC-A'},
            },
            'messages': [],
        }
        with self.assertLogs(level='INFO') as captured:
            vm.log_checked_versions(inventories, compliance)
        text = '\n'.join(captured.output)
        self.assertIn('Host == n1 ==', text)
        self.assertIn('BKC: BKC-A', text)
        self.assertIn('BIOS: 2.0a', text)
        self.assertIn('BMC: 1.11', text)
        self.assertIn('ROCm: 7.14.1', text)
        self.assertIn('AMDGPU: 6.19.14.31400100', text)
        self.assertIn('GPU firmware PLDM_BUNDLE: 01.26.01.03', text)
        self.assertIn('NIC firmware eth0 (bnxt_en): 237.1.148.0', text)
        self.assertIn('GPU firmware PLDM_BUNDLE: gpu 0 01.26.01.03, gpu 1 01.25.06.08', text)

    def test_skipped_matrix_logs_the_skip_as_the_bkc(self):
        compliance = {'skipped': 'no version matrix', 'nodes': {}, 'messages': []}
        with self.assertLogs(level='INFO') as captured:
            vm.log_checked_versions({'n1': _node()}, compliance)
        self.assertIn('BKC: no version matrix', '\n'.join(captured.output))
