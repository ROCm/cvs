'''Unit tests for the kernel parameters check.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib.preflight.host_kernel_params import (
    KernelParamsCheck,
    options_of,
    parse_cmdline,
    token_present,
)

TUNED_CMDLINE = (
    'BOOT_IMAGE=/vmlinuz-6.8 root=/dev/nvme0n1p2 ro pci=realloc=off,bfsort iommu=pt '
    'numa_balancing=disable modprobe.blacklist=amdgpu intel_iommu=on'
)


def _probe(cmdline=TUNED_CMDLINE, vendor='GenuineIntel', numa='0', initstate='live', product='Helios 8x'):
    return (
        f'CMDLINE={cmdline}\nCPU_VENDOR={vendor}\nNUMA_BALANCING={numa}\n'
        f'AMDGPU_INITSTATE={initstate}\nPRODUCT_NAME={product}\n'
    )


def _evaluate(output, **kwargs):
    return KernelParamsCheck(MagicMock(), **kwargs).evaluate_node('n1', output)


class TestParseCmdline(unittest.TestCase):
    def test_last_value_of_a_key_wins_and_differing_scalars_are_reported(self):
        params, duplicates = parse_cmdline('iommu=off ro iommu=pt')
        self.assertEqual(params, {'iommu': 'pt', 'ro': None})
        self.assertEqual(duplicates, {'iommu': ['off', 'pt']})

    def test_repeating_the_same_scalar_is_not_a_duplicate(self):
        self.assertEqual(parse_cmdline('iommu=pt iommu=pt')[1], {})

    def test_comma_list_keys_merge_their_options_and_are_never_duplicates(self):
        params, duplicates = parse_cmdline('pci=realloc=off pci=bfsort')
        self.assertEqual(params['pci'], 'realloc=off,bfsort')
        self.assertEqual(duplicates, {})

    def test_merged_options_keep_first_seen_order_without_repeats(self):
        params, _ = parse_cmdline('pci=realloc=off,bfsort modprobe.blacklist=a modprobe.blacklist=b,a pci=bfsort')
        self.assertEqual(params['pci'], 'realloc=off,bfsort')
        self.assertEqual(params['modprobe.blacklist'], 'a,b')

    def test_comma_key_without_a_value_stays_bare_until_another_occurrence_has_options(self):
        self.assertIsNone(parse_cmdline('pci')[0]['pci'])
        self.assertEqual(parse_cmdline('pci pci=bfsort')[0]['pci'], 'bfsort')

    def test_quoted_values_stay_together(self):
        params, _ = parse_cmdline('console=ttyS0 foo="a b"')
        self.assertEqual(params['foo'], 'a b')

    def test_unbalanced_quote_falls_back_to_whitespace_split(self):
        params, _ = parse_cmdline('foo="a b')
        self.assertEqual(params, {'foo': '"a', 'b': None})

    def test_options_of(self):
        self.assertEqual(options_of({'pci': 'realloc=off,bfsort'}, 'pci'), {'realloc=off', 'bfsort'})
        self.assertEqual(options_of({'ro': None}, 'ro'), set())
        self.assertEqual(options_of({}, 'pci'), set())


class TestTokenPresent(unittest.TestCase):
    def test_amd_iommu_does_not_satisfy_iommu(self):
        params, _ = parse_cmdline('amd_iommu=pt')
        self.assertFalse(token_present(params, 'iommu=pt'))

    def test_one_pci_value_satisfies_both_pci_tokens(self):
        params, _ = parse_cmdline('pci=realloc=off,bfsort')
        self.assertTrue(token_present(params, 'pci=realloc=off'))
        self.assertTrue(token_present(params, 'pci=bfsort'))

    def test_comma_option_must_match_exactly(self):
        params, _ = parse_cmdline('pci=realloc=on')
        self.assertFalse(token_present(params, 'pci=realloc=off'))

    def test_scalar_needs_the_same_value(self):
        params, _ = parse_cmdline('iommu=off')
        self.assertFalse(token_present(params, 'iommu=pt'))

    def test_bare_key(self):
        params, _ = parse_cmdline('nomodeset')
        self.assertTrue(token_present(params, 'nomodeset'))
        self.assertFalse(token_present(params, 'quiet'))

    def test_separate_occurrences_of_a_comma_key_each_count(self):
        params, _ = parse_cmdline('pci=realloc=off pci=bfsort')
        self.assertTrue(token_present(params, 'pci=realloc=off'))
        self.assertTrue(token_present(params, 'pci=bfsort'))
        self.assertFalse(token_present(params, 'pci=nomsi'))


class TestEvaluate(unittest.TestCase):
    def test_tuned_intel_node_has_no_findings(self):
        found = _evaluate(_probe())
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))
        self.assertEqual(found['details']['product_name'], 'Helios 8x')

    def test_missing_parameter_message_names_what_was_found(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace('iommu=pt ', '')))
        self.assertEqual(found['mismatches'], ['Kernel parameter iommu=pt is not set (found: absent)'])

    def test_wrong_value_is_reported_with_the_value_found(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace('iommu=pt', 'iommu=off')))
        self.assertEqual(found['mismatches'], ['Kernel parameter iommu=pt is not set (found: off)'])
        self.assertEqual(found['warnings'], [])

    def test_amd_iommu_alone_leaves_iommu_missing(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace('iommu=pt ', 'amd_iommu=pt ')))
        self.assertEqual(found['mismatches'], ['Kernel parameter iommu=pt is not set (found: absent)'])

    def test_duplicate_scalar_is_a_warning_naming_both_values(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' iommu=off iommu=pt'))
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'],
            ['Kernel parameter iommu is given more than once (pt, off, pt); the last one applies'],
        )

    def test_intel_host_needs_intel_iommu(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace(' intel_iommu=on', '')))
        self.assertEqual(found['mismatches'], ['Kernel parameter intel_iommu=on is not set (found: absent)'])

    def test_amd_host_uses_required_amd_and_not_required_intel(self):
        cmdline = TUNED_CMDLINE.replace(' intel_iommu=on', '')
        self.assertEqual(_evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'))['mismatches'], [])
        found = _evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'), required_amd=['amd_iommu=on'])
        self.assertEqual(found['mismatches'], ['Kernel parameter amd_iommu=on is not set (found: absent)'])

    def test_pci_options_on_separate_arguments_pass(self):
        cmdline = TUNED_CMDLINE.replace('pci=realloc=off,bfsort', 'pci=realloc=off pci=bfsort')
        found = _evaluate(_probe(cmdline=cmdline))
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_unreadable_vendor_is_an_error_when_vendor_lists_are_set(self):
        found = _evaluate(_probe(vendor=''))
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('found: nothing', found['errors'][0])
        self.assertEqual(found['warnings'], [])

    def test_unrecognized_vendor_is_an_error_and_names_the_vendor(self):
        found = _evaluate(_probe(vendor='HygonGenuine'))
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('found: "HygonGenuine"', found['errors'][0])

    def test_unknown_vendor_error_survives_warn_mode(self):
        check = KernelParamsCheck(MagicMock(), on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(vendor='')}
        self.assertEqual(check.run()['n1']['status'], 'FAIL')

    def test_unknown_vendor_is_fine_when_both_vendor_lists_are_empty(self):
        found = _evaluate(_probe(vendor=''), required_intel=[], required_amd=[])
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_unknown_vendor_is_an_error_when_only_the_other_vendor_list_is_set(self):
        found = _evaluate(_probe(vendor=''), required_intel=[], required_amd=['amd_iommu=on'])
        self.assertEqual(len(found['errors']), 1)

    def test_forbidden_token(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' nomodeset'), forbidden=['nomodeset'])
        self.assertEqual(found['mismatches'], ['Kernel parameter nomodeset is set but must not be'])

    def test_numa_balancing_enabled_is_a_mismatch(self):
        found = _evaluate(_probe(numa='1'))
        self.assertEqual(
            found['mismatches'], ['NUMA balancing is on (/proc/sys/kernel/numa_balancing is 1), expected 0']
        )

    def test_numa_balancing_is_not_read_when_not_required(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'])
        self.assertEqual(found['mismatches'], [])

    def test_numa_balancing_required_by_the_applicable_vendor_list_is_read(self):
        cmdline = TUNED_CMDLINE.replace('numa_balancing=disable ', '') + ' numa_balancing=disable'
        found = _evaluate(
            _probe(cmdline=cmdline, numa='1'), required=['iommu=pt'], required_intel=['numa_balancing=disable']
        )
        self.assertEqual(
            found['mismatches'], ['NUMA balancing is on (/proc/sys/kernel/numa_balancing is 1), expected 0']
        )

    def test_numa_balancing_in_the_other_vendor_list_is_not_read(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'], required_amd=['numa_balancing=disable'])
        self.assertEqual(found['mismatches'], [])

    def test_numa_balancing_enable_is_checked_against_a_runtime_value_of_1(self):
        cmdline = TUNED_CMDLINE.replace('numa_balancing=disable', 'numa_balancing=enable')
        ok = _evaluate(_probe(cmdline=cmdline, numa='1'), required=['numa_balancing=enable'])
        self.assertEqual(ok['mismatches'], [])
        bad = _evaluate(_probe(cmdline=cmdline, numa='0'), required=['numa_balancing=enable'])
        self.assertEqual(
            bad['mismatches'], ['NUMA balancing is off (/proc/sys/kernel/numa_balancing is 0), expected 1']
        )

    def test_forbidden_numa_balancing_enable_fails_a_node_that_has_it_on(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'], forbidden=['numa_balancing=enable'])
        self.assertEqual(
            found['mismatches'],
            ['NUMA balancing is on (/proc/sys/kernel/numa_balancing is 1) but numa_balancing=enable is forbidden'],
        )
        self.assertEqual(
            _evaluate(_probe(numa='0'), required=['iommu=pt'], forbidden=['numa_balancing=enable'])['mismatches'], []
        )

    def test_forbidden_numa_balancing_disable_fails_a_node_that_has_it_off(self):
        found = _evaluate(_probe(numa='0'), required=['iommu=pt'], forbidden=['numa_balancing=disable'])
        self.assertIn(
            'NUMA balancing is off (/proc/sys/kernel/numa_balancing is 0) but numa_balancing=disable is forbidden',
            found['mismatches'],
        )

    def test_numa_balancing_listed_twice_is_reported_once(self):
        found = _evaluate(_probe(numa='1'), required_intel=['numa_balancing=disable'])
        self.assertEqual(len(found['mismatches']), 1)

    def test_unreadable_numa_balancing_is_an_error(self):
        found = _evaluate(_probe(numa=''))
        self.assertEqual(found['errors'], ['Cannot read /proc/sys/kernel/numa_balancing'])

    def test_blacklisted_amdgpu_that_is_not_live_is_an_error(self):
        found = _evaluate(_probe(initstate=''))
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('initstate: unreadable', found['errors'][0])

    def test_blacklisted_amdgpu_error_survives_warn_mode(self):
        results = KernelParamsCheck(MagicMock(), on_mismatch='warn')
        results.orch.all.exec.return_value = {'n1': _probe(initstate='coming')}
        self.assertEqual(results.run()['n1']['status'], 'FAIL')

    def test_empty_cmdline_is_an_error(self):
        found = _evaluate(_probe(cmdline=''))
        self.assertEqual(found['errors'], ['Cannot read /proc/cmdline: it is empty or missing'])
        self.assertIsNone(found['signature'])

    def test_warn_mode_keeps_the_node_passing(self):
        check = KernelParamsCheck(MagicMock(), on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(cmdline=TUNED_CMDLINE.replace('iommu=pt ', ''))}
        result = check.run()['n1']
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['warnings'], ['Kernel parameter iommu=pt is not set (found: absent)'])


class TestDrift(unittest.TestCase):
    def test_signature_leaves_out_per_node_keys(self):
        signature = _evaluate(_probe())['signature']
        self.assertNotIn('Kernel parameter BOOT_IMAGE', signature)
        self.assertNotIn('Kernel parameter root', signature)
        self.assertEqual(signature['Kernel parameter iommu'], 'pt')
        self.assertEqual(signature['Kernel parameter pci'], ['bfsort', 'realloc=off'])

    def test_a_parameter_the_config_does_not_name_is_compared(self):
        check = KernelParamsCheck(MagicMock(), drift='warn')
        odd = TUNED_CMDLINE + ' transparent_hugepage=never'
        check.orch.all.exec.return_value = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(cmdline=odd)}
        results = check.run()
        self.assertEqual(results['n3']['status'], 'PASS')
        self.assertEqual(
            results['n3']['warnings'],
            ['Kernel parameter transparent_hugepage never differs from 2/3 nodes in the cluster (absent)'],
        )
        self.assertEqual(results['n1']['warnings'], [])

    def test_ignore_list_is_configurable(self):
        check = KernelParamsCheck(MagicMock(), drift='warn', drift_ignore=[])
        other_root = TUNED_CMDLINE.replace('nvme0n1p2', 'sda2')
        check.orch.all.exec.return_value = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(cmdline=other_root)}
        self.assertIn('Kernel parameter root', check.run()['n3']['warnings'][0])

    def test_drift_fail_fails_the_odd_node_only(self):
        check = KernelParamsCheck(MagicMock(), drift='fail')
        odd = TUNED_CMDLINE + ' mitigations=off'
        check.orch.all.exec.return_value = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(cmdline=odd)}
        results = check.run()
        self.assertEqual([results[node]['status'] for node in ('n1', 'n2', 'n3')], ['PASS', 'PASS', 'FAIL'])

    def test_probe_reads_the_documented_files(self):
        command = KernelParamsCheck(MagicMock()).build_command()
        for fragment in (
            '/proc/cmdline',
            '/proc/cpuinfo',
            '/proc/sys/kernel/numa_balancing',
            '/sys/module/amdgpu/initstate',
            '/sys/class/dmi/id/product_name',
        ):
            self.assertIn(fragment, command)


if __name__ == '__main__':
    unittest.main()
