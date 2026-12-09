'''Unit tests for the kernel parameters check.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib.platform.host_kernel_params import (
    KernelParamsCheck,
    blacklisted_modules,
    parse_cmdline,
    resolve_options,
    token_present,
)
from cvs.parsers.schemas import HostKernelParamsConfig

TUNED_CMDLINE = (
    'BOOT_IMAGE=/vmlinuz-6.8 root=/dev/nvme0n1p2 ro pci=realloc=off,bfsort iommu=pt '
    'numa_balancing=disable modprobe.blacklist=amdgpu intel_iommu=on'
)


def _probe(cmdline=TUNED_CMDLINE, vendor='GenuineIntel', numa='0', initstate='live'):
    return f'CMDLINE={cmdline}\nCPU_VENDOR={vendor}\nNUMA_BALANCING={numa}\nAMDGPU_INITSTATE={initstate}\n'


def _check(**settings):
    return KernelParamsCheck(MagicMock(), HostKernelParamsConfig.model_validate(settings))


def _evaluate(output, **settings):
    return _check(**settings).evaluate_node('n1', output)


class TestParseCmdline(unittest.TestCase):
    def test_last_value_of_a_key_wins_and_differing_scalars_are_reported(self):
        params, duplicates = parse_cmdline('iommu=off ro iommu=pt')
        self.assertEqual(params, {'iommu': 'pt', 'ro': None})
        self.assertEqual(duplicates, [('iommu', ['off', 'pt'])])

    def test_repeating_the_same_scalar_is_not_a_duplicate(self):
        self.assertEqual(parse_cmdline('iommu=pt iommu=pt')[1], [])

    def test_options_on_separate_arguments_add_up(self):
        params, duplicates = parse_cmdline('pci=realloc=off pci=bfsort')
        self.assertEqual(params['pci'], {'realloc': 'off', 'bfsort': None})
        self.assertEqual(duplicates, [])

    def test_later_option_value_overrides_an_earlier_one_on_another_argument(self):
        params, duplicates = parse_cmdline('pci=realloc=off pci=realloc=on')
        self.assertEqual(params['pci'], {'realloc': 'on'})
        self.assertEqual(duplicates, [('pci option realloc', ['realloc=off', 'realloc=on'])])

    def test_later_option_value_overrides_an_earlier_one_in_the_same_argument(self):
        params, duplicates = parse_cmdline('pci=realloc=off,realloc=on')
        self.assertEqual(params['pci'], {'realloc': 'on'})
        self.assertEqual(len(duplicates), 1)

    def test_bare_realloc_means_realloc_on(self):
        self.assertEqual(parse_cmdline('pci=realloc=off pci=realloc')[0]['pci'], {'realloc': 'on'})

    def test_exclusive_option_cancels_its_partner(self):
        self.assertEqual(parse_cmdline('pci=bfsort pci=nobfsort')[0]['pci'], {'nobfsort': None})
        params, duplicates = parse_cmdline('intel_iommu=on intel_iommu=off')
        self.assertEqual(params['intel_iommu'], {'off': None})
        self.assertEqual(duplicates, [('intel_iommu option off/on', ['on', 'off'])])

    def test_no_prefix_is_not_treated_as_a_negation(self):
        self.assertEqual(parse_cmdline('pci=msi pci=nomsi')[0]['pci'], {'msi': None, 'nomsi': None})

    def test_repeating_the_same_option_is_not_a_duplicate(self):
        self.assertEqual(parse_cmdline('pci=bfsort pci=bfsort,realloc=off')[1], [])

    def test_blacklists_add_up_across_arguments(self):
        params, duplicates = parse_cmdline('modprobe.blacklist=a modprobe.blacklist=amdgpu,b module_blacklist=c')
        self.assertEqual(params['modprobe.blacklist'], {'a', 'amdgpu', 'b'})
        self.assertEqual(blacklisted_modules(params), {'a', 'amdgpu', 'b', 'c'})
        self.assertEqual(duplicates, [])

    def test_option_key_without_a_value_has_no_options(self):
        self.assertEqual(parse_cmdline('pci')[0]['pci'], {})
        self.assertEqual(parse_cmdline('pci pci=bfsort')[0]['pci'], {'bfsort': None})

    def test_double_quoted_values_stay_together(self):
        params, _ = parse_cmdline('console=ttyS0 foo="a b"')
        self.assertEqual(params['foo'], 'a b')

    def test_a_whole_argument_in_double_quotes_is_one_argument(self):
        self.assertEqual(parse_cmdline('"foo=a b" bar')[0], {'foo': 'a b', 'bar': None})

    def test_unbalanced_double_quote_runs_to_the_end_of_the_line(self):
        self.assertEqual(parse_cmdline('foo="a b')[0], {'foo': 'a b'})

    def test_single_quotes_and_backslashes_are_literal(self):
        self.assertEqual(parse_cmdline("foo='a b'")[0], {'foo': "'a", "b'": None})
        self.assertEqual(parse_cmdline('foo=a\\ b')[0], {'foo': 'a\\', 'b': None})

    def test_a_quote_inside_a_value_is_kept(self):
        self.assertEqual(parse_cmdline('foo=a"b c"d')[0], {'foo': 'a"b c"d'})

    def test_arguments_after_a_lone_double_dash_are_not_kernel_parameters(self):
        params, _ = parse_cmdline('ro iommu=pt -- single iommu=off')
        self.assertEqual(params, {'ro': None, 'iommu': 'pt'})

    def test_double_dash_with_a_value_does_not_end_the_arguments(self):
        self.assertIn('ro', parse_cmdline('--=1 ro')[0])

    def test_dash_and_underscore_are_the_same_in_a_name(self):
        params, _ = parse_cmdline('intel-iommu=on numa-balancing=disable')
        self.assertEqual(params, {'intel_iommu': {'on': None}, 'numa_balancing': 'disable'})

    def test_dash_and_underscore_are_not_the_same_in_a_value(self):
        self.assertEqual(parse_cmdline('foo=a-b bar=a_b')[0], {'foo': 'a-b', 'bar': 'a_b'})

    def test_both_spellings_of_a_name_are_one_parameter(self):
        params, duplicates = parse_cmdline('intel_iommu=on intel-iommu=off')
        self.assertEqual(params['intel_iommu'], {'off': None})
        self.assertEqual(duplicates, [('intel_iommu option off/on', ['on', 'off'])])

    def test_page_table_modes_are_exclusive(self):
        params, duplicates = parse_cmdline('amd_iommu=pgtbl_v1,pgtbl_v2')
        self.assertEqual(params['amd_iommu'], {'pgtbl_v2': None})
        self.assertEqual(duplicates, [('amd_iommu option pgtbl_v1/pgtbl_v2', ['pgtbl_v1', 'pgtbl_v2'])])
        self.assertEqual(parse_cmdline('amd_iommu=pgtbl_v2 amd_iommu=pgtbl_v1')[0]['amd_iommu'], {'pgtbl_v1': None})

    def test_resolve_options_orders_by_last_setting(self):
        options, conflicts = resolve_options('amd_iommu', ['fullflush,pgtbl_v2', 'fullflush'])
        self.assertEqual(list(options), ['pgtbl_v2', 'fullflush'])
        self.assertEqual(conflicts, {})


class TestTokenPresent(unittest.TestCase):
    def test_amd_iommu_does_not_satisfy_iommu(self):
        params, _ = parse_cmdline('amd_iommu=pt')
        self.assertFalse(token_present(params, 'iommu=pt'))

    def test_one_pci_value_satisfies_both_pci_tokens(self):
        params, _ = parse_cmdline('pci=realloc=off,bfsort')
        self.assertTrue(token_present(params, 'pci=realloc=off'))
        self.assertTrue(token_present(params, 'pci=bfsort'))
        self.assertTrue(token_present(params, 'pci=realloc=off,bfsort'))

    def test_option_value_must_match_exactly(self):
        params, _ = parse_cmdline('pci=realloc=on')
        self.assertFalse(token_present(params, 'pci=realloc=off'))
        self.assertTrue(token_present(params, 'pci=realloc'))

    def test_scalar_needs_the_same_value(self):
        params, _ = parse_cmdline('iommu=off')
        self.assertFalse(token_present(params, 'iommu=pt'))

    def test_bare_key(self):
        params, _ = parse_cmdline('nomodeset')
        self.assertTrue(token_present(params, 'nomodeset'))
        self.assertFalse(token_present(params, 'quiet'))

    def test_intel_iommu_sm_on_does_not_satisfy_on(self):
        params, _ = parse_cmdline('intel_iommu=sm_on')
        self.assertFalse(token_present(params, 'intel_iommu=on'))
        params, _ = parse_cmdline('intel_iommu=on,sm_on')
        self.assertTrue(token_present(params, 'intel_iommu=on'))

    def test_blacklist_token_is_a_subset_match(self):
        params, _ = parse_cmdline('modprobe.blacklist=a,amdgpu')
        self.assertTrue(token_present(params, 'modprobe.blacklist=amdgpu'))
        self.assertFalse(token_present(params, 'modprobe.blacklist=b'))

    def test_a_token_matches_whichever_way_its_name_is_spelled(self):
        params, _ = parse_cmdline('intel-iommu=on')
        self.assertTrue(token_present(params, 'intel_iommu=on'))
        self.assertTrue(token_present(params, 'intel-iommu=on'))
        params, _ = parse_cmdline('intel_iommu=on')
        self.assertTrue(token_present(params, 'intel-iommu=on'))

    def test_a_value_is_not_normalized(self):
        params, _ = parse_cmdline('foo=a-b')
        self.assertFalse(token_present(params, 'foo=a_b'))


class TestEvaluate(unittest.TestCase):
    def test_tuned_intel_node_has_no_findings(self):
        found = _evaluate(_probe())
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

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

    def test_duplicate_scalar_is_a_warning_naming_every_value(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' iommu=off iommu=pt'))
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'],
            ['Kernel parameter iommu is given more than once (pt, off, pt); the last one applies'],
        )

    def test_later_pci_realloc_on_fails_the_node(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' pci=realloc=on'))
        self.assertEqual(
            found['mismatches'], ['Kernel parameter pci=realloc=off is not set (found: bfsort,realloc=on)']
        )
        self.assertEqual(
            found['warnings'],
            [
                'Kernel parameter pci option realloc is given more than once (realloc=off, realloc=on); the last one applies'
            ],
        )

    def test_realloc_on_later_in_the_same_argument_fails_the_node(self):
        cmdline = TUNED_CMDLINE.replace('pci=realloc=off,bfsort', 'pci=realloc=off,bfsort,realloc=on')
        found = _evaluate(_probe(cmdline=cmdline))
        self.assertEqual(
            found['mismatches'], ['Kernel parameter pci=realloc=off is not set (found: bfsort,realloc=on)']
        )

    def test_later_intel_iommu_off_fails_an_intel_node(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' intel_iommu=off'))
        self.assertEqual(found['mismatches'], ['Kernel parameter intel_iommu=on is not set (found: off)'])
        self.assertEqual(
            found['warnings'],
            ['Kernel parameter intel_iommu option off/on is given more than once (on, off); the last one applies'],
        )

    def test_later_nobfsort_fails_a_node_that_requires_bfsort(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' pci=nobfsort'), required=['pci=bfsort'], required_intel=[])
        self.assertEqual(found['mismatches'], ['Kernel parameter pci=bfsort is not set (found: realloc=off,nobfsort)'])

    def test_intel_host_needs_intel_iommu(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace(' intel_iommu=on', '')))
        self.assertEqual(found['mismatches'], ['Kernel parameter intel_iommu=on is not set (found: absent)'])

    def test_amd_host_uses_required_amd_and_not_required_intel(self):
        cmdline = TUNED_CMDLINE.replace(' intel_iommu=on', '')
        self.assertEqual(_evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'))['mismatches'], [])
        found = _evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'), required_amd=['amd_iommu=pgtbl_v2'])
        self.assertEqual(found['mismatches'], ['Kernel parameter amd_iommu=pgtbl_v2 is not set (found: absent)'])

    def test_a_requirement_after_a_lone_double_dash_is_not_met(self):
        cmdline = TUNED_CMDLINE.replace(' iommu=pt', '') + ' -- iommu=pt'
        found = _evaluate(_probe(cmdline=cmdline))
        self.assertEqual(found['mismatches'], ['Kernel parameter iommu=pt is not set (found: absent)'])

    def test_a_forbidden_parameter_after_a_lone_double_dash_is_not_set(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' -- mitigations=off'), forbidden=['mitigations=off'])
        self.assertEqual(found['mismatches'], [])

    def test_a_dashed_name_on_the_command_line_meets_the_requirement(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace('intel_iommu=on', 'intel-iommu=on')))
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_a_dashed_name_in_the_config_meets_the_requirement(self):
        found = _evaluate(_probe(), required=['intel-iommu=on'], required_intel=[])
        self.assertEqual(found['mismatches'], [])

    def test_a_dashed_numa_token_is_judged_from_the_running_kernel(self):
        found = _evaluate(_probe(numa='1'), required=['numa-balancing=disable'], required_intel=[])
        self.assertEqual(len(found['mismatches']), 1)
        self.assertIn('/proc/sys/kernel/numa_balancing is 1', found['mismatches'][0])

    def test_amd_page_table_mode_overridden_later_is_not_met(self):
        cmdline = TUNED_CMDLINE.replace(' intel_iommu=on', '') + ' amd_iommu=pgtbl_v1,pgtbl_v2'
        found = _evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'), required_amd=['amd_iommu=pgtbl_v1'])
        self.assertEqual(found['mismatches'], ['Kernel parameter amd_iommu=pgtbl_v1 is not set (found: pgtbl_v2)'])
        self.assertEqual(
            found['warnings'],
            [
                'Kernel parameter amd_iommu option pgtbl_v1/pgtbl_v2 is given more than once '
                '(pgtbl_v1, pgtbl_v2); the last one applies'
            ],
        )

    def test_amd_page_table_mode_set_last_is_met(self):
        cmdline = TUNED_CMDLINE.replace(' intel_iommu=on', '') + ' amd_iommu=pgtbl_v2,pgtbl_v1'
        found = _evaluate(_probe(cmdline=cmdline, vendor='AuthenticAMD'), required_amd=['amd_iommu=pgtbl_v1'])
        self.assertEqual(found['mismatches'], [])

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
        check = _check(on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(vendor='')}
        self.assertEqual(check.run()['n1']['status'], 'FAIL')

    def test_unknown_vendor_is_fine_when_both_vendor_lists_are_empty(self):
        found = _evaluate(_probe(vendor=''), required_intel=[], required_amd=[])
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_unknown_vendor_is_an_error_when_only_the_other_vendor_list_is_set(self):
        found = _evaluate(_probe(vendor=''), required_intel=[], required_amd=['amd_iommu=pgtbl_v2'])
        self.assertEqual(len(found['errors']), 1)

    def test_forbidden_token(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' nomodeset'), forbidden=['nomodeset'])
        self.assertEqual(found['mismatches'], ['Kernel parameter nomodeset is set but must not be'])

    def test_blacklisted_amdgpu_that_is_not_live_is_an_error(self):
        found = _evaluate(_probe(initstate=''))
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('initstate: unreadable', found['errors'][0])

    def test_amdgpu_blacklisted_on_a_later_argument_is_still_checked(self):
        cmdline = TUNED_CMDLINE.replace('modprobe.blacklist=amdgpu', 'modprobe.blacklist=a modprobe.blacklist=amdgpu')
        found = _evaluate(_probe(cmdline=cmdline, initstate='coming'))
        self.assertEqual(len(found['errors']), 1)

    def test_amdgpu_blacklist_is_checked_even_when_not_required(self):
        found = _evaluate(_probe(initstate='coming'), required=['iommu=pt'])
        self.assertEqual(len(found['errors']), 1)

    def test_blacklisted_amdgpu_error_survives_warn_mode(self):
        check = _check(on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(initstate='coming')}
        self.assertEqual(check.run()['n1']['status'], 'FAIL')

    def test_empty_cmdline_is_an_error(self):
        found = _evaluate(_probe(cmdline=''))
        self.assertEqual(found['errors'], ['Cannot read /proc/cmdline: it is empty or missing'])
        self.assertIsNone(found['signature'])

    def test_warn_mode_keeps_the_node_passing(self):
        check = _check(on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(cmdline=TUNED_CMDLINE.replace('iommu=pt ', ''))}
        result = check.run()['n1']
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['warnings'], ['Kernel parameter iommu=pt is not set (found: absent)'])


class TestNumaBalancing(unittest.TestCase):
    def test_runtime_on_is_a_mismatch_even_with_the_boot_token(self):
        found = _evaluate(_probe(numa='1'))
        self.assertEqual(
            found['mismatches'],
            ['NUMA balancing is on (/proc/sys/kernel/numa_balancing is 1), but numa_balancing=disable is required'],
        )

    def test_node_tuned_with_sysctl_passes_with_a_warning(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE.replace('numa_balancing=disable ', ''), numa='0'))
        self.assertEqual((found['mismatches'], found['errors']), ([], []))
        self.assertEqual(len(found['warnings']), 1)
        self.assertIn('numa_balancing=disable is not on the kernel command line (found: absent)', found['warnings'][0])

    def test_digit_spelling_counts_as_the_same_token(self):
        cmdline = TUNED_CMDLINE.replace('numa_balancing=disable', 'numa_balancing=0')
        found = _evaluate(_probe(cmdline=cmdline), required=['numa_balancing=0'])
        self.assertEqual((found['mismatches'], found['warnings']), ([], []))

    def test_not_read_when_not_required(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'])
        self.assertEqual((found['mismatches'], found['warnings']), ([], []))

    def test_required_by_the_applicable_vendor_list_is_read(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'], required_intel=['numa_balancing=disable'])
        self.assertEqual(len(found['mismatches']), 1)

    def test_in_the_other_vendor_list_is_not_read(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'], required_amd=['numa_balancing=disable'])
        self.assertEqual(found['mismatches'], [])

    def test_enable_is_checked_against_a_runtime_value_of_1(self):
        cmdline = TUNED_CMDLINE.replace('numa_balancing=disable', 'numa_balancing=enable')
        ok = _evaluate(_probe(cmdline=cmdline, numa='1'), required=['numa_balancing=enable'])
        self.assertEqual(ok['mismatches'], [])
        bad = _evaluate(_probe(cmdline=cmdline, numa='0'), required=['numa_balancing=enable'])
        self.assertEqual(
            bad['mismatches'],
            ['NUMA balancing is off (/proc/sys/kernel/numa_balancing is 0), but numa_balancing=enable is required'],
        )

    def test_forbidden_enable_fails_a_node_that_has_it_on(self):
        found = _evaluate(_probe(numa='1'), required=['iommu=pt'], forbidden=['numa_balancing=enable'])
        self.assertEqual(
            found['mismatches'],
            ['NUMA balancing is on (/proc/sys/kernel/numa_balancing is 1), but numa_balancing=enable is forbidden'],
        )
        self.assertEqual(
            _evaluate(_probe(numa='0'), required=['iommu=pt'], forbidden=['numa_balancing=enable'])['mismatches'], []
        )

    def test_forbidden_token_on_the_command_line_but_off_at_runtime_is_a_warning(self):
        cmdline = TUNED_CMDLINE.replace('numa_balancing=disable', 'numa_balancing=enable')
        found = _evaluate(_probe(cmdline=cmdline, numa='0'), required=['iommu=pt'], forbidden=['numa_balancing=enable'])
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'],
            [
                'numa_balancing=enable is on the kernel command line, but NUMA balancing is off '
                '(/proc/sys/kernel/numa_balancing is 0)'
            ],
        )

    def test_listed_twice_is_reported_once(self):
        found = _evaluate(_probe(numa='1'), required_intel=['numa_balancing=disable'])
        self.assertEqual(len(found['mismatches']), 1)

    def test_unreadable_value_is_an_error(self):
        found = _evaluate(_probe(numa=''))
        self.assertEqual(found['errors'], ['Cannot read /proc/sys/kernel/numa_balancing'])


class TestOptional(unittest.TestCase):
    def test_a_missing_optional_token_warns_and_the_node_passes_when_failing_on_mismatch(self):
        cmdline = TUNED_CMDLINE.replace('pci=realloc=off,bfsort', 'pci=realloc=off').replace(
            ' modprobe.blacklist=amdgpu', ''
        )
        check = _check(on_mismatch='fail')
        check.orch.all.exec.return_value = {'n1': _probe(cmdline=cmdline)}
        result = check.run()['n1']
        self.assertEqual((result['status'], result['errors']), ('PASS', []))
        self.assertEqual(
            result['warnings'],
            [
                'Optional kernel parameter pci=bfsort is not set (found: realloc=off)',
                'Optional kernel parameter modprobe.blacklist=amdgpu is not set (found: absent)',
            ],
        )

    def test_optional_tokens_that_are_present_say_nothing(self):
        found = _evaluate(_probe())
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_a_token_in_both_lists_is_required(self):
        cmdline = TUNED_CMDLINE.replace('pci=realloc=off,bfsort', 'pci=realloc=off')
        found = _evaluate(_probe(cmdline=cmdline), required=['pci=bfsort'], optional=['pci=bfsort'])
        self.assertEqual(found['mismatches'], ['Kernel parameter pci=bfsort is not set (found: realloc=off)'])
        self.assertEqual(found['warnings'], [])

    def test_optional_has_the_same_option_resolution_as_required(self):
        found = _evaluate(_probe(cmdline=TUNED_CMDLINE + ' pci=nobfsort'))
        self.assertEqual(
            found['warnings'][0], 'Optional kernel parameter pci=bfsort is not set (found: realloc=off,nobfsort)'
        )

    def test_optional_numa_token_is_judged_from_the_running_kernel(self):
        found = _evaluate(_probe(numa='1'), required=[], required_intel=[], optional=['numa_balancing=disable'])
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(len(found['warnings']), 1)
        self.assertIn('optional numa_balancing=disable is not met', found['warnings'][0])
        self.assertIn('/proc/sys/kernel/numa_balancing is 1', found['warnings'][0])

    def test_optional_numa_token_that_is_met_says_nothing(self):
        found = _evaluate(_probe(numa='0'), required=[], required_intel=[], optional=['numa_balancing=disable'])
        self.assertEqual(found['warnings'], [])

    def test_an_unreadable_numa_value_is_not_an_error_when_only_optional_tokens_use_it(self):
        found = _evaluate(_probe(numa=''), required=[], required_intel=[], optional=['numa_balancing=disable'])
        self.assertEqual((found['errors'], found['warnings']), ([], []))

    def test_a_blacklisted_amdgpu_that_is_not_loaded_is_still_an_error(self):
        found = _evaluate(_probe(initstate=''), required=[], required_intel=[])
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('amdgpu is blacklisted', found['errors'][0])

    def test_optional_misses_never_become_node_failures_under_warn(self):
        cmdline = TUNED_CMDLINE.replace(' modprobe.blacklist=amdgpu', '')
        check = _check(on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _probe(cmdline=cmdline)}
        self.assertEqual(check.run()['n1']['status'], 'PASS')


class TestPciReallocAgreement(unittest.TestCase):
    def test_a_disagreeing_value_is_rejected_naming_both_fields(self):
        with self.assertRaises(ValueError) as ctx:
            _check().validate_host_config({'pci_realloc': 'on'})
        self.assertEqual(
            str(ctx.exception),
            'host.pci_realloc is "on" but kernel_params requires pci=realloc=off; set both to the same value',
        )

    def test_the_same_value_is_accepted_whatever_its_case(self):
        _check().validate_host_config({'pci_realloc': 'off'})
        _check().validate_host_config({'pci_realloc': 'OFF'})

    def test_a_missing_field_is_not_a_conflict(self):
        _check().validate_host_config({})
        _check().validate_host_config(None)

    def test_a_requirement_for_on_agrees_with_on(self):
        _check(required=['pci=realloc=on']).validate_host_config({'pci_realloc': 'on'})

    def test_a_bare_realloc_means_on(self):
        _check(required=['pci=realloc']).validate_host_config({'pci_realloc': 'on'})
        with self.assertRaises(ValueError):
            _check(required=['pci=realloc']).validate_host_config({'pci_realloc': 'off'})

    def test_a_vendor_list_is_checked_too(self):
        with self.assertRaises(ValueError):
            _check(required=[], required_intel=['pci=realloc=on']).validate_host_config({'pci_realloc': 'off'})

    def test_a_section_with_no_realloc_requirement_has_nothing_to_contradict(self):
        _check(required=['iommu=pt'], required_intel=[]).validate_host_config({'pci_realloc': 'on'})

    def test_an_optional_token_is_not_a_requirement(self):
        _check(required=['iommu=pt'], required_intel=[], optional=['pci=realloc=off']).validate_host_config(
            {'pci_realloc': 'on'}
        )


class TestDrift(unittest.TestCase):
    def test_signature_leaves_out_per_node_keys(self):
        cmdline = TUNED_CMDLINE + ' BOOTIF=01-aa-bb-cc-dd-ee-ff ip=dhcp'
        signature = _evaluate(_probe(cmdline=cmdline))['signature']
        for key in ('BOOT_IMAGE', 'root', 'BOOTIF', 'ip'):
            self.assertNotIn(f'Kernel parameter {key}', signature)
        self.assertEqual(signature['Kernel parameter iommu'], 'pt')
        self.assertEqual(signature['Kernel parameter pci'], ['bfsort', 'realloc=off'])
        self.assertEqual(signature['Kernel parameter modprobe.blacklist'], ['amdgpu'])

    def test_combined_and_separate_options_give_the_same_signature(self):
        split = TUNED_CMDLINE.replace('pci=realloc=off,bfsort', 'pci=bfsort pci=realloc=off')
        self.assertEqual(_evaluate(_probe())['signature'], _evaluate(_probe(cmdline=split))['signature'])

    def test_a_parameter_the_config_does_not_name_is_compared(self):
        check = _check(drift='warn')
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
        check = _check(drift='warn', drift_ignore=[])
        other_root = TUNED_CMDLINE.replace('nvme0n1p2', 'sda2')
        check.orch.all.exec.return_value = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(cmdline=other_root)}
        self.assertIn('Kernel parameter root', check.run()['n3']['warnings'][0])

    def test_ignore_list_matches_a_name_whichever_way_it_is_spelled(self):
        cmdline = TUNED_CMDLINE + ' my_key=1'
        signature = _evaluate(_probe(cmdline=cmdline), drift_ignore=['my-key'])['signature']
        self.assertNotIn('Kernel parameter my_key', signature)

    def test_signature_does_not_see_arguments_after_a_lone_double_dash(self):
        self.assertEqual(
            _evaluate(_probe(cmdline=TUNED_CMDLINE + ' -- init_only=1'))['signature'], _evaluate(_probe())['signature']
        )

    def test_drift_fail_fails_the_odd_node_only(self):
        check = _check(drift='fail')
        odd = TUNED_CMDLINE + ' mitigations=off'
        check.orch.all.exec.return_value = {'n1': _probe(), 'n2': _probe(), 'n3': _probe(cmdline=odd)}
        results = check.run()
        self.assertEqual([results[node]['status'] for node in ('n1', 'n2', 'n3')], ['PASS', 'PASS', 'FAIL'])

    def test_drift_defaults_to_warn_from_the_schema(self):
        self.assertEqual(_check().drift, 'warn')


class TestProbe(unittest.TestCase):
    def test_probe_reads_the_documented_files(self):
        command = _check().build_command()
        for fragment in (
            '/proc/cmdline',
            '/proc/cpuinfo',
            '/proc/sys/kernel/numa_balancing',
            '/sys/module/amdgpu/initstate',
        ):
            self.assertIn(fragment, command)


if __name__ == '__main__':
    unittest.main()
