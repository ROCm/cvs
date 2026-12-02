'''Unit tests for the platform extras check.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib.preflight.host_platform_extras import PlatformExtrasCheck, effective_limits, parse_limit_entries
from cvs.lib.preflight.host_readiness_base import parse_markers

BAR_OK = 'BAR=card1:206158430208:206158430208'
ATOMIC_OK = 'ATOMIC=0000:23:00.0|AtomicOpsCtl: ReqEn+'
LIMITS_OK = [
    'LIMITS_USER=alice',
    'LIMITS_GROUPS=alice hpc',
    'LIMITS_LINE=/etc/security/limits.conf:* - memlock unlimited',
    'LIMITS_LINE=/etc/security/limits.conf:* - nofile 1048576',
]
RDMA_OK = ['RDMA_MOD=ib_core:1', 'RDMA_MOD=ib_uverbs:1', 'RDMA_MOD=rdma_ucm:1', 'RDMA_MOD=rdma_cm:1', 'RDMA_DEVICES=8']
MODULES = ['ib_core', 'ib_uverbs', 'rdma_ucm', 'rdma_cm']


def _probe(*groups, cwsr='0'):
    lines = [line for group in groups for line in group]
    lines.append(f'CWSR={cwsr}')
    return '\n'.join(lines) + '\n'


def _check(**kwargs):
    kwargs.setdefault('limits', {'memlock': 'unlimited', 'nofile_min': 1048576})
    kwargs.setdefault('rdma_modules', MODULES)
    return PlatformExtrasCheck(MagicMock(), **kwargs)


def _good(**changes):
    parts = {'bar': [BAR_OK], 'atomic': [ATOMIC_OK], 'limits': LIMITS_OK, 'rdma': RDMA_OK}
    parts.update(changes)
    return _probe(*parts.values())


class TestLimitParsing(unittest.TestCase):
    def _entries(self, *lines):
        return parse_limit_entries(parse_markers('\n'.join(f'LIMITS_LINE={line}' for line in lines)))

    def test_entries_skip_comments_blank_and_malformed_lines(self):
        entries = self._entries(
            '/etc/security/limits.conf:# comment',
            '/etc/security/limits.conf:* soft nofile 1024 # trailing',
            '/etc/security/limits.conf:short line',
            '/etc/security/limits.conf:* weird nofile 1',
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['value'], '1024')

    def test_a_user_line_beats_a_group_line_beats_the_wildcard(self):
        entries = self._entries(
            '/etc/security/limits.conf:alice soft nofile 300',
            '/etc/security/limits.conf:@hpc soft nofile 200',
            '/etc/security/limits.conf:* soft nofile 100',
        )
        self.assertEqual(effective_limits(entries, 'alice', ['alice', 'hpc'])[('nofile', 'soft')][0], '300')
        self.assertEqual(effective_limits(entries, 'bob', ['bob', 'hpc'])[('nofile', 'soft')][0], '200')
        self.assertEqual(effective_limits(entries, 'carol', ['carol'])[('nofile', 'soft')][0], '100')

    def test_rank_beats_order(self):
        entries = self._entries(
            '/etc/security/limits.conf:alice soft nofile 300',
            '/etc/security/limits.d/zz.conf:* soft nofile 100',
        )
        self.assertEqual(effective_limits(entries, 'alice', ['alice'])[('nofile', 'soft')][0], '300')

    def test_the_later_line_of_the_same_rank_wins(self):
        entries = self._entries(
            '/etc/security/limits.conf:* soft nofile 100',
            '/etc/security/limits.d/90-hpc.conf:* soft nofile 900',
        )
        value, source = effective_limits(entries, 'alice', ['alice'])[('nofile', 'soft')]
        self.assertEqual((value, source), ('900', '/etc/security/limits.d/90-hpc.conf'))

    def test_root_ignores_the_wildcard_and_group_lines(self):
        entries = self._entries(
            '/etc/security/limits.conf:* - nofile 100',
            '/etc/security/limits.conf:@root - nofile 200',
            '/etc/security/limits.conf:root - memlock unlimited',
        )
        effective = effective_limits(entries, 'root', ['root'])
        self.assertNotIn(('nofile', 'soft'), effective)
        self.assertEqual(effective[('memlock', 'hard')][0], 'unlimited')

    def test_a_dash_type_sets_soft_and_hard(self):
        entries = self._entries('/etc/security/limits.conf:* - memlock unlimited')
        effective = effective_limits(entries, 'alice', ['alice'])
        self.assertEqual({kind for item, kind in effective if item == 'memlock'}, {'soft', 'hard'})

    def test_a_soft_line_does_not_set_the_hard_limit(self):
        entries = self._entries('/etc/security/limits.conf:* soft nofile 100')
        self.assertEqual(list(effective_limits(entries, 'alice', ['alice'])), [('nofile', 'soft')])


class TestLargeBar(unittest.TestCase):
    def test_visible_equal_to_total_passes(self):
        found = _check().evaluate_node('n1', _good())
        self.assertEqual((found['mismatches'], found['errors']), ([], []))

    def test_small_bar_names_resizable_bar_and_above_4g_decoding(self):
        found = _check().evaluate_node('n1', _good(bar=['BAR=card2:206158430208:268435456']))
        self.assertEqual(
            found['mismatches'],
            [
                'card2: CPU-visible VRAM is 268435456 bytes but total VRAM is 206158430208; '
                'enable Resizable BAR and Above 4G decoding in the BIOS'
            ],
        )

    def test_every_gpu_is_checked(self):
        found = _check().evaluate_node('n1', _good(bar=[BAR_OK, 'BAR=card2:200:100', 'BAR=card3:200:100']))
        self.assertEqual(len(found['mismatches']), 2)

    def test_no_gpu_memory_info_is_an_error(self):
        found = _check().evaluate_node('n1', _good(bar=[]))
        self.assertEqual(
            found['errors'], ['No AMD GPU memory info (mem_info_vram_total) was found under /sys/class/drm']
        )

    def test_unreadable_visible_vram_is_an_error(self):
        found = _check().evaluate_node('n1', _good(bar=['BAR=card1:200:']))
        self.assertEqual(found['errors'], ['card1: mem_info_vram_total or mem_info_vis_vram_total is unreadable'])

    def test_can_be_switched_off(self):
        check = _check(large_bar=False)
        self.assertNotIn('mem_info_vram_total', check.build_command())
        self.assertEqual(check.evaluate_node('n1', _good(bar=[]))['errors'], [])


class TestAtomicOps(unittest.TestCase):
    def test_req_en_plus_passes(self):
        self.assertEqual(_check().evaluate_node('n1', _good())['mismatches'], [])

    def test_req_en_minus_is_a_mismatch_naming_the_function(self):
        found = _check().evaluate_node('n1', _good(atomic=['ATOMIC=0000:23:00.0|AtomicOpsCtl: ReqEn-']))
        self.assertEqual(
            found['mismatches'],
            ['AtomicOps is not enabled on 0000:23:00.0 (AtomicOpsCtl: ReqEn-); AtomicOpsCtl must contain ReqEn+'],
        )

    def test_a_function_that_reports_nothing_is_a_mismatch(self):
        found = _check().evaluate_node('n1', _good(atomic=['ATOMIC=0000:23:00.0|']))
        self.assertIn('AtomicOpsCtl not reported', found['mismatches'][0])

    def test_every_function_is_checked(self):
        atomic = [ATOMIC_OK, 'ATOMIC=0000:83:00.0|AtomicOpsCtl: ReqEn-']
        self.assertEqual(len(_check().evaluate_node('n1', _good(atomic=atomic))['mismatches']), 1)

    def test_refused_sudo_fails_and_names_lspci_in_either_mode(self):
        output = _good(atomic=['CVS_CMD_DENIED sudo -n lspci -vvv -s 0000:23:00.0: sudo: a password is required'])
        for mode in ('fail', 'warn'):
            check = _check(on_mismatch=mode)
            check.orch.all.exec.return_value = {'n1': output}
            result = check.run()['n1']
            self.assertEqual(result['status'], 'FAIL')
            self.assertIn('sudo -n lspci was refused', result['errors'][0])
            self.assertIn('platform_extras.atomic_ops', result['errors'][0])

    def test_missing_lspci_is_an_error(self):
        found = _check().evaluate_node('n1', _good(atomic=['LSPCI_MISSING=1']))
        self.assertEqual(found['errors'], ['lspci was not found, so AtomicOps cannot be checked'])

    def test_no_amd_function_is_an_error(self):
        found = _check().evaluate_node('n1', _good(atomic=[]))
        self.assertEqual(
            found['errors'], ['lspci found no AMD display or accelerator function, so AtomicOps cannot be checked']
        )

    def test_switching_it_off_removes_the_privileged_command(self):
        check = _check(atomic_ops=False)
        self.assertNotIn('lspci', check.build_command())
        self.assertEqual(check.evaluate_node('n1', _good(atomic=['CVS_CMD_DENIED x']))['errors'], [])

    def test_probe_selects_amd_display_and_accelerator_functions_only(self):
        command = _check().build_command()
        self.assertIn('lspci -D -d 1002:', command)
        self.assertIn('Display controller|Processing accelerators', command)
        self.assertIn('sudo -n lspci -vvv -s', command)


class TestCwsr(unittest.TestCase):
    def test_recorded_and_not_compared_by_default(self):
        found = _check().evaluate_node('n1', _good().replace('CWSR=0', 'CWSR=1'))
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(found['details']['cwsr_enable'], '1')

    def test_compared_when_a_number_is_set(self):
        found = _check(cwsr_enable=0).evaluate_node('n1', _good().replace('CWSR=0', 'CWSR=1'))
        self.assertEqual(found['mismatches'], ['amdgpu cwsr_enable is 1, expected 0'])
        self.assertEqual(_check(cwsr_enable=0).evaluate_node('n1', _good())['mismatches'], [])

    def test_unreadable_value_when_one_is_expected(self):
        found = _check(cwsr_enable=0).evaluate_node('n1', _good().replace('CWSR=0', 'CWSR='))
        self.assertEqual(found['mismatches'], ['amdgpu cwsr_enable is unreadable, expected 0'])


class TestLimits(unittest.TestCase):
    def test_defaults_pass(self):
        self.assertEqual(_check().evaluate_node('n1', _good())['mismatches'], [])

    def test_missing_memlock_is_reported_for_soft_and_hard(self):
        found = _check().evaluate_node(
            'n1',
            _good(
                limits=[
                    'LIMITS_USER=alice',
                    'LIMITS_GROUPS=alice',
                    'LIMITS_LINE=/etc/security/limits.conf:* - nofile 2000000',
                ]
            ),
        )
        self.assertEqual(
            found['mismatches'],
            [
                'Login limit memlock soft for alice is not set in /etc/security/limits.conf or limits.d (expected unlimited)',
                'Login limit memlock hard for alice is not set in /etc/security/limits.conf or limits.d (expected unlimited)',
            ],
        )

    def test_low_nofile_names_the_file_and_the_floor(self):
        limits = LIMITS_OK[:3] + [
            'LIMITS_LINE=/etc/security/limits.d/10-low.conf:alice hard nofile 4096',
            'LIMITS_LINE=/etc/security/limits.d/10-low.conf:alice soft nofile 4096',
        ]
        found = _check().evaluate_node('n1', _good(limits=limits))
        self.assertEqual(
            found['mismatches'],
            [
                'Login limit nofile soft for alice is 4096 in /etc/security/limits.d/10-low.conf, expected at least 1048576',
                'Login limit nofile hard for alice is 4096 in /etc/security/limits.d/10-low.conf, expected at least 1048576',
            ],
        )

    def test_unlimited_nofile_counts(self):
        limits = LIMITS_OK[:3] + ['LIMITS_LINE=/etc/security/limits.conf:* - nofile unlimited']
        self.assertEqual(_check().evaluate_node('n1', _good(limits=limits))['mismatches'], [])

    def test_a_user_line_overrides_a_good_wildcard(self):
        limits = LIMITS_OK + ['LIMITS_LINE=/etc/security/limits.d/50.conf:alice - memlock 65536']
        found = _check().evaluate_node('n1', _good(limits=limits))
        self.assertEqual(len(found['mismatches']), 2)
        self.assertIn('memlock soft for alice is 65536', found['mismatches'][0])

    def test_null_limits_skips_both_and_does_not_probe(self):
        check = _check(limits=None)
        self.assertNotIn('limits.conf', check.build_command())
        self.assertEqual(check.evaluate_node('n1', _good(limits=[]))['mismatches'], [])

    def test_a_null_field_skips_only_that_field(self):
        limits = [
            'LIMITS_USER=alice',
            'LIMITS_GROUPS=alice',
            'LIMITS_LINE=/etc/security/limits.conf:* - memlock unlimited',
        ]
        found = _check(limits={'memlock': 'unlimited', 'nofile_min': None}).evaluate_node('n1', _good(limits=limits))
        self.assertEqual(found['mismatches'], [])
        found = _check(limits={'memlock': None, 'nofile_min': 1000}).evaluate_node('n1', _good(limits=limits))
        self.assertEqual(len(found['mismatches']), 2)

    def test_unreadable_user_is_an_error(self):
        found = _check().evaluate_node('n1', _good(limits=['LIMITS_USER=']))
        self.assertEqual(found['errors'], ['Cannot read the login user, so the persistent limits cannot be resolved'])

    def test_probe_filters_comments_and_reads_limits_d(self):
        command = _check().build_command()
        self.assertIn('/etc/security/limits.d/*.conf', command)
        self.assertIn("grep -H -v -E '^[[:space:]]*(#|$)'", command)
        self.assertNotIn('ulimit', command)


class TestRdma(unittest.TestCase):
    def test_modules_and_a_device_pass(self):
        self.assertEqual(_check().evaluate_node('n1', _good())['mismatches'], [])

    def test_missing_module_and_no_device(self):
        rdma = [
            'RDMA_MOD=ib_core:1',
            'RDMA_MOD=ib_uverbs:0',
            'RDMA_MOD=rdma_ucm:1',
            'RDMA_MOD=rdma_cm:1',
            'RDMA_DEVICES=0',
        ]
        found = _check().evaluate_node('n1', _good(rdma=rdma))
        self.assertEqual(
            found['mismatches'],
            ['Kernel module ib_uverbs is not loaded', 'No RDMA device is listed in /sys/class/infiniband'],
        )

    def test_a_module_missing_from_the_output_is_not_loaded(self):
        found = _check().evaluate_node('n1', _good(rdma=['RDMA_MOD=ib_core:1', 'RDMA_DEVICES=1']))
        self.assertEqual(len(found['mismatches']), 3)

    def test_empty_list_skips_the_part(self):
        check = _check(rdma_modules=[])
        self.assertNotIn('RDMA_MOD', check.build_command())
        self.assertEqual(check.evaluate_node('n1', _good(rdma=[]))['mismatches'], [])

    def test_probe_names_every_module(self):
        command = _check().build_command()
        self.assertIn('for m in ib_core ib_uverbs rdma_ucm rdma_cm;', command)
        self.assertIn('/sys/class/infiniband', command)


class TestRocmLibDeps(unittest.TestCase):
    def test_off_by_default(self):
        check = _check()
        self.assertNotIn('ldd', check.build_command())
        self.assertEqual(check.probe_timeout, 120)

    def test_enabled_adds_a_bounded_ldd_scan(self):
        check = _check(rocm_lib_deps={'enabled': True, 'max_depth': 3, 'timeout_sec': 45}, rocm_path='/opt/rocm-7.0')
        command = check.build_command()
        self.assertIn('timeout 45 find /opt/rocm-7.0/lib -maxdepth 3', command)
        self.assertIn('ldd', command)
        self.assertEqual(check.probe_timeout, 165)

    def test_unresolved_dependency_fails(self):
        check = _check(rocm_lib_deps={'enabled': True})
        found = check.evaluate_node('n1', _good() + 'LDD_MISSING=/opt/rocm/lib/libx.so: libfoo.so => not found\n')
        self.assertEqual(
            found['mismatches'], ['Unresolved ROCm library dependency: /opt/rocm/lib/libx.so: libfoo.so => not found']
        )

    def test_a_timeout_is_a_warning(self):
        check = _check(rocm_lib_deps={'enabled': True, 'timeout_sec': 30})
        found = check.evaluate_node('n1', _good() + 'LDD_TIMEOUT=1\n')
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'], ['The ROCm library scan stopped after 30s; later libraries were not checked']
        )

    def test_disabled_scan_ignores_ldd_lines(self):
        found = _check().evaluate_node('n1', _good() + 'LDD_MISSING=x\n')
        self.assertEqual(found['mismatches'], [])


class TestFailureRules(unittest.TestCase):
    def test_warn_mode_turns_a_mismatch_into_a_warning(self):
        check = _check(on_mismatch='warn')
        check.orch.all.exec.return_value = {'n1': _good(bar=['BAR=card1:200:100'])}
        result = check.run()['n1']
        self.assertEqual((result['status'], len(result['warnings'])), ('PASS', 1))

    def test_one_node_failing_does_not_affect_another(self):
        check = _check()
        check.orch.all.exec.return_value = {'n1': _good(), 'n2': _good(bar=['BAR=card1:200:100'])}
        results = check.run()
        self.assertEqual((results['n1']['status'], results['n2']['status']), ('PASS', 'FAIL'))


if __name__ == '__main__':
    unittest.main()
