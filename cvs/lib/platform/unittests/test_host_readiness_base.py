'''Unit tests for the shared host readiness base: markers, failure rules, config sections and aggregation.'''

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from cvs.lib.platform.host_readiness_base import (
    PRODUCT_NAME_PROBE,
    HostReadinessCheck,
    count_summary,
    denied_lines,
    first_marker,
    is_timed_out,
    is_unreachable,
    new_found,
    node_result,
    parse_markers,
    section_settings,
    to_number,
)


class TestMarkers(unittest.TestCase):
    def test_parse_markers_collects_repeated_keys_in_order(self):
        markers = parse_markers('A=1\nB=two words\nA=3\nnoise line\nlower=ignored\n')
        self.assertEqual(markers, {'A': ['1', '3'], 'B': ['two words']})

    def test_first_marker_defaults(self):
        markers = parse_markers('A=1\n')
        self.assertEqual(first_marker(markers, 'A'), '1')
        self.assertEqual(first_marker(markers, 'B', 'x'), 'x')

    def test_timeout_detection(self):
        self.assertTrue(is_timed_out('x=1\nABORT: Timeout Error in Host: n1'))
        self.assertFalse(is_timed_out('fine'))
        self.assertFalse(is_timed_out(None))

    def test_unreachable_detection(self):
        self.assertTrue(is_unreachable('x\nABORT: Host Unreachable Error'))
        self.assertFalse(is_unreachable('fine'))

    def test_to_number_reads_integers_and_decimals_and_rejects_the_rest(self):
        self.assertEqual(to_number(' 42 '), 42)
        self.assertIsInstance(to_number('3.0'), int)
        self.assertEqual(to_number('2.5'), 2.5)
        for text in ('', 'abc', None, 'nan', 'inf', '-inf'):
            self.assertIsNone(to_number(text), text)

    def test_denied_lines_finds_only_lines_that_start_with_the_marker(self):
        output = 'A=1\nCVS_CMD_DENIED sudo -n lspci: a password is required\nnote CVS_CMD_DENIED inside\n'
        self.assertEqual(denied_lines(output), ['CVS_CMD_DENIED sudo -n lspci: a password is required'])
        self.assertEqual(denied_lines(None), [])


class TestNodeResult(unittest.TestCase):
    def _found(self, mismatches=(), errors=(), warnings=()):
        found = new_found()
        found['mismatches'].extend(mismatches)
        found['errors'].extend(errors)
        found['warnings'].extend(warnings)
        return found

    def test_mismatch_fails_the_node_under_fail(self):
        result = node_result(self._found(mismatches=['m']), 'fail')
        self.assertEqual((result['status'], result['errors'], result['warnings']), ('FAIL', ['m'], []))

    def test_mismatch_is_a_warning_under_warn(self):
        result = node_result(self._found(mismatches=['m'], warnings=['w']), 'warn')
        self.assertEqual((result['status'], result['errors'], result['warnings']), ('PASS', [], ['w', 'm']))

    def test_error_fails_in_either_mode(self):
        for mode in ('fail', 'warn'):
            self.assertEqual(node_result(self._found(errors=['e']), mode)['status'], 'FAIL')

    def test_drift_follows_its_own_setting(self):
        found = self._found()
        self.assertEqual(node_result(found, 'fail', ['d'], 'warn')['warnings'], ['d'])
        self.assertEqual(node_result(found, 'fail', ['d'], 'fail')['status'], 'FAIL')
        self.assertEqual(
            node_result(found, 'fail', ['d'], 'off'), {'status': 'PASS', 'errors': [], 'warnings': [], 'details': {}}
        )

    def test_count_summary(self):
        results = {
            'a': {'status': 'PASS', 'warnings': ['w']},
            'b': {'status': 'PASS', 'warnings': []},
            'c': {'status': 'FAIL', 'warnings': ['w']},
        }
        self.assertEqual(count_summary(results), (2, 3, 1))


class TestSectionSettings(unittest.TestCase):
    def test_missing_section_skips(self):
        settings, reason = section_settings({}, 'kernel_params')
        self.assertIsNone(settings)
        self.assertEqual(reason, 'kernel_params is not configured')

    def test_none_config_skips(self):
        self.assertEqual(section_settings(None, 'kernel_params'), (None, 'kernel_params is not configured'))

    def test_other_host_keys_are_not_a_section(self):
        self.assertEqual(
            section_settings({'os_version': 'x', 'fw_dict': {}}, 'kernel_params'),
            (None, 'kernel_params is not configured'),
        )

    def test_null_section_is_a_config_error(self):
        with self.assertRaises(ValueError) as ctx:
            section_settings({'kernel_params': None}, 'kernel_params')
        self.assertEqual(str(ctx.exception), 'kernel_params must be an object')

    def test_non_object_section_is_a_config_error(self):
        for value in ([], 'on', 1):
            with self.assertRaises(ValueError):
                section_settings({'kernel_params': value}, 'kernel_params')

    def test_disabled_section_skips(self):
        config = {'kernel_params': {'enabled': False}}
        self.assertEqual(section_settings(config, 'kernel_params'), (None, 'kernel_params is disabled'))

    def test_defaults_apply_to_an_empty_section(self):
        settings, _ = section_settings({'kernel_params': {}}, 'kernel_params')
        self.assertEqual(settings.on_mismatch, 'fail')
        self.assertEqual(settings.drift, 'warn')
        self.assertIn('iommu=pt', settings.required)

    def test_unknown_key_names_the_bad_key(self):
        config = {'kernel_params': {'requird': []}}
        with self.assertRaises(ValueError) as ctx:
            section_settings(config, 'kernel_params')
        self.assertEqual(str(ctx.exception), 'Invalid kernel_params: requird: Extra inputs are not permitted')

    def test_bad_value_is_a_config_error(self):
        config = {'kernel_params': {'on_mismatch': 'ignore'}}
        with self.assertRaises(ValueError) as ctx:
            section_settings(config, 'kernel_params')
        self.assertIn('on_mismatch', str(ctx.exception))

    def test_comment_keys_are_ignored(self):
        config = {'kernel_params': {'_comment': 'note', '_example_required': []}}
        self.assertIsNotNone(section_settings(config, 'kernel_params')[0])


class _EchoCheck(HostReadinessCheck):
    label = 'Echo'

    def __init__(self, orch, signatures=None, **settings):
        super().__init__(orch, SimpleNamespace(**{'on_mismatch': 'fail', **settings}))
        self.signatures = signatures or {}

    def build_command(self):
        return 'echo probe'

    def evaluate_node(self, node, output):
        found = new_found()
        if 'bad' in output:
            found['mismatches'].append(f'{node} is bad')
        found['signature'] = self.signatures.get(node)
        return found


class TestRun(unittest.TestCase):
    def _orch(self, outputs):
        orch = MagicMock()
        orch.all.exec.return_value = outputs
        return orch

    def test_probe_runs_once_through_orch_all_with_the_probe_timeout(self):
        orch = self._orch({'n1': 'ok'})
        _EchoCheck(orch).run()
        orch.all.exec.assert_called_once_with(f'echo probe; {PRODUCT_NAME_PROBE}', timeout=120, print_console=False)

    def test_an_empty_check_command_still_sends_a_valid_probe(self):
        orch = self._orch({'n1': 'ok'})
        check = _EchoCheck(orch)
        check.build_command = lambda: ''
        check.run()
        self.assertEqual(orch.all.exec.call_args.args[0], PRODUCT_NAME_PROBE)

    def test_the_product_name_is_recorded_on_the_node(self):
        results = _EchoCheck(self._orch({'n1': 'PRODUCT_NAME=Helios 8x\n', 'n2': 'PRODUCT_NAME=\n'})).run()
        self.assertEqual(results['n1']['details']['product_name'], 'Helios 8x')
        self.assertNotIn('product_name', results['n2']['details'])

    def test_one_failing_node_does_not_affect_the_others(self):
        results = _EchoCheck(self._orch({'n1': 'ok', 'n2': 'bad', 'n3': 'ok'})).run()
        self.assertEqual(
            {node: result['status'] for node, result in results.items()}, {'n1': 'PASS', 'n2': 'FAIL', 'n3': 'PASS'}
        )

    def test_unreachable_node_fails_with_its_name(self):
        results = _EchoCheck(self._orch({'n1': 'ok', 'n2': 'ABORT: Host Unreachable Error'})).run()
        self.assertEqual(results['n2']['status'], 'FAIL')
        self.assertEqual(results['n2']['errors'], ['Node n2 is unreachable'])
        self.assertEqual(results['n1']['status'], 'PASS')

    def test_timed_out_node_fails_even_when_its_partial_output_would_pass(self):
        partial = 'ok\nABORT: Timeout Error in Host: n2'
        results = _EchoCheck(self._orch({'n1': 'ok', 'n2': partial})).run()
        self.assertEqual(results['n2']['status'], 'FAIL')
        self.assertEqual(results['n2']['errors'], ['Node n2 probe timed out after 120s; its output is incomplete'])
        self.assertEqual(results['n1']['status'], 'PASS')

    def test_timed_out_node_fails_in_warn_mode(self):
        results = _EchoCheck(self._orch({'n1': 'ok\nABORT: Timeout Error in Host: n1'}), on_mismatch='warn').run()
        self.assertEqual(results['n1']['status'], 'FAIL')

    def test_node_missing_from_the_output_gets_no_row(self):
        results = _EchoCheck(self._orch({'n1': 'ok'})).run()
        self.assertEqual(list(results), ['n1'])

    def test_drift_is_off_for_a_section_without_it_and_runs_when_enabled(self):
        signatures = {'n1': {'x': 1}, 'n2': {'x': 1}, 'n3': {'x': 2}}
        outputs = {'n1': 'ok', 'n2': 'ok', 'n3': 'ok'}
        off = _EchoCheck(self._orch(outputs), signatures=signatures).run()
        self.assertEqual(off['n3']['warnings'], [])
        warned = _EchoCheck(self._orch(outputs), signatures=signatures, drift='warn').run()
        self.assertEqual(warned['n3']['status'], 'PASS')
        self.assertEqual(warned['n3']['warnings'], ['x 2 differs from 2/3 nodes in the cluster (1)'])
        failed = _EchoCheck(self._orch(outputs), signatures=signatures, drift='fail').run()
        self.assertEqual(failed['n3']['status'], 'FAIL')
        self.assertEqual(failed['n1']['status'], 'PASS')

    def test_single_node_gets_a_drift_note_instead_of_a_comparison(self):
        results = _EchoCheck(self._orch({'n1': 'ok'}), signatures={'n1': {'x': 1}}, drift='warn').run()
        self.assertEqual(results['n1']['warnings'], [])
        self.assertEqual(results['n1']['details']['drift'], 'Drift not checked: n1 is the only node in the cluster')

    def test_nodes_without_a_signature_are_left_out_of_drift(self):
        signatures = {'n1': {'x': 1}, 'n2': {'x': 1}}
        results = _EchoCheck(
            self._orch({'n1': 'ok', 'n2': 'ok', 'n3': 'ok'}), signatures=signatures, drift='warn'
        ).run()
        self.assertEqual([result['warnings'] for result in results.values()], [[], [], []])

    def test_finish_runs_once_with_the_final_results(self):
        seen = []
        check = _EchoCheck(self._orch({'n1': 'ok', 'n2': 'bad'}))
        check.finish = seen.append
        results = check.run()
        self.assertEqual(seen, [results])
        self.assertEqual(results['n2']['status'], 'FAIL')

    def test_settings_and_results_are_kept_on_the_check(self):
        check = _EchoCheck(self._orch({'n1': 'ok'}), on_mismatch='warn')
        results = check.run()
        self.assertIs(check.results, results)
        self.assertEqual((check.on_mismatch, check.drift), ('warn', 'off'))


class TestGroupedDrift(unittest.TestCase):
    OUTPUTS = {
        'a1': 'PRODUCT_NAME=A\n',
        'a2': 'PRODUCT_NAME=A\n',
        'a3': 'PRODUCT_NAME=A\n',
        'b1': 'PRODUCT_NAME=B\n',
        'x1': 'PRODUCT_NAME=\n',
    }

    def _run(self, signatures, group_of=None, tolerances=None):
        orch = MagicMock()
        orch.all.exec.return_value = self.OUTPUTS
        check = _EchoCheck(orch, signatures=signatures, drift='warn')
        check.group_of = group_of
        if tolerances:
            check.drift_tolerances = tolerances
        return check.run()

    @staticmethod
    def _by_product(node, product_name):
        return product_name or 'unknown'

    def test_nodes_are_compared_only_within_their_group(self):
        signatures = {'a1': {'x': 1}, 'a2': {'x': 1}, 'a3': {'x': 2}, 'b1': {'x': 9}, 'x1': {'x': 7}}
        results = self._run(signatures, self._by_product)
        self.assertEqual(results['a3']['warnings'], ['x 2 differs from 2/3 nodes in profile A (1)'])
        self.assertEqual(results['a1']['warnings'], [])
        self.assertEqual(results['b1']['warnings'], [])
        self.assertEqual(results['b1']['details']['drift'], 'Drift not checked: b1 is the only node in profile B')
        self.assertEqual(results['x1']['details']['drift'], 'Drift not checked: x1 is the only node in profile unknown')

    def test_without_a_group_function_all_nodes_form_one_group(self):
        signatures = {'a1': {'x': 1}, 'a2': {'x': 1}, 'a3': {'x': 1}, 'b1': {'x': 9}, 'x1': {'x': 1}}
        results = self._run(signatures)
        self.assertEqual(results['b1']['warnings'], ['x 9 differs from 4/5 nodes in the cluster (1)'])

    def test_a_tolerance_treats_close_numbers_as_equal(self):
        signatures = {
            'a1': {'mem': 1000.0},
            'a2': {'mem': 1005.0},
            'a3': {'mem': 1100.0},
            'b1': {'mem': 1000.0},
            'x1': {'mem': 1000.0},
        }
        results = self._run(signatures, tolerances={'mem': 0.01})
        self.assertEqual(results['a2']['warnings'], [])
        self.assertEqual(results['a3']['warnings'], ['mem 1100.0 differs from 4/5 nodes in the cluster (1000.0)'])


if __name__ == '__main__':
    unittest.main()
