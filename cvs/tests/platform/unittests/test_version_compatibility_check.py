'''Suite tests for version_compatibility_check with the orchestrator mocked.'''

import inspect
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

from _pytest.outcomes import Failed, Skipped

from cvs.lib import globals
from cvs.lib.report.health_lifecycle import HealthLifecycle
from cvs.tests.platform import version_compatibility_check as suite


def _dump(bios, market='AMD Instinct MI325X'):
    asic = json.dumps([{'gpu': 0, 'market_name': market, 'device_id': '0x74a5'}])
    return '\n'.join(
        [
            'CVS_VM_SECTION sudo',
            'yes',
            'CVS_VM_SECTION os',
            'Ubuntu 22.04.5 LTS',
            'CVS_VM_SECTION kernel',
            '6.8.0-124-generic',
            'CVS_VM_SECTION bios',
            bios,
            'CVS_VM_SECTION asic',
            asic,
            'CVS_VM_SECTION env',
            'ROCM_PATH=/opt/rocm',
        ]
    )


_SSH_FAILURE = (
    "('Authentication error while connecting to %s:%s - %s - retries %s/%s', 'n2', 22, SocketSendError(), 3, 3)\n"
    'ABORT: Host Unreachable Error\n'
)


def _orch(outputs, head='n1'):
    orch = MagicMock()
    orch.hosts = list(outputs)
    orch.head_node = head
    orch.all.exec.return_value = outputs
    return orch


def _config(path, enforce='True', reference=''):
    return {'version_matrix_file': path, 'version_matrix_enforce': enforce, 'version_drift_reference': reference}


class TestVersionCompatibilityCheck(unittest.TestCase):
    def setUp(self):
        globals.error_list = []
        self.directory = tempfile.TemporaryDirectory()
        self.matrix = os.path.join(self.directory.name, 'matrix.json')

    def tearDown(self):
        self.directory.cleanup()

    def _write(self, rows):
        document = {
            'schema_version': 1,
            'platform': 'mi3xx',
            'skus': {'MI325X': {'match': {'market_name': ['AMD Instinct MI325X'], 'device_id': ['0x74a5']}}},
            'bkcs': rows,
        }
        with open(self.matrix, 'w', encoding='utf-8') as handle:
            json.dump(document, handle)

    def test_drift_fails_and_compliance_skips_without_rows(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a'), 'n2': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        orch.all.exec.assert_called_once()
        self.assertIn('print_console', orch.all.exec.call_args.kwargs)
        self.assertFalse(orch.all.exec.call_args.kwargs['print_console'])
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_version_drift(run, records, {'cluster_name': 'lab'}, None)
        self.assertEqual(records['groups']['version_drift']['nodes']['n2']['status'], 'fail')
        self.assertIn('bios: 1.9c', records['groups']['version_drift']['nodes']['n2']['items_summary'])
        with self.assertRaises(Skipped) as skipped:
            suite.test_check_version_matrix(run, records, {'cluster_name': 'lab'}, None)
        self.assertIn('no version matrix', str(skipped.exception))
        self.assertEqual(records['groups']['version_matrix']['nodes']['n1']['status'], 'na')

    def test_enforce_false_reports_a_miss_without_failing(self):
        self._write(
            [
                {
                    'bkc_id': 'BKC-A',
                    'status': 'approved',
                    'reference': 'fixture',
                    'skus': ['MI325X'],
                    'components': {'bios': ['2.0a']},
                }
            ]
        )
        orch = _orch({'n1': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix, enforce='False'))
        suite.test_check_version_matrix(run, {}, {}, None)
        self.assertEqual(globals.error_list, [])
        self.assertEqual(run['compliance']['nodes']['n1']['verdict'], 'Not compliant')

    def test_unknown_reference_fails_setup(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a')})
        with self.assertRaises(suite.version_matrix.SetupError):
            suite.version_matrix.prepare_version_run(orch, _config(self.matrix, reference='missing'))

    def test_page_link_is_attached_from_the_test(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        request = MagicMock()
        suite.test_check_version_drift(run, {}, {}, request)
        manager = request.config._html_report_manager
        self.assertEqual(manager.add_html_to_report.call_count, 2)
        self.assertIs(manager.add_html_to_report.call_args_list[0].kwargs['request'], request)
        with self.assertRaises(Skipped):
            suite.test_check_version_matrix(run, {}, {}, request)
        self.assertEqual(manager.add_html_to_report.call_count, 2)

    def test_page_files_exist_when_the_manager_is_called_and_are_removed_after(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        seen = []

        def add_html_to_report(path, **kwargs):
            with open(path, encoding='utf-8') as handle:
                seen.append((path, handle.read()))

        request = MagicMock()
        request.config._html_report_manager.add_html_to_report.side_effect = add_html_to_report
        suite._attach_version_page(run, request)
        self.assertEqual(
            [os.path.basename(path) for path, _ in seen], ['version_compatibility.html', 'version_inventory.json']
        )
        self.assertTrue(all(content for _, content in seen))
        self.assertFalse(any(os.path.exists(path) for path, _ in seen))

    def test_terminal_summary_prints_every_check(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a'), 'n2': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        reporter = MagicMock()
        suite.VersionSummary(run).pytest_terminal_summary(reporter)
        reporter.write_sep.assert_called_once_with('=', 'version compatibility summary')
        written = [(call.args[0], call.kwargs) for call in reporter.write_line.call_args_list]
        self.assertEqual(
            written,
            [
                ('FAIL  Version drift: 1/2 nodes pass (reference n1)', {'red': True}),
                ('SKIP  Version matrix: skipped (no version matrix)', {}),
                ('SKIP  Expected values: skipped (expected_values_file not set)', {}),
            ],
        )

    def test_single_node_is_its_own_reference(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        self.assertEqual(run['drift']['reference'], 'n1')
        suite.test_check_version_drift(run, {}, {}, None)
        self.assertEqual(globals.error_list, [])

    def test_golden_check_is_skipped_without_a_golden_file(self):
        self._write([])
        orch = _orch({'n1': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        self.assertEqual(run['golden_label'], '')
        self.assertEqual(run['golden']['skipped'], 'expected_values_file not set')
        records = {}
        with self.assertRaises(Skipped) as skipped:
            suite.test_check_expected_values(run, records, {'cluster_name': 'lab'}, None)
        self.assertIn('expected_values_file not set', str(skipped.exception))
        self.assertEqual(records['groups']['expected_values']['nodes']['n1']['status'], 'na')
        self.assertEqual(globals.error_list, [])

    def test_blank_matrix_and_expected_paths_leave_only_drift(self):
        orch = _orch({'n1': _dump('2.0a'), 'n2': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, _config(''))
        self.assertEqual(run['matrix_label'], '')
        self.assertEqual(run['compliance']['skipped'], 'version_matrix_file not set')
        self.assertEqual(run['golden']['skipped'], 'expected_values_file not set')
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_version_drift(run, records, {'cluster_name': 'lab'}, None)
        self.assertEqual(records['groups']['version_drift']['nodes']['n2']['status'], 'fail')
        with self.assertRaises(Skipped) as skipped:
            suite.test_check_version_matrix(run, {}, {}, None)
        self.assertIn('version_matrix_file not set', str(skipped.exception))
        with self.assertRaises(Skipped):
            suite.test_check_expected_values(run, {}, {}, None)

    def test_golden_check_is_skipped_when_every_value_is_blank(self):
        self._write([])
        blank = os.path.join(self.directory.name, 'blank_golden.json')
        with open(blank, 'w', encoding='utf-8') as handle:
            json.dump({'expected': {'bios_version': ''}}, handle)
        config = _config(self.matrix)
        config['expected_values_file'] = blank
        orch = _orch({'n1': _dump('2.0a')})
        run = suite.version_matrix.prepare_version_run(orch, config)
        self.assertEqual(run['golden']['skipped'], 'no expected values set')
        with self.assertRaises(Skipped):
            suite.test_check_expected_values(run, {}, {}, None)

    def test_set_golden_value_fails_a_mismatch(self):
        self._write([])
        golden = os.path.join(self.directory.name, 'golden.json')
        with open(golden, 'w', encoding='utf-8') as handle:
            json.dump({'expected': {'bios_version': '2.0a', 'kernel_version': ''}}, handle)
        config = _config(self.matrix)
        config['expected_values_file'] = golden
        orch = _orch({'n1': _dump('1.9c')})
        run = suite.version_matrix.prepare_version_run(orch, config)
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_expected_values(run, records, {'cluster_name': 'lab'}, None)
        self.assertEqual(records['groups']['expected_values']['nodes']['n1']['status'], 'fail')
        self.assertIn('bios: 1.9c', records['groups']['expected_values']['nodes']['n1']['items_summary'])
        self.assertNotIn('kernel', records['groups']['expected_values']['nodes']['n1']['items_summary'])

    def test_unreachable_node_fails_drift_and_is_not_compared(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a'), 'n2': _SSH_FAILURE})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        self.assertEqual(list(run['unreachable']), ['n2'])
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_version_drift(run, records, {'cluster_name': 'lab'}, None)
        nodes = records['groups']['version_drift']['nodes']
        self.assertEqual(nodes['n1']['status'], 'pass')
        self.assertEqual(nodes['n2']['status'], 'fail')
        self.assertIn('unreachable', nodes['n2']['items_summary'])
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('n2 unreachable', globals.error_list[0])

    def test_every_node_unreachable_fails_drift(self):
        self._write([])
        orch = _orch({'n1': _SSH_FAILURE, 'n2': _SSH_FAILURE})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_version_drift(run, records, {'cluster_name': 'lab'}, None)
        nodes = records['groups']['version_drift']['nodes']
        self.assertEqual({node: info['status'] for node, info in nodes.items()}, {'n1': 'fail', 'n2': 'fail'})

    def test_unreachable_reference_fails_every_node(self):
        self._write([])
        orch = _orch({'n1': _SSH_FAILURE, 'n2': _dump('2.0a')})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        self.assertEqual(run['drift']['reference'], 'n1')
        with self.assertRaises(Failed):
            suite.test_check_version_drift(run, {}, {}, None)
        self.assertTrue(any('n2 drift not evaluated: reference n1 is unreachable' in m for m in globals.error_list))
        self.assertTrue(any('n1 unreachable' in m for m in globals.error_list))

    def test_matrix_check_fails_an_unreachable_node_even_when_enforce_is_false(self):
        self._write(
            [
                {
                    'bkc_id': 'BKC-A',
                    'status': 'approved',
                    'reference': 'fixture',
                    'skus': ['MI325X'],
                    'components': {'bios': ['2.0a']},
                }
            ]
        )
        orch = _orch({'n1': _dump('2.0a'), 'n2': _SSH_FAILURE})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix, enforce='False'))
        self.assertEqual(run['compliance']['nodes']['n1']['verdict'], 'Compliant')
        self.assertNotIn('n2', run['compliance']['nodes'])
        records = {}
        with self.assertRaises(Failed):
            suite.test_check_version_matrix(run, records, {'cluster_name': 'lab'}, None)
        nodes = records['groups']['version_matrix']['nodes']
        self.assertEqual(nodes['n1']['status'], 'pass')
        self.assertEqual(nodes['n2']['status'], 'fail')

    def test_matrix_check_stays_skipped_when_the_matrix_has_no_rows(self):
        self._write([])
        orch = _orch({'n1': _SSH_FAILURE})
        run = suite.version_matrix.prepare_version_run(orch, _config(self.matrix))
        with self.assertRaises(Skipped):
            suite.test_check_version_matrix(run, {}, {}, None)

    def test_inventory_wall_clock_is_recorded_as_the_lifecycle_stage(self):
        self._write([])
        orch = _orch({'n1': _dump('2.0a')})
        lifecycle = HealthLifecycle()
        config = MagicMock()
        run = suite.version_run.__wrapped__(orch, _config(self.matrix), config, lifecycle)
        self.assertIn('drift', run)
        stages = [label for label, _, _ in lifecycle.report['health']]
        self.assertEqual(stages, [suite.INVENTORY_STAGE])
        config.pluginmanager.register.assert_called_once()

    def test_setup_failure_still_records_the_inventory_stage(self):
        self._write([])
        lifecycle = HealthLifecycle()
        with self.assertRaises(Failed):
            suite.version_run.__wrapped__(
                _orch({'n1': _dump('2.0a')}), _config(self.matrix, reference='missing'), MagicMock(), lifecycle
            )
        self.assertEqual([label for label, _, _ in lifecycle.report['health']], [suite.INVENTORY_STAGE])

    def test_profile_session_labels_are_the_stages_the_suite_records(self):
        path = os.path.join(
            os.path.dirname(suite.__file__), '..', '..', 'lib', 'report', 'profiles', 'version_compatibility_check.json'
        )
        with open(path, encoding='utf-8') as handle:
            profile = json.load(handle)
        self.assertEqual(profile['lifecycle']['session_labels'], [suite.INVENTORY_STAGE])

    def test_tests_do_not_take_the_lifecycle_fixture(self):
        for test in (
            suite.test_check_version_drift,
            suite.test_check_version_matrix,
            suite.test_check_expected_values,
        ):
            self.assertNotIn('lifecycle', inspect.signature(test).parameters)

    def test_request_is_a_required_fixture_argument(self):
        for test in (
            suite.test_check_version_drift,
            suite.test_check_version_matrix,
            suite.test_check_expected_values,
        ):
            parameter = inspect.signature(test).parameters['request']
            self.assertIs(parameter.default, inspect.Parameter.empty)
