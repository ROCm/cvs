import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from cvs.core.acceptance import execute as ex
from cvs.core.acceptance import summary as sm
from cvs.core.acceptance.attempt import Attempt
from cvs.core.acceptance.labeling import label_plan
from cvs.core.acceptance.outcome import judge
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase, base_manifest, requirement
from cvs.core.acceptance.unittests.test_execute import FakeCvsRun


def counts(passed=0, failed=0, skipped=0, not_run=0, enabled=None):
    return {
        'requirements_enabled': enabled if enabled is not None else passed + failed + skipped + not_run,
        'requirements_passed': passed,
        'requirements_failed': failed,
        'requirements_skipped': skipped,
        'requirements_not_run': not_run,
    }


class TestDisplayVerdict(unittest.TestCase):
    def test_strings(self):
        self.assertEqual(
            sm.display_verdict('AMD Acceptance', True, counts(passed=26)),
            'AMD Acceptance — PASSED (26 of 26 requirements)',
        )
        self.assertEqual(
            sm.display_verdict('AMD Acceptance', False, counts(passed=24, failed=2)),
            'AMD Acceptance — FAILED (2 of 26 requirements failed)',
        )
        self.assertEqual(
            sm.display_verdict('Modified Acceptance', False, counts(passed=23, failed=1, skipped=1)),
            'Modified Acceptance — FAILED (1 failed, 1 skipped, of 25 requirements)',
        )
        self.assertEqual(
            sm.display_verdict('Customer Acceptance', False, counts(passed=1, not_run=2)),
            'Customer Acceptance — FAILED (2 not run, of 3 requirements)',
        )
        self.assertEqual(
            sm.display_verdict('AMD Acceptance', False, counts(passed=2)),
            'AMD Acceptance — FAILED (no enabled requirement counts toward the gate)',
        )


class FakeGenerated:
    def __init__(self, output, suites, pending=(), pending_thresholds=()):
        self.config_file = os.path.basename(output)
        self.output = output
        self.override_file = output + '.overrides'
        self.suites = suites
        self.skipped_globals = [('rocm_dir', 'x.rocm_dir')]
        self.pending = list(pending)
        self.pending_thresholds = list(pending_thresholds)


class FakeFacts:
    def __init__(self, path):
        self.path = path
        self.provenance = {'source_node': '10.0.0.1', 'verified': True, 'reused': False, 'file': '/ws/facts.json'}


class SummaryCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        data = base_manifest()
        data['acceptance_check_list'] = [
            {'REQ_ID': 'R-1', 'enabled': True},
            {'REQ_ID': 'R-2', 'enabled': True},
            {'REQ_ID': 'R-3', 'enabled': True},
            {'REQ_ID': 'R-4', 'enabled': False, '_reason': 'needs a new test'},
        ]
        data['guide_requirements'] = {
            'R-1': dict(requirement('suite_a', ['test_a']), _notes='kept'),
            'R-2': requirement('suite_a', ['test_a', 'test_b']),
            'R-3': requirement('rvs_cvs', ['test_rvs_level_config']),
            'R-4': requirement('suite_not_written_yet', []),
        }
        data['bkc'] = {'rocm_version': '<amd-pending: version>', 'sbios': '1.0'}
        data['suite_inputs'] = {
            name: {'config_file': 'a_config.json'} for name in ('suite_a', 'rvs_cvs', 'install_rvs')
        }
        self.manifest = self.load(data)
        self.plan = build_plan(self.manifest)
        self.attempt = Attempt.create(os.path.join(self.dir, 'ws'))
        self.attempt.use_config_gen_dir('gen')
        output = os.path.join(self.attempt.config_gen_dir, 'site', 'a_config.json')
        self.generated = [
            FakeGenerated(
                output,
                ['install_rvs', 'suite_a', 'rvs_cvs'],
                [('rvs_cvs', 'x.image', '<amd-pending: i>')],
                [('suite_a', 'CELL=1', 'm', '<amd-pending: bar>')],
            )
        ]
        for run in self.plan.runs:
            run.config = self.generated[0]
        self.facts = FakeFacts(os.path.join(self.attempt.config_gen_dir, 'detected_config_inputs.json'))

    def summarize(self, fake):
        with mock.patch.object(ex, 'run_cvs', side_effect=fake), redirect_stdout(io.StringIO()):
            execution = ex.execute_plan(self.plan, self.attempt, self.write_json('cluster.json', {}))
        judgement = judge(self.plan, execution)
        return sm.build_summary(
            self.plan, self.attempt, self.facts, self.generated, execution, judgement, label_plan(self.plan)
        )


class TestBuildSummary(SummaryCase):
    def test_passing_attempt(self):
        cases = {
            'suite_a': [('test_a', 'passed', None), ('test_b', 'passed', None)],
            'rvs_cvs': [('test_rvs_level_config', 'passed', None)],
        }
        summary = self.summarize(FakeCvsRun(cases=cases))
        self.assertTrue(summary['preview'])
        self.assertTrue(summary['gate'])
        self.assertEqual(summary['label'], 'Customer Acceptance')
        self.assertEqual(summary['display_verdict'], 'Customer Acceptance — PASSED (3 of 3 requirements)')
        self.assertTrue(summary['deviations']['no_canonical_baseline'])
        self.assertEqual(summary['manifest']['copy'], 'acceptance_manifest.json')
        self.assertEqual(summary['manifest']['sha256'], self.manifest.sha256)
        self.assertIsNone(summary['manifest']['canonical'])
        self.assertEqual(summary['accept_run_dir'], self.attempt.path)
        self.assertEqual(list(summary['results']), ['R-1', 'R-2', 'R-3', 'R-4'])
        self.assertEqual(summary['failed_nodes'], [])
        self.assertFalse(summary['interrupted'])

    def test_result_entries_keep_the_manifest_block(self):
        cases = {'suite_a': [('test_a', 'passed', None), ('test_b', 'skipped', 'needs level 0')]}
        summary = self.summarize(FakeCvsRun(cases=cases, codes={'install_rvs': 1}))
        r1, r2, r3, r4 = (summary['results'][rid] for rid in ('R-1', 'R-2', 'R-3', 'R-4'))
        self.assertEqual(
            (r1['_notes'], r1['category'], r1['status'], r1['enabled']), ('kept', 'Health', 'passed', True)
        )
        self.assertEqual(
            r1['bundle'],
            os.path.join('suites', 'suite_a', 'cvs_runs', 'local-20261208-101500', 'suite_a_2026-12-08T101500.zip'),
        )
        self.assertEqual(r1['failed_nodes'], [])
        self.assertEqual(r1['run_time_s'], 1.5)
        self.assertEqual(r2['status'], 'skipped')
        self.assertEqual(r2['skip_reasons'], {'test_b': 'needs level 0'})
        self.assertEqual((r3['status'], r3['reason'], r3['bundle']), ('not_run', 'installer install_rvs failed', None))
        self.assertEqual(
            (r4['status'], r4['reason'], r4['verdict'], r4['bundle']), ('disabled', 'needs a new test', None, None)
        )
        self.assertFalse(summary['gate'])
        self.assertEqual(summary['skipped_requirements'], ['R-2'])
        self.assertEqual(
            summary['display_verdict'], 'Customer Acceptance — FAILED (1 skipped, 1 not run, of 3 requirements)'
        )

    def test_failed_requirements_and_messages(self):
        cases = {
            'suite_a': [('test_a', 'failed', 'node-03 GPU 5 at 16 GT/s')],
            'rvs_cvs': [('test_rvs_level_config', 'passed', None)],
        }
        summary = self.summarize(FakeCvsRun(cases=cases))
        self.assertEqual(summary['failed_requirements'], ['R-1', 'R-2'])
        self.assertEqual(summary['results']['R-1']['failure_messages'], {'test_a': 'node-03 GPU 5 at 16 GT/s'})

    def test_suite_coverage(self):
        cases = {
            'suite_a': [('test_a', 'passed', None), ('test_b', 'failed', 'x')],
            'rvs_cvs': [('test_rvs_level_config', 'passed', None)],
        }
        coverage = self.summarize(FakeCvsRun(cases=cases))['suite_coverage']
        self.assertEqual(coverage['suite_a']['suite_status'], 'failed')
        self.assertEqual(coverage['suite_a']['tests'], {'passed': 1, 'failed': 1, 'error': 0, 'skipped': 0})
        self.assertEqual(coverage['suite_a']['requirements'], {'R-1': 'passed', 'R-2': 'failed'})
        self.assertEqual(
            coverage['suite_not_written_yet'],
            {
                'suite': 'suite_not_written_yet',
                'config': None,
                'suite_status': 'disabled',
                'tests': None,
                'bundle': None,
                'requirements': {'R-4': 'disabled'},
            },
        )
        self.assertEqual((coverage['suite_a']['suite'], coverage['suite_a']['config']), ('suite_a', 'a_config.json'))

    def test_disabled_requirement_sits_with_the_run_of_its_config(self):
        coverage = self.summarize(FakeCvsRun())['suite_coverage']
        self.assertEqual(coverage['suite_not_written_yet']['requirements'], {'R-4': 'disabled'})
        self.assertNotIn('R-4', coverage['suite_a']['requirements'])

    def test_deviations(self):
        cases = {'suite_a': [('test_a', 'passed', None), ('test_b', 'skipped', 'needs level 0')]}
        deviations = self.summarize(FakeCvsRun(cases=cases))['deviations']
        self.assertEqual(
            deviations['disabled_requirements'],
            [{'REQ_ID': 'R-4', 'reason': 'needs a new test', 'canonical_enabled': None}],
        )
        self.assertEqual(
            deviations['skipped_tests'],
            [{'REQ_ID': 'R-2', 'suite': 'suite_a', 'test': 'test_b', 'reason': 'needs level 0'}],
        )
        self.assertEqual(
            deviations['amd_pending'],
            [
                {'where': 'bkc.rocm_version', 'value': '<amd-pending: version>'},
                {'where': 'suite_inputs.rvs_cvs.config_overrides.x.image', 'value': '<amd-pending: i>'},
                {'where': 'suite_inputs.suite_a.threshold_overrides.CELL=1.m', 'value': '<amd-pending: bar>'},
            ],
        )

    def test_requirement_removed_from_the_manifest_is_listed(self):
        class Removed:
            label = 'Modified Acceptance'
            deviations = {'disabled_requirements': [{'REQ_ID': 'R-9', 'reason': 'removed from the manifest'}]}

        with mock.patch.object(ex, 'run_cvs', side_effect=FakeCvsRun()), redirect_stdout(io.StringIO()):
            execution = ex.execute_plan(self.plan, self.attempt, self.write_json('cluster.json', {}))
        summary = sm.build_summary(
            self.plan, self.attempt, self.facts, self.generated, execution, judge(self.plan, execution), Removed()
        )
        self.assertIn(
            {'REQ_ID': 'R-9', 'reason': 'removed from the manifest', 'canonical_enabled': True},
            summary['deviations']['disabled_requirements'],
        )

    def test_runs_configs_and_provenance_use_attempt_paths(self):
        summary = self.summarize(FakeCvsRun())
        runs = summary['suite_runs']
        self.assertEqual(
            [(r['order'], r['suite'], r['installer']) for r in runs],
            [(1, 'install_rvs', True), (2, 'suite_a', False), (3, 'rvs_cvs', False)],
        )
        self.assertEqual(runs[1]['config'], os.path.join('gen', 'site', 'a_config.json'))
        self.assertEqual(runs[1]['junit'], os.path.join('junit', 'suite_a.xml'))
        self.assertEqual(runs[1]['requirements'], ['R-1', 'R-2'])
        self.assertEqual((runs[1]['name'], runs[1]['tests']), ('suite_a', ['test_a', 'test_b']))
        self.assertIsNone(runs[1]['selected'])
        self.assertIsNone(runs[1]['step'])
        self.assertIsNone(runs[0]['tests'])
        self.assertEqual(
            summary['generated_configs'][0]['globals_skipped'], [{'key': 'rocm_dir', 'field': 'x.rocm_dir'}]
        )
        provenance = summary['detected_config_provenance']
        self.assertEqual(provenance['copy'], os.path.join('gen', 'detected_config_inputs.json'))
        self.assertEqual(provenance['file'], '/ws/facts.json')

    def test_interrupted_attempt_still_summarized(self):
        summary = self.summarize(FakeCvsRun(interrupt_on='suite_a'))
        self.assertTrue(summary['interrupted'])
        self.assertEqual(summary['results']['R-3']['reason'], 'the run was interrupted')


class TestWriteSummary(AcceptanceCase):
    def test_atomic_write(self):
        path = os.path.join(self.dir, 'summary.json')
        sm.write_summary(path, {'a': 'é'})
        with open(path, encoding='utf-8') as handle:
            self.assertEqual(json.load(handle), {'a': 'é'})
        self.assertEqual([n for n in os.listdir(self.dir) if n.endswith('.tmp')], [])

    def test_summary_mode_follows_the_umask(self):
        path = os.path.join(self.dir, 'summary.json')
        previous = os.umask(0o022)
        try:
            sm.write_summary(path, {})
        finally:
            os.umask(previous)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o644)

    def test_failed_write_leaves_nothing(self):
        path = os.path.join(self.dir, 'summary.json')
        with self.assertRaises(TypeError):
            sm.write_summary(path, {'a': object()})
        self.assertFalse(os.path.exists(path))
        self.assertEqual([n for n in os.listdir(self.dir) if n.endswith('.tmp')], [])


if __name__ == '__main__':
    unittest.main()
