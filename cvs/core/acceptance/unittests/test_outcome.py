import os
import tempfile
import unittest

from cvs.core.acceptance import outcome as oc
from cvs.core.acceptance.execute import FAILED, INTERRUPTED, NOT_RUN, PASSED, SKIPPED, Execution, RunRecord
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase, base_manifest, junit_xml, requirement


class FakeReq:
    def __init__(self, tests, enabled=True, suite='suite_a', reason=None):
        self.tests = tests
        self.enabled = enabled
        self.suite = suite
        self.reason = reason


class FakeRecord:
    def __init__(self, status=PASSED, exit_code=0, reason=None):
        self.status = status
        self.exit_code = exit_code
        self.reason = reason
        self.started_at = None if status in (NOT_RUN, SKIPPED) else 't'

    @property
    def started(self):
        return self.started_at is not None


def cases_of(*cases):
    return {name: oc.CaseResult(name, outcome, message) for name, outcome, message in cases}


class TestReadJunit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text):
        path = os.path.join(self.tmp.name, 'r.xml')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(text)
        return path

    def test_outcomes_messages_and_times(self):
        cases = oc.read_junit(
            self.write(
                junit_xml(
                    [
                        ('test_a', 'passed', None),
                        ('test_b[x]', 'failed', 'GPU 5 at 16 GT/s'),
                        ('test_c', 'error', 'setup broke'),
                        ('test_d', 'skipped', 'needs level 0'),
                    ]
                )
            )
        )
        self.assertEqual(list(cases), ['test_a', 'test_b[x]', 'test_c', 'test_d'])
        self.assertEqual(
            [(c.outcome, c.message) for c in cases.values()],
            [
                ('passed', None),
                ('failed', 'GPU 5 at 16 GT/s'),
                ('error', 'setup broke'),
                ('skipped', 'needs level 0'),
            ],
        )
        self.assertEqual(cases['test_a'].time, 1.5)

    def test_a_test_in_a_class_keeps_its_class(self):
        path = self.write(
            '<testsuite><testcase classname="cvs.tests.anc.anc_installation.TestInstall" name="test_step[a]"/>'
            '<testcase classname="cvs.tests.anc.anc_installation" name="test_plain"/></testsuite>'
        )
        self.assertEqual(list(oc.read_junit(path)), ['TestInstall::test_step[a]', 'test_plain'])

    def test_failure_text_when_no_message(self):
        path = self.write('<testsuite><testcase name="t"><failure>assert 1 == 2</failure></testcase></testsuite>')
        self.assertEqual(oc.read_junit(path)['t'].message, 'assert 1 == 2')

    def test_same_name_twice_keeps_the_worse_outcome(self):
        path = self.write(junit_xml([('t', 'passed', None), ('t', 'error', 'teardown'), ('t', 'passed', None)]))
        case = oc.read_junit(path)['t']
        self.assertEqual((case.outcome, case.message), ('error', 'teardown'))
        self.assertEqual(case.time, 4.5)

    def test_long_message_is_cut(self):
        path = self.write(junit_xml([('t', 'failed', 'x' * 2000)]))
        self.assertEqual(len(oc.read_junit(path)['t'].message), oc.MESSAGE_LIMIT + 3)

    def test_missing_or_broken_file(self):
        self.assertIsNone(oc.read_junit(None))
        self.assertIsNone(oc.read_junit(os.path.join(self.tmp.name, 'absent.xml')))
        self.assertIsNone(oc.read_junit(self.write('<testsuite')))

    def test_bad_time(self):
        path = self.write('<testsuite><testcase name="t" time="soon"/></testsuite>')
        self.assertEqual(oc.read_junit(path)['t'].time, 0.0)


class TestMatching(unittest.TestCase):
    CASES = cases_of(
        ('test_rccl_perf[all_reduce_perf]', 'passed', None),
        ('test_rccl_perf[all_gather_perf]', 'passed', None),
        ('test_rccl_perf_extra', 'passed', None),
    )

    def test_name_matches_every_parameter_but_not_a_longer_name(self):
        self.assertEqual(
            oc.matching(self.CASES, 'test_rccl_perf'),
            ['test_rccl_perf[all_reduce_perf]', 'test_rccl_perf[all_gather_perf]'],
        )

    def test_one_case_and_whole_suite(self):
        self.assertEqual(
            oc.matching(self.CASES, 'test_rccl_perf[all_gather_perf]'), ['test_rccl_perf[all_gather_perf]']
        )
        self.assertEqual(oc.matching(self.CASES, 'test_rccl_perf[nope]'), [])
        self.assertEqual(len(oc.matching(self.CASES, '*')), 3)


class TestJudgeRequirement(unittest.TestCase):
    def test_disabled(self):
        result = oc.judge_requirement(FakeReq(['t'], enabled=False, reason='later'), None, None)
        self.assertEqual((result.status, result.reason), (oc.REQ_DISABLED, 'later'))

    def test_not_run(self):
        for record in (None, FakeRecord(NOT_RUN, None, 'installer x failed'), FakeRecord(SKIPPED, None, 's')):
            self.assertEqual(oc.judge_requirement(FakeReq(['t']), record, None).status, oc.REQ_NOT_RUN)
        result = oc.judge_requirement(FakeReq(['t']), FakeRecord(NOT_RUN, None, 'installer x failed'), None)
        self.assertEqual(result.reason, 'installer x failed')

    def test_interrupted_is_not_run(self):
        record = FakeRecord(INTERRUPTED, None, 'interrupted (Ctrl-C)')
        self.assertEqual(oc.judge_requirement(FakeReq(['t']), record, cases_of()).status, oc.REQ_NOT_RUN)

    def test_no_result_file_is_failed(self):
        result = oc.judge_requirement(FakeReq(['t']), FakeRecord(FAILED, 3), None)
        self.assertEqual((result.status, result.reason), (oc.REQ_FAILED, 'suite_a wrote no result file (exit 3)'))

    def test_every_case_passed(self):
        cases = cases_of(('t[a]', 'passed', None), ('t[b]', 'passed', None), ('u', 'failed', 'not mapped'))
        result = oc.judge_requirement(FakeReq(['t']), FakeRecord(FAILED, 1), cases)
        self.assertEqual(result.status, oc.REQ_PASSED)
        self.assertEqual(result.verdict, {'passed': 2, 'failed': 0, 'error': 0, 'skipped': 0})
        self.assertEqual(result.test_results, {'t[a]': 'passed', 't[b]': 'passed'})
        self.assertEqual(result.run_time, 0.0)

    def test_a_skipped_case_is_not_met_even_with_exit_zero(self):
        cases = cases_of(('t', 'passed', None), ('u', 'skipped', 'needs level 0'))
        result = oc.judge_requirement(FakeReq(['t', 'u']), FakeRecord(), cases)
        self.assertEqual(result.status, oc.REQ_SKIPPED)
        self.assertEqual(result.skip_reasons, {'u': 'needs level 0'})

    def test_a_failed_or_errored_case_fails(self):
        for outcome in ('failed', 'error'):
            cases = cases_of(('t', outcome, 'why'), ('u', 'skipped', None))
            result = oc.judge_requirement(FakeReq(['t', 'u']), FakeRecord(FAILED, 1), cases)
            self.assertEqual(result.status, oc.REQ_FAILED)
            self.assertEqual(result.failure_messages, {'t': 'why'})

    def test_a_test_not_collected_fails(self):
        result = oc.judge_requirement(FakeReq(['t', 'gone']), FakeRecord(), cases_of(('t', 'passed', None)))
        self.assertEqual(result.status, oc.REQ_FAILED)
        self.assertEqual(result.test_results['gone'], 'not collected')
        self.assertIn('gone was not collected in suite_a', result.failure_messages['gone'])

    def test_an_abnormal_exit_fails_even_when_the_cases_passed(self):
        cases = cases_of(('t', 'passed', None))
        for code in (2, 3, 4, 5, -9):
            result = oc.judge_requirement(FakeReq(['t']), FakeRecord(FAILED, code), cases)
            self.assertEqual(result.status, oc.REQ_FAILED, code)
            self.assertEqual(result.reason, f'suite_a ended abnormally (exit {code}); its results may be incomplete')
            self.assertEqual(result.test_results, {'t': 'passed'})
            self.assertEqual(oc.suite_outcome(FakeRecord(FAILED, code), cases), oc.REQ_FAILED)

    def test_whole_suite(self):
        result = oc.judge_requirement(
            FakeReq(['*']), FakeRecord(), cases_of(('a', 'passed', None), ('b', 'passed', None))
        )
        self.assertEqual((result.status, result.verdict['passed']), (oc.REQ_PASSED, 2))
        self.assertEqual(oc.judge_requirement(FakeReq(['*']), FakeRecord(), {}).status, oc.REQ_FAILED)

    def test_a_legacy_name_is_judged_by_the_name_cvs_run_uses(self):
        result = oc.judge_requirement(
            FakeReq(['test_node_smoke']), FakeRecord(), cases_of(('test_node_smoke_tier1', 'passed', None))
        )
        self.assertEqual(result.status, oc.REQ_PASSED)

    def test_a_collected_case_with_no_result_fails(self):
        cases = cases_of(('t[a]', 'passed', None))
        result = oc.judge_requirement(FakeReq(['t']), FakeRecord(), cases, expected=['t[a]', 't[b]'])
        self.assertEqual(result.status, oc.REQ_FAILED)
        self.assertEqual(result.test_results['t[b]'], 'did not run')

    def test_a_case_named_twice_counts_once(self):
        cases = cases_of(('t[a]', 'passed', None))
        result = oc.judge_requirement(FakeReq(['t', 't[a]']), FakeRecord(), cases)
        self.assertEqual(result.verdict['passed'], 1)


class TestSuiteOutcome(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(oc.suite_outcome(None, None), oc.REQ_NOT_RUN)
        self.assertEqual(oc.suite_outcome(FakeRecord(NOT_RUN), None), oc.REQ_NOT_RUN)
        self.assertEqual(oc.suite_outcome(FakeRecord(INTERRUPTED), cases_of()), oc.REQ_NOT_RUN)
        self.assertEqual(oc.suite_outcome(FakeRecord(FAILED, 3), None), oc.REQ_FAILED)
        self.assertEqual(
            oc.suite_outcome(FakeRecord(), cases_of(('a', 'passed', None), ('b', 'skipped', None))), 'passed'
        )
        self.assertEqual(
            oc.suite_outcome(FakeRecord(), cases_of(('a', 'passed', None), ('b', 'error', None))), 'failed'
        )
        self.assertEqual(oc.suite_outcome(FakeRecord(), cases_of(('a', 'skipped', None))), 'skipped')


class TestJudgePlan(AcceptanceCase):
    def manifest(self, kinds=None):
        data = base_manifest()
        data['acceptance_check_list'] = [
            {'REQ_ID': 'R-1', 'enabled': True},
            {'REQ_ID': 'R-2', 'enabled': True},
            {'REQ_ID': 'R-3', 'enabled': False, '_reason': 'later'},
        ]
        kinds = kinds or {}
        data['guide_requirements'] = {
            'R-1': requirement('suite_a', ['test_a'], kinds.get('R-1', 'Required')),
            'R-2': requirement('suite_a', ['test_a', 'test_b'], kinds.get('R-2', 'Required')),
            'R-3': requirement('suite_a', ['test_c']),
        }
        return self.load(data)

    def execution(self, plan, cases):
        junit = self.write_json('placeholder.json', {})
        with open(junit, 'w', encoding='utf-8') as handle:
            handle.write(junit_xml(cases))
        execution = Execution()
        record = RunRecord(plan.suites[0], PASSED)
        record.started_at, record.exit_code, record.junit = 't', 0, junit
        execution.records.append(record)
        return execution

    def test_shared_test_is_credited_to_both_requirements(self):
        plan = build_plan(self.manifest())
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'failed', 'x')]))
        self.assertEqual(
            [(rid, r.status) for rid, r in judgement.results.items()],
            [('R-1', 'passed'), ('R-2', 'failed'), ('R-3', 'disabled')],
        )
        self.assertEqual(judgement.outcomes['suite_a'], 'failed')
        self.assertFalse(oc.gate(plan.manifest, judgement.results))

    def test_gate_counts_only_gating_kinds(self):
        manifest = self.manifest({'R-2': 'Record'})
        plan = build_plan(manifest)
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'failed', 'x')]))
        self.assertTrue(oc.gate(manifest, judgement.results))

    def test_gate_with_nothing_to_count_is_false(self):
        manifest = self.manifest({'R-1': 'Optional', 'R-2': 'Record'})
        plan = build_plan(manifest)
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'passed', None)]))
        self.assertFalse(oc.gate(manifest, judgement.results))

    def test_each_requirement_is_judged_from_its_own_run(self):
        self.write_json('single.json', {'a': {'level': 1}})
        data = base_manifest()
        data['acceptance_check_list'] = [{'REQ_ID': 'R-1', 'enabled': True}, {'REQ_ID': 'R-2', 'enabled': True}]
        data['guide_requirements'] = {
            'R-1': requirement('suite_a', ['test_a']),
            'R-2': dict(requirement('suite_a', ['test_a']), config_file='single.json'),
        }
        plan = build_plan(self.load(data))
        execution = Execution()
        for run, outcome in zip(plan.suites, ('passed', 'failed')):
            junit = self.write_json(f'{run.name}.xml', {})
            with open(junit, 'w', encoding='utf-8') as handle:
                handle.write(junit_xml([('test_a', outcome, 'x')]))
            record = RunRecord(run, PASSED)
            record.started_at, record.exit_code, record.junit = 't', 0, junit
            execution.records.append(record)
        results = oc.judge(plan, execution).results
        self.assertEqual((results['R-1'].status, results['R-2'].status), ('passed', 'failed'))

    def test_readiness(self):
        plan = build_plan(self.manifest())
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'skipped', 's')]))
        counts = oc.readiness(plan.manifest, judgement.results)
        self.assertEqual(
            {k: v for k, v in counts.items() if k != 'display'},
            {
                'requirements_in_guide': 3,
                'requirements_enabled': 2,
                'requirements_passed': 1,
                'requirements_failed': 0,
                'requirements_skipped': 1,
                'requirements_not_run': 0,
                'requirements_disabled': 1,
                'readiness_pct': 50.0,
                'guide_coverage_pct': None,
            },
        )
        self.assertEqual(counts['display'], '1/2 enabled requirements passed')

    def test_readiness_names_guide_coverage_for_an_amd_guide(self):
        manifest = self.manifest()
        manifest.guide_version = 'AMD-UNIT@1'
        plan = build_plan(manifest)
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'passed', None)]))
        counts = oc.readiness(manifest, judgement.results)
        self.assertEqual(counts['guide_coverage_pct'], 66.7)
        self.assertEqual(counts['display'], '2/2 enabled requirements passed (2 of 3 in the guide)')

    def test_guide_coverage_counts_the_canonical_requirements(self):
        manifest = self.manifest()

        class Canonical:
            data = {'guide_requirements': {'R-1': {}, 'R-2': {}, 'R-3': {}, 'R-9': {}, '_note': {}}}

        manifest.canonical, manifest.guide_version = Canonical(), 'AMD-UNIT@1'
        plan = build_plan(manifest)
        judgement = oc.judge(plan, self.execution(plan, [('test_a', 'passed', None), ('test_b', 'passed', None)]))
        counts = oc.readiness(manifest, judgement.results)
        self.assertEqual((counts['requirements_in_guide'], counts['guide_coverage_pct']), (4, 50.0))
        Canonical.data = {'guide_requirements': {}}
        self.assertEqual(oc.readiness(manifest, judgement.results)['guide_coverage_pct'], 0.0)

    def test_nothing_enabled(self):
        data = base_manifest()
        data['acceptance_check_list'][0]['enabled'] = False
        manifest = self.load(data)
        judgement = oc.judge(build_plan(manifest), Execution())
        self.assertEqual(oc.readiness(manifest, judgement.results)['readiness_pct'], 0.0)


if __name__ == '__main__':
    unittest.main()
