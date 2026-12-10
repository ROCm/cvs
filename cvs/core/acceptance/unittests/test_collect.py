import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from cvs.core.acceptance import collect as cl
from cvs.core.acceptance.attempt import Attempt
from cvs.core.acceptance.outcome import REQ_FAILED, judge_requirement
from cvs.core.acceptance.plan import SETUP_TESTS, build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase
from cvs.core.acceptance.unittests.test_outcome import FakeRecord, cases_of
from cvs.core.acceptance.unittests.test_plan import multi_suite_manifest


class FakeConfig:
    def __init__(self, output):
        self.output = output


RCCL = """
cvs/tests/rccl/rccl_perf.py::test_collect_hostinfo
cvs/tests/rccl/rccl_perf.py::test_collect_networkinfo
cvs/tests/rccl/rccl_perf.py::test_disable_firewall
cvs/tests/rccl/rccl_perf.py::test_print_env_once
cvs/tests/rccl/rccl_perf.py::test_rccl_perf[all_reduce_perf]
cvs/tests/rccl/rccl_perf.py::test_rccl_perf[all_gather_perf]
cvs/tests/rccl/rccl_perf.py::test_rccl_perf_extra
cvs/tests/rccl/rccl_perf.py::test_gen_graph

8 tests collected in 0.05s
"""


class TestParse(unittest.TestCase):
    def test_node_ids_in_order_with_spaces_kept(self):
        self.assertEqual(
            cl.parse_collected("x.py::test_a\nx.py::test_b[case one (x)]\nx.py::test_a\n2 tests collected\n"),
            ['test_a', 'test_b[case one (x)]'],
        )

    def test_nothing_collected(self):
        self.assertEqual(cl.parse_collected('no tests collected in 0.00s\n'), [])


class CollectCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        self.attempt = Attempt.create(os.path.join(self.dir, 'ws'))
        self.plan = build_plan(self.load(multi_suite_manifest()))
        for run in self.plan.runs:
            run.config = FakeConfig(os.path.join(self.dir, f'{run.name}.json'))
        self.rccl = self.plan.suites[2]
        self.calls = []

    def check(self, outputs):
        def capture(*args, env=None):
            self.calls.append((args, env))
            return outputs.get(args[1], (0, 'x.py::test_a\nx.py::test_b\nx.py::test_rvs_level_config\n'))

        out = io.StringIO()
        with mock.patch.object(cl, 'capture_cvs', side_effect=capture), redirect_stdout(out):
            result = cl.check_selections(self.plan, self.attempt, 'cluster.json')
        return result, out.getvalue()


class TestCollected(CollectCase):
    def test_exact_names_in_file_order(self):
        result = cl.Collected(self.rccl, cl.parse_collected(RCCL))
        self.assertEqual(result.missing, [])
        self.assertEqual(result.missing_setup, [])
        self.assertEqual(
            result.selected,
            [
                'test_collect_hostinfo',
                'test_collect_networkinfo',
                'test_disable_firewall',
                'test_print_env_once',
                'test_rccl_perf[all_reduce_perf]',
                'test_gen_graph',
            ],
        )

    def test_a_name_and_one_of_its_cases_select_the_name_once(self):
        self.rccl.requirements[0].tests[:] = ['test_rccl_perf', 'test_rccl_perf[all_reduce_perf]']
        selected = cl.Collected(self.rccl, cl.parse_collected(RCCL)).selected
        self.assertIn('test_rccl_perf', selected)
        self.assertNotIn('test_rccl_perf[all_reduce_perf]', selected)
        self.assertNotIn('test_rccl_perf_extra', selected)

    def test_names_are_matched_exactly(self):
        self.rccl.requirements[0].tests[:] = ['TEST_RCCL_PERF']
        result = cl.Collected(self.rccl, cl.parse_collected(RCCL))
        self.assertEqual(result.missing, ['TEST_RCCL_PERF'])


class TestCheckSelections(CollectCase):
    def test_every_selection_is_collected_whole_with_its_config(self):
        with mock.patch.dict(os.environ, {'PYTEST_ADDOPTS': '-q'}):
            result, out = self.check({'rccl_perf': (0, RCCL)})
        self.assertEqual(sorted(result), ['rccl_perf', 'rvs_cvs', 'suite_a'])
        command, env = next(call for call in self.calls if call[0][1] == 'rccl_perf')
        self.assertEqual(
            list(command),
            [
                'run',
                'rccl_perf',
                '--cluster_file',
                os.path.abspath('cluster.json'),
                '--config_file',
                self.rccl.config.output,
                '--workspace',
                os.path.join(self.attempt.path, 'collect', 'rccl_perf'),
                '--collect-only',
                '-q',
                '-p',
                'no:cacheprovider',
                '--no-html',
                '--no-log-file',
            ],
        )
        self.assertNotIn('PYTEST_ADDOPTS', env)
        self.assertEqual(self.rccl.selected, result['rccl_perf'].selected)
        self.assertIn('Selected rccl_perf: test_collect_hostinfo', out)

    def test_missing_setup_test_is_a_note(self):
        _, out = self.check({'rccl_perf': (0, 'x.py::test_rccl_perf[all_reduce_perf]\n')})
        self.assertIn('note: rccl_perf has no ' + ', '.join(SETUP_TESTS['rccl_perf']), out)

    def test_a_run_that_names_no_test_is_not_collected(self):
        for req in self.plan.suites[0].requirements:
            req.tests[:] = ['*']
        self.check({'rccl_perf': (0, RCCL)})
        self.assertNotIn('suite_a', [call[0][1] for call in self.calls])
        self.assertIsNone(self.plan.suites[0].selected)

    def test_names_next_to_a_whole_suite_are_still_checked(self):
        self.plan.suites[0].requirements[0].tests[:] = ['*']
        _, out = self.check({'rccl_perf': (0, RCCL)})
        self.assertIn('suite_a', [call[0][1] for call in self.calls])
        self.assertIsNone(self.plan.suites[0].selected)
        self.assertNotIn('Selected suite_a', out)
        with self.assertRaises(cl.CollectError) as ctx:
            self.check({'suite_a': (0, 'x.py::test_a\n'), 'rccl_perf': (0, RCCL)})
        self.assertIn('suite_a: test_b not collected', str(ctx.exception))

    def test_a_whole_suite_run_still_fails_a_named_case_with_no_result(self):
        run = self.plan.suites[0]
        run.requirements[0].tests[:] = ['*']
        self.check({'suite_a': (0, 'x.py::test_a\nx.py::test_b[1]\nx.py::test_b[2]\n'), 'rccl_perf': (0, RCCL)})
        self.assertEqual(run.expected_cases, ['test_a', 'test_b[1]', 'test_b[2]'])
        named = next(req for req in run.requirements if 'test_b' in req.tests)
        cases = cases_of(('test_a', 'passed', None), ('test_b[1]', 'passed', None))
        result = judge_requirement(named, FakeRecord(), cases, run.expected_cases)
        self.assertEqual(result.status, REQ_FAILED)
        self.assertEqual(result.test_results['test_b[2]'], 'did not run')

    def test_expected_cases_are_the_collected_cases_of_the_selection(self):
        self.check({'rccl_perf': (0, RCCL)})
        self.assertIn('test_rccl_perf[all_reduce_perf]', self.rccl.expected_cases)
        self.assertNotIn('test_rccl_perf[all_gather_perf]', self.rccl.expected_cases)
        self.assertNotIn('test_rccl_perf_extra', self.rccl.expected_cases)

    def test_a_requirement_test_not_collected_stops(self):
        with self.assertRaises(cl.CollectError) as ctx:
            self.check({'rccl_perf': (5, 'no tests collected\n')})
        self.assertIn('rccl_perf: test_rccl_perf[all_reduce_perf] not collected with a_config.json', str(ctx.exception))

    def test_collection_failure_shows_its_output(self):
        with self.assertRaises(cl.CollectError) as ctx:
            self.check({'rvs_cvs': (4, 'ERROR: usage\nbad flag')})
        self.assertIn('rvs_cvs: collecting its tests failed (exit 4):\nERROR: usage\nbad flag', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
