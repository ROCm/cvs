import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from cvs.core.acceptance import collect as cl
from cvs.core.acceptance.attempt import Attempt
from cvs.core.acceptance.plan import SETUP_TESTS, build_plan, selection_argument
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase
from cvs.core.acceptance.unittests.test_plan import multi_suite_manifest


class FakeConfig:
    def __init__(self, output):
        self.output = output


OUTPUT = '''
cvs/tests/rccl/rccl_perf.py::test_collect_hostinfo
cvs/tests/rccl/rccl_perf.py::test_rccl_perf[all_reduce_perf]
cvs/tests/rccl/rccl_perf.py::test_rccl_perf_extra

3/9 tests collected (6 deselected) in 0.05s
'''


class TestParse(unittest.TestCase):
    def test_node_ids_in_order(self):
        self.assertEqual(
            cl.parse_collected(OUTPUT + 'cvs/tests/rccl/rccl_perf.py::test_collect_hostinfo\n'),
            ['test_collect_hostinfo', 'test_rccl_perf[all_reduce_perf]', 'test_rccl_perf_extra'],
        )

    def test_nothing_collected(self):
        self.assertEqual(cl.parse_collected('no tests collected (5 deselected) in 0.00s\n'), [])

    def test_selection_argument_is_one_word(self):
        self.assertEqual(selection_argument(['a', 'b[x]']), '-ka or b[x]')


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
        def capture(*args):
            self.calls.append(args)
            return outputs.get(args[1], (0, 'x.py::test_a\nx.py::test_b\nx.py::test_rvs_level_config\n'))

        out = io.StringIO()
        with mock.patch.object(cl, 'capture_cvs', side_effect=capture), redirect_stdout(out):
            result = cl.check_selections(self.plan, self.attempt, 'cluster.json')
        return result, out.getvalue()


class TestCollected(CollectCase):
    def test_missing_unplanned_and_missing_setup(self):
        result = cl.Collected(self.rccl, cl.parse_collected(OUTPUT))
        self.assertEqual(result.missing, [])
        self.assertEqual(result.unplanned, ['test_rccl_perf_extra'])
        self.assertEqual(result.missing_setup, [t for t in SETUP_TESTS['rccl_perf'] if t != 'test_collect_hostinfo'])


class TestCheckSelections(CollectCase):
    def test_every_selection_is_collected_with_its_config(self):
        result, out = self.check({'rccl_perf': (0, OUTPUT)})
        self.assertEqual(sorted(result), ['rccl_perf', 'rvs_cvs', 'suite_a'])
        command = next(call for call in self.calls if call[1] == 'rccl_perf')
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
                selection_argument(self.rccl.selection),
                '--collect-only',
                '-q',
                '-p',
                'no:cacheprovider',
                '--no-html',
                '--no-log-file',
            ],
        )
        self.assertIn('also matched, credited to no requirement: test_rccl_perf_extra', out)
        self.assertIn('note: rccl_perf has no test_collect_networkinfo', out)

    def test_whole_suite_runs_are_not_collected(self):
        self.plan.suites[0].requirements[0].tests[:] = ['*']
        self.check({'rccl_perf': (0, OUTPUT)})
        self.assertNotIn('suite_a', [call[1] for call in self.calls])

    def test_a_requirement_test_not_collected_stops(self):
        with self.assertRaises(cl.CollectError) as ctx:
            self.check({'rccl_perf': (5, 'no tests collected (9 deselected)\n')})
        self.assertIn('rccl_perf: test_rccl_perf[all_reduce_perf] not collected with a_config.json', str(ctx.exception))

    def test_collection_failure_shows_its_output(self):
        with self.assertRaises(cl.CollectError) as ctx:
            self.check({'rvs_cvs': (4, 'ERROR: usage\nbad flag')})
        self.assertIn('rvs_cvs: collecting its tests failed (exit 4):\nERROR: usage\nbad flag', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
