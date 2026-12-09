import io
import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from unittest import mock

from cvs.core.acceptance import execute as ex
from cvs.core.acceptance.attempt import Attempt
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase, base_manifest, junit_xml, requirement


class FakeConfig:
    def __init__(self, output):
        self.output = output


def plan_manifest():
    data = base_manifest()
    data['acceptance_check_list'] = [{'REQ_ID': rid, 'enabled': True} for rid in ('R-1', 'R-2', 'R-3')]
    data['guide_requirements'] = {
        'R-1': requirement('rvs_cvs', ['test_rvs_level_config']),
        'R-2': requirement('suite_a', ['test_a']),
        'R-3': requirement('rccl_perf', ['test_rccl_perf']),
    }
    entry = {'config_file': 'a_config.json'}
    data['suite_inputs'] = {
        name: dict(entry)
        for name in ('rvs_cvs', 'suite_a', 'rccl_perf', 'install_rvs', 'install_ompi', 'install_rccl_tests')
    }
    return data


class FakeCvsRun:
    """Stand in for ``cvs run``: write a run folder, a bundle and a JUnit file, and exit as told."""

    def __init__(self, codes=None, interrupt_on=None, junit=True, cases=None):
        self.codes = codes or {}
        self.interrupt_on = interrupt_on
        self.junit = junit
        self.cases = cases or {}
        self.calls = []

    def __call__(self, *args, env=None):
        self.calls.append(args)
        suite = args[1]
        workspace = args[args.index('--workspace') + 1]
        run_dir = os.path.join(workspace, 'cvs_runs', 'local-20261208-101500')
        os.makedirs(run_dir, exist_ok=True)
        open(os.path.join(run_dir, f'{suite}_2026-12-08T101500.zip'), 'wb').close()
        open(os.path.join(run_dir, 'logs.zip'), 'wb').close()
        if self.junit:
            junit = next(a for a in args if a.startswith('--junitxml=')).split('=', 1)[1]
            with open(junit, 'w', encoding='utf-8') as handle:
                handle.write(junit_xml(self.cases.get(suite, [])))
        if suite == self.interrupt_on:
            raise KeyboardInterrupt
        return self.codes.get(suite, 0)


class ExecuteCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        self.attempt = Attempt.create(os.path.join(self.dir, 'ws'))
        self.cluster = self.write_json('cluster.json', {})
        self.use_plan()

    def use_plan(self, skip_install=False):
        self.plan = build_plan(self.load(plan_manifest()), skip_install)
        for run in self.plan.active_runs:
            run.config = FakeConfig(os.path.join(self.dir, f'{run.suite}.json'))

    def execute(self, fake, **kwargs):
        with mock.patch.object(ex, 'run_cvs', side_effect=fake), redirect_stdout(io.StringIO()):
            return ex.execute_plan(self.plan, self.attempt, self.cluster, **kwargs)

    def statuses(self, execution):
        return [(r.run.suite, r.status, r.reason) for r in execution.records]


class TestSuiteCommand(ExecuteCase):
    def test_suite_and_installer_commands(self):
        suite = self.plan.suites[0]
        suite.selected = ['test_rvs_level_config']
        self.assertEqual(
            ex.suite_command(suite, self.attempt, 'cluster.json'),
            [
                'run',
                'rvs_cvs',
                'test_rvs_level_config',
                '--cluster_file',
                os.path.abspath('cluster.json'),
                '--config_file',
                suite.config.output,
                '--workspace',
                os.path.join(self.attempt.path, 'suites', 'rvs_cvs'),
                f'--junitxml={os.path.join(self.attempt.path, "junit", "rvs_cvs.xml")}',
            ],
        )
        self.assertEqual(ex.suite_command(self.plan.installers[0], self.attempt, 'c.json')[-1], '--no-html')


class TestExecutePlan(ExecuteCase):
    def test_installers_then_suites_with_their_files(self):
        fake = FakeCvsRun()
        execution = self.execute(fake)
        self.assertEqual(
            [call[1] for call in fake.calls],
            ['install_rvs', 'install_ompi', 'install_rccl_tests', 'rvs_cvs', 'suite_a', 'rccl_perf'],
        )
        self.assertTrue(all(r.status == ex.PASSED for r in execution.records))
        self.assertFalse(execution.interrupted)
        record = execution.records[3]
        self.assertEqual(record.exit_code, 0)
        self.assertTrue(record.junit.endswith(os.path.join('junit', 'rvs_cvs.xml')))
        self.assertTrue(record.run_dir.endswith(os.path.join('rvs_cvs', 'cvs_runs', 'local-20261208-101500')))
        self.assertTrue(record.bundle.endswith('rvs_cvs_2026-12-08T101500.zip'))
        self.assertIsNotNone(datetime.fromisoformat(record.started_at).tzinfo)
        self.assertIsNotNone(datetime.fromisoformat(record.finished_at).tzinfo)

    def test_failed_suite_does_not_stop_the_run(self):
        execution = self.execute(FakeCvsRun(codes={'rvs_cvs': 1}))
        self.assertEqual([r.status for r in execution.records[3:]], [ex.FAILED, ex.PASSED, ex.PASSED])

    def test_failed_installer_blocks_only_its_suites(self):
        execution = self.execute(FakeCvsRun(codes={'install_ompi': 1}))
        self.assertEqual(
            self.statuses(execution)[1:],
            [
                ('install_ompi', ex.FAILED, None),
                ('install_rccl_tests', ex.PASSED, None),
                ('rvs_cvs', ex.PASSED, None),
                ('suite_a', ex.PASSED, None),
                ('rccl_perf', ex.NOT_RUN, 'installer install_ompi failed'),
            ],
        )

    def test_skip_install(self):
        self.use_plan(skip_install=True)
        fake = FakeCvsRun()
        execution = self.execute(fake)
        self.assertEqual([call[1] for call in fake.calls], ['rvs_cvs', 'suite_a', 'rccl_perf'])
        self.assertEqual([r.status for r in execution.records[:3]], [ex.SKIPPED] * 3)
        self.assertEqual([r.status for r in execution.records[3:]], [ex.PASSED] * 3)

    def test_fail_fast_stops_after_the_first_failed_suite(self):
        execution = self.execute(FakeCvsRun(codes={'rvs_cvs': 1}), fail_fast=True)
        self.assertEqual(
            self.statuses(execution)[3:],
            [
                ('rvs_cvs', ex.FAILED, None),
                ('suite_a', ex.NOT_RUN, '--fail_fast: stopped after rvs_cvs failed'),
                ('rccl_perf', ex.NOT_RUN, '--fail_fast: stopped after rvs_cvs failed'),
            ],
        )

    def test_fail_fast_ignores_a_failed_installer(self):
        execution = self.execute(FakeCvsRun(codes={'install_rvs': 1}), fail_fast=True)
        self.assertEqual([r.status for r in execution.records[3:]], [ex.NOT_RUN, ex.PASSED, ex.PASSED])

    def test_interrupt_records_the_run_and_stops(self):
        execution = self.execute(FakeCvsRun(interrupt_on='suite_a'))
        self.assertTrue(execution.interrupted)
        self.assertEqual(
            self.statuses(execution)[4:],
            [
                ('suite_a', ex.INTERRUPTED, 'interrupted (Ctrl-C)'),
                ('rccl_perf', ex.NOT_RUN, 'the run was interrupted'),
            ],
        )
        self.assertIsNotNone(execution.records[4].finished_at)
        self.assertIsNotNone(execution.records[4].junit)

    def test_a_suite_that_cannot_start_is_failed_and_the_run_goes_on(self):
        fake = FakeCvsRun()

        def run(*args, env=None):
            if args[1] == 'suite_a':
                raise FileNotFoundError('cannot find the cvs command')
            return fake(*args, env=env)

        execution = self.execute(run)
        record = execution.records[4]
        self.assertEqual(
            (record.status, record.reason), (ex.FAILED, 'could not start cvs run: cannot find the cvs command')
        )
        self.assertEqual(execution.records[5].status, ex.PASSED)

    def test_suites_run_without_pytest_addopts(self):
        envs = []
        fake = FakeCvsRun()

        def run(*args, env=None):
            envs.append(env)
            return fake(*args, env=env)

        with mock.patch.dict(os.environ, {'PYTEST_ADDOPTS': '-k nothing'}):
            self.execute(run)
        self.assertTrue(envs and all(env is not None and 'PYTEST_ADDOPTS' not in env for env in envs))

    def test_missing_results_are_none(self):
        execution = self.execute(FakeCvsRun(junit=False))
        self.assertIsNone(execution.records[3].junit)

    def test_describe(self):
        text = self.execute(FakeCvsRun(codes={'install_ompi': 1})).describe()
        self.assertIn('failed      install_ompi  (exit 1)', text)
        self.assertIn('not_run     rccl_perf  (installer install_ompi failed)', text)


class TestFinders(unittest.TestCase):
    def test_no_run_dir_no_bundle(self):
        self.assertIsNone(ex.find_bundle(None))


if __name__ == '__main__':
    unittest.main()
