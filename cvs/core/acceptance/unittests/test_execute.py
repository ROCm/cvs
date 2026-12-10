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
        self.launches = []

    def __call__(self, *args, env=None, **launch):
        self.calls.append(args)
        self.launches.append({'env': env, **launch})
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
            if launch.get('on_interrupt'):
                launch['on_interrupt']()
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


class FakeTarget:
    """Stands in for a JobTarget: names steps, builds a fake prefix and reports when the job ends."""

    job_id = '4813'

    def __init__(self, end_after=None):
        self.end_after = end_after
        self.cancelled = []
        self.checks = 0

    def step_name(self, name):
        return f'cvs-accept:{name}'

    def step_prefix(self, name, gpus=True):
        return ['srun', '--jobid=4813', f'--job-name=cvs-accept:{name}']

    def step_environment(self, environ):
        return {key: value for key, value in environ.items() if not key.startswith('SLURM_')}

    def cancel(self, name):
        self.cancelled.append(name)

    def ended(self):
        self.checks += 1
        return 'job 4813 ended (TIMEOUT)' if self.end_after and self.checks >= self.end_after else None


class TestJobSteps(ExecuteCase):
    def execute_in_job(self, fake, target, cluster_file=None, **kwargs):
        with mock.patch.object(ex, 'run_cvs', side_effect=fake), redirect_stdout(io.StringIO()) as out:
            with mock.patch.dict(os.environ, {'SLURM_NTASKS': '1'}), mock.patch('sys.stderr', io.StringIO()):
                execution = ex.execute_plan(self.plan, self.attempt, cluster_file, target=target, **kwargs)
        return execution, out.getvalue()

    def test_every_run_is_a_named_step_without_a_cluster_file(self):
        fake = FakeCvsRun()
        execution, out = self.execute_in_job(fake, FakeTarget())
        self.assertTrue(all(r.status == ex.PASSED for r in execution.records))
        self.assertTrue(all('--cluster_file' not in call for call in fake.calls))
        first = fake.launches[0]
        self.assertEqual(first['prefix'], ['srun', '--jobid=4813', '--job-name=cvs-accept:install_rvs'])
        self.assertNotIn('SLURM_NTASKS', first['env'])
        self.assertEqual(execution.records[0].step, 'cvs-accept:install_rvs')
        self.assertIn('(installer, step cvs-accept:install_rvs of job 4813)', out)

    def test_a_given_cluster_file_is_passed_on(self):
        fake = FakeCvsRun()
        self.execute_in_job(fake, FakeTarget(), cluster_file=self.cluster)
        self.assertTrue(all('--cluster_file' in call for call in fake.calls))

    def test_ctrl_c_cancels_the_running_step_only(self):
        target = FakeTarget()
        execution, _ = self.execute_in_job(FakeCvsRun(interrupt_on='suite_a'), target)
        self.assertEqual(target.cancelled, ['suite_a'])
        self.assertTrue(execution.interrupted)

    def test_a_job_that_ends_leaves_the_rest_not_run(self):
        target = FakeTarget(end_after=2)
        execution, _ = self.execute_in_job(FakeCvsRun(), target)
        statuses = [(r.run.name, r.status, r.reason) for r in execution.records]
        self.assertEqual(statuses[0][1], ex.PASSED)
        self.assertEqual(statuses[1][1], ex.PASSED)
        self.assertTrue(
            all(status == ex.NOT_RUN and reason == 'job 4813 ended (TIMEOUT)' for _, status, reason in statuses[2:])
        )


class TestCtrlCAfterAStep(ExecuteCase):
    def test_ctrl_c_while_the_job_is_read_still_records_the_run(self):
        class Interrupting(FakeTarget):
            def ended(self):
                raise KeyboardInterrupt

        with mock.patch.object(ex, 'run_cvs', side_effect=FakeCvsRun()), redirect_stdout(io.StringIO()):
            execution = ex.execute_plan(self.plan, self.attempt, None, target=Interrupting())
        self.assertTrue(execution.interrupted)
        self.assertEqual(execution.records[0].status, ex.PASSED)
        self.assertTrue(all(r.status == ex.NOT_RUN for r in execution.records[1:]))


class TestSpurSteps(ExecuteCase):
    def test_unnamed_steps_are_described_by_their_job(self):
        class SpurTarget(FakeTarget):
            def step_name(self, name):
                return None

            def step_prefix(self, name, gpus=True):
                return ['spur', 'run', '--overlap']

        fake = FakeCvsRun()
        with mock.patch.object(ex, 'run_cvs', side_effect=fake), redirect_stdout(io.StringIO()) as out:
            execution = ex.execute_plan(self.plan, self.attempt, None, target=SpurTarget())
        self.assertTrue(all(r.step is None and r.status == ex.PASSED for r in execution.records))
        self.assertIn('(installer, a step of job 4813)', out.getvalue())
        self.assertEqual(fake.launches[0]['prefix'], ['spur', 'run', '--overlap'])


if __name__ == '__main__':
    unittest.main()
