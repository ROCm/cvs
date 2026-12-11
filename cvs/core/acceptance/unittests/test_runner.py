import argparse
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from cvs.core.acceptance import runner
from cvs.core.acceptance.job import JobTarget
from cvs.core.acceptance.attempt import DEFAULT_WORKSPACE, MANIFEST_COPY
from cvs.core.acceptance.generate import config_location
from cvs.core.acceptance.unittests.fixtures import SUITES, AcceptanceCase, base_manifest, junit_xml
from cvs.core.acceptance.unittests.test_generate import in_process_generator
from cvs.core.schedulers.slurm_job import Job, JobError


def answered_manifest():
    data = base_manifest()
    data['suite_inputs']['suite_a']['config_overrides'] = {'a.path': '/opt/a'}
    return data


class RunnerCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        self.cluster = self.write_json('cluster.json', {'node_dict': {'10.0.0.1': {}}})
        self.manifest = self.write_json('manifest.json', answered_manifest())
        cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, cwd)
        for target, value in (
            ('cvs.core.acceptance.manifest.known_suites', SUITES),
            ('cvs.core.acceptance.runner.is_managed_compute', False),
            ('cvs.core.acceptance.evidence.cvs_source', None),
            ('cvs.core.acceptance.runner.report_available', False),
        ):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cvs_calls = []
        self.generator = in_process_generator(self.cvs_calls)
        self.collected_output = 'cvs/tests/unit/suite_a.py::test_a\n\n1 test collected in 0.01s\n'
        patcher = mock.patch('cvs.core.acceptance.collect.capture_cvs', side_effect=self.fake_collect)
        patcher.start()
        self.addCleanup(patcher.stop)
        for target in ('cvs.core.acceptance.facts.run_cvs', 'cvs.core.acceptance.generate.run_cvs'):
            patcher = mock.patch(target, side_effect=self.fake_cvs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_collect(self, *args, env=None):
        self.cvs_calls.append(args)
        return 0, self.collected_output

    def fake_cvs(self, *args, env=None):
        if args[:2] == ('generate', 'suite_config_json'):
            return self.generator(*args, env=env)
        self.cvs_calls.append(args)
        if args[:2] == ('generate', 'detected_config_json'):
            with open(args[args.index('-o') + 1], 'w', encoding='utf-8') as handle:
                json.dump({'rocm_version': '6.4'}, handle)
        return 0

    def args(self, **changes):
        values = dict(
            manifest=self.manifest,
            cluster_file=self.cluster,
            workspace=None,
            config_gen_dir=None,
            golden_node=None,
            job_id=None,
            redetect=False,
            skip_install=False,
            fail_fast=False,
            dry_run=True,
        )
        values.update(changes)
        return argparse.Namespace(**values)

    def run_accept(self, **changes):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = runner.run_acceptance(self.args(**changes))
        return code, out.getvalue(), err.getvalue()

    def attempts(self, workspace=None):
        folder = os.path.join(self.dir, workspace or DEFAULT_WORKSPACE)
        return sorted(n for n in os.listdir(folder) if n.startswith('accept-')) if os.path.isdir(folder) else []


class TestDryRun(RunnerCase):
    def test_prints_preview_plan_and_creates_the_attempt(self):
        code, out, _ = self.run_accept()
        self.assertEqual(code, runner.EXIT_PASSED)
        self.assertTrue(out.startswith('PREVIEW: cvs accept is a preview feature'))
        self.assertIn('Execution plan: 0 installer(s), 1 suite run(s)', out)
        self.assertIn('Dry run: nothing has been installed or run.', out)
        self.assertIn('Label: Customer Acceptance', out)
        [name] = self.attempts()
        self.assertTrue(name.endswith('-dry_run'))
        copy = os.path.join(self.dir, DEFAULT_WORKSPACE, name, MANIFEST_COPY)
        with open(copy, 'rb') as handle, open(self.manifest, 'rb') as original:
            self.assertEqual(handle.read(), original.read())

    def test_facts_detected_once_then_reused(self):
        self.run_accept()
        code, out, err = self.run_accept()
        self.assertEqual(code, runner.EXIT_PASSED, err)
        detections = [call for call in self.cvs_calls if call[1] == 'detected_config_json']
        self.assertEqual(len(detections), 1)
        self.assertIn('has no _provenance', out)
        for name in self.attempts():
            copy = os.path.join(self.dir, DEFAULT_WORKSPACE, name, 'acceptance_configs', 'detected_config_inputs.json')
            self.assertTrue(os.path.isfile(copy))

    def test_default_workspace_ignores_cvs_workspace(self):
        elsewhere = os.path.join(self.dir, 'elsewhere')
        with mock.patch.dict(os.environ, {'CVS_WORKSPACE': elsewhere}):
            self.run_accept()
        self.assertEqual(len(self.attempts()), 1)
        self.assertFalse(os.path.exists(elsewhere))

    def test_explicit_workspace(self):
        self.run_accept(workspace='site')
        self.assertEqual(len(self.attempts('site')), 1)
        self.assertEqual(self.attempts(), [])

    def test_two_attempts_get_two_folders(self):
        self.run_accept()
        self.run_accept()
        self.assertEqual(len(self.attempts()), 2)


class TestStops(RunnerCase):
    def assert_stopped(self, expected, **changes):
        code, _, err = self.run_accept(**changes)
        self.assertEqual(code, runner.EXIT_STOPPED)
        self.assertIn(expected, err)
        self.assertIn('No suite has run.', err)

    def test_broken_manifest(self):
        data = base_manifest()
        data['schema_version'] = 1
        self.write_json('manifest.json', data)
        self.assert_stopped('schema_version 1 is not supported')
        self.assertEqual(self.attempts(), [])

    def test_cluster_file_problems(self):
        self.assert_stopped('cannot read the cluster file', cluster_file=os.path.join(self.dir, 'absent.json'))
        with open(self.cluster, 'w', encoding='utf-8') as handle:
            handle.write('[')
        self.assert_stopped('is not valid JSON')
        self.write_json('cluster.json', [1])
        self.assert_stopped('does not hold a JSON object')

    def test_config_gen_dir_flag_must_stay_inside_the_attempt(self):
        self.assert_stopped('--config_gen_dir', config_gen_dir='../out')
        self.assertEqual(self.attempts(), [])

    def test_config_gen_dir_must_not_take_a_name_cvs_accept_uses(self):
        for name in (
            'acceptance_manifest.json',
            'junit',
            'suites/x',
            '.',
            'acceptance_compliance_summary.json',
            'report',
        ):
            self.assert_stopped('is a name cvs accept uses', config_gen_dir=name)

    def test_filesystem_error_before_any_suite(self):
        with open(os.path.join(self.dir, 'blocked'), 'w', encoding='utf-8') as handle:
            handle.write('a file, not a folder')
        self.assert_stopped('ERROR:', workspace='blocked')

    def test_config_gen_dir_flag_overrides_the_manifest(self):
        self.run_accept(config_gen_dir='mine')
        [name] = self.attempts()
        facts = os.path.join(self.dir, DEFAULT_WORKSPACE, name, 'mine', 'detected_config_inputs.json')
        self.assertTrue(os.path.isfile(facts))

    def test_inside_a_job_step(self):
        with mock.patch('cvs.core.acceptance.runner.is_managed_compute', return_value=True):
            self.assert_stopped('inside a scheduler job step')

    def test_generated_configs_and_override_files(self):
        code, out, _ = self.run_accept()
        self.assertEqual(code, runner.EXIT_PASSED)
        self.assertIn('Generated 1 config(s)', out)
        [name] = self.attempts()
        gen_dir = os.path.join(self.dir, DEFAULT_WORKSPACE, name, 'acceptance_configs')
        location = config_location(os.path.join(self.dir, 'a_config.json'))
        with open(os.path.join(gen_dir, location), encoding='utf-8') as handle:
            self.assertEqual(json.load(handle)['a']['path'], '/opt/a')
        self.assertTrue(os.path.isfile(os.path.join(gen_dir, '_overrides', location)))

    def test_unanswered_field_stops_before_anything_runs(self):
        self.write_json('manifest.json', base_manifest())
        code, out, err = self.run_accept()
        self.assertEqual(code, runner.EXIT_STOPPED)
        self.assertIn('1 unresolved field(s)', err)
        self.assertIn('a.path', err)
        self.assertNotIn('Dry run: nothing', out)

    def test_generator_failure(self):
        data = answered_manifest()
        data['suite_inputs']['suite_a']['config_overrides'] = {'a.path': '/x', '.a.path': '/y'}
        self.write_json('manifest.json', data)
        self.assert_stopped('both set a.path')

    def test_a_planned_test_that_is_not_collected_stops_the_run(self):
        self.collected_output = 'no tests collected (3 deselected)\n'
        self.assert_stopped('suite_a: test_a not collected', dry_run=False)

    def test_dry_run_collects_the_selection(self):
        code, out, _ = self.run_accept()
        self.assertEqual(code, runner.EXIT_PASSED)
        self.assertIn('Selected suite_a: test_a', out)
        collect = [call for call in self.cvs_calls if '--collect-only' in call]
        self.assertEqual(len(collect), 1)
        self.assertFalse(any(arg.startswith('-k') for arg in collect[0]))

    def test_fact_detection_failure(self):
        with mock.patch('cvs.core.acceptance.facts.run_cvs', return_value=1):
            self.assert_stopped('fact detection failed (exit 1)')


class TestRun(RunnerCase):
    def fake_cvs(self, *args, env=None):
        if args[0] == 'run':
            self.cvs_calls.append(args)
            junit = next(a for a in args if a.startswith('--junitxml=')).split('=', 1)[1]
            with open(junit, 'w', encoding='utf-8') as handle:
                handle.write(junit_xml([('test_a', self.outcome, 'boom')]))
            return self.exit_code
        return super().fake_cvs(*args, env=env)

    def setUp(self):
        self.exit_code = 0
        self.outcome = 'passed'
        super().setUp()
        patcher = mock.patch('cvs.core.acceptance.execute.run_cvs', side_effect=self.fake_cvs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def summary(self, name):
        with open(
            os.path.join(self.dir, DEFAULT_WORKSPACE, name, 'acceptance_compliance_summary.json'), encoding='utf-8'
        ) as handle:
            return json.load(handle)

    def test_runs_the_plan(self):
        code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED)
        runs = [call for call in self.cvs_calls if call[0] == 'run' and '--collect-only' not in call]
        self.assertEqual([call[1:3] for call in runs], [('suite_a', 'test_a')])
        self.assertIn('passed      suite_a  (exit 0)', out)
        self.assertIn('passed    R-1  suite_a', out)
        self.assertIn('disabled: 1 (listed with their reasons in the summary)', out)
        self.assertNotIn('R-2', out.split('Requirements:')[1])
        [name] = self.attempts()
        self.assertFalse(name.endswith('-dry_run'))
        summary = self.summary(name)
        self.assertTrue(summary['preview'])
        self.assertTrue(summary['gate'])
        self.assertEqual(summary['display_verdict'], 'Customer Acceptance — PASSED (1 of 1 requirements)')
        self.assertIn('Customer Acceptance — PASSED (1 of 1 requirements)', out)
        self.assertEqual(out.count('PREVIEW: cvs accept is a preview feature'), 2)
        environment = summary['evidence']['test_environment']
        self.assertEqual(environment['manifest_sha256'], summary['manifest']['sha256'])
        self.assertEqual(environment['install'], 'installed package')
        self.assertEqual(summary['evidence']['bkc_comparison'], [])

    def test_failed_suite_exits_one(self):
        self.exit_code = 1
        self.outcome = 'failed'
        code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_FAILED)
        self.assertIn('failed    R-1  suite_a', out)

    def test_skipped_test_fails_the_gate_even_with_exit_zero(self):
        self.outcome = 'skipped'
        code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_FAILED)
        self.assertIn('skipped   R-1  suite_a', out)

    def test_interrupted_run_exits_130_with_a_summary(self):
        with mock.patch('cvs.core.acceptance.execute.run_cvs', side_effect=KeyboardInterrupt):
            code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_INTERRUPTED)
        self.assertIn('interrupted', out)
        [name] = self.attempts()
        self.assertTrue(self.summary(name)['interrupted'])

    def test_summary_that_cannot_be_written(self):
        with mock.patch('cvs.core.acceptance.runner.write_summary', side_effect=OSError('disk full')):
            code, _, err = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_FAILED)
        self.assertIn('could not write', err)
        self.assertIn('disk full', err)

    def test_skip_install_runs_only_the_suites(self):
        code, out, _ = self.run_accept(dry_run=False, skip_install=True)
        self.assertEqual(code, runner.EXIT_PASSED)

    def test_no_report_command_is_noted_and_skipped(self):
        with mock.patch('cvs.core.acceptance.runner.build_report') as build:
            code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED)
        self.assertIn('no cvs consolidate-report, so no consolidated report will be built', out)
        build.assert_not_called()

    def test_report_is_built_after_the_summary(self):
        def build(attempt):
            self.assertTrue(os.path.isfile(attempt.summary_path))
            return os.path.join(attempt.path, 'report'), 0

        with (
            mock.patch('cvs.core.acceptance.runner.report_available', return_value=True),
            mock.patch('cvs.core.acceptance.runner.build_report', side_effect=build) as built,
            mock.patch('cvs.core.acceptance.runner.runs_without_deck', return_value=[]),
        ):
            code, out, _ = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED)
        built.assert_called_once()
        self.assertIn('Consolidated report: ', out)

    def test_a_run_without_a_run_deck_is_named(self):
        with (
            mock.patch('cvs.core.acceptance.runner.report_available', return_value=True),
            mock.patch('cvs.core.acceptance.runner.build_report', return_value=(os.path.join(self.dir, 'r'), 0)),
            mock.patch('cvs.core.acceptance.runner.runs_without_deck', return_value=['suite_a']),
        ):
            code, _, err = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED)
        self.assertIn('suite_a left no Run Deck, so the consolidated report does not show it', err)

    def test_a_failed_report_keeps_the_result(self):
        for effect in ((os.path.join(self.dir, 'r'), 3), OSError('no cvs'), KeyboardInterrupt()):
            side = (lambda attempt, effect=effect: effect) if isinstance(effect, tuple) else effect
            with (
                mock.patch('cvs.core.acceptance.runner.report_available', return_value=True),
                mock.patch('cvs.core.acceptance.runner.build_report', side_effect=side),
            ):
                code, _, err = self.run_accept(dry_run=False)
            self.assertEqual(code, runner.EXIT_PASSED)
            self.assertIn('the summary is complete', err)

    def test_dry_run_builds_no_report(self):
        with (
            mock.patch('cvs.core.acceptance.runner.report_available', return_value=True),
            mock.patch('cvs.core.acceptance.runner.build_report') as build,
        ):
            code, _, _ = self.run_accept(dry_run=True)
        self.assertEqual(code, runner.EXIT_PASSED)
        build.assert_not_called()

    def test_interrupt_before_any_suite(self):
        with mock.patch('cvs.core.acceptance.runner.generate_configs', side_effect=KeyboardInterrupt):
            code, _, err = self.run_accept(dry_run=False)
        self.assertEqual(code, runner.EXIT_INTERRUPTED)
        self.assertIn('Interrupted before any suite ran.', err)


class TestFactsFolderOverSsh(RunnerCase):
    def test_facts_stays_a_valid_config_gen_dir_over_ssh(self):
        code, _, err = self.run_accept(config_gen_dir='facts')
        self.assertEqual(code, runner.EXIT_PASSED, err)


class TestJobMode(RunnerCase):
    """cvs accept --job_id end to end, with Slurm and every child cvs replaced by stand-ins."""

    def setUp(self):
        super().setUp()
        data = answered_manifest()
        data['guide_requirements']['R-1']['min_run_time'] = '2 h'
        self.manifest = self.write_json('manifest.json', data)
        self.job = Job('4813', 'RUNNING', 'me', ['g38', 'g39'], gpus_per_node=8, time_left=7200)
        self.launches = []
        self.node_checks = []
        self.fact_scheduler = 'slurm'
        patchers = (
            mock.patch.object(runner, 'open_job', side_effect=self.open_job),
            mock.patch.object(JobTarget, 'check_nodes', side_effect=lambda self_, path: None, autospec=True),
            mock.patch('cvs.core.schedulers.slurm_job.read_job', side_effect=lambda job_id: self.job),
            mock.patch('cvs.core.acceptance.execute.run_cvs', side_effect=self.fake_step),
            mock.patch('cvs.core.acceptance.facts.run_cvs', side_effect=self.fake_step),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def open_job(self, job_id, cluster, golden_node):
        self.opened = (job_id, cluster, golden_node)
        return JobTarget(self.job, token='t1')

    def fake_step(self, *args, env=None, prefix=None, on_interrupt=None):
        self.launches.append((args, prefix, env))
        if args[:2] == ('generate', 'detected_config_json'):
            template = args[args.index('--template') + 1]
            if '--local' not in args:
                with open(template, 'w', encoding='utf-8') as handle:
                    json.dump({'rocm_version': '<detect>'}, handle)
                return 0
            folder = args[args.index('--output_dir') + 1]
            os.makedirs(folder, exist_ok=True)
            for node in self.job.nodes:
                prov = {'source_node': node, 'source': 'local', 'verified': False, 'scheduler': self.fact_scheduler}
                prov.update(job_id='4813', node_list_sha256=self.job.node_list_sha256())
                with open(os.path.join(folder, f'{node}.json'), 'w', encoding='utf-8') as handle:
                    json.dump({'_provenance': prov, 'rocm_version': '6.4'}, handle)
            return 0
        if args[0] == 'run':
            junit = next(a for a in args if a.startswith('--junitxml=')).split('=', 1)[1]
            with open(junit, 'w', encoding='utf-8') as handle:
                handle.write(junit_xml([('test_a', 'passed', None)]))
            return 0
        return self.fake_cvs(*args, env=env)

    def test_a_cluster_file_is_staged_for_the_steps_and_collection_names_every_node(self):
        code, _, err = self.run_accept(job_id='4813', dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED, err)
        collect = next(call for call in self.cvs_calls if '--collect-only' in call)
        self.assertTrue(collect[collect.index('--cluster_file') + 1].endswith('job_cluster.json'))
        args = next(launch[0] for launch in self.launches if launch[0][0] == 'run')
        staged = args[args.index('--cluster_file') + 1]
        self.assertEqual(os.path.basename(staged), runner.STAGED_CLUSTER_FILE)
        with open(staged, 'rb') as copy, open(self.cluster, 'rb') as original:
            self.assertEqual(copy.read(), original.read())

    def test_facts_is_reserved_only_in_a_job(self):
        code, _, err = self.run_accept(cluster_file=None, job_id='4813', config_gen_dir='facts')
        self.assertEqual(code, runner.EXIT_STOPPED)
        self.assertIn('is a name cvs accept uses in the attempt folder', err)

    def test_on_spur_inside_the_allocation(self):
        self.fact_scheduler = 'spur'
        spur = Job('4813', 'RUNNING', 'me', ['g38', 'g39'], gpus_per_node=8, time_left=None, kind='SPUR')
        with mock.patch.object(runner, 'open_job', return_value=JobTarget(spur, scheduler='spur')):
            code, out, err = self.run_accept(cluster_file=None, job_id='4813', dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED, err)
        self.assertIn('time left not known on SPUR', out)
        runs = [launch for launch in self.launches if launch[0][0] == 'run']
        self.assertTrue(all(prefix[:2] == ['spur', 'run'] for _, prefix, _ in runs))
        summary_path = os.path.join(
            self.dir, DEFAULT_WORKSPACE, self.attempts()[-1], 'acceptance_compliance_summary.json'
        )
        with open(summary_path, encoding='utf-8') as handle:
            summary = json.load(handle)
        self.assertEqual(summary['evidence']['test_environment']['cluster']['scheduler'], 'spur')
        self.assertIsNone(summary['suite_runs'][0]['step'])

    def test_neither_a_cluster_file_nor_a_job(self):
        code, _, err = self.run_accept(cluster_file=None)
        self.assertEqual(code, runner.EXIT_STOPPED)
        self.assertIn('give --cluster_file to run over SSH, or --job_id to run as steps of a Slurm job', err)

    def test_a_failing_job_check_stops_before_anything(self):
        with mock.patch.object(runner, 'open_job', side_effect=JobError('job 4813 is PENDING, not RUNNING')):
            code, _, err = self.run_accept(cluster_file=None, job_id='4813')
        self.assertEqual(code, runner.EXIT_STOPPED)
        self.assertIn('ERROR: job 4813 is PENDING, not RUNNING', err)
        self.assertEqual(self.attempts(), [])

    def test_dry_run_checks_the_job_and_reads_the_facts_as_a_step(self):
        self.job.time_left = 600
        code, out, err = self.run_accept(cluster_file=None, job_id='4813')
        self.assertEqual(code, runner.EXIT_PASSED, err)
        self.assertEqual(self.opened, ('4813', {}, None))
        self.assertIn('Slurm job 4813: 2 nodes (g38, g39), 8 GPUs per node', out)
        self.assertIn(
            "Job 4813: 0h 10m left; the guide's minimum run times of the planned suites add up to 2h 00m", out
        )
        self.assertIn('WARNING: job 4813 may end before the plan does', err)
        JobTarget.check_nodes.assert_called_once()
        facts_step = next(launch for launch in self.launches if '--local' in launch[0])
        self.assertEqual(facts_step[1][:2], ['srun', '--jobid=4813'])
        self.assertIn('--job-name=cvs-accept:t1:facts', facts_step[1])
        collect = next(call for call in self.cvs_calls if '--collect-only' in call)
        self.assertTrue(
            collect[collect.index('--cluster_file') + 1].endswith(os.path.join('collect', 'job_cluster.json'))
        )

    def test_the_run_starts_every_suite_as_a_step(self):
        code, _, err = self.run_accept(cluster_file=None, job_id='4813', dry_run=False)
        self.assertEqual(code, runner.EXIT_PASSED, err)
        runs = [launch for launch in self.launches if launch[0][0] == 'run']
        self.assertTrue(runs)
        for args, prefix, _ in runs:
            self.assertNotIn('--cluster_file', args)
            self.assertEqual(prefix[:2], ['srun', '--jobid=4813'])
        summary_path = os.path.join(
            self.dir, DEFAULT_WORKSPACE, self.attempts()[-1], 'acceptance_compliance_summary.json'
        )
        with open(summary_path, encoding='utf-8') as handle:
            summary = json.load(handle)
        cluster = summary['evidence']['test_environment']['cluster']
        self.assertEqual((cluster['scheduler'], cluster['job_id'], cluster['nodes']), ('slurm', '4813', ['g38', 'g39']))
        self.assertEqual(summary['suite_runs'][0]['step'], 'cvs-accept:t1:suite_a')
        self.assertEqual(summary['detected_config_provenance']['scheduler'], 'slurm')


if __name__ == '__main__':
    unittest.main()
