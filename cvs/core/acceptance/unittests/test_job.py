import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from cvs.core.acceptance import job as jb
from cvs.core.scheduler import Scheduler
from cvs.core.schedulers.slurm_job import Job, JobError, JobGone

NODES = ['tus1-p3-g38', 'tus1-p3-g39']


def running_job(user='me', state='RUNNING', nodes=NODES):
    return Job('4813', state, user, nodes if state == 'RUNNING' else [], gpus_per_node=8, time_left=3600)


class JobCase(unittest.TestCase):
    def setUp(self):
        for patcher in (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(jb, 'current_user', return_value='me'),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def open(self, scheduler=Scheduler.SLURM, job=None, **kwargs):
        with (
            mock.patch.object(jb, 'detect_scheduler', return_value=scheduler),
            mock.patch.object(jb.slurm_job, 'read_job', return_value=job or running_job()) as read,
        ):
            return jb.open_job('4813', **kwargs), read


class TestOpenJob(JobCase):
    def test_a_running_job_of_the_user(self):
        target, read = self.open()
        read.assert_called_once_with('4813')
        self.assertEqual((target.job_id, target.nodes, target.scheduler), ('4813', NODES, 'slurm'))
        self.assertIn('Slurm job 4813: 2 nodes', target.describe())

    def test_in_the_jobs_own_salloc_shell(self):
        with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '4813'}):
            target, _ = self.open()
        self.assertEqual(target.job_id, '4813')

    def test_every_check_names_itself(self):
        cases = (
            ({'scheduler': Scheduler.SPUR}, '--job_id on SPUR runs inside the allocation'),
            ({'scheduler': Scheduler.BARE_METAL}, '--job_id needs a Slurm or SPUR cluster, but CVS detects bare_metal'),
            ({'job': running_job(state='PENDING')}, 'job 4813 is PENDING, not RUNNING'),
            ({'job': running_job(user='other')}, 'job 4813 belongs to other, not me'),
            ({'cluster': {'node_dict': {'tus1-p3-g38': {}, '10.0.0.9': {}}}}, 'names nodes outside job 4813: 10.0.0.9'),
            ({'golden_node': 'tus1-p3-g40'}, '--golden_node tus1-p3-g40 is not a node of job 4813'),
        )
        for kwargs, text in cases:
            with self.subTest(text=text), self.assertRaises(JobError) as ctx:
                self.open(**kwargs)
            self.assertIn(text, str(ctx.exception))

    def test_inside_a_step_refuses_whatever_the_scheduler(self):
        step = {'SLURM_JOB_ID': '4813', 'SLURM_STEP_ID': '3', 'SLURM_PROCID': '0'}
        for forced in ({}, {'CVS_SCHEDULER': 'bare_metal'}):
            with self.subTest(forced=forced), mock.patch.dict(os.environ, {**step, **forced}):
                with self.assertRaises(JobError) as ctx:
                    self.open()
            self.assertIn('running inside job step 4813.3', str(ctx.exception))
            self.assertIn('salloc --no-shell', str(ctx.exception))

    def test_a_lone_step_id_is_not_a_step(self):
        with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '4813', 'SLURM_STEP_ID': '4294967291'}):
            target, _ = self.open()
        self.assertEqual(target.job_id, '4813')

    def test_a_salloc_shell_is_not_a_step(self):
        shell = {'SLURM_JOB_ID': '4813', 'SLURM_NNODES': '2', 'SLURM_NODELIST': 'tus1-p3-g[38-39]', 'SLURM_NTASKS': '2'}
        with mock.patch.dict(os.environ, shell):
            target, _ = self.open()
        self.assertEqual(target.job_id, '4813')

    def test_nodes_with_different_gpu_counts_are_a_warning(self):
        mixed = Job('4813', 'RUNNING', 'me', NODES, gpus_per_node=4, time_left=3600, gpu_counts=[8, 4])
        err = unittest.mock.MagicMock()
        with mock.patch('sys.stderr', err):
            target, _ = self.open(job=mixed)
        self.assertEqual(target.job.gpus_per_node, 4)
        self.assertIn(
            'have different GPU counts (4, 8); every step requests 4',
            ''.join(c.args[0] for c in err.write.call_args_list),
        )

    def test_nodes_with_and_without_gpus(self):
        mixed = Job('4813', 'RUNNING', 'me', NODES, gpus_per_node=0, time_left=3600, gpu_counts=[0, 8])
        err = unittest.mock.MagicMock()
        with mock.patch('sys.stderr', err):
            self.open(job=mixed)
        self.assertIn(
            "(0, 8); no step requests GPUs, so they get Slurm's default",
            ''.join(c.args[0] for c in err.write.call_args_list),
        )

    def test_a_forced_scheduler_is_named(self):
        with mock.patch.dict(os.environ, {'CVS_SCHEDULER': 'bare_metal'}), self.assertRaises(JobError) as ctx:
            self.open(scheduler=Scheduler.BARE_METAL)
        self.assertIn('(CVS_SCHEDULER is set)', str(ctx.exception))

    def test_another_allocations_shell(self):
        with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '99'}), self.assertRaises(JobError) as ctx:
            self.open()
        self.assertIn('--job_id 4813 is not the job of this shell (SLURM_JOB_ID=99)', str(ctx.exception))

    def test_a_cluster_file_and_golden_node_inside_the_job(self):
        target, _ = self.open(cluster={'node_dict': {'tus1-p3-g39': {}}}, golden_node='tus1-p3-g39')
        self.assertEqual(target.nodes, NODES)


class TestJobTarget(unittest.TestCase):
    def setUp(self):
        self.target = jb.JobTarget(running_job(), token='t1')

    def test_step_prefix_and_name(self):
        prefix = self.target.step_prefix('rvs_cvs')
        self.assertEqual(prefix[:2], ['srun', '--jobid=4813'])
        self.assertIn('--gpus-per-node=8', prefix)
        self.assertNotIn('--gpus-per-node=8', self.target.step_prefix('check', gpus=False))
        self.assertIn('--job-name=cvs-accept:t1:rvs_cvs', prefix)
        self.assertIn('--nodelist=tus1-p3-g38,tus1-p3-g39', prefix)
        self.assertEqual(self.target.step_name('rvs_cvs'), 'cvs-accept:t1:rvs_cvs')

    def test_every_attempt_has_its_own_token(self):
        self.assertNotEqual(jb.JobTarget(running_job()).token, jb.JobTarget(running_job()).token)

    def test_cancel_the_running_step(self):
        with (
            mock.patch.object(jb.slurm_job, 'running_step', return_value='4813.5') as find,
            mock.patch.object(jb.slurm_job, 'cancel_step') as cancel,
            mock.patch('sys.stdout'),
        ):
            self.target.cancel('rvs_cvs')
        find.assert_called_once_with('4813', 't1:rvs_cvs')
        cancel.assert_called_once_with('4813.5')

    def test_cancel_without_a_step_or_with_slurm_failing(self):
        with (
            mock.patch.object(jb.slurm_job, 'running_step', return_value=None),
            mock.patch.object(jb.slurm_job, 'cancel_step') as cancel,
        ):
            self.target.cancel('rvs_cvs')
        cancel.assert_not_called()
        err = unittest.mock.MagicMock()
        with (
            mock.patch.object(jb.slurm_job, 'running_step', side_effect=JobError('squeue failed')),
            mock.patch('sys.stderr', err),
        ):
            self.target.cancel('rvs_cvs')
        self.assertIn(
            'could not cancel the step of rvs_cvs: squeue failed', ''.join(c.args[0] for c in err.write.call_args_list)
        )

    def test_ended(self):
        for found, expected in (
            (running_job(), None),
            (running_job(state='TIMEOUT'), 'job 4813 ended (TIMEOUT)'),
            (JobGone('Slurm has no job 4813'), 'job 4813 ended (Slurm has no job 4813)'),
            (running_job(nodes=['tus1-p3-g40', 'tus1-p3-g41']), 'job 4813 now runs on tus1-p3-g40, tus1-p3-g41'),
        ):
            side = {'side_effect': found} if isinstance(found, Exception) else {'return_value': found}
            with self.subTest(expected=expected), mock.patch.object(jb.slurm_job, 'read_job', **side):
                result = self.target.ended()
                if expected is None:
                    self.assertIsNone(result)
                else:
                    self.assertIn(expected, result)

    def test_a_failed_query_is_not_the_end_of_the_job(self):
        err = unittest.mock.MagicMock()
        with (
            mock.patch.object(jb.slurm_job, 'read_job', side_effect=JobError('squeue did not answer')),
            mock.patch('sys.stderr', err),
        ):
            self.assertIsNone(self.target.ended())
        self.assertIn('could not read job 4813 after a step', ''.join(c.args[0] for c in err.write.call_args_list))


class TestClusterFile(unittest.TestCase):
    def test_names_the_jobs_nodes_for_collection(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(jb, 'current_user', return_value='me'):
            path = jb.JobTarget(running_job()).write_cluster_file(os.path.join(tmp, 'collect'))
            with open(path, encoding='utf-8') as handle:
                document = json.load(handle)
        self.assertEqual(os.path.basename(path), jb.CLUSTER_FILE_NAME)
        self.assertEqual(list(document['node_dict']), NODES)
        self.assertEqual(document['head_node_dict'], {'mgmt_ip': 'tus1-p3-g38'})
        self.assertEqual(document['username'], 'me')


class TestNodeCheck(unittest.TestCase):
    """The check step's real bash script, run once per node by a stand-in for srun."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cvs = os.path.join(self.tmp.name, 'cvs')
        self.write_cvs('cvs: 0.4.0')
        self.target = jb.JobTarget(running_job(), token='t1')

    def write_cvs(self, version):
        with open(self.cvs, 'w', encoding='utf-8') as handle:
            handle.write(f'#!/bin/sh\necho "{version}"\n')
        os.chmod(self.cvs, 0o700)

    def check(self, per_node=None, code=0, nodes=2):
        """Run check_nodes; ``per_node`` edits the script for node i, as a node that sees something else."""

        def capture(command, env=None):
            if command[0] != 'srun':
                done = subprocess.run(command, capture_output=True, text=True, check=False)
                return done.returncode, done.stdout
            script = command[-1]
            out = ''
            for index in range(nodes):
                text = per_node(index, script) if per_node else script
                out += subprocess.run(['bash', '-c', text], capture_output=True, text=True, check=False).stdout
            return code, out

        with (
            mock.patch.object(jb, 'cvs_executable', return_value=self.cvs),
            mock.patch.object(jb, 'capture_command', side_effect=capture),
            mock.patch('sys.stdout'),
        ):
            self.target.check_nodes(self.tmp.name)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, jb.MARKER_NAME)))

    def test_every_node_sees_the_folder_and_runs_this_cvs(self):
        self.check()

    def test_a_node_without_the_shared_folder(self):
        def elsewhere(index, script):
            return script.replace(self.tmp.name, '/node-local') if index == 1 else script

        with self.assertRaises(JobError) as ctx:
            self.check(per_node=elsewhere)
        self.assertIn('cannot see the attempt folder (the workspace must be shared storage)', str(ctx.exception))

    def test_a_node_with_another_cvs(self):
        other = os.path.join(self.tmp.name, 'other_cvs')
        with open(other, 'w', encoding='utf-8') as handle:
            handle.write('#!/bin/sh\necho "cvs: 0.3.0"\n')
        os.chmod(other, 0o700)

        def older(index, script):
            return script.replace(self.cvs, other) if index == 0 else script

        with self.assertRaises(JobError) as ctx:
            self.check(per_node=older)
        self.assertIn('runs cvs: 0.3.0, not cvs: 0.4.0', str(ctx.exception))

    def test_too_few_answers_or_a_failed_step(self):
        for kwargs in ({'nodes': 1}, {'code': 1}):
            with self.subTest(**kwargs), self.assertRaises(JobError) as ctx:
                self.check(**kwargs)
            self.assertIn('nodes answered the check step', str(ctx.exception))

    def test_the_step_uses_no_gpus_and_the_step_environment(self):
        calls = []

        def capture(command, env=None):
            calls.append((command, env))
            if command[0] != 'srun':
                return 0, 'cvs: 0.4.0\n'
            with open(os.path.join(self.tmp.name, jb.MARKER_NAME), encoding='utf-8') as handle:
                token = handle.read()
            return 0, ''.join(f'n{i}|{token}|cvs: 0.4.0 \n' for i in range(2))

        with (
            mock.patch.object(jb, 'cvs_executable', return_value=self.cvs),
            mock.patch.object(jb, 'capture_command', side_effect=capture),
            mock.patch.dict(os.environ, {'SLURM_NTASKS': '1'}),
            mock.patch('sys.stdout'),
        ):
            self.target.check_nodes(self.tmp.name)
        command, env = calls[1]
        self.assertIn('--job-name=cvs-accept:t1:node_check', command)
        self.assertFalse(any(arg.startswith('--gpus-per-node') for arg in command))
        self.assertNotIn('SLURM_NTASKS', env)


class FakeReq:
    def __init__(self, min_run_time):
        self.block = {'min_run_time': min_run_time}


class FakeRun:
    def __init__(self, *times):
        self.requirements = [FakeReq(t) for t in times]


class FakePlan:
    def __init__(self, *runs):
        self.suites = list(runs)


class TestTime(unittest.TestCase):
    def test_parse_duration(self):
        for text, seconds in (
            ('24 h (2-3 sets, up to 128 nodes)', 86400),
            ('10 min', 600),
            ('1.5 h', 5400),
            ('2 d', 172800),
            ('2 h each', 7200),
            (None, None),
            ('None', None),
            ('until it passes', None),
        ):
            with self.subTest(text=text):
                self.assertEqual(jb.parse_duration(text), seconds)

    def test_each_run_counts_its_longest_requirement_once(self):
        plan = FakePlan(FakeRun('2 h', '10 min'), FakeRun(None, '12 h'), FakeRun(None))
        self.assertEqual(jb.guide_minimum_seconds(plan), 14 * 3600)

    def test_time_note(self):
        plan = FakePlan(FakeRun('2 h'))
        for left, short, text in (
            (3 * 3600, False, '3h 00m left'),
            (3600, True, '1h 00m left'),
            (None, False, 'no time limit'),
        ):
            target = jb.JobTarget(Job('7', 'RUNNING', 'me', ['n1'], time_left=left))
            with self.subTest(left=left):
                message, is_short = jb.time_note(target, plan)
                self.assertEqual(is_short, short)
                self.assertIn(text, message)
                self.assertIn('add up to 2h 00m (guide times, not CVS run times)', message)


SPUR_SHELL = {'SPUR_JOB_ID': '4813', 'SPUR_NODES': 'tus1-p3-g[38-39]', 'SLURM_GPUS_PER_NODE': '8'}


class TestSpur(JobCase):
    def open_spur(self, env=SPUR_SHELL, **kwargs):
        with mock.patch.dict(os.environ, env), mock.patch.object(jb, 'detect_scheduler', return_value=Scheduler.SPUR):
            return jb.open_job('4813', **kwargs)

    def test_inside_the_allocation(self):
        target = self.open_spur()
        self.assertEqual((target.scheduler, target.job_id, target.nodes), ('spur', '4813', NODES))
        self.assertTrue(target.describe().startswith('SPUR job 4813: 2 nodes'))
        self.assertEqual(
            target.step_prefix('rvs_cvs'),
            ['spur', 'run', '--overlap', '-N', '2', '-n', '2', '--ntasks-per-node', '1', '--mpi=none']
            + ['--gpus-per-node', '8'],
        )
        self.assertIsNone(target.step_name('rvs_cvs'))
        self.assertIsNone(target.ended())

    def test_cluster_file_and_golden_node_are_checked_as_on_slurm(self):
        with self.assertRaises(JobError) as ctx:
            self.open_spur(golden_node='tus1-p3-g40')
        self.assertIn('--golden_node tus1-p3-g40 is not a node of job 4813', str(ctx.exception))
        with self.assertRaises(JobError) as ctx:
            self.open_spur(cluster={'node_dict': {'10.0.0.9': {}}})
        self.assertIn('names nodes outside job 4813: 10.0.0.9', str(ctx.exception))

    def test_unknown_gpu_count_is_a_warning(self):
        err = unittest.mock.MagicMock()
        env = {'SPUR_JOB_ID': '4813', 'SPUR_NODES': 'tus1-p3-g[38-39]'}
        with mock.patch('sys.stderr', err):
            target = self.open_spur(env=env)
        self.assertEqual(target.job.gpus_per_node, 0)
        self.assertIn('does not say how many GPUs a node has', ''.join(c.args[0] for c in err.write.call_args_list))

    def test_cancel_leaves_the_step_to_spur_run(self):
        target = self.open_spur()
        with mock.patch.object(jb.slurm_job, 'cancel_step') as cancel, mock.patch('sys.stdout'):
            target.cancel('rvs_cvs')
        cancel.assert_not_called()

    def test_environment_keeps_the_allocation(self):
        target = self.open_spur()
        env = target.step_environment({**SPUR_SHELL, 'SLURM_STEP_ID': '0', 'SRUN_OUTPUT': 'x'})
        self.assertEqual(env, SPUR_SHELL)

    def test_time_note(self):
        message, short = jb.time_note(self.open_spur(), FakePlan(FakeRun('2 h')))
        self.assertIn('time left not known on SPUR', message)
        self.assertFalse(short)


if __name__ == '__main__':
    unittest.main()
