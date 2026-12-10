import os
import unittest
from unittest import mock

from cvs.core.acceptance import job as jb
from cvs.core.scheduler import Scheduler
from cvs.core.schedulers.slurm_job import Job, JobError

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
            ({'scheduler': Scheduler.SPUR}, '--job_id is not supported on SPUR yet'),
            ({'scheduler': Scheduler.BARE_METAL}, '--job_id needs a Slurm cluster, but CVS detects bare_metal'),
            ({'job': running_job(state='PENDING')}, 'job 4813 is PENDING, not RUNNING'),
            ({'job': running_job(user='other')}, 'job 4813 belongs to other, not me'),
            ({'cluster': {'node_dict': {'tus1-p3-g38': {}, '10.0.0.9': {}}}}, 'names nodes outside job 4813: 10.0.0.9'),
            ({'golden_node': 'tus1-p3-g40'}, '--golden_node tus1-p3-g40 is not a node of job 4813'),
        )
        for kwargs, text in cases:
            with self.subTest(text=text), self.assertRaises(JobError) as ctx:
                self.open(**kwargs)
            self.assertIn(text, str(ctx.exception))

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
        self.target = jb.JobTarget(running_job())

    def test_step_prefix_and_name(self):
        prefix = self.target.step_prefix('rvs_cvs')
        self.assertEqual(prefix[:2], ['srun', '--jobid=4813'])
        self.assertIn('--gpus-per-node=8', prefix)
        self.assertNotIn('--gpus-per-node=8', self.target.step_prefix('check', gpus=False))
        self.assertEqual(self.target.step_name('rvs_cvs'), 'cvs-accept:rvs_cvs')

    def test_cancel_the_running_step(self):
        with (
            mock.patch.object(jb.slurm_job, 'running_step', return_value='4813.5') as find,
            mock.patch.object(jb.slurm_job, 'cancel_step') as cancel,
            mock.patch('sys.stdout'),
        ):
            self.target.cancel('rvs_cvs')
        find.assert_called_once_with('4813', 'rvs_cvs')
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
            (JobError('Slurm has no job 4813'), 'job 4813 ended (Slurm has no job 4813)'),
        ):
            side = {'side_effect': found} if isinstance(found, Exception) else {'return_value': found}
            with self.subTest(expected=expected), mock.patch.object(jb.slurm_job, 'read_job', **side):
                self.assertEqual(self.target.ended(), expected)


if __name__ == '__main__':
    unittest.main()
