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


if __name__ == '__main__':
    unittest.main()
