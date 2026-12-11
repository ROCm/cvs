'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Unit tests for cvs/core/schedulers/slurm_job.py, on squeue and scontrol output captured
# from Slurm 25.11.

import subprocess
import unittest
from unittest import mock

from cvs.core.schedulers import slurm_job as sj

SHOW_JOB_D = """JobId=4813 JobName=cvs
   JobState=RUNNING Reason=None Dependency=(null)
   RunTime=00:21:35 TimeLimit=06:00:00 TimeMin=N/A
   NumNodes=2 NumCPUs=256 NumTasks=2 CPUs/Task=1 ReqB:S:C:T=0:0:*:*
   ReqTRES=cpu=2,mem=6000000M,node=2,billing=2
   AllocTRES=cpu=256,mem=6000000M,node=2,billing=256,gres/gpu=16
   JOB_GRES=gpu:mi325x:16
     Nodes=tus1-p3-g[38-39] CPU_IDs=0-127 Mem=3000000 GRES=gpu:mi325x:8(IDX:0-7)
"""
NO_GPU_JOB_D = """JobId=77 JobName=cpu
   JobState=RUNNING Reason=None Dependency=(null)
   AllocTRES=cpu=8,mem=1000M,node=2,billing=8
     Nodes=cpu[1-2] CPU_IDs=0-3 Mem=500 GRES=
"""


class FakeSlurm:
    """Stands in for subprocess.run: answers squeue and scontrol from canned output."""

    def __init__(self, squeue='RUNNING|ssolaiya@amd.com|2|tus1-p3-g[38-39]|5:38:25\n', detail=SHOW_JOB_D):
        self.squeue = squeue
        self.detail = detail
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == 'squeue':
            return subprocess.CompletedProcess(cmd, 0, self.squeue, '')
        if cmd[:3] == ['scontrol', 'show', 'hostnames']:
            return subprocess.CompletedProcess(cmd, 0, '\n'.join(sj._expand_hostlist(cmd[3])) + '\n', '')
        if cmd[:3] == ['scontrol', 'show', 'job']:
            return subprocess.CompletedProcess(cmd, 0, self.detail, '')
        raise AssertionError(f'unexpected command {cmd}')


class SlurmCase(unittest.TestCase):
    def slurm(self, fake, have=('squeue', 'scontrol')):
        patches = (
            mock.patch.object(
                sj.shutil, 'which', side_effect=lambda name: f'/usr/bin/{name}' if name in have else None
            ),
            mock.patch.object(sj.subprocess, 'run', side_effect=fake),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        return fake


class TestParsing(unittest.TestCase):
    def test_time_left_forms(self):
        for text, seconds in (
            ('5:38:25', 5 * 3600 + 38 * 60 + 25),
            ('2-03:04:05', 2 * 86400 + 3 * 3600 + 4 * 60 + 5),
            ('59:10', 59 * 60 + 10),
            ('0:05', 5),
            ('UNLIMITED', None),
            ('NOT_SET', None),
            ('INVALID', None),
        ):
            with self.subTest(text=text):
                self.assertEqual(sj.parse_time_left(text), seconds)

    def test_gpus_from_the_node_lines(self):
        self.assertEqual(sj.parse_gpus_per_node(SHOW_JOB_D, 2), 8)
        two_types = '     Nodes=n1 CPU_IDs=0-7 Mem=1 GRES=gpu:a:4(IDX:0-3),gpu:b:4(IDX:4-7)\n'
        self.assertEqual(sj.parse_gpus_per_node(two_types, 1), 8)
        untyped = (
            '     Nodes=n1 CPU_IDs=0-7 Mem=1 GRES=gpu:8(IDX:0-7)\n     Nodes=n2 CPU_IDs=0-7 Mem=1 GRES=gpu:4(IDX:0-3)\n'
        )
        self.assertEqual(sj.parse_gpus_per_node(untyped, 2), 4)

    def test_gpu_count_of_each_node_line(self):
        mixed = '     Nodes=n1 CPU_IDs=0-7 Mem=1 GRES=gpu:a:4(IDX:0-3),gpu:b:4(IDX:4-7)\n     Nodes=n2 CPU_IDs=0-7 Mem=1 GRES=gpu:a:4(IDX:0-3)\n'
        self.assertEqual(sj.node_gpu_counts(mixed), [8, 4])
        self.assertEqual(sj.node_gpu_counts(SHOW_JOB_D), [8])
        self.assertEqual(sj.node_gpu_counts(''), [])

    def test_gpus_from_the_tres_when_no_node_line(self):
        self.assertEqual(sj.parse_gpus_per_node('   AllocTRES=cpu=256,node=2,gres/gpu=16\n', 2), 8)

    def test_no_gpus(self):
        self.assertEqual(sj.parse_gpus_per_node(NO_GPU_JOB_D, 2), 0)
        self.assertEqual(sj.parse_gpus_per_node('', 2), 0)

    def test_format_seconds(self):
        self.assertEqual(sj.format_seconds(5 * 3600 + 38 * 60), '5h 38m')
        self.assertEqual(sj.format_seconds(3 * 86400 + 60), '3d 00h 01m')


class TestReadJob(SlurmCase):
    def test_running_job(self):
        fake = self.slurm(FakeSlurm())
        job = sj.read_job('4813')
        self.assertEqual(
            (job.job_id, job.state, job.user, job.nodes, job.gpus_per_node, job.time_left),
            ('4813', 'RUNNING', 'ssolaiya@amd.com', ['tus1-p3-g38', 'tus1-p3-g39'], 8, 5 * 3600 + 38 * 60 + 25),
        )
        self.assertEqual(fake.calls[0], ['squeue', '-h', '-j', '4813', '-o', '%T|%u|%D|%N|%L'])
        self.assertIn(['scontrol', 'show', 'job', '-d', '4813'], fake.calls)
        self.assertIn('2 nodes (tus1-p3-g38, tus1-p3-g39), 8 GPUs per node, 5h 38m left', job.describe())
        self.assertEqual(job.gpu_counts, [8])

    def test_nodes_with_different_gpu_counts_are_recorded(self):
        mixed = SHOW_JOB_D.replace(
            '     Nodes=tus1-p3-g[38-39] CPU_IDs=0-127 Mem=3000000 GRES=gpu:mi325x:8(IDX:0-7)\n',
            '     Nodes=tus1-p3-g38 CPU_IDs=0-127 Mem=3000000 GRES=gpu:mi325x:8(IDX:0-7)\n'
            '     Nodes=tus1-p3-g39 CPU_IDs=0-127 Mem=3000000 GRES=gpu:mi325x:4(IDX:0-3)\n',
        )
        self.slurm(FakeSlurm(detail=mixed))
        job = sj.read_job('4813')
        self.assertEqual((job.gpus_per_node, job.gpu_counts), (4, [4, 8]))

    def test_node_list_hash_depends_on_nodes_and_order_only(self):
        a = sj.Job('1', 'RUNNING', 'u', ['n1', 'n2'])
        self.assertEqual(a.node_list_sha256(), sj.Job('2', 'RUNNING', 'v', ['n1', 'n2']).node_list_sha256())
        self.assertNotEqual(a.node_list_sha256(), sj.Job('1', 'RUNNING', 'u', ['n2', 'n1']).node_list_sha256())

    def test_scontrol_is_needed_and_node_lists_expand_without_it(self):
        def no_hostnames(cmd, **kwargs):
            if cmd[:3] == ['scontrol', 'show', 'hostnames']:
                raise AssertionError('scontrol is not on PATH')
            return FakeSlurm()(cmd, **kwargs)

        self.slurm(no_hostnames, have=('squeue',))
        with self.assertRaises(sj.JobError) as ctx:
            sj.read_job('4813')
        self.assertIn('scontrol is not on PATH', str(ctx.exception))
        self.assertEqual(sj.expand_nodes('tus1-p3-g[38-39]'), ['tus1-p3-g38', 'tus1-p3-g39'])

    def test_unknown_job(self):
        self.slurm(FakeSlurm(squeue=''))
        with self.assertRaises(sj.JobGone) as ctx:
            sj.read_job('99')
        self.assertIn('Slurm has no job 99', str(ctx.exception))

    def test_pending_job_reads_no_nodes(self):
        fake = self.slurm(FakeSlurm(squeue='PENDING|ssolaiya@amd.com|2|(Resources)|6:00:00\n'))
        job = sj.read_job('5')
        self.assertEqual((job.state, job.nodes, job.gpus_per_node), ('PENDING', [], 0))
        self.assertEqual(len(fake.calls), 1)

    def test_node_count_must_match_the_list(self):
        self.slurm(FakeSlurm(squeue='RUNNING|u|3|tus1-p3-g[38-39]|1:00:00\n'))
        with self.assertRaises(sj.JobError) as ctx:
            sj.read_job('4813')
        self.assertIn('has 3 nodes but its node list', str(ctx.exception))

    def test_slurm_client_missing_or_failing(self):
        self.slurm(FakeSlurm(), have=())
        with self.assertRaises(sj.JobError) as ctx:
            sj.read_job('1')
        self.assertIn('squeue is not on PATH; run cvs accept --job_id on a Slurm submit host', str(ctx.exception))

        def failing(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, '', 'slurm_load_jobs error: Invalid job id specified\n')

        self.slurm(failing)
        with self.assertRaises(sj.JobError) as ctx:
            sj.read_job('1')
        self.assertIn('failed (exit 1): slurm_load_jobs error: Invalid job id specified', str(ctx.exception))

        def hanging(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, sj.QUERY_TIMEOUT)

        self.slurm(hanging)
        with self.assertRaises(sj.JobError) as ctx:
            sj.read_job('1')
        self.assertIn(f'did not answer in {sj.QUERY_TIMEOUT} s', str(ctx.exception))


class TestRequireUsable(unittest.TestCase):
    def test_running_and_owned(self):
        sj.require_usable(sj.Job('1', 'RUNNING', 'me', ['n1']), 'me')

    def test_not_running_or_not_owned(self):
        for job, text in (
            (sj.Job('1', 'PENDING', 'me', []), 'job 1 is PENDING, not RUNNING'),
            (sj.Job('1', 'RUNNING', 'other', ['n1']), 'job 1 belongs to other, not me'),
        ):
            with self.subTest(text=text), self.assertRaises(sj.JobError) as ctx:
                sj.require_usable(job, 'me')
            self.assertIn(text, str(ctx.exception))


class TestStepCommand(unittest.TestCase):
    def test_every_option_is_explicit(self):
        job = sj.Job('4813', 'RUNNING', 'me', ['n1', 'n2', 'n3'], gpus_per_node=8)
        self.assertEqual(
            sj.step_command(job, 'rvs_cvs'),
            [
                'srun',
                '--jobid=4813',
                '--overlap',
                '--nodes=3',
                '--ntasks=3',
                '--nodelist=n1,n2,n3',
                '--ntasks-per-node=1',
                '--mpi=none',
                '--job-name=cvs-accept:rvs_cvs',
                '--gpus-per-node=8',
            ],
        )

    def test_no_gpu_option_without_gpus(self):
        with_gpus = sj.Job('1', 'RUNNING', 'me', ['n1'], gpus_per_node=8)
        self.assertNotIn('--gpus-per-node=8', sj.step_command(with_gpus, 'facts', gpus=False))
        cpu_only = sj.Job('1', 'RUNNING', 'me', ['n1'], gpus_per_node=0)
        self.assertFalse(any(arg.startswith('--gpus') for arg in sj.step_command(cpu_only, 'x')))

    def test_environment_drops_the_shells_slurm_options(self):
        shell = {
            'PATH': '/usr/bin',
            'CVS_PREVIEW': '1',
            'SLURM_CONF': '/etc/slurm/slurm.conf',
            'SLURM_JOB_ID': '4813',
            'SLURM_NTASKS': '1',
            'SLURM_NNODES': '1',
            'SLURM_CPU_BIND': 'cores',
            'SLURM_STEP_ID': '0',
            'SLURM_TASKS_PER_NODE': '1',
            'SLURM_CLUSTERS': 'b',
            'SLURM_CONF_SERVER': 'ctl:6817',
            'SRUN_EXPORT_ENV': 'NONE',
            'SRUN_OUTPUT': '/tmp/out',
        }
        self.assertEqual(
            sj.step_environment(shell),
            {
                'PATH': '/usr/bin',
                'CVS_PREVIEW': '1',
                'SLURM_CONF': '/etc/slurm/slurm.conf',
                'SLURM_CLUSTERS': 'b',
                'SLURM_CONF_SERVER': 'ctl:6817',
            },
        )


class TestSteps(SlurmCase):
    SQUEUE_S = '4813.extern|extern\n4813.batch|batch\n4813.3|cvs-accept:rvs_cvs\n4813.4|cvs-accept:rccl_perf\n'

    def test_running_step_by_name(self):
        fake = self.slurm(FakeSlurm(squeue=self.SQUEUE_S))
        self.assertEqual(sj.running_step('4813', 'rccl_perf'), '4813.4')
        self.assertIsNone(sj.running_step('4813', 'host_configs_cvs'))
        self.assertEqual(fake.calls[0], ['squeue', '-s', '-h', '-j', '4813', '-o', '%i|%j'])

    def test_cancel_one_step_never_the_job(self):
        calls = []

        def scancel(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, '', '')

        self.slurm(scancel, have=('scancel',))
        sj.cancel_step('4813.4')
        self.assertEqual(calls, [['scancel', '4813.4']])
        for job_only in ('4813', '4813.', '.4', ''):
            with self.subTest(step_id=job_only), self.assertRaises(sj.JobError):
                sj.cancel_step(job_only)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
