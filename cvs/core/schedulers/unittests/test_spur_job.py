'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Unit tests for cvs/core/schedulers/spur_job.py: a SPUR allocation read from the environment of
# its own shell, and the spur run prefix of a step.

import unittest

from cvs.core.schedulers import spur_job as sp
from cvs.core.schedulers.slurm_job import JobError

ALLOCATION_ENV = {
    'SPUR_JOB_ID': '107252',
    'SPUR_NODES': 'node[06-07]',
    'SPUR_CONTROLLER_ADDR': 'ctl:7000',
    'SLURM_JOB_ID': '107252',
    'SLURM_NODELIST': 'node[06-07]',
    'SLURM_GPUS_PER_NODE': '8',
}


class TestAllocationJob(unittest.TestCase):
    def test_the_allocation_of_this_shell(self):
        job = sp.allocation_job('107252', ALLOCATION_ENV, 'me')
        self.assertEqual(
            (job.job_id, job.state, job.user, job.nodes, job.gpus_per_node, job.time_left),
            ('107252', 'RUNNING', 'me', ['node06', 'node07'], 8, None),
        )
        self.assertTrue(job.describe().startswith('SPUR job 107252: 2 nodes (node06, node07), 8 GPUs per node'))

    def test_node_list_falls_back_to_the_slurm_twin(self):
        env = {key: value for key, value in ALLOCATION_ENV.items() if key != 'SPUR_NODES'}
        self.assertEqual(sp.allocation_job('107252', env, 'me').nodes, ['node06', 'node07'])

    def test_every_check_names_itself(self):
        for env, text in (
            ({}, 'start cvs accept from the allocation shell or batch script, where SPUR_JOB_ID is set'),
            ({**ALLOCATION_ENV, 'SPUR_JOB_ID': '9'}, '--job_id 107252 is not the allocation of this shell'),
            ({'SPUR_JOB_ID': '107252'}, 'sets none of SPUR_NODES, SLURM_NODELIST, SLURM_JOB_NODELIST'),
            ({**ALLOCATION_ENV, 'SPUR_NODES': 'node[06-'}, "cannot expand the node list 'node[06-'"),
        ):
            with self.subTest(text=text), self.assertRaises(JobError) as ctx:
                sp.allocation_job('107252', env, 'me')
            self.assertIn(text, str(ctx.exception))

    def test_gpus_per_node_forms(self):
        for env, gpus in (
            ({'SPUR_GPUS_PER_NODE': '4', 'SLURM_GPUS_PER_NODE': '8'}, 4),
            ({'SLURM_GPUS_PER_NODE': 'mi325x:8'}, 8),
            ({'SLURM_GPUS_PER_NODE': 'mi325x:4,mi300x:4'}, 8),
            ({'SLURM_GPUS_PER_NODE': 'gpu:a:4, gpu:b:2'}, 6),
            ({'SLURM_GPUS_PER_NODE': 'lots'}, 0),
            ({'SLURM_GPUS_PER_NODE': 'a::4,b:4'}, 0),
            ({'SLURM_GPUS_PER_NODE': 'gpu:8'}, 8),
            ({'SPUR_GPUS_PER_NODE': 'lots', 'SLURM_GPUS_PER_NODE': '8'}, 8),
            ({'SLURM_GPUS_PER_NODE': ''}, 0),
            ({}, 0),
        ):
            with self.subTest(env=env):
                self.assertEqual(sp.gpus_per_node(env), gpus)


class TestStep(unittest.TestCase):
    def test_spur_run_with_the_options_cvs_already_uses(self):
        job = sp.allocation_job('107252', ALLOCATION_ENV, 'me')
        self.assertEqual(
            sp.step_command(job),
            ['spur', 'run', '--overlap', '-N', '2', '-n', '2', '--ntasks-per-node', '1', '--mpi=none']
            + ['--gpus-per-node', '8'],
        )
        self.assertNotIn('--gpus-per-node', sp.step_command(job, gpus=False))

    def test_no_gpu_option_when_the_allocation_does_not_say(self):
        env = {key: value for key, value in ALLOCATION_ENV.items() if key != 'SLURM_GPUS_PER_NODE'}
        self.assertNotIn('--gpus-per-node', sp.step_command(sp.allocation_job('107252', env, 'me')))

    def test_environment_keeps_the_allocation_and_drops_step_settings(self):
        shell = {
            **ALLOCATION_ENV,
            'PATH': '/usr/bin',
            'SLURM_STEP_ID': '0',
            'SPUR_STEP_ID': '0',
            'SLURM_CPU_BIND': 'cores',
            'SPUR_DISTRIBUTION': 'block',
            'SLURM_CPUS_PER_TASK': '4',
            'SRUN_EXPORT_ENV': 'NONE',
        }
        self.assertEqual(sp.step_environment(shell), {**ALLOCATION_ENV, 'PATH': '/usr/bin'})


if __name__ == '__main__':
    unittest.main()
