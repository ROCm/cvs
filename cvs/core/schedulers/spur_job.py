'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

A SPUR allocation seen from its own shell or batch script, outside any of its steps.

SPUR's job queries, and attaching a step to a job from outside it, are not confirmed, so cvs
accept runs inside the allocation on SPUR: the job comes from the environment SPUR sets there,
and each step is a plain ``spur run``, which joins that allocation. SPUR mirrors each SPUR_*
variable to a SLURM_* twin.
'''

import re

from cvs.core.schedulers.slurm import _expand_hostlist
from cvs.core.schedulers.slurm_job import RUNNING, Job, JobError

GPU_VARS = ('SPUR_GPUS_PER_NODE', 'SLURM_GPUS_PER_NODE')
NODE_LIST_VARS = ('SPUR_NODES', 'SLURM_NODELIST', 'SLURM_JOB_NODELIST')
# Step and task settings of the shell that spur run could read as this step's options. The job's
# identity (SPUR_JOB_ID, SPUR_NODES, SPUR_CONTROLLER_ADDR and their twins) stays: spur run joins
# the allocation through it.
STEP_VAR_PREFIXES = tuple(
    f'{scheduler}_{name}'
    for scheduler in ('SLURM', 'SPUR')
    for name in ('STEP_', 'CPU_BIND', 'DISTRIBUTION', 'CPUS_PER_TASK')
) + ('SRUN_',)
_GPU_ENTRY_RE = re.compile(r'(?:gpu:)?(?:[^:,\s]+:)?(\d+)')


def gpus_per_node(environ):
    """GPUs per node from the allocation's environment; 0 when it does not say, or says it in a form not read.

    ``8`` and ``type:8`` give 8, and several types (``a:4,b:4``) are added up, so a node with two
    GPU types is not undercounted.
    """
    for name in GPU_VARS:
        value = environ.get(name, '').strip()
        if not value:
            continue
        counts = [_GPU_ENTRY_RE.fullmatch(part.strip()) for part in value.split(',')]
        if all(counts):
            return sum(int(match.group(1)) for match in counts)
    return 0


def allocation_job(job_id, environ, user):
    """The Job of the SPUR allocation this shell belongs to; JobError naming the check that fails."""
    shell_job = environ.get('SPUR_JOB_ID')
    if not shell_job:
        raise JobError(
            '--job_id on SPUR runs inside the allocation: start cvs accept from the allocation shell or '
            'batch script, where SPUR_JOB_ID is set'
        )
    if shell_job != str(job_id):
        raise JobError(f'--job_id {job_id} is not the allocation of this shell (SPUR_JOB_ID={shell_job})')
    node_list = next((environ[name] for name in NODE_LIST_VARS if environ.get(name)), None)
    if not node_list:
        raise JobError(f'this SPUR allocation shell sets none of {", ".join(NODE_LIST_VARS)}')
    try:
        nodes = _expand_hostlist(node_list)
    except ValueError as exc:
        raise JobError(f'cannot expand the node list {node_list!r}: {exc}') from exc
    return Job(job_id, RUNNING, user, nodes, gpus_per_node(environ), None, kind='SPUR')


def step_command(job, gpus=True):
    """The spur run prefix that runs one task on every node of the allocation.

    The options are the ones CVS already starts SPUR steps with. SPUR 0.11 ignores --nodelist on
    steps, so every step uses the whole allocation.
    """
    cmd = ['spur', 'run', '--overlap', '-N', str(job.node_count), '-n', str(job.node_count)]
    cmd += ['--ntasks-per-node', '1', '--mpi=none']
    if gpus and job.gpus_per_node:
        cmd += ['--gpus-per-node', str(job.gpus_per_node)]
    return cmd


def step_environment(environ):
    """``environ`` without the step and task settings of the shell; the allocation's identity stays."""
    return {key: value for key, value in environ.items() if not key.startswith(STEP_VAR_PREFIXES)}
