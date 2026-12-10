'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

cvs accept --job_id: the operator's Slurm job, checked before anything runs.

The operator allocates the nodes. cvs accept stays on the submit host, outside any step (a
salloc shell or batch script of the job is fine), and runs each node-side action as a step of
that job, one at a time. It never cancels the job: the allocation belongs to the operator.
'''

import getpass
import os
import sys

from cvs.core.scheduler import SCHEDULER_ENV_VAR, Scheduler, detect_scheduler
from cvs.core.schedulers import slurm_job
from cvs.core.schedulers.slurm_job import JobError


def current_user():
    """The login name squeue reports as the job's owner, or the numeric user id without one."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return str(os.getuid())


class JobTarget:
    """The Slurm job an attempt runs in, and how each of its steps is started."""

    scheduler = 'slurm'

    def __init__(self, job):
        self.job = job

    @property
    def job_id(self):
        return self.job.job_id

    @property
    def nodes(self):
        return self.job.nodes

    def describe(self):
        return self.job.describe()

    def step_prefix(self, name, gpus=True):
        """The srun options that start ``name`` as a step on every node of the job."""
        return slurm_job.step_command(self.job, name, gpus)

    def step_environment(self, environ):
        return slurm_job.step_environment(environ)

    def step_name(self, name):
        return slurm_job.step_name(name)

    def cancel(self, name):
        """Cancel the running step of ``name``, never the job; a failure is printed, not raised."""
        try:
            step = slurm_job.running_step(self.job_id, name)
            if step:
                slurm_job.cancel_step(step)
                print(f'Cancelled step {step} ({name}); job {self.job_id} keeps running', flush=True)
        except JobError as exc:
            print(f'WARNING: could not cancel the step of {name}: {exc}', file=sys.stderr, flush=True)

    def ended(self):
        """Why the job can take no more steps, or None while it is running."""
        try:
            job = slurm_job.read_job(self.job_id)
        except JobError as exc:
            return f'job {self.job_id} ended ({exc})'
        return None if job.state == slurm_job.RUNNING else f'job {self.job_id} ended ({job.state})'


def open_job(job_id, cluster=None, golden_node=None):
    """The JobTarget for ``job_id`` once every check of step 1 passes; JobError naming the one that fails."""
    scheduler = detect_scheduler()
    if scheduler == Scheduler.SPUR:
        raise JobError('--job_id is not supported on SPUR yet; run cvs accept over SSH with --cluster_file')
    if scheduler != Scheduler.SLURM:
        forced = f' ({SCHEDULER_ENV_VAR} is set)' if os.environ.get(SCHEDULER_ENV_VAR) else ''
        raise JobError(f'--job_id needs a Slurm cluster, but CVS detects {scheduler.value}{forced}')
    shell_job = os.environ.get('SLURM_JOB_ID')
    if shell_job and shell_job != str(job_id):
        raise JobError(
            f'--job_id {job_id} is not the job of this shell (SLURM_JOB_ID={shell_job}); '
            'pass this allocation, or run cvs accept outside it'
        )
    job = slurm_job.read_job(job_id)
    slurm_job.require_usable(job, current_user())
    node_dict = (cluster or {}).get('node_dict') or {}
    outside = sorted(set(node_dict) - set(job.nodes))
    if outside:
        raise JobError(f'the cluster file names nodes outside job {job_id}: {", ".join(outside)}')
    if golden_node and golden_node not in job.nodes:
        raise JobError(f'--golden_node {golden_node} is not a node of job {job_id} ({", ".join(job.nodes)})')
    return JobTarget(job)
