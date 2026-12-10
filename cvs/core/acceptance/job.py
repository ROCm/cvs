'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

cvs accept --job_id: the operator's Slurm job or SPUR allocation, checked before anything runs.

The operator allocates the nodes. cvs accept stays outside any step and runs each node-side
action as a step of that job, one at a time. On Slurm it runs on a submit host (a salloc shell
or batch script of the job is fine) and starts steps with srun --jobid; on SPUR it runs in the
allocation's shell or batch script and starts them with spur run. It never cancels the job: the
allocation belongs to the operator.
'''

import getpass
import json
import os
import re
import shlex
import sys
import uuid

from cvs.core.acceptance.launcher import capture_command, cvs_executable
from cvs.core.scheduler import SCHEDULER_ENV_VAR, Scheduler, detect_scheduler
from cvs.core.schedulers import slurm_job, spur_job
from cvs.core.schedulers.slurm_job import JobError, JobGone

_DURATION_RE = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*(min|h|d)\b')
_DURATION_UNITS = {'min': 60, 'h': 3600, 'd': 86400}
MARKER_NAME = '.cvs_accept_node_check'
# Every task srun or spur run starts has both; SPUR mirrors its own to these names.
STEP_TASK_VARS = ('SLURM_STEP_ID', 'SLURM_PROCID')
CLUSTER_FILE_NAME = 'job_cluster.json'
OUTPUT_TAIL_LINES = 10


def current_user():
    """The login name squeue reports as the job's owner, or the numeric user id without one."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return str(os.getuid())


class JobTarget:
    """The job an attempt runs in, and how each of its steps is started.

    On Slurm, step names carry a token of this attempt, so cancelling one never finds another
    attempt's step in the same job. SPUR steps are unnamed: they are stopped through spur run,
    and the job cannot be read again after a step.
    """

    def __init__(self, job, token=None, scheduler='slurm'):
        self.job = job
        self.token = token or uuid.uuid4().hex[:8]
        self.scheduler = scheduler

    @property
    def spur(self):
        return self.scheduler == 'spur'

    @property
    def job_id(self):
        return self.job.job_id

    @property
    def nodes(self):
        return self.job.nodes

    def describe(self):
        return self.job.describe()

    def _step(self, name):
        return f'{self.token}:{name}'

    def step_prefix(self, name, gpus=True):
        """The srun or spur run options that start ``name`` as a step on every node of the job."""
        if self.spur:
            return spur_job.step_command(self.job, gpus)
        return slurm_job.step_command(self.job, self._step(name), gpus)

    def step_environment(self, environ):
        return spur_job.step_environment(environ) if self.spur else slurm_job.step_environment(environ)

    def step_name(self, name):
        """The step's name in the job, or None on SPUR, whose steps are unnamed."""
        return None if self.spur else slurm_job.step_name(self._step(name))

    def cancel(self, name):
        """Cancel the running step of ``name``, never the job; a failure is printed, not raised."""
        if self.spur:
            print(f'Stopping the spur run step of {name}; allocation {self.job_id} keeps running', flush=True)
            return
        try:
            step = slurm_job.running_step(self.job_id, self._step(name))
            if step:
                slurm_job.cancel_step(step)
                print(f'Cancelled step {step} ({name}); job {self.job_id} keeps running', flush=True)
        except JobError as exc:
            print(f'WARNING: could not cancel the step of {name}: {exc}', file=sys.stderr, flush=True)

    def write_cluster_file(self, folder):
        """A cluster file naming the job's nodes, for the collect-only runs on this host.

        Collection imports a suite and reads its config; it reaches no node, so the file only has
        to name the nodes, which suites that parametrize by node read.
        """
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, CLUSTER_FILE_NAME)
        document = {
            'username': current_user(),
            'priv_key_file': '',
            'head_node_dict': {'mgmt_ip': self.nodes[0]},
            'node_dict': {node: {'bmc_ip': 'NA', 'vpc_ip': node} for node in self.nodes},
        }
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(document, handle, indent=2)
        return path

    def check_nodes(self, attempt_path):
        """JobError unless every node sees the attempt folder and runs the cvs this host runs.

        One step on every node reads a marker this host wrote in the attempt folder and runs
        ``cvs --version`` with the same path, because every later step uses that path and the
        attempt folder is where each step writes its results.
        """
        cvs = cvs_executable()
        token = uuid.uuid4().hex
        marker = os.path.join(attempt_path, MARKER_NAME)
        with open(marker, 'w', encoding='utf-8') as handle:
            handle.write(token)
        try:
            _, local = capture_command([cvs, '--version'])
            command = [*self.step_prefix('node_check', gpus=False), 'bash', '-c', node_check_script(marker, cvs)]
            code, output = capture_command(command, env=self.step_environment(os.environ))
        finally:
            os.remove(marker)
        answered, problems = parse_node_check(output, token, _one_line(local))
        if code != 0 or len(answered) != len(self.nodes):
            tail = '\n'.join(output.strip().splitlines()[-OUTPUT_TAIL_LINES:])
            problems.append(
                f'{len(answered)} of {len(self.nodes)} nodes answered the check step (exit {code}):\n{tail}'
            )
        if problems:
            raise JobError('the nodes of job {} are not ready: {}'.format(self.job_id, '; '.join(problems)))
        print(f'All {len(self.nodes)} nodes see the attempt folder and run {_one_line(local)}', flush=True)

    def ended(self):
        """Why the job can take no more steps for this attempt, or None while it still can.

        A job that runs on other nodes than the ones checked (requeued) counts as ended. A query
        that fails is not proof the job ended, so it is a warning and the run goes on. A SPUR
        allocation is not read again: a step that cannot start fails its suite instead.
        """
        if self.spur:
            return None
        try:
            job = slurm_job.read_job(self.job_id)
        except JobGone as exc:
            return f'job {self.job_id} ended ({exc})'
        except JobError as exc:
            print(f'WARNING: could not read job {self.job_id} after a step ({exc}); carrying on', file=sys.stderr)
            return None
        if job.state != slurm_job.RUNNING:
            return f'job {self.job_id} ended ({job.state})'
        if job.nodes != self.job.nodes:
            return f'job {self.job_id} now runs on {", ".join(job.nodes)}, not the nodes this attempt checked'
        return None


def _one_line(text):
    return ' '.join(text.split())


def node_check_script(marker, cvs):
    """Bash that prints ``hostname|marker contents|cvs --version`` on one line."""
    return (
        f'printf "%s|%s|%s\\n" "$(hostname)" "$(cat {shlex.quote(marker)} 2>/dev/null)" '
        f'"$({shlex.quote(cvs)} --version 2>&1 | tr "\\n" " ")"'
    )


def parse_node_check(output, token, version):
    """``(answered, problems)`` from the node check output: each node line's host, and what is wrong."""
    answered, problems = [], []
    for line in output.splitlines():
        fields = line.strip().split('|')
        if len(fields) != 3:
            continue
        host, seen, theirs = fields
        answered.append(host)
        if seen != token:
            problems.append(f'{host} cannot see the attempt folder (the workspace must be shared storage)')
        elif _one_line(theirs) != version:
            problems.append(f'{host} runs {_one_line(theirs) or "no cvs"}, not {version}')
    return answered, problems


def parse_duration(text):
    """Seconds from the start of a guide run time such as ``24 h (2-3 sets)`` or ``10 min``; None otherwise."""
    match = _DURATION_RE.match(str(text or ''))
    return float(match.group(1)) * _DURATION_UNITS[match.group(2)] if match else None


def guide_minimum_seconds(plan):
    """The guide's minimum run times of the planned suites: per run the longest of its requirements, added up."""
    total = 0
    for run in plan.suites:
        times = [parse_duration(req.block.get('min_run_time')) for req in run.requirements]
        total += max((t for t in times if t is not None), default=0)
    return total


def time_note(target, plan):
    """``(message, short)``: the job's time left next to the guide's minimum run times, and whether it falls short.

    The guide times are a guide's minimums, not what CVS takes, so a short job is a warning only.
    """
    left = target.job.time_left
    minimum = guide_minimum_seconds(plan)
    if target.spur:
        left_text = 'time left not known on SPUR'
    else:
        left_text = 'no time limit' if left is None else f'{slurm_job.format_seconds(left)} left'
    message = (
        f'Job {target.job_id}: {left_text}; the guide\'s minimum run times of the planned suites add up to '
        f'{slurm_job.format_seconds(minimum)} (guide times, not CVS run times)'
    )
    return message, left is not None and minimum > left


def open_job(job_id, cluster=None, golden_node=None):
    """The JobTarget for ``job_id`` once every check of step 1 passes; JobError naming the one that fails.

    Refused inside a step, whatever scheduler is detected: cvs accept starts the steps itself,
    and the variables of its own step would reach every step it starts.
    """
    if all(os.environ.get(name) for name in STEP_TASK_VARS):
        step = f'{os.environ.get("SLURM_JOB_ID", "?")}.{os.environ["SLURM_STEP_ID"]}'
        raise JobError(
            f'cvs accept --job_id is running inside job step {step}; run it outside any step: on the submit '
            "host, or in the job's salloc shell or batch script (where the salloc shell is itself a step, "
            'allocate with salloc --no-shell and run it on the submit host)'
        )
    scheduler = detect_scheduler()
    if scheduler == Scheduler.SPUR:
        job = spur_job.allocation_job(job_id, os.environ, current_user())
        if not job.gpus_per_node:
            print(
                f'WARNING: SPUR allocation {job_id} does not say how many GPUs a node has '
                '(SPUR_GPUS_PER_NODE or SLURM_GPUS_PER_NODE); its steps request none',
                file=sys.stderr,
                flush=True,
            )
        target = JobTarget(job, scheduler='spur')
    elif scheduler == Scheduler.SLURM:
        shell_job = os.environ.get('SLURM_JOB_ID')
        if shell_job and shell_job != str(job_id):
            raise JobError(
                f'--job_id {job_id} is not the job of this shell (SLURM_JOB_ID={shell_job}); '
                'pass this allocation, or run cvs accept outside it'
            )
        job = slurm_job.read_job(job_id)
        slurm_job.require_usable(job, current_user())
        if len(job.gpu_counts) > 1:
            print(
                f'WARNING: the nodes of job {job_id} have different GPU counts '
                f'({", ".join(map(str, job.gpu_counts))}); '
                + (
                    f'every step requests {job.gpus_per_node} GPUs per node, so nodes with more run on part of '
                    'their GPUs'
                    if job.gpus_per_node
                    else "no step requests GPUs, so they get Slurm's default"
                ),
                file=sys.stderr,
                flush=True,
            )
        target = JobTarget(job)
    else:
        forced = f' ({SCHEDULER_ENV_VAR} is set)' if os.environ.get(SCHEDULER_ENV_VAR) else ''
        raise JobError(f'--job_id needs a Slurm or SPUR cluster, but CVS detects {scheduler.value}{forced}')
    node_dict = (cluster or {}).get('node_dict') or {}
    outside = sorted(set(node_dict) - set(job.nodes))
    if outside:
        raise JobError(f'the cluster file names nodes outside job {job_id}: {", ".join(outside)}')
    if golden_node and golden_node not in job.nodes:
        raise JobError(f'--golden_node {golden_node} is not a node of job {job_id} ({", ".join(job.nodes)})')
    return target
