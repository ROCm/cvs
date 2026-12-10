'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

An existing Slurm job seen from a submit host, outside any of its steps.

cvs accept runs on a submit host and starts each node-side action as a step of a job the
operator allocated. This module reads that job with squeue and scontrol.
'''

import hashlib
import re
import shutil
import subprocess  # nosec B404 - runs squeue and scontrol with argument lists, never a shell

from cvs.core.schedulers.slurm import _expand_hostlist

QUERY_TIMEOUT = 30
RUNNING = 'RUNNING'
STEP_NAME_PREFIX = 'cvs-accept:'
# How this host finds the controller, which the step must reach too.
KEEP_SLURM_VARS = ('SLURM_CONF', 'SLURM_CONF_SERVER', 'SLURM_CLUSTERS')
_JOB_FIELDS = '%T|%u|%D|%N|%L'
_TIME_LEFT_RE = re.compile(r'^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$')
_NODE_GRES_RE = re.compile(r'^\s*Nodes=\S+ .*\bGRES=(\S*)', re.M)
_GPU_GRES_RE = re.compile(r'gpu(?::[^:,(]+)?:(\d+)')
_ALLOC_GPUS_RE = re.compile(r'\bAllocTRES=\S*?\bgres/gpu=(\d+)')


class JobError(Exception):
    """The job cannot be used, or Slurm could not be asked about it; the message names the check."""


class JobGone(JobError):
    """Slurm no longer knows the job: it has finished, or squeue cannot see it."""


class Job:
    """One Slurm job: its state, owner, nodes, GPUs per node and time left."""

    def __init__(self, job_id, state, user, nodes, gpus_per_node=0, time_left=None, gpu_counts=(), kind='Slurm'):
        self.kind = kind
        self.job_id = str(job_id)
        self.state = state
        self.user = user
        self.nodes = list(nodes)
        self.gpus_per_node = gpus_per_node
        self.time_left = time_left
        self.gpu_counts = sorted(set(gpu_counts))

    @property
    def node_count(self):
        return len(self.nodes)

    def node_list_sha256(self):
        """A hash of the node list, the same for any job on the same nodes in the same order."""
        return hashlib.sha256('\n'.join(self.nodes).encode('utf-8')).hexdigest()

    def describe(self):
        gpus = f', {self.gpus_per_node} GPUs per node' if self.gpus_per_node else ''
        left = '' if self.time_left is None else f', {format_seconds(self.time_left)} left'
        return f'{self.kind} job {self.job_id}: {self.node_count} nodes ({", ".join(self.nodes)}){gpus}{left}'


def format_seconds(seconds):
    days, rest = divmod(int(seconds), 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    return f'{days}d {hours:02d}h {minutes:02d}m' if days else f'{hours}h {minutes:02d}m'


def query(*cmd):
    """The stdout of a Slurm command; JobError when it is missing, times out or fails."""
    if shutil.which(cmd[0]) is None:
        raise JobError(f'{cmd[0]} is not on PATH; run cvs accept --job_id on a Slurm submit host')
    try:
        done = subprocess.run(  # nosec B603 - Slurm client with an argument list
            list(cmd), capture_output=True, text=True, timeout=QUERY_TIMEOUT, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise JobError(f'{" ".join(cmd)} did not answer in {QUERY_TIMEOUT} s') from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or '').strip().splitlines()
        raise JobError(f'{" ".join(cmd)} failed (exit {done.returncode}): {detail[-1] if detail else "no output"}')
    return done.stdout


def parse_time_left(text):
    """Seconds from squeue's %L (``D-HH:MM:SS``, ``HH:MM:SS`` or ``MM:SS``); None when the job has no limit."""
    match = _TIME_LEFT_RE.match(text.strip())
    if not match:
        return None
    days, hours, minutes, seconds = (int(group or 0) for group in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def node_gpu_counts(detail):
    """The GPU count of each node line of ``scontrol show job -d``, every GPU type added up."""
    return [sum(int(count) for count in _GPU_GRES_RE.findall(gres)) for gres in _NODE_GRES_RE.findall(detail)]


def parse_gpus_per_node(detail, node_count):
    """GPUs per node from ``scontrol show job -d``: the fewest any node has, else the job's GPU TRES per node."""
    per_node = node_gpu_counts(detail)
    if per_node:
        return min(per_node)
    total = _ALLOC_GPUS_RE.search(detail)
    if total and node_count:
        return int(total.group(1)) // node_count
    return 0


def expand_nodes(node_list):
    """The job's hostnames in Slurm's order: scontrol when it is there, CVS's own expansion otherwise."""
    if shutil.which('scontrol'):
        return query('scontrol', 'show', 'hostnames', node_list).split()
    try:
        return _expand_hostlist(node_list)
    except ValueError as exc:
        raise JobError(f'cannot expand the node list {node_list!r}: {exc}') from exc


def read_job(job_id):
    """The Job for ``job_id``; JobError when Slurm does not know it."""
    out = query('squeue', '-h', '-j', str(job_id), '-o', _JOB_FIELDS).strip()
    if not out:
        raise JobGone(f'Slurm has no job {job_id}: it has finished, or squeue cannot see it')
    fields = out.splitlines()[0].split('|')
    if len(fields) != 5:
        raise JobError(f'unexpected squeue output for job {job_id}: {out!r}')
    state, user, count, node_list, time_left = (field.strip() for field in fields)
    nodes = expand_nodes(node_list) if state == RUNNING else []
    if state == RUNNING and count.isdigit() and len(nodes) != int(count):
        raise JobError(f'job {job_id} has {count} nodes but its node list {node_list!r} names {len(nodes)}')
    detail = query('scontrol', 'show', 'job', '-d', str(job_id)) if nodes else ''
    gpus = parse_gpus_per_node(detail, len(nodes)) if nodes else 0
    return Job(job_id, state, user, nodes, gpus, parse_time_left(time_left), node_gpu_counts(detail))


def require_usable(job, user):
    """JobError unless ``job`` is running and belongs to ``user``: only then can a step start in it."""
    if job.state != RUNNING:
        raise JobError(f'job {job.job_id} is {job.state}, not {RUNNING}; a step can only start in a running job')
    if job.user != user:
        raise JobError(f'job {job.job_id} belongs to {job.user}, not {user}; use a job you allocated')


def step_name(name):
    return f'{STEP_NAME_PREFIX}{name}'


def step_command(job, name, gpus=True):
    """The srun prefix that runs one task on every node of ``job`` as a step named ``cvs-accept:<name>``.

    Every option a managed cvs run depends on is explicit, so nothing comes from the shell:
    --overlap because a site may hold an interactive step on the first node, and steps run one
    at a time; --mpi=none because suites start their own PMIx steps; --nodelist so a step runs
    only on the nodes that were checked.
    """
    cmd = [
        'srun',
        f'--jobid={job.job_id}',
        '--overlap',
        f'--nodes={job.node_count}',
        f'--ntasks={job.node_count}',
        f'--nodelist={",".join(job.nodes)}',
        '--ntasks-per-node=1',
        '--mpi=none',
        f'--job-name={step_name(name)}',
    ]
    if gpus and job.gpus_per_node:
        cmd.append(f'--gpus-per-node={job.gpus_per_node}')
    return cmd


def step_environment(environ):
    """``environ`` without the Slurm and srun variables srun would read as this step's options.

    In a salloc shell or a batch script, SLURM_NTASKS, SLURM_CPU_BIND and the like describe that
    allocation's defaults, and SRUN_* variables set srun options such as its output or the
    environment it exports; a step that inherits them can start the wrong tasks or lose its
    environment. The controller settings stay.
    """
    return {
        key: value
        for key, value in environ.items()
        if not key.startswith(('SLURM_', 'SRUN_')) or key in KEEP_SLURM_VARS
    }


def running_step(job_id, name):
    """The ``<job>.<step>`` ID of the running step named ``cvs-accept:<name>``, or None."""
    wanted = step_name(name)
    for line in query('squeue', '-s', '-h', '-j', str(job_id), '-o', '%i|%j').splitlines():
        step_id, _, step = line.strip().partition('|')
        if step == wanted:
            return step_id
    return None


def cancel_step(step_id):
    """Cancel one step. A bare job ID is refused: the allocation belongs to the operator."""
    job, dot, step = str(step_id).partition('.')
    if not (job and dot and step):
        raise JobError(f'{step_id!r} is not a <job>.<step> ID; cvs accept never cancels the job')
    query('scancel', str(step_id))
