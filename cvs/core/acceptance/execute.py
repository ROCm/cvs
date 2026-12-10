'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Steps 6 and 7: run the installers, then every suite of the plan, each as its own cvs run.

A failed suite does not stop the run: an acceptance run is evidence for every requirement in
the guide and should not end hours early over one failure. --fail_fast stops it instead. A
failed installer marks only the suites that need it as not run. With a Slurm job, every run is
a step of that job, and a job that is no longer running leaves the rest not run.
'''

import glob
import os
import re
import sys
from datetime import datetime

from cvs.core.acceptance.launcher import pytest_environment, run_cvs

BUNDLE_RE = re.compile(r'_\d{4}-\d{2}-\d{2}T\d{6}\.zip$')
PASSED, FAILED, NOT_RUN, SKIPPED, INTERRUPTED = 'passed', 'failed', 'not_run', 'skipped', 'interrupted'


class RunRecord:
    """What happened to one run of the plan."""

    def __init__(self, run, status=NOT_RUN, reason=None):
        self.run = run
        self.status = status
        self.reason = reason
        self.exit_code = None
        self.started_at = None
        self.finished_at = None
        self.junit = None
        self.run_dir = None
        self.bundle = None
        self.step = None

    @property
    def started(self):
        return self.started_at is not None


class Execution:
    """Every run record of an attempt, in run order, and whether Ctrl-C ended it."""

    def __init__(self):
        self.records = []
        self.interrupted = False

    def describe(self):
        lines = ['Runs:']
        for record in self.records:
            detail = f'exit {record.exit_code}' if record.started else record.reason
            lines.append(f'  {record.status:<11} {record.run.name}  ({detail})')
        return '\n'.join(lines)


def _now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def suite_command(run, attempt, cluster_file):
    """The ``cvs run`` arguments of one run: its generated config, its own workspace and JUnit file.

    Each run gets its own workspace so two runs never share a run directory; in a job, where
    every step has the job ID as its run ID, this is what keeps them apart. Installers write no
    HTML report, because installing a tool is not an acceptance result. Without a cluster file,
    a managed cvs run builds its own from the job.
    """
    args = ['run', run.suite, *(run.selected or [])]
    if cluster_file:
        args += ['--cluster_file', os.path.abspath(cluster_file)]
    args += [
        '--config_file',
        run.config.output,
        '--workspace',
        attempt.suite_workspace(run.name),
        f'--junitxml={attempt.junit_path(run.name)}',
    ]
    if run.installer:
        args.append('--no-html')
    return args


def find_run_dir(attempt, run):
    """The run directory cvs run created in this run's workspace, or None."""
    found = sorted(glob.glob(os.path.join(attempt.suite_workspace(run.name), 'cvs_runs', '*')), key=os.path.getmtime)
    return found[-1] if found else None


def find_bundle(run_dir):
    """The report bundle cvs run zipped in ``run_dir``, or None."""
    if not run_dir:
        return None
    found = sorted(p for p in glob.glob(os.path.join(run_dir, '*.zip')) if BUNDLE_RE.search(p))
    return found[-1] if found else None


def _run(record, attempt, cluster_file, position, total, target=None):
    """Run one installer or suite and fill in ``record``; KeyboardInterrupt is passed on."""
    run = record.run
    kind = 'installer' if run.installer else 'suite'
    launch = {'env': pytest_environment()}
    if target:
        record.step = target.step_name(run.name)
        kind += f', step {record.step} of job {target.job_id}' if record.step else f', a step of job {target.job_id}'
        launch = {
            'env': target.step_environment(launch['env']),
            'prefix': target.step_prefix(run.name),
            'on_interrupt': lambda: target.cancel(run.name),
        }
    print(f'\n=== [{position}/{total}] {run.name} ({kind}) ===', flush=True)
    junit = attempt.junit_path(run.name)
    os.makedirs(os.path.dirname(junit), exist_ok=True)
    record.started_at = _now()
    try:
        record.exit_code = run_cvs(*suite_command(run, attempt, cluster_file), **launch)
        record.status = PASSED if record.exit_code == 0 else FAILED
    except OSError as exc:
        record.status = FAILED
        record.reason = f'could not start cvs run: {exc}'
    except KeyboardInterrupt:
        record.status = INTERRUPTED
        record.reason = 'interrupted (Ctrl-C)'
        raise
    finally:
        record.finished_at = _now()
        record.run_dir = find_run_dir(attempt, run)
        record.bundle = find_bundle(record.run_dir)
        record.junit = junit if os.path.isfile(junit) else None
    print(f'=== {run.name}: {record.status} (exit {record.exit_code}) ===', flush=True)


def execute_plan(plan, attempt, cluster_file, fail_fast=False, target=None):
    """Run every installer and suite of ``plan`` and return the Execution; with ``target``, as job steps."""
    execution = Execution()
    total = len(plan.runs)
    failed_installers = []
    stop_reason = None
    for position, run in enumerate(plan.runs, 1):
        if run.skipped:
            execution.records.append(RunRecord(run, SKIPPED, '--skip_install'))
            continue
        blocked = [name for name in run.installers if name in failed_installers]
        if stop_reason or blocked:
            reason = stop_reason or f'installer {blocked[0]} failed'
            execution.records.append(RunRecord(run, NOT_RUN, reason))
            continue
        record = RunRecord(run)
        execution.records.append(record)
        try:
            _run(record, attempt, cluster_file, position, total, target)
        except KeyboardInterrupt:
            execution.interrupted = True
            stop_reason = 'the run was interrupted'
            continue
        try:
            ended = target.ended() if target else None
        except KeyboardInterrupt:
            execution.interrupted = True
            stop_reason = 'the run was interrupted'
            continue
        if ended:
            stop_reason = ended
            print(f'WARNING: {ended}; the remaining runs are not run', file=sys.stderr, flush=True)
        if record.status == FAILED:
            if run.installer:
                failed_installers.append(run.suite)
            elif fail_fast:
                stop_reason = f'--fail_fast: stopped after {run.name} failed'
    return execution
