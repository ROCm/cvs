'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The steps of one cvs accept run, in order.

A broken manifest or an unanswered field stops the run before anything is installed or run,
because no result would be valid; such a stop exits 2.
'''

import json
import os
import shutil
import sys
from datetime import datetime

from cvs.core.acceptance import PREVIEW_NOTICE
from cvs.core.acceptance.attempt import DEFAULT_WORKSPACE, MANIFEST_COPY, RERUNS_DIR, SUMMARY_NAME, Attempt
from cvs.core.acceptance.evidence import collect_evidence
from cvs.core.acceptance.collect import CollectError, check_selections
from cvs.core.acceptance.execute import execute_plan
from cvs.core.acceptance.facts import FACTS_DIR, FactsError, prepare_facts
from cvs.core.acceptance.generate import GenerateError, format_unresolved, generate_configs, unresolved_fields
from cvs.core.acceptance.job import JobError, open_job, time_note
from cvs.core.acceptance.labeling import label_plan
from cvs.core.acceptance.manifest import ManifestError, is_inside_attempt, load_manifest
from cvs.core.acceptance.outcome import REQ_DISABLED, judge
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.report import REPORT_DIR, build_report, report_available, runs_without_deck
from cvs.core.acceptance.resume import (
    SUBSET_CLUSTER_FILE,
    ResumeError,
    build_subset_cluster,
    check_subset_guard,
    compile_summary,
    latest_report_dirs,
    load_prior_summary,
    parse_csv_arg,
    prior_cluster_nodes,
    select_requirements,
    validate_subset_nodes,
)
from cvs.core.acceptance.summary import build_summary, display_verdict, write_summary
from cvs.core.scheduler import is_managed_compute

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_STOPPED = 2
EXIT_INTERRUPTED = 130
# Names cvs accept itself writes at the top of an attempt folder; generated configs must not land on them.
RESERVED_NAMES = (MANIFEST_COPY, SUMMARY_NAME, 'junit', 'suites', 'collect', REPORT_DIR, RERUNS_DIR)
STAGED_CLUSTER_FILE = 'cluster_file.json'


class AcceptError(Exception):
    """A problem that stops the run before any suite starts."""


def say(text=''):
    print(text, flush=True)


def load_cluster_file(path):
    if path is None:
        return {}
    """The cluster file as a dict; it must exist and hold a JSON object."""
    try:
        with open(path, encoding='utf-8') as handle:
            cluster = json.load(handle)
    except OSError as exc:
        raise AcceptError(f'cannot read the cluster file {path}: {exc.strerror}') from exc
    except ValueError as exc:
        raise AcceptError(f'the cluster file {path} is not valid JSON: {exc}') from exc
    if not isinstance(cluster, dict):
        raise AcceptError(f'the cluster file {path} does not hold a JSON object')
    return cluster


def prepare(args):
    """Step 1: validate the inputs, build the plan and create the attempt folder."""
    if is_managed_compute():
        raise AcceptError(
            'cvs accept is running inside a scheduler job step. It starts every suite itself, '
            'over SSH or as a step of --job_id; run it on the runner node, outside srun or spur run'
        )
    if not args.cluster_file and not args.job_id:
        raise AcceptError('give --cluster_file to run over SSH, or --job_id to run as steps of a Slurm job')

    resume_dir = getattr(args, 'resume', None)
    requirements_arg = getattr(args, 'requirements', None)
    nodes_arg = getattr(args, 'nodes', None)
    if not resume_dir:
        if requirements_arg or nodes_arg:
            raise AcceptError('--requirements and --nodes can only be used with --resume')
        if not args.manifest:
            raise AcceptError('--manifest is required unless --resume is given')

    cluster = load_cluster_file(args.cluster_file)
    target = open_job(args.job_id, cluster, args.golden_node) if args.job_id else None

    if resume_dir:
        prior_summary, saved_manifest = load_prior_summary(resume_dir)
        manifest = load_manifest(args.manifest or saved_manifest)
        prior_sha = (prior_summary.get('manifest') or {}).get('sha256')
        manifest_changed = bool(args.manifest) and manifest.sha256 != prior_sha
        selected = select_requirements(prior_summary, manifest, parse_csv_arg(requirements_arg) or None)
        plan = build_plan(manifest, args.skip_install, only_requirements=selected)
        prior_nodes = prior_cluster_nodes(prior_summary)
        nodes = parse_csv_arg(nodes_arg)
        if nodes and target:
            raise AcceptError('--nodes cannot be combined with --job_id; allocate a job with the repaired nodes')
        run_nodes = nodes or (list(target.nodes) if target else list((cluster.get('node_dict') or {}).keys()))
        if nodes:
            validate_subset_nodes(cluster, nodes, prior_nodes)
        check_subset_guard(plan, run_nodes, prior_nodes)
    else:
        prior_summary, manifest_changed, selected, nodes, prior_nodes = None, False, None, [], []
        manifest = load_manifest(args.manifest)
        plan = build_plan(manifest, args.skip_install)

    gen_dir = args.config_gen_dir or manifest.config_gen_dir
    if not is_inside_attempt(gen_dir):
        raise AcceptError(f'--config_gen_dir {gen_dir!r} must be a relative path inside the attempt folder')
    first = os.path.normpath(gen_dir).replace('\\', '/').split('/')[0]
    if first in RESERVED_NAMES or first == '.' or (target and first == FACTS_DIR):
        raise AcceptError(f'config_gen_dir {gen_dir!r} is a name cvs accept uses in the attempt folder; pick another')

    if resume_dir:
        attempt = Attempt.for_rerun(resume_dir, dry_run=args.dry_run)
    else:
        attempt = Attempt.create(args.workspace or DEFAULT_WORKSPACE, dry_run=args.dry_run)
    attempt.use_config_gen_dir(gen_dir)
    attempt.save_manifest(manifest)

    subset_cluster_file = None
    if nodes:
        cluster, subset_cluster_file = build_subset_cluster(
            cluster, nodes, prior_nodes, os.path.join(attempt.path, SUBSET_CLUSTER_FILE)
        )
    resume_state = (
        {
            'prior_summary': prior_summary,
            'selected': selected,
            'manifest_changed': manifest_changed,
            'subset_cluster_file': subset_cluster_file,
            'nodes': list(target.nodes) if target else list((cluster.get('node_dict') or {}).keys()),
        }
        if resume_dir
        else None
    )
    return cluster, manifest, plan, attempt, target, resume_state


def report(attempt, execution, log_dirs=None):
    """Build the consolidated report; a report that fails is a warning, since the summary is already written."""
    try:
        folder, code = build_report(attempt, log_dirs=log_dirs) if log_dirs else build_report(attempt)
    except (OSError, KeyboardInterrupt) as exc:
        print(
            f'WARNING: the consolidated report was not built ({exc!r}); the summary is complete',
            file=sys.stderr,
            flush=True,
        )
        return
    if code == 0:
        say(f'Consolidated report: {folder}')
        missing = runs_without_deck(attempt, execution)
        if missing:
            print(
                f'WARNING: {", ".join(missing)} left no Run Deck, so the consolidated report does not show it; '
                'the summary has its results',
                file=sys.stderr,
                flush=True,
            )
    else:
        print(
            f'WARNING: cvs consolidate-report failed (exit {code}); the summary is complete',
            file=sys.stderr,
            flush=True,
        )


def run_acceptance(args):
    """Run every step for ``args`` and return the exit code."""
    say(PREVIEW_NOTICE)
    started = datetime.now().astimezone()
    try:
        cluster, manifest, plan, attempt, target, resume_state = prepare(args)
        say(f'Manifest: {os.path.abspath(manifest.path)} ({manifest.guide_version})')
        say(f'Attempt folder: {attempt.path}')
        if resume_state:
            say(
                f'Resuming {attempt.root} ({attempt.rerun_id}): '
                f'rerunning {len(resume_state["selected"])} requirement(s): {", ".join(resume_state["selected"])}'
            )
        if target:
            say(target.describe())
        say(plan.describe())
        labeling = label_plan(plan)
        say(f'Label: {labeling.describe()}')
        with_report = report_available()
        if not with_report:
            say('Note: this CVS has no cvs consolidate-report, so no consolidated report will be built.')
        if target:
            note, short = time_note(target, plan)
            say(note)
            if short:
                print(
                    f'WARNING: job {target.job_id} may end before the plan does; suites not started by then are '
                    'not run',
                    file=sys.stderr,
                    flush=True,
                )
            target.check_nodes(attempt.path)
        facts = prepare_facts(attempt, args.cluster_file, args.golden_node, args.redetect, target=target)
        say(f'Facts for this attempt: {facts.path}')
        generated = generate_configs(plan, attempt, facts)
        fields = unresolved_fields(generated)
        if fields:
            print(f'ERROR: {format_unresolved(fields, generated, attempt)}', file=sys.stderr, flush=True)
            return EXIT_STOPPED
        say(f'Generated {len(generated)} config(s) in {attempt.config_gen_dir}; nothing is left to answer.')
        run_cluster = (resume_state or {}).get('subset_cluster_file') or args.cluster_file
        if target:
            # Collection names every node of the job; the suite steps read the operator's file on the nodes.
            check_selections(plan, attempt, target.write_cluster_file(os.path.join(attempt.path, 'collect')))
            if args.cluster_file:
                run_cluster = os.path.join(attempt.path, STAGED_CLUSTER_FILE)
                shutil.copyfile(args.cluster_file, run_cluster)
        else:
            check_selections(plan, attempt, run_cluster)
        if args.dry_run:
            say('Dry run: nothing has been installed or run.')
            return EXIT_PASSED
    except (ManifestError, AcceptError, ResumeError, JobError, FactsError, GenerateError, CollectError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        print('No suite has run.', file=sys.stderr, flush=True)
        return EXIT_STOPPED
    except KeyboardInterrupt:
        print('Interrupted before any suite ran.', file=sys.stderr, flush=True)
        return EXIT_INTERRUPTED

    execution = execute_plan(plan, attempt, run_cluster, args.fail_fast, target=target)
    judgement = judge(plan, execution)
    say()
    say(execution.describe())
    say('Requirements:')
    disabled = 0
    for req in manifest.requirements:
        result = judgement.results[req.req_id]
        if result.status == REQ_DISABLED:
            disabled += 1
            continue
        if resume_state and req.req_id not in resume_state['selected']:
            continue
        detail = f'  ({result.reason})' if result.reason else ''
        say(f'  {result.status:<9} {req.req_id}  {req.suite or ""}{detail}')
    if disabled:
        say(f'  disabled: {disabled} (listed with their reasons in the summary)')

    finished = datetime.now().astimezone()
    evidence = collect_evidence(
        manifest,
        run_cluster,
        cluster,
        facts,
        started.isoformat(timespec='seconds'),
        finished.isoformat(timespec='seconds'),
        round((finished - started).total_seconds()),
        target,
    )
    new_summary = build_summary(plan, attempt, facts, generated, execution, judgement, labeling, evidence)
    if resume_state:
        summary = compile_summary(
            resume_state['prior_summary'],
            new_summary,
            manifest,
            attempt.rerun_id,
            resume_state['selected'],
            resume_state['nodes'],
            display_verdict,
            manifest_changed=resume_state['manifest_changed'],
        )
        report_dirs = latest_report_dirs(attempt, summary)
    else:
        summary = new_summary
        report_dirs = None
    try:
        write_summary(attempt.summary_path, summary)
    except OSError as exc:
        print(f'ERROR: could not write {attempt.summary_path}: {exc}', file=sys.stderr, flush=True)
        return EXIT_INTERRUPTED if execution.interrupted else EXIT_FAILED
    if with_report:
        report(attempt, execution, log_dirs=report_dirs)
    say()
    say(PREVIEW_NOTICE)
    say(summary['display_verdict'])
    say(f'  {summary["readiness"]["display"]}')
    say(f'Summary: {attempt.summary_path}')
    if execution.interrupted:
        return EXIT_INTERRUPTED
    return EXIT_PASSED if summary['gate'] else EXIT_FAILED
