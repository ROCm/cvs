'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Resume and rerun failed acceptance validations into an existing attempt folder.

Original evidence stays untouched while each rerun writes into ``reruns/rerun-NN/``. The top-level
``acceptance_compliance_summary.json`` is atomically recompiled to reflect the latest verdict of
every requirement together with the full pass history.
'''

import copy
import json
import os
from pathlib import Path

from cvs.core.acceptance.attempt import MANIFEST_COPY, SUMMARY_NAME
from cvs.core.acceptance.manifest import suite_modules
from cvs.core.acceptance.outcome import (
    REQ_DISABLED,
    REQ_FAILED,
    REQ_NOT_RUN,
    REQ_SKIPPED,
    RequirementResult,
    gate,
    readiness,
)
from cvs.lib.report.consolidate.discovery import discover
from cvs.lib.report.consolidate.warning_log import WarningLog

NON_PASSING_STATUSES = (REQ_FAILED, REQ_SKIPPED, REQ_NOT_RUN)
CLUSTER_WIDE_SUITES = (
    'version_compatibility_check',
    'rccl_perf',
    'rccl_regression',
    'rccl_pairwise',
    'ib_perf_bw_test',
    'topology_validation',
)
CLUSTER_WIDE_PACKAGES = ('cvs.tests.training.',)
SUBSET_CLUSTER_FILE = 'subset_cluster.json'


class ResumeError(Exception):
    """The prior attempt cannot be resumed or the rerun selection is invalid."""


def parse_csv_arg(value):
    """Split a comma-separated CLI value into unique non-empty strings in order."""
    if not value:
        return []
    seen, items = set(), []
    for raw in value.split(','):
        token = raw.strip()
        if token and token not in seen:
            seen.add(token)
            items.append(token)
    return items


def load_prior_summary(attempt_dir):
    """Load ``acceptance_compliance_summary.json`` and verify the saved manifest exists."""
    root = os.path.abspath(attempt_dir)
    if not os.path.isdir(root):
        raise ResumeError(f'resume target {attempt_dir!r} is not an existing directory')
    summary_path = os.path.join(root, SUMMARY_NAME)
    if not os.path.isfile(summary_path):
        raise ResumeError(f'no {SUMMARY_NAME} found in {root}')
    manifest_path = os.path.join(root, MANIFEST_COPY)
    if not os.path.isfile(manifest_path):
        raise ResumeError(f'no saved {MANIFEST_COPY} found in {root}')
    try:
        with open(summary_path, encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ResumeError(f'cannot read {summary_path}: {exc}') from exc
    if not isinstance(data, dict) or not isinstance(data.get('results'), dict):
        raise ResumeError(f'{summary_path} is not a valid acceptance summary')
    saved_rel = (data.get('manifest') or {}).get('copy')
    if isinstance(saved_rel, str) and saved_rel:
        candidate = os.path.normpath(os.path.join(root, saved_rel))
        if os.path.isfile(candidate):
            manifest_path = candidate
    return data, manifest_path


def select_requirements(prior_summary, manifest, requested=None):
    """Return the ordered list of requirement IDs to rerun.

    Without ``requested``, every enabled requirement whose prior status is failed, skipped,
    not_run, or absent is selected. With ``requested``, every ID must exist and be enabled.
    """
    enabled_by_id = {req.req_id: req for req in manifest.enabled_requirements}
    all_by_id = {req.req_id: req for req in manifest.requirements}
    if requested:
        unknown = [rid for rid in requested if rid not in all_by_id]
        if unknown:
            raise ResumeError(f'unknown requirement ID(s) for --requirements: {", ".join(unknown)}')
        disabled = [rid for rid in requested if rid not in enabled_by_id]
        if disabled:
            raise ResumeError(f'cannot rerun disabled requirement(s): {", ".join(disabled)}')
        return list(requested)

    prior_results = prior_summary.get('results') or {}
    selected = []
    for req in manifest.enabled_requirements:
        entry = prior_results.get(req.req_id)
        status = entry.get('status') if isinstance(entry, dict) else None
        if status in NON_PASSING_STATUSES or status is None:
            selected.append(req.req_id)
    if not selected:
        raise ResumeError('all enabled requirements already passed; pass --requirements to force a rerun')
    return selected


def is_cluster_wide(suite_run):
    """True when a suite checks across nodes and cannot be validated on a node subset."""
    if suite_run.suite in CLUSTER_WIDE_SUITES:
        return True
    module = suite_modules().get(suite_run.suite, '')
    if module.startswith(CLUSTER_WIDE_PACKAGES):
        return True
    return any('-MN-' in req.req_id for req in suite_run.requirements)


def prior_cluster_nodes(prior_summary):
    """The node list recorded in the prior summary's test environment, if any."""
    env = (prior_summary.get('evidence') or {}).get('test_environment') or {}
    nodes = (env.get('cluster') or {}).get('nodes')
    return list(nodes) if isinstance(nodes, list) else []


def validate_subset_nodes(cluster, nodes, prior_nodes):
    """Validate that ``nodes`` exist in ``cluster['node_dict']`` and in ``prior_nodes`` when known."""
    node_dict = cluster.get('node_dict')
    if not isinstance(node_dict, dict) or not node_dict:
        raise ResumeError('cannot apply --nodes: cluster file has no node_dict')
    missing = [node for node in nodes if node not in node_dict]
    if missing:
        raise ResumeError(f'--nodes not found in cluster file: {", ".join(missing)}')
    if prior_nodes:
        unknown_prior = [node for node in nodes if node not in prior_nodes]
        if unknown_prior:
            raise ResumeError(f'--nodes not in the original attempt cluster: {", ".join(unknown_prior)}')
    return node_dict


def build_subset_cluster(cluster, nodes, prior_nodes, dest_path):
    """Write a cluster JSON containing only ``nodes`` and return ``(subset_dict, dest_path)``."""
    node_dict = validate_subset_nodes(cluster, nodes, prior_nodes)
    subset = copy.deepcopy(cluster)
    subset['node_dict'] = {node: node_dict[node] for node in nodes}
    with open(dest_path, 'w', encoding='utf-8') as handle:
        json.dump(subset, handle, indent=2)
        handle.write('\n')
    return subset, dest_path


def check_subset_guard(plan, run_nodes, prior_nodes):
    """Block cluster-wide suites when rerunning on a strict subset of the original cluster."""
    if not prior_nodes or not run_nodes:
        return
    if not (set(run_nodes) < set(prior_nodes)):
        return
    blocked = [run for run in plan.suites if is_cluster_wide(run)]
    if not blocked:
        return
    details = ', '.join(f'{run.name} ({", ".join(r.req_id for r in run.requirements)})' for run in blocked)
    raise ResumeError(
        f'cannot rerun cluster-wide suite(s) on a node subset ({len(run_nodes)} of {len(prior_nodes)} nodes): '
        f'{details}. Rerun node-level requirements with --requirements, or run on the full cluster'
    )


def extract_failed_nodes(run_dir):
    """Best-effort list of failed node names from Run Deck status_matrix data under ``run_dir``."""
    if not run_dir or not os.path.isdir(run_dir):
        return []
    decks, _ = discover([Path(run_dir)], WarningLog())
    failed = set()
    for deck in decks:
        if not isinstance(deck.data, dict):
            continue
        matrix = (deck.data.get('datasets') or {}).get('status_matrix')
        grid = matrix.get('grid') if isinstance(matrix, dict) else None
        if not isinstance(grid, dict):
            continue
        for node, cells in grid.items():
            if isinstance(cells, dict) and any(
                isinstance(cell, dict) and cell.get('status') == 'fail' for cell in cells.values()
            ):
                failed.add(str(node))
    return sorted(failed)


def _initial_pass_record(prior_summary):
    """Snapshot the original attempt as pass 1 when seeding ``history``."""
    env = (prior_summary.get('evidence') or {}).get('test_environment') or {}
    prior_results = prior_summary.get('results') or {}
    ran = [
        rid for rid, entry in prior_results.items() if isinstance(entry, dict) and entry.get('status') != REQ_DISABLED
    ]
    return {
        'pass_id': 'initial',
        'started_at': env.get('started_at'),
        'finished_at': env.get('finished_at'),
        'manifest_sha256': (prior_summary.get('manifest') or {}).get('sha256'),
        'manifest_changed': False,
        'nodes': prior_cluster_nodes(prior_summary),
        'requirements_run': ran,
        'gate': prior_summary.get('gate'),
        'display_verdict': prior_summary.get('display_verdict'),
        'readiness': copy.deepcopy(prior_summary.get('readiness')),
        'failed_requirements': list(prior_summary.get('failed_requirements') or []),
        'suite_runs': copy.deepcopy(prior_summary.get('suite_runs') or []),
    }


def _merge_suite_runs(prior_runs, new_runs, pass_id):
    """Keep the latest run entry per suite name, tagging each entry with its ``pass_id``."""
    tagged_prior = []
    for entry in prior_runs:
        item = copy.deepcopy(entry)
        item.setdefault('pass_id', 'initial')
        tagged_prior.append(item)
    by_name = {}
    for item in new_runs:
        updated = copy.deepcopy(item)
        updated['pass_id'] = pass_id
        by_name[updated['name']] = updated
    merged = []
    seen = set()
    for item in tagged_prior:
        name = item.get('name')
        if name in by_name:
            merged.append(by_name[name])
            seen.add(name)
        else:
            merged.append(item)
    for name, item in by_name.items():
        if name not in seen:
            merged.append(item)
    for order, item in enumerate(merged, 1):
        item['order'] = order
    return merged


def compile_summary(
    prior_summary,
    new_summary,
    manifest,
    rerun_id,
    selected_req_ids,
    nodes_tested,
    display_verdict_fn,
    manifest_changed=False,
):
    """Merge a rerun pass into ``prior_summary`` while preserving full pass history."""
    selected = set(selected_req_ids)
    compiled = copy.deepcopy(prior_summary)
    history = copy.deepcopy(prior_summary.get('history'))
    if not isinstance(history, list) or not history:
        history = [_initial_pass_record(prior_summary)]

    prior_results = compiled.get('results') or {}
    new_results = new_summary.get('results') or {}
    merged_results = {}
    for req in manifest.requirements:
        rid = req.req_id
        prev = prior_results.get(rid)
        if rid in selected or not isinstance(prev, dict) or not req.enabled:
            updated = copy.deepcopy(new_results[rid])
            if isinstance(prev, dict) and prev.get('status') != REQ_DISABLED:
                prev_hist = list(prev.get('previous_statuses') or [])
                prev_hist.append({'pass_id': prev.get('pass_id', 'initial'), 'status': prev.get('status')})
                updated['previous_statuses'] = prev_hist
            updated['pass_id'] = (
                rerun_id if rid in selected else prev.get('pass_id', 'initial') if isinstance(prev, dict) else rerun_id
            )
            merged_results[rid] = updated
        else:
            carried = copy.deepcopy(prev)
            carried.setdefault('pass_id', 'initial')
            merged_results[rid] = carried

    judged = {rid: RequirementResult(entry['status'], entry.get('reason')) for rid, entry in merged_results.items()}
    passed_gate = gate(manifest, judged)
    counts = readiness(manifest, judged)
    label = new_summary['label'] if manifest_changed else prior_summary.get('label', new_summary['label'])
    verdict = display_verdict_fn(label, passed_gate, counts)

    coverage = copy.deepcopy(prior_summary.get('suite_coverage') or {})
    for run_name, entry in (new_summary.get('suite_coverage') or {}).items():
        if run_name in coverage and entry.get('suite_status') == REQ_DISABLED:
            continue
        coverage[run_name] = copy.deepcopy(entry)

    failed_reqs = [rid for rid, r in judged.items() if r.status == REQ_FAILED]
    skipped_reqs = [rid for rid, r in judged.items() if r.status == REQ_SKIPPED]
    failed_nodes = sorted(
        {
            node
            for rid, entry in merged_results.items()
            if entry.get('status') == REQ_FAILED
            for node in (entry.get('failed_nodes') or [])
        }
    )

    new_env = (new_summary.get('evidence') or {}).get('test_environment') or {}
    history.append(
        {
            'pass_id': rerun_id,
            'started_at': new_env.get('started_at'),
            'finished_at': new_env.get('finished_at'),
            'manifest_sha256': (new_summary.get('manifest') or {}).get('sha256'),
            'manifest_changed': manifest_changed,
            'nodes': list(nodes_tested),
            'requirements_run': list(selected_req_ids),
            'gate': passed_gate,
            'display_verdict': verdict,
            'readiness': copy.deepcopy(counts),
            'failed_requirements': failed_reqs,
            'suite_runs': copy.deepcopy(new_summary.get('suite_runs') or []),
        }
    )

    if manifest_changed:
        compiled['manifest'] = copy.deepcopy(new_summary['manifest'])
        compiled['label'] = label
        compiled['deviations'] = copy.deepcopy(new_summary['deviations'])
    compiled['gate'] = passed_gate
    compiled['display_verdict'] = verdict
    compiled['interrupted'] = new_summary.get('interrupted', False)
    compiled['readiness'] = counts
    compiled['failed_requirements'] = failed_reqs
    compiled['skipped_requirements'] = skipped_reqs
    compiled['failed_nodes'] = failed_nodes
    compiled['results'] = merged_results
    compiled['suite_coverage'] = coverage
    compiled['suite_runs'] = _merge_suite_runs(
        prior_summary.get('suite_runs') or [],
        new_summary.get('suite_runs') or [],
        rerun_id,
    )
    compiled['history'] = history
    return compiled


def latest_report_dirs(attempt, compiled_summary):
    """Existing absolute suite run directories for the latest pass of each suite."""
    dirs = []
    seen = set()
    for entry in compiled_summary.get('suite_runs') or []:
        if entry.get('installer'):
            continue
        rel = entry.get('run_dir')
        if not rel:
            continue
        full = os.path.normpath(os.path.join(attempt.root, rel))
        if os.path.isdir(full) and full not in seen:
            seen.add(full)
            dirs.append(full)
    return dirs
