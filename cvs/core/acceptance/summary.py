'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Write acceptance_compliance_summary.json: one result per requirement, and what they came from.

The summary is the machine-readable record of an attempt, the file CI and audit tooling
read. Every path in it is relative to the attempt folder, so the folder can be moved or
archived as a whole.
'''

import json
import os
import tempfile

from cvs.core.acceptance import PREVIEW
from cvs.core.acceptance.attempt import MANIFEST_COPY, umask
from cvs.core.acceptance.generate import bkc_pending
from cvs.core.acceptance.outcome import (
    REQ_DISABLED,
    REQ_FAILED,
    REQ_NOT_RUN,
    REQ_SKIPPED,
    gate,
    readiness,
)
from cvs.core.acceptance.resume import extract_failed_nodes

SCHEMA_VERSION = 1


def display_verdict(label, passed_gate, counts):
    """The one string every rendering shows, so the label is never read without the gate."""
    enabled = counts['requirements_enabled']
    if passed_gate:
        return f'{label} — PASSED ({counts["requirements_passed"]} of {enabled} requirements)'
    failed, skipped, not_run = (counts[f'requirements_{s}'] for s in ('failed', 'skipped', 'not_run'))
    if failed and not skipped and not not_run:
        return f'{label} — FAILED ({failed} of {enabled} requirements failed)'
    parts = [f'{n} {word}' for n, word in ((failed, 'failed'), (skipped, 'skipped'), (not_run, 'not run')) if n]
    if not parts:
        return f'{label} — FAILED (no enabled requirement counts toward the gate)'
    return f'{label} — FAILED ({", ".join(parts)}, of {enabled} requirements)'


def _relative(attempt, path):
    return attempt.relative(path) if path else None


def _result(req, result, record, attempt):
    entry = dict(req.block)
    entry['enabled'] = req.enabled
    entry['status'] = result.status
    if result.status == REQ_DISABLED:
        entry.update(reason=result.reason or 'no reason given', verdict=None, test_results=None, bundle=None)
        return entry
    entry['reason'] = result.reason
    entry['verdict'] = result.verdict
    entry['failed_nodes'] = (
        extract_failed_nodes(record.run_dir) if result.status == REQ_FAILED and record and record.run_dir else []
    )
    entry['test_results'] = result.test_results
    entry['failure_messages'] = result.failure_messages
    entry['skip_reasons'] = result.skip_reasons
    entry['run_time_s'] = round(result.run_time, 1)
    entry['bundle'] = _relative(attempt, record.bundle) if record else None
    return entry


def _suite_coverage(plan, judgement, records, attempt):
    """One entry per suite run, keyed by run name, and one per suite that only disabled requirements name."""
    coverage, first_run = {}, {}
    for run in plan.suites:
        first_run.setdefault(run.suite, run.name)
        record, cases = records.get(run.name), judgement.cases.get(run.name)
        counts = None
        if cases is not None:
            counts = {'passed': 0, 'failed': 0, 'error': 0, 'skipped': 0}
            for case in cases.values():
                counts[case.outcome] += 1
        coverage[run.name] = {
            'suite': run.suite,
            'config': run.inputs.config_file,
            'suite_status': judgement.outcomes.get(run.name, REQ_NOT_RUN),
            'tests': counts,
            'bundle': _relative(attempt, record.bundle) if record else None,
            'requirements': {req.req_id: judgement.results[req.req_id].status for req in run.requirements},
        }
    for req in plan.manifest.requirements:
        if req.enabled or not req.suite:
            continue
        inputs = plan.manifest.suite_inputs.get(req.suite)
        config = req.block.get('config_file') or (inputs.config_file if inputs else None)
        same_config = next(
            (r.name for r in plan.suites if r.suite == req.suite and r.inputs.config_file == config), None
        )
        entry = coverage.setdefault(
            same_config or first_run.get(req.suite, req.suite),
            {
                'suite': req.suite,
                'config': None,
                'suite_status': REQ_DISABLED,
                'tests': None,
                'bundle': None,
                'requirements': {},
            },
        )
        entry['requirements'][req.req_id] = REQ_DISABLED
    return coverage


def _deviations(plan, judgement, generated, labeling):
    manifest = plan.manifest
    narrowing = {entry['REQ_ID'] for entry in labeling.deviations.get('disabled_requirements', [])}
    disabled = [
        {
            'REQ_ID': req.req_id,
            'reason': judgement.results[req.req_id].reason or 'no reason given',
            'canonical_enabled': None if manifest.canonical is None else req.req_id in narrowing,
        }
        for req in manifest.requirements
        if not req.enabled
    ]
    listed = {req.req_id for req in manifest.requirements}
    disabled += [
        {'REQ_ID': entry['REQ_ID'], 'reason': entry['reason'], 'canonical_enabled': True}
        for entry in labeling.deviations.get('disabled_requirements', [])
        if entry['REQ_ID'] not in listed
    ]
    skipped = []
    for req in manifest.requirements:
        for test, reason in judgement.results[req.req_id].skip_reasons.items():
            skipped.append({'REQ_ID': req.req_id, 'suite': req.suite, 'test': test, 'reason': reason})
    pending = [{'where': f'bkc.{field}', 'value': manifest.bkc[field]} for field in bkc_pending(manifest.bkc)]
    for config in generated:
        for suite, key, value in config.pending:
            pending.append({'where': f'suite_inputs.{suite}.config_overrides.{key}', 'value': value})
        for suite, cell, metric, spec in config.pending_thresholds:
            pending.append({'where': f'suite_inputs.{suite}.threshold_overrides.{cell}.{metric}', 'value': spec})
    deviations = {'disabled_requirements': disabled, 'skipped_tests': skipped, 'amd_pending': pending}
    deviations.update({k: v for k, v in labeling.deviations.items() if k != 'disabled_requirements'})
    return deviations


def _suite_runs(execution, attempt):
    runs = []
    for order, record in enumerate(execution.records, 1):
        run = record.run
        runs.append(
            {
                'order': order,
                'suite': run.suite,
                'name': run.name,
                'installer': run.installer,
                'tests': None if run.installer else run.tests,
                'setup_tests': [] if run.installer else run.setup_tests,
                'selected': run.selected,
                'status': record.status,
                'reason': record.reason,
                'exit_code': record.exit_code,
                'step': record.step,
                'started_at': record.started_at,
                'finished_at': record.finished_at,
                'config': _relative(attempt, run.config.output) if run.config else None,
                'requirements': [req.req_id for req in run.requirements],
                'run_dir': _relative(attempt, record.run_dir),
                'junit': _relative(attempt, record.junit),
                'bundle': _relative(attempt, record.bundle),
            }
        )
    return runs


def build_summary(plan, attempt, facts, generated, execution, judgement, labeling, evidence=None):
    """The summary document of one attempt."""
    manifest = plan.manifest
    label = labeling.label
    records = {record.run.name: record for record in execution.records}
    passed_gate = gate(manifest, judgement.results)
    counts = readiness(manifest, judgement.results)
    canonical = manifest.canonical
    results = {}
    for req in manifest.requirements:
        run = plan.run_of(req)
        record = records.get(run.name) if run else None
        results[req.req_id] = _result(req, judgement.results[req.req_id], record, attempt)
    top_failed_nodes = sorted(
        {
            node
            for entry in results.values()
            if entry.get('status') == REQ_FAILED
            for node in (entry.get('failed_nodes') or [])
        }
    )
    return {
        'schema_version': SCHEMA_VERSION,
        'preview': PREVIEW,
        'manifest': {
            'file': os.path.abspath(manifest.path),
            'copy': attempt.relative(os.path.join(attempt.path, MANIFEST_COPY)),
            'sha256': manifest.sha256,
            'canonical': {'file': canonical.path, 'sha256': canonical.sha256} if canonical else None,
        },
        'guide': manifest.guide,
        'accept_run_dir': getattr(attempt, 'root', attempt.path),
        'label': label,
        'gate': passed_gate,
        'display_verdict': display_verdict(label, passed_gate, counts),
        'interrupted': execution.interrupted,
        'readiness': counts,
        'failed_requirements': [rid for rid, r in judgement.results.items() if r.status == REQ_FAILED],
        'skipped_requirements': [rid for rid, r in judgement.results.items() if r.status == REQ_SKIPPED],
        'failed_nodes': top_failed_nodes,
        'results': results,
        'suite_coverage': _suite_coverage(plan, judgement, records, attempt),
        'deviations': _deviations(plan, judgement, generated, labeling),
        'detected_config_provenance': dict(facts.provenance, copy=_relative(attempt, facts.path)),
        'generated_configs': [
            {
                'config_file': config.config_file,
                'output': _relative(attempt, config.output),
                'override_file': _relative(attempt, config.override_file),
                'suites': config.suites,
                'globals_skipped': [{'key': key, 'field': field} for key, field in config.skipped_globals],
            }
            for config in generated
        ],
        'suite_runs': _suite_runs(execution, attempt),
        'evidence': evidence or {},
    }


def write_summary(path, summary):
    """Write ``summary`` to ``path`` atomically, so a reader never sees half a file.

    The temporary file is private, so it is given the mode a new file gets from the umask
    before it takes the summary's name; others sharing the workspace can then read it.
    """
    folder = os.path.dirname(path)
    handle = tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=folder, suffix='.tmp', delete=False)
    try:
        with handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
        os.chmod(handle.name, 0o666 & ~umask())
        os.replace(handle.name, path)
    finally:
        if os.path.exists(handle.name):
            os.unlink(handle.name)
