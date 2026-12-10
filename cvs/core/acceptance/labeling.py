'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Label a run by comparing its manifest with the canonical manifest of the same guide.

The label says what ran, not whether it passed. It is derived mechanically, with no allowlist:
a value the canonical manifest sets is the bar, so differing from it or dropping it changes the
bar; any other override is judged by what it replaces in the shipped config, and filling a
placeholder is an answer a site must give, never a change.
'''

import json
import os

from cvs.core.acceptance.generate import _fillable
from cvs.core.acceptance.manifest import is_pending, is_pending_spec, strip_comments
from cvs.input.generate.suite_config_json import ROOT, GenerationError, _parent, match_overrides, override_entries
from cvs.lib.utils.placeholders import format_path, is_placeholder

AMD_ACCEPTANCE = 'AMD Acceptance'
MODIFIED_ACCEPTANCE = 'Modified Acceptance'
CUSTOMER_ACCEPTANCE = 'Customer Acceptance'
# Signals that change the bar make a run Customer Acceptance; signals that only leave part of
# the guide out make it Modified Acceptance.
BAR_CHANGING = ('changed_mappings', 'bar_changing_overrides', 'threshold_overrides', 'bkc_changes')
NARROWING = ('disabled_requirements', 'swapped_configs')
_MISSING = object()


class Labeling:
    """The label and every difference from the canonical manifest behind it."""

    def __init__(self, label, deviations):
        self.label = label
        self.deviations = deviations

    def describe(self):
        counts = [f'{len(v)} {k.replace("_", " ")}' for k, v in self.deviations.items() if isinstance(v, list) and v]
        return f'{self.label}' + (f' ({", ".join(counts)})' if counts else '')


def _enabled(data):
    return {e['REQ_ID']: e['enabled'] for e in data.get('acceptance_check_list', []) if isinstance(e, dict)}


def _mapping(block):
    return {
        'kind': block.get('kind'),
        'test_suite_name': block.get('test_suite_name'),
        'tests': sorted(block.get('tests') or []),
        'config_file': block.get('config_file'),
    }


def _requirements(manifest, canonical):
    supplied, expected = _enabled(manifest.data), _enabled(canonical)
    blocks = strip_comments(canonical.get('guide_requirements', {}))
    disabled, added, changed = [], [], []
    reasons = {req.req_id: req.reason for req in manifest.requirements}
    for req_id, enabled in expected.items():
        if enabled and not supplied.get(req_id, False):
            reason = reasons.get(req_id) or 'removed from the manifest'
            disabled.append({'REQ_ID': req_id, 'reason': reason})
    for req in manifest.enabled_requirements:
        if not expected.get(req.req_id, False):
            added.append({'REQ_ID': req.req_id, 'title': req.block.get('title')})
            continue
        canonical_map, supplied_map = _mapping(blocks.get(req.req_id, {})), _mapping(strip_comments(req.block))
        for field, value in canonical_map.items():
            if supplied_map[field] != value:
                changed.append(
                    {'REQ_ID': req.req_id, 'field': field, 'canonical': value, 'supplied': supplied_map[field]}
                )
    return disabled, added, changed


def _fields(config, overrides):
    """``{field path: (key, value)}`` as the generator applies ``overrides`` to ``config``.

    The whole map is matched at once, so a dotted key wins over a flat key on the same field,
    exactly as in the generated config. When a key matches nothing (a canonical key on a
    swapped config), the other keys are still matched one by one, dotted keys first so they
    still win, and only that key is compared by its spelling.
    """
    try:
        planned = match_overrides(config, overrides)
    except GenerationError:
        fields = {}
        for key, value in sorted(override_entries(overrides), key=lambda entry: not _is_exact(entry[0])):
            try:
                single = match_overrides(config, {key: value})
            except GenerationError:
                fields[(key,)] = (key, value)
                continue
            for spec, matches, entry_value in single:
                for parts in matches:
                    fields.setdefault(parts, (spec, entry_value))
        return fields
    return {parts: (key, value) for key, matches, value in planned for parts in matches}


def _is_exact(key):
    """True for a key that sets one field: dotted, indexed, or a top-level name written as ``.name``."""
    return key.startswith(ROOT) or '.' in key or '[' in key


def _shipped(config, parts):
    try:
        return _parent(config, parts)[parts[-1]]
    except (KeyError, IndexError, TypeError):
        return _MISSING


def classify_override(canonical_value, supplied, shipped):
    """True when an override changes the bar; False for no change or an answer.

    ``canonical_value`` and ``supplied`` are the canonical and supplied override values, or
    ``_MISSING``; ``shipped`` is what the shipped config holds at that field, or ``_MISSING``.
    """
    canonical_sets = canonical_value is not _MISSING and not is_pending(canonical_value)
    if canonical_sets and is_placeholder(canonical_value):
        return False
    if canonical_sets:
        return supplied is _MISSING or supplied != canonical_value
    if supplied is _MISSING or (shipped is not _MISSING and supplied == shipped):
        return False
    if shipped is _MISSING:
        return True
    return not _fillable(shipped)


def _merged(blocks):
    merged = {}
    for block in blocks:
        merged.update(strip_comments(block or {}))
    return merged


def _merged_thresholds(blocks):
    """Threshold overrides merged cell by metric, as the generator merges them into the threshold copy.

    A pending spec is left out on both sides: the generator writes nothing for it.
    """
    merged = {}
    for block in blocks:
        for cell, metrics in strip_comments(block or {}).items():
            if isinstance(metrics, dict):
                set_now = {metric: spec for metric, spec in metrics.items() if not is_pending_spec(spec)}
                merged.setdefault(cell, {}).update(set_now)
    return {cell: metrics for cell, metrics in merged.items() if metrics}


def _overrides(plan, canonical):
    """Swapped configs, bar-changing overrides and threshold changes.

    Overrides are compared per generated config: every planned suite that names a config writes
    into the same file, so a suite the canonical manifest does not plan can still change a field
    a canonical suite runs with. A config only such added suites use is not compared.
    """
    manifest = plan.manifest
    canonical_inputs = strip_comments(canonical.get('suite_inputs', {}))
    swapped, changing, thresholds = [], [], []
    for suite in dict.fromkeys(run.suite for run in plan.active_runs):
        expected = canonical_inputs.get(suite)
        supplied_file = manifest.suite_inputs[suite].config_file
        if expected is not None and expected.get('config_file') != supplied_file:
            swapped.append({'suite': suite, 'canonical': expected.get('config_file'), 'supplied': supplied_file})
    groups = {}
    for run in plan.active_runs:
        groups.setdefault(os.path.realpath(run.inputs.config_path), []).append(run)
    for path, runs in groups.items():
        suites = list(dict.fromkeys(run.suite for run in runs))
        planned_in_canonical = [suite for suite in suites if suite in canonical_inputs]
        if not planned_in_canonical:
            continue
        with open(path, encoding='utf-8') as handle:
            config = json.load(handle)
        canonical_overrides = _merged(canonical_inputs[s].get('config_overrides') for s in planned_in_canonical)
        supplied_overrides = {
            key: value
            for key, value in _merged(manifest.suite_inputs[s].config_overrides for s in suites).items()
            if not is_pending(value)
        }
        canonical_fields, supplied_fields = _fields(config, canonical_overrides), _fields(config, supplied_overrides)
        where = ', '.join(suites)
        for parts in list(canonical_fields) + [p for p in supplied_fields if p not in canonical_fields]:
            canonical_key, canonical_value = canonical_fields.get(parts, (None, _MISSING))
            supplied_key, supplied = supplied_fields.get(parts, (None, _MISSING))
            shipped = _shipped(config, parts)
            if classify_override(canonical_value, supplied, shipped):
                changing.append(
                    {
                        'suite': where,
                        'key': supplied_key or canonical_key or format_path(parts),
                        'canonical': None if canonical_value is _MISSING else canonical_value,
                        'supplied': None if supplied is _MISSING else supplied,
                        'shipped': None if shipped is _MISSING else shipped,
                    }
                )
        thresholds.extend(
            _threshold_changes(
                where,
                _merged_thresholds(canonical_inputs[s].get('threshold_overrides') for s in planned_in_canonical),
                _merged_thresholds(manifest.suite_inputs[s].threshold_overrides for s in suites),
            )
        )
    return swapped, changing, thresholds


def _threshold_changes(suite, canonical, supplied):
    changes = []
    for cell in list(canonical) + [c for c in supplied if c not in canonical]:
        expected, given = canonical.get(cell, {}), supplied.get(cell, {})
        for metric in list(expected) + [m for m in given if m not in expected]:
            canonical_spec, supplied_spec = expected.get(metric, _MISSING), given.get(metric, _MISSING)
            if canonical_spec != supplied_spec:
                changes.append(
                    {
                        'suite': suite,
                        'cell': cell,
                        'metric': metric,
                        'canonical': None if canonical_spec is _MISSING else canonical_spec,
                        'supplied': None if supplied_spec is _MISSING else supplied_spec,
                    }
                )
    return changes


def _bkc_changes(manifest, canonical):
    expected = strip_comments(canonical.get('bkc') or {})
    supplied = manifest.bkc
    return [
        {'field': field, 'canonical': expected.get(field), 'supplied': supplied.get(field)}
        for field in list(expected) + [f for f in supplied if f not in expected]
        if expected.get(field) != supplied.get(field)
    ]


def label_plan(plan):
    """The Labeling of ``plan``'s manifest against its canonical manifest."""
    manifest = plan.manifest
    if manifest.is_custom or manifest.canonical is None:
        return Labeling(CUSTOMER_ACCEPTANCE, {'no_canonical_baseline': True})
    canonical = manifest.canonical.data
    disabled, added, changed = _requirements(manifest, canonical)
    swapped, changing, thresholds = _overrides(plan, canonical)
    deviations = {
        'disabled_requirements': disabled,
        'changed_mappings': changed,
        'swapped_configs': swapped,
        'bar_changing_overrides': changing,
        'threshold_overrides': thresholds,
        'bkc_changes': _bkc_changes(manifest, canonical),
        'additional_requirements': added,
    }
    if any(deviations[key] for key in BAR_CHANGING):
        label = CUSTOMER_ACCEPTANCE
    elif any(deviations[key] for key in NARROWING):
        label = MODIFIED_ACCEPTANCE
    else:
        label = AMD_ACCEPTANCE
    return Labeling(label, deviations)
