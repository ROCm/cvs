'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Shared behavior of the host readiness checks run by host_configs_cvs.

Every check sends one probe per node through ``orch.all.exec``. The probe prints
``KEY=value`` marker lines, and the check turns each node's output into
``{status, errors, warnings, details}``. Three kinds of finding exist:

- a mismatch: a setting differs from the config. ``on_mismatch`` decides whether it
  fails the node or is recorded as a warning.
- an error: the node could not be read (missing tool, refused ``sudo -n``,
  unreachable, probe timed out). It fails the node in either mode.
- a warning: informational.
'''

import re

from cvs.lib import globals
from cvs.lib.preflight.base import PreflightCheck
from cvs.lib.preflight.host_readiness_drift import DRIFT_FAIL, DRIFT_OFF, DRIFT_WARN, group_drift
from cvs.parsers.schemas import HOST_READINESS_SECTION_MODELS, ValidationError, validation_problem_lines

log = globals.log

ON_MISMATCH_FAIL = 'fail'
ON_MISMATCH_WARN = 'warn'
STATUS_PASS = 'PASS'
STATUS_FAIL = 'FAIL'
UNREACHABLE_TOKENS = ('ABORT: Host Unreachable', 'Host Unreachable Error')
TIMEOUT_TOKENS = ('ABORT: Timeout Error',)

_MARKER_RE = re.compile(r'^([A-Z][A-Z0-9_]*)=(.*)$')


def parse_markers(output):
    '''Return ``{KEY: [value, ...]}`` for every ``KEY=value`` line, in output order.'''
    markers = {}
    for line in str(output or '').splitlines():
        match = _MARKER_RE.match(line.rstrip('\r'))
        if match:
            markers.setdefault(match.group(1), []).append(match.group(2))
    return markers


def first_marker(markers, key, default=None):
    values = markers.get(key)
    return values[0] if values else default


def is_unreachable(output):
    text = str(output or '')
    return any(token in text for token in UNREACHABLE_TOKENS)


def is_timed_out(output):
    '''True when the orchestrator cut the probe short; any output it returned is partial.'''
    text = str(output or '')
    return any(token in text for token in TIMEOUT_TOKENS)


def new_found():
    return {'mismatches': [], 'errors': [], 'warnings': [], 'details': {}, 'signature': None}


def node_result(found, on_mismatch, drift_messages=(), drift=DRIFT_WARN):
    '''Apply ``on_mismatch`` and ``drift`` to one node's findings.'''
    errors = list(found['errors'])
    warnings = list(found['warnings'])
    if on_mismatch == ON_MISMATCH_WARN:
        warnings.extend(found['mismatches'])
    else:
        errors.extend(found['mismatches'])
    if drift == DRIFT_FAIL:
        errors.extend(drift_messages)
    elif drift == DRIFT_WARN:
        warnings.extend(drift_messages)
    return {
        'status': STATUS_FAIL if errors else STATUS_PASS,
        'errors': errors,
        'warnings': warnings,
        'details': dict(found['details']),
    }


def section_settings(config_dict, section):
    '''Validate ``host_readiness.<section>`` and return ``(settings, skip_reason)``.

    A missing ``host_readiness`` key, a missing section, or ``enabled: false`` gives
    ``(None, reason)``. A key that is present but not an object, ``null`` included, and a
    malformed section raise ``ValueError`` naming the bad key, so a config mistake is
    never mistaken for a section left out on purpose.
    '''
    config_dict = config_dict or {}
    if 'host_readiness' not in config_dict:
        return None, 'host_readiness is not configured'
    readiness = config_dict['host_readiness']
    if not isinstance(readiness, dict):
        raise ValueError('host_readiness must be an object')
    if section not in readiness:
        return None, f'host_readiness.{section} is not configured'
    raw = readiness[section]
    if not isinstance(raw, dict):
        raise ValueError(f'host_readiness.{section} must be an object')
    try:
        settings = HOST_READINESS_SECTION_MODELS[section].model_validate(raw)
    except ValidationError as exc:
        problems = '; '.join(validation_problem_lines(exc))
        raise ValueError(f'Invalid host_readiness.{section}: {problems}') from None
    if not settings.enabled:
        return None, f'host_readiness.{section} is disabled'
    return settings, ''


def unknown_sections(config_dict):
    '''Names under ``host_readiness`` that are not one of the six sections.'''
    readiness = (config_dict or {}).get('host_readiness')
    if not isinstance(readiness, dict):
        return []
    return sorted(set(readiness) - set(HOST_READINESS_SECTION_MODELS))


def count_summary(results):
    '''Return ``(passed, total, with_warnings)`` for one check's node results.'''
    total = len(results)
    passed = sum(1 for result in results.values() if result['status'] == STATUS_PASS)
    warned = sum(1 for result in results.values() if result['status'] == STATUS_PASS and result['warnings'])
    return passed, total, warned


class HostReadinessCheck(PreflightCheck):
    '''One probe per node, one result per node.

    Subclasses set ``label`` and implement ``build_command`` and ``evaluate_node``.
    A check that compares nodes with their peers also sets ``found['signature']`` to
    ``{field: value}`` and names the group of each node through ``group_of``.
    '''

    label = 'Host readiness'
    probe_timeout = 120
    drift_tolerances = {}

    def __init__(self, orch, on_mismatch=ON_MISMATCH_FAIL, drift=DRIFT_OFF, group_of=None, config_dict=None):
        super().__init__(orch, config_dict)
        self.on_mismatch = on_mismatch
        self.drift = drift
        self.group_of = group_of or (lambda node, product_name: None)

    def build_command(self):
        raise NotImplementedError

    def evaluate_node(self, node, output):
        raise NotImplementedError

    def collect(self):
        return self.orch.all.exec(self.build_command(), timeout=self.probe_timeout, print_console=False)

    def finish(self, results):
        '''Hook run after the results are final, for example to export files.'''

    def unreachable(self, node):
        found = new_found()
        found['errors'].append(f'Node {node} is unreachable')
        return found

    def timed_out(self, node):
        found = new_found()
        found['errors'].append(f'Node {node} probe timed out after {self.probe_timeout}s; its output is incomplete')
        return found

    def drift_findings(self, founds):
        '''Return ``{node: [message, ...]}``, and put a note on nodes whose group was too small to compare.'''
        groups = {}
        for node, found in founds.items():
            if found['signature'] is None:
                continue
            product = found['details'].get('product_name')
            groups.setdefault(self.group_of(node, product), {})[node] = found['signature']
        messages = {}
        for label, signatures in groups.items():
            scope = 'in the cluster' if label is None else f'in profile {label}'
            group_messages, note = group_drift(signatures, scope, self.drift_tolerances)
            messages.update(group_messages)
            if note:
                for node in signatures:
                    founds[node]['details']['drift'] = note
        return messages

    def run(self):
        outputs = self.collect()
        founds = {}
        for node, output in outputs.items():
            if is_unreachable(output):
                founds[node] = self.unreachable(node)
            elif is_timed_out(output):
                founds[node] = self.timed_out(node)
            else:
                founds[node] = self.evaluate_node(node, output)
        drift_messages = self.drift_findings(founds) if self.drift != DRIFT_OFF else {}
        self.results = {
            node: node_result(found, self.on_mismatch, drift_messages.get(node, ()), self.drift)
            for node, found in founds.items()
        }
        self.finish(self.results)
        return self.results
