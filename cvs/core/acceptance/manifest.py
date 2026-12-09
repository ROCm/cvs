'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Load and validate an acceptance manifest (schema 2).

A manifest encodes one acceptance guide: every requirement in guide order with its
``enabled`` flag, the CVS suite and tests that verify each one, and the config each suite
runs against. Everything that would make a result invalid is rejected here, before
anything runs, and every problem is reported at once.
'''

import copy
import hashlib
import json
import os
import re
from importlib import resources

import cvs
from cvs.input.generate.suite_config_json import GenerationError, match_overrides

SCHEMA_VERSION = 2
CUSTOM_PREFIX = 'custom:'
DEFAULT_CONFIG_GEN_DIR = 'acceptance_configs'
WHOLE_SUITE = '*'

KINDS = (
    'Required',
    'Conditional',
    'Alternative',
    'Required (RVG credit)',
    'Required + Record',
    'Alternative + Record',
    'Record',
    'Optional',
)
# Record and Optional requirements are reported but never decide the gate.
NO_GATE_KINDS = ('Record', 'Optional')

TOP_KEYS = (
    'schema_version',
    'guide',
    'config_gen_dir',
    'acceptance_check_list',
    'guide_requirements',
    'bkc',
    'global_config_overrides',
    'suite_inputs',
)
REQUIRED_TOP_KEYS = ('schema_version', 'guide', 'acceptance_check_list', 'guide_requirements', 'suite_inputs')
GUIDE_KEYS = ('title', 'revision', 'source', 'guide_version', 'approved_by', 'requirement_table')
CHECK_KEYS = ('REQ_ID', 'enabled')
REQUIREMENT_KEYS = (
    'category',
    'title',
    'kind',
    'pass_criterion',
    'min_run_time',
    'test_suite_name',
    'tests',
    'test_suites',
    'config_file',
)
REQUIRED_REQUIREMENT_KEYS = ('category', 'title', 'kind', 'pass_criterion', 'test_suite_name', 'tests')
SUITE_INPUT_KEYS = ('config_file', 'config_overrides', 'threshold_overrides')
THRESHOLD_KEY = 'threshold_json'

_PENDING_RE = re.compile(r'\s*<amd-pending\b.*>\s*', re.DOTALL)


class ManifestError(Exception):
    """The manifest cannot be run; ``problems`` lists every reason."""

    def __init__(self, path, problems):
        self.path = path
        self.problems = list(problems)
        super().__init__(
            f'the acceptance manifest {path} is not valid:\n' + '\n'.join(f'  - {p}' for p in self.problems)
        )


def is_pending(value):
    """True for an ``<amd-pending: ...>`` value: one AMD has not supplied yet, so it sets no bar."""
    return isinstance(value, str) and bool(_PENDING_RE.fullmatch(value))


def is_pending_spec(spec):
    """True for a threshold spec AMD has not supplied: a pending value, or a spec holding one."""
    return is_pending(spec) or (isinstance(spec, dict) and any(is_pending(value) for value in spec.values()))


def is_inside_attempt(path):
    """True for a non-empty relative path that cannot climb out of the attempt folder."""
    if not isinstance(path, str) or not path.strip() or os.path.isabs(path):
        return False
    return '..' not in path.replace('\\', '/').split('/')


def strip_comments(node):
    """A copy of ``node`` without ``_`` keys at any level; they are comments."""
    if isinstance(node, dict):
        return {k: strip_comments(v) for k, v in node.items() if not (isinstance(k, str) and k.startswith('_'))}
    if isinstance(node, list):
        return [strip_comments(v) for v in node]
    return node


def shipped_manifest_dir():
    """The folder of canonical manifests in the installed CVS package."""
    return str(resources.files('cvs.input') / 'acceptance_manifest')


def resolve_config_file(value, manifest_dir):
    """The file a manifest ``config_file`` names.

    ``cvs/...`` is read from the installed package, so a manifest behaves the same from a pip
    install as from a source checkout; any other relative path is read from the manifest's
    folder, where a site keeps its own variant configs.
    """
    if os.path.isabs(value):
        return value
    if value.replace('\\', '/').startswith('cvs/'):
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cvs.__file__))), value)
    return os.path.join(manifest_dir, value)


def suite_modules():
    """``{suite name: test module}`` for every suite ``cvs list`` knows."""
    from cvs.cli_plugins.list_plugin import ListPlugin

    return {suite: module for suites in ListPlugin.discover_tests().values() for suite, module in suites.items()}


def known_suites():
    """Every suite name ``cvs list`` knows."""
    return set(suite_modules())


class Requirement:
    """One guide requirement with its place in the check list."""

    def __init__(self, req_id, enabled, reason, block):
        self.req_id = req_id
        self.enabled = enabled
        self.reason = reason
        self.block = block
        self.suite = block.get('test_suite_name')
        self.tests = list(block.get('tests') or [])
        self.kind = block.get('kind')

    @property
    def counts_toward_gate(self):
        return self.enabled and self.kind not in NO_GATE_KINDS

    @property
    def whole_suite(self):
        return self.tests == [WHOLE_SUITE]


class SuiteInput:
    """A suite's config file and the overrides the manifest sets on it."""

    def __init__(self, name, block, manifest_dir):
        self.name = name
        self.manifest_dir = manifest_dir
        self.config_file = block.get('config_file')
        self.config_path = resolve_config_file(self.config_file, manifest_dir) if self.config_file else None
        self.config_overrides = block.get('config_overrides') or {}
        self.threshold_overrides = block.get('threshold_overrides') or {}

    def with_config(self, config_file):
        """The same suite inputs on another config: a requirement that needs its own config keeps the suite's overrides."""
        variant = copy.copy(self)
        variant.config_file = config_file
        variant.config_path = resolve_config_file(config_file, self.manifest_dir)
        return variant


class CanonicalManifest:
    """The shipped manifest a manifest under test is compared with."""

    def __init__(self, path, raw, data):
        self.path = path
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = data


class Manifest:
    """A validated acceptance manifest.

    ``raw`` is the exact bytes read, so the hash and any copy of the file describe what was
    validated, even if the file changes on disk later.
    """

    def __init__(self, path, raw, data, canonical):
        self.path = path
        self.raw = raw
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = data
        self.canonical = canonical
        self.guide = data['guide']
        self.guide_version = self.guide['guide_version']
        self.config_gen_dir = data.get('config_gen_dir') or DEFAULT_CONFIG_GEN_DIR
        self.bkc = strip_comments(data.get('bkc') or {})
        self.global_overrides = strip_comments(data.get('global_config_overrides') or {})
        manifest_dir = os.path.dirname(os.path.abspath(path))
        self.suite_inputs = {
            name: SuiteInput(name, block, manifest_dir)
            for name, block in data['suite_inputs'].items()
            if not name.startswith('_')
        }
        self.requirements = _requirements(data)

    @property
    def is_custom(self):
        return self.guide_version.startswith(CUSTOM_PREFIX)

    @property
    def enabled_requirements(self):
        return [req for req in self.requirements if req.enabled]

    def check_suite_inputs(self, names):
        """Check the config and overrides of every suite in ``names``; raise ManifestError listing each problem."""
        self.check_inputs([(name, self.suite_inputs.get(name)) for name in names])

    def check_inputs(self, entries):
        """Check ``[(suite name, SuiteInput or None)]``; raise ManifestError listing each problem.

        Override keys are matched against the config now, so a mistyped key stops the run
        before fact detection, not after it. Suites sharing a config get one generated file,
        so two of them setting the same field to different values is an error.
        """
        problems, owners = [], {}
        for name, inputs in entries:
            if inputs is None or not inputs.config_file:
                problems.append(f'suite_inputs.{name}: needs a config_file')
                continue
            config = _load_config(inputs, problems)
            if config is None:
                continue
            try:
                planned = match_overrides(config, inputs.config_overrides)
            except GenerationError as exc:
                problems.append(f'suite_inputs.{name}.config_overrides: {exc}')
                continue
            threshold = inputs.config_overrides.get(THRESHOLD_KEY, config.get(THRESHOLD_KEY))
            if inputs.threshold_overrides and not (isinstance(threshold, str) and threshold.strip()):
                problems.append(
                    f'suite_inputs.{name}.threshold_overrides: {inputs.config_file} names no threshold file; '
                    'set its pass criteria through config_overrides instead'
                )
            fields = owners.setdefault(os.path.realpath(inputs.config_path), {})
            for spec, matches, value in planned:
                for parts in matches:
                    if parts in fields and fields[parts][1] != value:
                        other, other_value = fields[parts]
                        problems.append(
                            f'suite_inputs: {other} and {name} share {inputs.config_file} but set {spec} to '
                            f'{json.dumps(other_value)} and {json.dumps(value)}'
                        )
                    fields.setdefault(parts, (name, value))
        if problems:
            raise ManifestError(self.path, problems)


def _requirements(data):
    checks = data['acceptance_check_list']
    blocks = data['guide_requirements']
    listed = []
    for entry in checks:
        req_id = entry['REQ_ID']
        reason = entry.get('_reason') if not entry['enabled'] else None
        listed.append(Requirement(req_id, entry['enabled'], reason, copy.deepcopy(blocks[req_id])))
    seen = {req.req_id for req in listed}
    for req_id, block in blocks.items():
        if req_id not in seen and not req_id.startswith('_'):
            listed.append(Requirement(req_id, False, 'not in acceptance_check_list', copy.deepcopy(block)))
    return listed


def _load_config(inputs, problems):
    path = inputs.config_path
    try:
        with open(path, encoding='utf-8') as handle:
            config = json.load(handle)
    except OSError as exc:
        problems.append(f'suite_inputs.{inputs.name}.config_file: cannot read {path}: {exc.strerror}')
        return None
    except ValueError as exc:
        problems.append(f'suite_inputs.{inputs.name}.config_file: {path} is not valid JSON: {exc}')
        return None
    if not isinstance(config, dict):
        problems.append(f'suite_inputs.{inputs.name}.config_file: {path} does not hold a JSON object')
        return None
    return config


def _unknown(where, block, allowed):
    return [f'{where}: unknown key {key!r}' for key in block if not key.startswith('_') and key not in allowed]


def _check_top(data):
    problems = _unknown('manifest', data, TOP_KEYS)
    problems += [f'manifest: missing {key!r}' for key in REQUIRED_TOP_KEYS if key not in data]
    if problems:
        return problems
    if data['schema_version'] != SCHEMA_VERSION:
        return [f'schema_version {data["schema_version"]!r} is not supported; this CVS reads {SCHEMA_VERSION}']
    guide = data['guide']
    if not isinstance(guide, dict):
        return ['guide: must be an object']
    problems += _unknown('guide', guide, GUIDE_KEYS)
    version = guide.get('guide_version')
    if not isinstance(version, str) or not version.strip():
        problems.append('guide.guide_version: must be a non-empty string')
    if not is_inside_attempt(data.get('config_gen_dir', DEFAULT_CONFIG_GEN_DIR)):
        problems.append('config_gen_dir: must be a relative path inside the attempt folder')
    if not isinstance(data['acceptance_check_list'], list):
        problems.append('acceptance_check_list: must be a list')
    for key in ('guide_requirements', 'suite_inputs', 'bkc', 'global_config_overrides'):
        if key in data and not isinstance(data[key], dict):
            problems.append(f'{key}: must be an object')
    return problems


def _check_requirements(data, suites):
    problems, seen = [], set()
    blocks = data['guide_requirements']
    for index, entry in enumerate(data['acceptance_check_list']):
        where = f'acceptance_check_list[{index}]'
        if not isinstance(entry, dict):
            problems.append(f'{where}: must be an object')
            continue
        problems += _unknown(where, entry, CHECK_KEYS)
        req_id, enabled = entry.get('REQ_ID'), entry.get('enabled')
        if not isinstance(req_id, str) or not req_id:
            problems.append(f'{where}: REQ_ID must be a non-empty string')
            continue
        if not isinstance(enabled, bool):
            problems.append(f'{where}: {req_id} enabled must be true or false')
        if req_id in seen:
            problems.append(f'{where}: {req_id} is listed twice')
        seen.add(req_id)
        block = blocks.get(req_id)
        if not isinstance(block, dict):
            problems.append(f'{where}: {req_id} has no guide_requirements entry')
            continue
        problems += _check_requirement(req_id, block, enabled is True, data['suite_inputs'], suites)
    for req_id, block in blocks.items():
        if req_id in seen or req_id.startswith('_'):
            continue
        if not isinstance(block, dict):
            problems.append(f'guide_requirements.{req_id}: must be an object')
            continue
        problems += _check_requirement(req_id, block, False, data['suite_inputs'], suites)
    return problems


def _check_requirement(req_id, block, enabled, suite_inputs, suites):
    where = f'guide_requirements.{req_id}'
    problems = _unknown(where, block, REQUIREMENT_KEYS)
    missing = [f'{where}: missing {key!r}' for key in REQUIRED_REQUIREMENT_KEYS if key not in block]
    if missing:
        return problems + missing
    if block['kind'] not in KINDS:
        problems.append(f'{where}: kind {block["kind"]!r} is not one of {", ".join(KINDS)}')
    tests = block['tests']
    if not isinstance(tests, list) or not all(isinstance(t, str) and t for t in tests):
        return problems + [f'{where}: tests must be a list of test names']
    if WHOLE_SUITE in tests and len(tests) > 1:
        problems.append(f'{where}: "{WHOLE_SUITE}" (the whole suite) must be the only entry in tests')
    suite = block['test_suite_name']
    if suite is not None and not (isinstance(suite, str) and suite):
        return problems + [f'{where}: test_suite_name must be a suite name or null']
    if not enabled:
        return problems
    if 'test_suites' in block:
        problems.append(f'{where}: test_suites (one requirement verified by several suites) is not supported yet')
    if suite is None:
        problems.append(f'{where}: names no test_suite_name; a requirement with no CVS suite cannot be enabled yet')
        return problems
    if suite not in suites:
        problems.append(f'{where}: suite {suite!r} is unknown to cvs list')
    if not tests:
        problems.append(f'{where}: enabled but names no tests')
    inputs = suite_inputs.get(suite)
    if not isinstance(inputs, dict):
        problems.append(f'{where}: suite {suite} has no suite_inputs entry')
    if 'config_file' in block and not (isinstance(block['config_file'], str) and block['config_file']):
        problems.append(f'{where}: config_file must be a path')
    return problems


def _check_suite_inputs(data):
    problems = []
    for name, block in data['suite_inputs'].items():
        if name.startswith('_'):
            continue
        where = f'suite_inputs.{name}'
        if not isinstance(block, dict):
            problems.append(f'{where}: must be an object')
            continue
        problems += _unknown(where, block, SUITE_INPUT_KEYS)
        if 'config_file' in block and not isinstance(block['config_file'], str):
            problems.append(f'{where}.config_file: must be a path')
        for key in ('config_overrides', 'threshold_overrides'):
            if key in block and not isinstance(block[key], dict):
                problems.append(f'{where}.{key}: must be an object')
        thresholds = block.get('threshold_overrides')
        if isinstance(thresholds, dict):
            for cell, metrics in thresholds.items():
                if not cell.startswith('_') and not isinstance(metrics, dict):
                    problems.append(f'{where}.threshold_overrides.{cell}: must map metrics to threshold specs')
    return problems


def find_canonical(guide_version, manifest_dir=None):
    """The shipped manifest with this ``guide_version``, or None."""
    folder = manifest_dir or shipped_manifest_dir()
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.json'):
            continue
        path = os.path.join(folder, name)
        with open(path, 'rb') as handle:
            raw = handle.read()
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get('guide'), dict):
            if data['guide'].get('guide_version') == guide_version:
                return CanonicalManifest(path, raw, data)
    return None


def load_manifest(path, canonical_dir=None, suites=None):
    """Read, validate and return the manifest at ``path``; raise ManifestError listing every problem.

    ``canonical_dir`` and ``suites`` default to the shipped manifests and the suites ``cvs list``
    knows; tests pass their own.
    """
    try:
        with open(path, 'rb') as handle:
            raw = handle.read()
    except OSError as exc:
        raise ManifestError(path, [f'cannot read it: {exc.strerror}']) from exc
    try:
        data = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ManifestError(path, [f'not valid JSON: {exc}']) from exc
    if not isinstance(data, dict):
        raise ManifestError(path, ['must hold a JSON object'])

    problems = _check_top(data)
    if problems:
        raise ManifestError(path, problems)
    problems = _check_suite_inputs(data) + _check_requirements(data, known_suites() if suites is None else suites)

    canonical = None
    version = data['guide']['guide_version']
    if not version.startswith(CUSTOM_PREFIX):
        canonical = find_canonical(version, canonical_dir)
        if canonical is None:
            problems.append(
                f'guide.guide_version {version!r} matches no shipped canonical manifest; '
                f'a manifest with no AMD guide behind it uses a version starting with {CUSTOM_PREFIX!r}'
            )
    if problems:
        raise ManifestError(path, problems)
    return Manifest(path, raw, data, canonical)
