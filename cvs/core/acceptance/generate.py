'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Steps 3 to 5: generate every suite config the plan needs, apply the BKC and threshold
overrides, then stop if anything is unanswered.

One config file is generated per distinct base config, not per suite, because several suites
read the same shipped config (health_config.json serves RVS, AGFHC, TransferBench and their
installers). Its override file holds the overrides of every planned suite that names it plus
the global entries that fill one of its placeholders, and is written to disk before the
generator runs, so the exact input of every call can be inspected afterwards.
'''

import copy
import hashlib
import json
import os
import re

from cvs.core.acceptance.launcher import generator_environment, run_cvs
from cvs.core.acceptance.manifest import is_pending, is_pending_spec, resolve_config_file
from cvs.input.generate.suite_config_json import (
    THRESHOLD_KEY,
    THRESHOLD_SUFFIX,
    GenerationError,
    _parent,
    match_overrides,
    override_key,
    parse_key,
    resolve_path,
    unresolved,
)
from cvs.lib.utils.placeholders import format_path, is_placeholder, iter_placeholders

TOKEN_RE = re.compile(r'\{([A-Za-z_][\w-]*)\}')
OVERRIDES_DIR = '_overrides'
GENERATOR_OK = (0, 2)

# Where each BKC value is the expected value: (bkc field, suite, config key). The tests then
# hold every node to the BKC, not only to the reference node.
BKC_FIELDS = (
    ('rocm_version', 'host_configs_cvs', 'host.rocm_version'),
    ('rocm_version', 'preflight_checks', 'preflight.node_check.expected_rocm_version'),
    ('sbios', 'host_configs_cvs', 'host.bios_version'),
    ('gpu_firmware', 'host_configs_cvs', 'host.fw_dict'),
    ('kernel_parameters', 'host_configs_cvs', 'host.kernel_params.required'),
    ('kernel_parameters_optional', 'host_configs_cvs', 'host.kernel_params.optional'),
    ('kernel_parameters_intel', 'host_configs_cvs', 'host.kernel_params.required_intel'),
)


class GenerateError(Exception):
    """A config could not be generated; nothing has run."""


class GeneratedConfig:
    """One generated config and everything that went into it."""

    def __init__(self, config_file, base, output, override_file, suites):
        self.config_file = config_file
        self.base = base
        self.output = output
        self.override_file = override_file
        self.suites = suites
        self.skipped_globals = []
        self.pending = []
        self.pending_thresholds = []
        self.bkc_notes = []
        self.exit_code = None

    @property
    def threshold(self):
        """The threshold copy the generator writes beside the config, if the config names one."""
        stem = os.path.splitext(self.output)[0]
        path = stem + THRESHOLD_SUFFIX
        return path if os.path.isfile(path) else None


def expand_tokens(value, tokens):
    """``value`` with every ``{name}`` defined in ``tokens`` replaced; other braces stay for run time."""
    if isinstance(value, str):
        return TOKEN_RE.sub(lambda m: str(tokens[m.group(1)]) if m.group(1) in tokens else m.group(0), value)
    if isinstance(value, list):
        return [expand_tokens(v, tokens) for v in value]
    if isinstance(value, dict):
        return {k: expand_tokens(v, tokens) for k, v in value.items()}
    return value


def resolve_globals(global_overrides):
    """The global entries with their own ``{name}`` references expanded; a cycle is an error."""
    resolved = copy.deepcopy(global_overrides)
    for _ in range(len(resolved) + 1):
        expanded = {key: expand_tokens(value, resolved) for key, value in resolved.items()}
        if expanded == resolved:
            break
        resolved = expanded
    # Once expansion settles, a value can only still name an entry if the entries refer to
    # each other in a loop.
    loops = sorted(k for k, v in resolved.items() if set(TOKEN_RE.findall(json.dumps(v))) & set(resolved))
    if loops:
        raise GenerateError(f'global_config_overrides refer to each other in a loop: {", ".join(loops)}')
    return resolved


def _fillable(value):
    """A field a global entry may fill: one still holding a placeholder or a ``{token}``, never an object."""
    if isinstance(value, dict):
        return False
    if isinstance(value, str):
        return bool(next(iter_placeholders(value), None)) or bool(TOKEN_RE.search(value))
    return bool(next(iter_placeholders(value), None))


def _within(parts, owned):
    return any(parts[: len(other)] == other or other[: len(parts)] == parts for other in owned)


def global_entries(config, global_overrides, owned):
    """``({override key: value}, [(global key, path skipped)])`` for the global entries that apply to ``config``.

    A global entry fills only fields that ship as placeholders or with a ``{token}``; a field with
    a concrete value, including ``""``, is someone's deliberate choice and is skipped and listed.
    Fields a suite override sets (``owned``) are the suite's. An entry that matches nothing in
    this config does not apply to it.
    """
    entries, skipped = {}, []
    for key, value in global_overrides.items():
        if is_pending(value):
            continue
        try:
            planned = match_overrides(config, {key: value})
        except GenerationError:
            continue
        for _, matches, entry_value in planned:
            for parts in matches:
                if _within(parts, owned):
                    continue
                if _fillable(_parent(config, parts)[parts[-1]]):
                    entries[override_key(config, parts)] = entry_value
                else:
                    skipped.append((key, format_path(parts)))
    return entries, skipped


def config_location(base):
    """Where a base config's generated copy goes, relative to the config folder.

    A shipped config keeps its path under cvs/input/config_file, so two configs of the same
    name in different categories never collide. A site's own config goes under ``site/``, in a
    folder named after its full path for the same reason.
    """
    shipped_root = resolve_config_file('cvs/input/config_file', '.')
    real, root = os.path.realpath(base), os.path.realpath(shipped_root)
    if os.path.commonpath([real, root]) == root:
        return os.path.relpath(real, root)
    folder = hashlib.sha256(real.encode('utf-8')).hexdigest()[:8]
    return os.path.join('site', folder, os.path.basename(base))


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def bkc_pending(bkc):
    """The BKC fields AMD has not supplied yet; nothing is compared with them."""
    return sorted(field for field, value in bkc.items() if is_pending(value))


def bkc_overrides(bkc, suite, config):
    """``({key: value}, [note])``: the BKC values written into ``suite``'s config as expected values.

    A pending value writes nothing, so the test keeps comparing nodes with the reference
    node. A field this CVS's config does not have yet is noted and the value only recorded.
    """
    entries, notes = {}, []
    for field, target, key in BKC_FIELDS:
        if target != suite or field not in bkc or is_pending(bkc[field]):
            continue
        value = bkc[field]
        if field == 'gpu_firmware':
            if not isinstance(value, dict):
                notes.append(f'bkc.{field} must map firmware ids to versions; not written')
                continue
            items = {f'{key}.{fw_id}': version for fw_id, version in value.items()}
        else:
            items = {key: value}
        for item_key, item_value in items.items():
            if resolve_path(config, parse_key(item_key)) is None:
                notes.append(f'bkc.{field}: {suite} has no field {item_key} in this CVS; recorded only')
            else:
                entries[item_key] = item_value
    return entries, notes


def _owned(config, overrides):
    return [parts for _, matches, _ in match_overrides(config, overrides) for parts in matches]


def build_overrides(config, runs, tokens, bkc):
    """The override file for one base config: ``(overrides, skipped globals, pending values, BKC notes)``."""
    suite_overrides, pending, bkc_entries, notes = {}, [], {}, []
    for run in runs:
        for key, value in run.inputs.config_overrides.items():
            if key.startswith('_'):
                continue
            value = expand_tokens(value, tokens)
            if is_pending(value):
                pending.append((run.suite, key, value))
                continue
            suite_overrides[key] = value
        entries, run_notes = bkc_overrides(bkc, run.suite, config)
        bkc_entries.update(entries)
        notes.extend(run_notes)
    owned = _owned(config, suite_overrides)
    bkc_owned = _owned(config, bkc_entries)
    clashes = sorted(format_path(parts) for parts in bkc_owned if _within(parts, owned))
    if clashes:
        raise GenerateError(
            f'config_overrides set {", ".join(clashes)}, which the bkc block sets; a BKC value is policy, '
            'so change it in bkc (a deviation) or drop the override'
        )
    globals_applied, skipped = global_entries(config, tokens, owned + bkc_owned)
    return {**globals_applied, **suite_overrides, **bkc_entries}, skipped, pending, notes


def apply_threshold_overrides(result, runs):
    """Merge the planned suites' threshold_overrides into the threshold copy beside ``result``'s config.

    A pending spec writes nothing, so the shipped threshold stays; it is listed in
    ``result.pending_thresholds``.
    """
    merged, owner = {}, {}
    for run in runs:
        for cell, metrics in run.inputs.threshold_overrides.items():
            if cell.startswith('_'):
                continue
            if not isinstance(metrics, dict):
                raise GenerateError(f'suite_inputs.{run.suite}.threshold_overrides.{cell} must map metrics to specs')
            for metric, spec in metrics.items():
                if is_pending_spec(spec):
                    result.pending_thresholds.append((run.suite, cell, metric, spec))
                    print(
                        f'  note: suite_inputs.{run.suite} threshold_overrides {cell} {metric} is pending; '
                        'the shipped threshold is used until it is set',
                        flush=True,
                    )
                    continue
                other = owner.get((cell, metric))
                if other and merged[cell][metric] != spec:
                    raise GenerateError(
                        f'{other} and {run.suite} share {result.config_file} but set threshold {cell} {metric} '
                        f'to {json.dumps(merged[cell][metric])} and {json.dumps(spec)}'
                    )
                owner[(cell, metric)] = run.suite
                merged.setdefault(cell, {})[metric] = spec
    if not merged:
        return
    path = result.threshold
    if path is None:
        name = _load(result.output).get(THRESHOLD_KEY)
        if isinstance(name, str) and name.strip() and not is_placeholder(name):
            raise GenerateError(f'{result.config_file}: the threshold file {name} was not copied beside the config')
        return
    thresholds = _load(path)
    if not isinstance(thresholds, dict):
        raise GenerateError(f'{os.path.basename(path)} does not hold a JSON object')
    unknown = sorted(cell for cell in merged if cell not in thresholds)
    if unknown:
        known = ', '.join(sorted(c for c in thresholds if not c.startswith('_')))
        raise GenerateError(
            f'threshold_overrides name cells not in {os.path.basename(path)}: {", ".join(unknown)}; '
            f'its cells are: {known}'
        )
    for cell, metrics in merged.items():
        if not isinstance(thresholds[cell], dict):
            raise GenerateError(f'{os.path.basename(path)} cell {cell} is not an object of metrics')
        thresholds[cell].update(metrics)
    _write_json(path, thresholds)


def generate_configs(plan, attempt, facts):
    """Generate one config per distinct base config of ``plan`` and point each run at its config."""
    tokens = resolve_globals(plan.manifest.global_overrides)
    groups = {}
    for run in plan.active_runs:
        groups.setdefault(os.path.realpath(run.inputs.config_path), []).append(run)

    generated = []
    for base, runs in groups.items():
        location = config_location(base)
        result = GeneratedConfig(
            runs[0].inputs.config_file,
            base,
            os.path.join(attempt.config_gen_dir, location),
            os.path.join(attempt.config_gen_dir, OVERRIDES_DIR, location),
            [run.suite for run in runs],
        )
        try:
            overrides, result.skipped_globals, result.pending, result.bkc_notes = build_overrides(
                _load(base), runs, tokens, plan.manifest.bkc
            )
        except GenerationError as exc:
            raise GenerateError(f'overrides for {result.config_file} ({", ".join(result.suites)}): {exc}') from exc
        _write_json(result.override_file, overrides)
        for suite, key, value in result.pending:
            print(
                f'  note: suite_inputs.{suite} {key} is {value}; the shipped value is used until it is set', flush=True
            )
        os.makedirs(os.path.dirname(result.output), exist_ok=True)
        print(f'Generating {attempt.relative(result.output)} for {", ".join(result.suites)}', flush=True)
        result.exit_code = run_cvs(
            'generate',
            'suite_config_json',
            '--base_json',
            base,
            '--detected_config',
            facts.path,
            '--override_config',
            result.override_file,
            '--output',
            result.output,
            env=generator_environment(),
        )
        if result.exit_code not in GENERATOR_OK:
            raise GenerateError(
                f'cvs generate suite_config_json failed for {result.config_file} (exit {result.exit_code}); '
                'see its output above'
            )
        apply_threshold_overrides(result, runs)
        for run in runs:
            run.config = result
        generated.append(result)
    return generated


def unresolved_fields(generated):
    """``[(file, override key, markers)]`` for every placeholder left in a generated config or threshold file."""
    fields = []
    for config in generated:
        for path in (config.output, config.threshold):
            if path:
                fields.extend(unresolved(path, _load(path)))
    return fields


def format_unresolved(fields, generated, attempt):
    """The message the run stops with: every unanswered field, by file, and how to answer it."""
    users, thresholds = {}, set()
    for config in generated:
        users[config.output] = config.suites
        if config.threshold:
            users[config.threshold] = config.suites
            thresholds.add(config.threshold)
    files = {}
    for path, key, markers in fields:
        files.setdefault(path, []).append((key, markers))
    width = max(len(key) for _, key, _ in fields)
    lines = [f'{len(fields)} unresolved field(s) across {len(files)} generated file(s). No suite has run.', '']
    for path, entries in files.items():
        kind = 'threshold_overrides' if path in thresholds else 'config_overrides'
        lines.append(f'  {attempt.relative(path)}  ({kind} of {", ".join(users.get(path, []))})')
        lines.extend(f'    {key.ljust(width)}  {markers}' for key, markers in entries)
    lines += [
        '',
        'Answer each one in the acceptance manifest, in the suite_inputs field named beside its file',
        '(config fields can also take a global_config_overrides entry; threshold fields are keyed by',
        'cell, then metric). Generated configs are rebuilt on every run, so editing them is not a fix.',
    ]
    return '\n'.join(lines)
