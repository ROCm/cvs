'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Steps 3 and 5: generate every suite config the plan needs, then stop if anything is unanswered.

One config file is generated per distinct base config, not per suite, because several suites
read the same shipped config (health_config.json serves RVS, AGFHC, TransferBench and their
installers). Its override file holds the overrides of every planned suite that names it plus
the global entries that fill one of its placeholders, and is written to disk before the
generator runs, so the exact input of every call can be inspected afterwards.
'''

import copy
import json
import os
import re

from cvs.core.acceptance.launcher import run_cvs
from cvs.core.acceptance.manifest import is_pending, resolve_config_file
from cvs.input.generate.suite_config_json import (
    THRESHOLD_SUFFIX,
    GenerationError,
    _parent,
    match_overrides,
    override_key,
    unresolved,
)
from cvs.lib.utils.placeholders import format_path, iter_placeholders

TOKEN_RE = re.compile(r'\{([A-Za-z_][\w-]*)\}')
OVERRIDES_DIR = '_overrides'
GENERATOR_OK = (0, 2)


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
    name in different categories never collide; a site's own config goes under ``site/``.
    """
    shipped_root = resolve_config_file('cvs/input/config_file', '.')
    real, root = os.path.realpath(base), os.path.realpath(shipped_root)
    if os.path.commonpath([real, root]) == root:
        return os.path.relpath(real, root)
    return os.path.join('site', os.path.basename(base))


def _load(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def build_overrides(config, runs, tokens):
    """The override file content for one base config, the skipped globals and the pending values."""
    suite_overrides, pending = {}, []
    for run in runs:
        for key, value in run.inputs.config_overrides.items():
            if key.startswith('_'):
                continue
            if is_pending(value):
                pending.append((run.suite, key, value))
                continue
            suite_overrides[key] = expand_tokens(value, tokens)
    owned = [parts for _, matches, _ in match_overrides(config, suite_overrides) for parts in matches]
    globals_applied, skipped = global_entries(config, tokens, owned)
    return {**globals_applied, **suite_overrides}, skipped, pending


def generate_configs(plan, attempt, facts):
    """Generate one config per distinct base config of ``plan`` and point each run at its config."""
    tokens = resolve_globals(plan.manifest.global_overrides)
    groups = {}
    for run in plan.runs:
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
            overrides, result.skipped_globals, result.pending = build_overrides(_load(base), runs, tokens)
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
        )
        if result.exit_code not in GENERATOR_OK:
            raise GenerateError(
                f'cvs generate suite_config_json failed for {result.config_file} (exit {result.exit_code}); '
                'see its output above'
            )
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
    users = {}
    for config in generated:
        users[config.output] = config.suites
        if config.threshold:
            users[config.threshold] = config.suites
    files = {}
    for path, key, markers in fields:
        files.setdefault(path, []).append((key, markers))
    width = max(len(key) for _, key, _ in fields)
    lines = [f'{len(fields)} unresolved field(s) across {len(files)} generated file(s). No suite has run.', '']
    for path, entries in files.items():
        lines.append(f'  {attempt.relative(path)}  (suite_inputs: {", ".join(users.get(path, []))})')
        lines.extend(f'    {key.ljust(width)}  {markers}' for key, markers in entries)
    lines += [
        '',
        'Answer each one with a config_overrides entry of that suite in the acceptance manifest',
        '(or a global_config_overrides entry). Generated configs are rebuilt on every run, so',
        'editing them is not a fix.',
    ]
    return '\n'.join(lines)
