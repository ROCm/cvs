#!/usr/bin/env python3
'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

cvs generate suite_config_json: resolve the placeholders of one suite config.

The base config is a shipped suite config, or a copy of one. Its placeholders are filled
from two sources: an override file the operator writes, and the facts file written by
``cvs generate detected_config_json``. An override is applied first and may replace any
value, because the operator chose it for this config; a detected fact only ever fills a
placeholder, so a reading from one node never replaces a value somebody set on purpose.
What neither source answers stays in the output and is listed with its path, which is
also a valid override key. The exit code tells a caller "written, nothing left" (0),
"written, placeholders left" (2) and "could not run, nothing written" (1) apart.
'''

import argparse
import contextlib
import copy
import json
import os
import re
import stat
import sys
import tempfile
from importlib import resources

from cvs.cli_plugins.generate_plugin import GeneratorPlugin
from cvs.input.generate.detected_config_json import DetectionError, check_output_path, read_json_object
from cvs.lib.detected_config_template import fact_key
from cvs.lib.utils.config_loader import _find_packaged_threshold
from cvs.lib.utils.placeholders import PLACEHOLDER_RE, ListIndex, format_path, is_placeholder, iter_placeholders

EXIT_ERROR = 1
EXIT_UNRESOLVED = 2
THRESHOLD_KEY = 'threshold_json'
THRESHOLD_SUFFIX = '_threshold.json'
ROOT = '.'

_SEGMENT_RE = re.compile(r'([^\[\]]+)((?:\[\d+\])*)')
_INDEX_RE = re.compile(r'\[(\d+)\]')


class GenerationError(Exception):
    """A problem with the inputs or the output that stops generation; nothing is written."""


class Result:
    """What one generation did, for the console summary and the exit code."""

    def __init__(self, base_json, output):
        self.base_json = base_json
        self.output = output
        self.overrides = []
        self.filled = []
        self.threshold = None
        self.unresolved = []


class _ArgumentParser(argparse.ArgumentParser):
    """Exit status 2 means "written, placeholders left", so a usage error exits 1 instead of argparse's 2."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f'{self.prog}: error: {message}\n')


def installed_input_dir():
    """The ``cvs/input`` folder of the installed package, which holds the shipped configs."""
    return os.path.realpath(str(resources.files('cvs.input')))


def shipped_input_dir(path):
    """The CVS input tree that ``path`` lies in, or None.

    That is the installed package's ``cvs/input``, or the ``cvs/input`` folder of a CVS source
    checkout. A run from a clone usually names the clone's own shipped configs, while the
    package installed from it is a separate copy, so guarding only the installed tree would
    leave the clone's configs open to an in-place rewrite.
    """
    absolute = os.path.abspath(path)
    # A write replaces the name in its folder, so a symlink inside the tree that points out
    # of it is checked as well as the file it points to.
    entry = os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute))
    for target in (entry, os.path.realpath(absolute)):
        root = _input_tree_of(target)
        if root:
            return root
    return None


def _input_tree_of(target):
    installed = installed_input_dir()
    if os.path.commonpath([installed, target]) == installed:
        return installed
    folder = os.path.dirname(target)
    while True:
        if (
            os.path.basename(folder) == 'input'
            and os.path.basename(os.path.dirname(folder)) == 'cvs'
            and os.path.isdir(os.path.join(folder, 'config_file'))
        ):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent


def check_not_shipped(path):
    """Refuse to write inside a CVS input tree, so the shipped configs stay as shipped."""
    root = shipped_input_dir(path)
    if root:
        raise GenerationError(
            f'{path} is inside the CVS input tree that holds the shipped configs ({root}); '
            'pass --output with a path outside it'
        )


def load_object(path, what):
    """The JSON object in ``path`` and its raw bytes; a missing, unreadable or non-object file stops generation."""
    try:
        return read_json_object(path, what)
    except DetectionError as exc:
        raise GenerationError(str(exc)) from exc


def parse_key(spec):
    """Split a dotted override key into names and list indices: ``a.b[1]`` gives ``['a', 'b', 1]``.

    A leading ``.`` anchors the key at the top of the config and is dropped (``.model`` is
    the top-level ``model``). Names stay separate even where a config key itself holds a
    dot; ``resolve_path`` joins them back when the config has such a key.
    """
    tokens = []
    for segment in spec[len(ROOT) :].split('.') if spec.startswith(ROOT) else spec.split('.'):
        match = _SEGMENT_RE.fullmatch(segment)
        if not match:
            raise GenerationError(f'override key {spec!r} is not a valid path')
        tokens.append(match.group(1))
        try:
            tokens.extend(ListIndex(index) for index in _INDEX_RE.findall(match.group(2)))
        except ValueError as exc:
            raise GenerationError(f'override key {spec!r} has a list index that is too long') from exc
    return tokens


def resolve_path(node, tokens, parts=()):
    """The parts of the one field ``tokens`` names under ``node``, or None when it names nothing.

    Consecutive names are first tried as one dotted key, longest first, because some configs
    use keys with dots in them (Aorta's ``"profiling.active"``). ``_`` keys are documentation
    and never match.
    """
    if not tokens:
        return parts
    head = tokens[0]
    if isinstance(head, int):
        if isinstance(node, list) and head < len(node):
            return resolve_path(node[head], tokens[1:], parts + (head,))
        return None
    if not isinstance(node, dict):
        return None
    names = 1
    while names < len(tokens) and isinstance(tokens[names], str):
        names += 1
    for end in range(names, 0, -1):
        key = '.'.join(tokens[:end])
        if key in node and not key.startswith('_'):
            found = resolve_path(node[key], tokens[end:], parts + (key,))
            if found is not None:
                return found
    return None


def find_key(node, name, parts=()):
    """The parts of every field called ``name`` under ``node``, at any depth, in document order."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and key.startswith('_'):
                continue
            if key == name:
                found.append(parts + (key,))
            found.extend(find_key(value, name, parts + (key,)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(find_key(value, name, parts + (ListIndex(index),)))
    return found


def override_entries(overrides, prefix=''):
    """Yield ``(key, value)`` for every setting in an override file, reading nested objects as dotted keys.

    ``{"server_params": {"model": "x"}}`` gives ``("server_params.model", "x")``, so a fragment
    copied from a config means the same as its dotted path. ``_`` keys document the file.
    """
    for key, value in overrides.items():
        if key.startswith('_'):
            continue
        spec = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict):
            # An empty object reads as "set nothing"; more likely the operator meant to clear
            # a block, which overrides cannot do, so say so instead of ignoring it.
            if not value:
                raise GenerationError(f'override {spec!r} is an empty object, which sets nothing')
            yield from override_entries(value, spec)
        else:
            yield spec, value


def match_overrides(config, overrides):
    """Return ``[(key, [parts, ...], value)]`` for every override, in the order they are applied.

    A key without dots or ``[n]`` is flat and sets every field with that name; any other key,
    including a top-level name written as ``.name``, sets exactly one field. Every key must
    match something: the file is written for this config, so a key that matches nothing is a
    typo that would leave the real field unset. A field named by both a flat and a dotted key
    takes the dotted key's value, the more specific one. A field set by two dotted keys, or a
    field inside another field an override sets, is an error, because the result would depend
    on the order of the file.

    A flat key that matches an object in one place and a value in another is an error too.
    Such a name means different things in the two places (ATOM's top-level ``model`` block and
    ``server_params.model``), so one answer would overwrite the other.
    """
    flat, exact, owner = [], [], {}
    for spec, value in override_entries(overrides):
        if spec.startswith(ROOT) or '.' in spec or '[' in spec:
            parts = resolve_path(config, parse_key(spec))
            if parts is None:
                raise GenerationError(f'override {spec!r} matches no field in the base config')
            if parts in owner:
                raise GenerationError(f'overrides {owner[parts]!r} and {spec!r} both set {format_path(parts)}')
            owner[parts] = spec
            exact.append((spec, [parts], value))
        else:
            matches = find_key(config, spec)
            if not matches:
                raise GenerationError(f'override {spec!r} matches no field in the base config')
            if len({isinstance(_parent(config, parts)[parts[-1]], dict) for parts in matches}) > 1:
                raise GenerationError(
                    f'override {spec!r} matches both an object and a value '
                    f'({", ".join(format_path(parts) for parts in matches)}); use a dotted key '
                    f"(or '{ROOT}{spec}' for the top-level one) to set only the field you mean"
                )
            flat.append((spec, matches, value))
    flat = [(spec, [parts for parts in matches if parts not in owner], value) for spec, matches, value in flat]
    planned = [entry for entry in flat if entry[1]] + exact
    _check_no_overlap(planned)
    return planned


def _check_no_overlap(planned):
    owner = {parts: spec for spec, matches, _ in planned for parts in matches}
    for parts, spec in owner.items():
        for cut in range(1, len(parts)):
            if parts[:cut] in owner:
                outer = owner[parts[:cut]]
                raise GenerationError(
                    f'overrides {outer!r} and {spec!r} overlap: {format_path(parts)} is inside {format_path(parts[:cut])}'
                )


def _is_glued(text, match):
    before, after = text[: match.start()], text[match.end() :]
    return bool(before and not before[-1].isspace()) or bool(after and not after[0].isspace())


def substitute(current, value):
    """The new value of a field holding ``current`` once it is answered with ``value``.

    A marker glued to other text is spliced, because that text is part of the answer:
    ``<changeme>/bin`` becomes ``/opt/rocm/bin``. A marker separated from the rest by
    whitespace replaces the whole value, because the rest is only a hint: ``eno0 <changeme>``
    becomes ``enp49s0``, not ``eno0 enp49s0``. A value with several markers is replaced whole,
    since one answer cannot serve two markers (Megatron's ``<changeme>:<changeme>`` volume), and
    so is a value that is not text.
    """
    if isinstance(current, str) and isinstance(value, str):
        markers = list(PLACEHOLDER_RE.finditer(current))
        if len(markers) == 1 and _is_glued(current, markers[0]):
            marker = markers[0]
            return current[: marker.start()] + value + current[marker.end() :]
    return copy.deepcopy(value)


def _parent(config, parts):
    node = config
    for part in parts[:-1]:
        node = node[part]
    return node


def apply_overrides(config, planned):
    """Apply the matched overrides to ``config`` in place; ``null`` deletes the key."""
    for spec, matches, value in planned:
        for parts in matches:
            parent, key = _parent(config, parts), parts[-1]
            if value is None:
                # Deleting from the middle of a list would renumber every later element, so
                # paths printed earlier would point at the wrong ones.
                if isinstance(key, int):
                    raise GenerationError(
                        f'override {spec!r} is null on the list element {format_path(parts)}; '
                        'override the whole list instead'
                    )
                del parent[key]
            else:
                parent[key] = substitute(parent[key], value)


def fact_table(detected):
    """The facts of a detected-config file by key: ``os_version``, ``rvs.path``, ``fw_dict.CP_MEC1``.

    ``_`` blocks are skipped: ``_provenance``, ``_unavailable`` and ``_read_errors`` describe
    the file, and ``_measured_only`` holds expected-value readings, which must never be written
    into a config or the reference node would set the bar every node is held to. A nested
    block is flattened to the dotted keys ``fact_key`` returns.
    """
    table = {}
    for key, value in detected.items():
        if key.startswith('_'):
            continue
        if isinstance(value, dict):
            for inner, fact in fact_table(value).items():
                table[f'{key}.{inner}'] = fact
        elif value is not None:
            table[key] = value
    return table


def _is_key(parts, text):
    return bool(parts) and isinstance(parts[-1], str) and parts[-1] == text


def apply_facts(config, facts):
    """Fill every placeholder a detected fact answers; return ``[(parts, fact key)]`` for each field filled.

    Facts reach placeholders only. They are matched with the rule the detection template was
    built with (``fact_key``), so the field a fact was detected for is the field it fills.

    A list fact is the whole list the node reports (``nic_link_interfaces``), so it answers
    a list only while every element is still a placeholder; a list holding a value someone
    set, by hand or by an indexed override, stays for a human. A value with several markers
    stays too: one fact cannot answer two of them, which takes an override.
    """
    filled, replaced = [], set()
    names = set(facts)
    for parts, text in list(iter_placeholders(config)):
        # A placeholder in a key is not a value to fill, and a list already replaced as a
        # whole no longer holds the elements found before it was replaced.
        if _is_key(parts, text) or any(parts[:cut] in replaced for cut in range(1, len(parts))):
            continue
        key = fact_key('.'.join(part for part in parts if isinstance(part, str)), names)
        if key not in facts or len(PLACEHOLDER_RE.findall(text)) > 1:
            continue
        fact = facts[key]
        if isinstance(parts[-1], ListIndex) and isinstance(fact, list):
            items = _parent(config, parts)
            if not all(is_placeholder(item) for item in items):
                continue
            parts = parts[:-1]
            replaced.add(parts)
            _parent(config, parts)[parts[-1]] = copy.deepcopy(fact)
        else:
            parent = _parent(config, parts)
            parent[parts[-1]] = substitute(parent[parts[-1]], fact)
        filled.append((parts, key))
    return filled


def carry_threshold(config, base_json, output):
    """Point ``config`` at a copy of its threshold file next to the output; return ``(source, copy)``.

    The copy is named ``<output stem>_threshold.json``, so a config and its thresholds travel
    together and two generated configs never share, or patch, one threshold file. A relative
    name is read from the base config's folder, as every suite reads it, and like the suites
    the generator falls back to the shipped threshold file of that name, so a config copied
    away from its folder still carries its thresholds. Returns None when the config names no
    threshold file, or still holds a placeholder there, which is then reported with the other
    unresolved fields.
    """
    name = config.get(THRESHOLD_KEY)
    if not isinstance(name, str) or not name.strip() or is_placeholder(name):
        return None
    name = name.strip()
    source = name if os.path.isabs(name) else os.path.join(os.path.dirname(os.path.abspath(base_json)), name)
    if not os.path.isfile(source):
        packaged = _find_packaged_threshold(os.path.basename(name))
        if packaged is None:
            raise GenerationError(f'{THRESHOLD_KEY} {name!r} not found: {source}')
        source = str(packaged)
    stem = os.path.splitext(os.path.basename(output))[0]
    destination = os.path.join(os.path.dirname(os.path.abspath(output)), stem + THRESHOLD_SUFFIX)
    config[THRESHOLD_KEY] = os.path.basename(destination)
    return source, destination


def override_key(document, parts):
    """The path of ``parts`` written as an override key that sets exactly that field.

    That is the run-time guard's path, except for a top-level field whose name also occurs
    deeper in the document: as a bare name it would be a flat key matching every one, so it
    is anchored with a leading ``.``.
    """
    path = format_path(parts)
    if len(parts) == 1 and isinstance(parts[0], str) and len(find_key(document, parts[0])) > 1:
        return ROOT + path
    return path


def unresolved(path, document):
    """``[(file, override key, markers)]`` for every placeholder left in ``document``."""
    return [
        (path, override_key(document, parts), ' '.join(match.group(0) for match in PLACEHOLDER_RE.finditer(text)))
        for parts, text in iter_placeholders(document)
    ]


def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _mode_for(path, default):
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        return default


def write_outputs(files):
    """Write every ``(path, bytes)`` pair, or leave every target as it was.

    Each file is staged beside its target first. An existing target is moved aside before
    the staged file takes its name, and moved back if a later step fails, so a failure never
    leaves a new config beside an old threshold file, or the other way round.
    """
    for path, _ in files:
        if os.path.isdir(path):
            raise GenerationError(f'cannot write {path}: it is a folder')
    default = 0o666 & ~_umask()
    staged, published = [], []
    try:
        for path, data in files:
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
            fd, temp = tempfile.mkstemp(dir=directory, prefix=f'.{os.path.basename(path)}.', suffix='.tmp')
            staged.append((temp, path))
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
            # mkstemp makes the file private to the owner. A new file gets the mode a plain
            # write would give it, and an existing one keeps its own, so a private config stays private.
            os.chmod(temp, _mode_for(path, default))
        for temp, path in staged:
            backup = None
            if os.path.lexists(path):
                backup = f'{temp}.old'
                os.replace(path, backup)
            published.append((path, backup))
            os.replace(temp, path)
    except OSError as exc:
        _roll_back(staged, published)
        raise GenerationError(f'cannot write {exc.filename or path}: {exc.strerror}') from exc
    for _, backup in published:
        if backup:
            with contextlib.suppress(OSError):
                os.remove(backup)


def _roll_back(staged, published):
    for path, backup in reversed(published):
        with contextlib.suppress(OSError):
            if backup:
                os.replace(backup, path)
            elif os.path.lexists(path):
                os.remove(path)
    for temp, _ in staged:
        with contextlib.suppress(OSError):
            if os.path.lexists(temp):
                os.remove(temp)


def generate_suite_config(base_json, detected_config=None, override_config=None, output=None):
    """Resolve ``base_json`` into ``output`` (default: ``base_json`` itself) and return a ``Result``.

    Every check runs before anything is written, so a GenerationError leaves no file behind.
    """
    if not detected_config and not override_config:
        raise GenerationError(
            'give --detected_config, --override_config or both; with neither there is nothing to apply'
        )
    output = output or base_json
    check_not_shipped(output)
    try:
        check_output_path(output, detected_config, override_config)
    except DetectionError as exc:
        raise GenerationError(str(exc)) from exc

    config, _ = load_object(base_json, 'Base config')
    overrides = load_object(override_config, 'Override file')[0] if override_config else {}
    detected = load_object(detected_config, 'Detected config')[0] if detected_config else {}

    result = Result(base_json, output)
    planned = match_overrides(config, overrides)
    apply_overrides(config, planned)
    result.overrides = [(spec, matches) for spec, matches, _ in planned]
    result.filled = apply_facts(config, fact_table(detected))

    files = []
    threshold = carry_threshold(config, base_json, output)
    if threshold:
        source, destination = threshold
        try:
            check_output_path(destination, base_json, detected_config, override_config)
            check_output_path(output, source)
        except DetectionError as exc:
            raise GenerationError(str(exc)) from exc
        thresholds, raw = load_object(source, 'Threshold file')
        result.threshold = threshold
        result.unresolved.extend(unresolved(destination, thresholds))
        # Re-running in place points the config at its own copy, so there is nothing to copy.
        # A link to the source is still replaced, or editing the copy would edit the source.
        same_entry = os.path.normpath(os.path.abspath(source)) == os.path.normpath(destination)
        if not same_entry or os.path.islink(destination):
            files.append((destination, raw))
    result.unresolved[:0] = unresolved(output, config)
    files.append((output, (json.dumps(config, indent=4, ensure_ascii=False) + '\n').encode('utf-8')))
    write_outputs(files)
    return result


def print_summary(result):
    print(f'Wrote {result.output} from {result.base_json}')
    override_fields = sum(len(matches) for _, matches in result.overrides)
    print(f'  overrides: {override_fields} fields  detected facts: {len(result.filled)} fields')
    for spec, matches in result.overrides:
        if len(matches) > 1:
            print(f'  {spec} set {len(matches)} fields: {", ".join(format_path(parts) for parts in matches)}')
    if result.threshold:
        print(f'  thresholds: {result.threshold[1]} (copied from {result.threshold[0]})')
    if not result.unresolved:
        return
    count = len(result.unresolved)
    fields = 'field still holds' if count == 1 else 'fields still hold'
    print(f'Unresolved: {count} {fields} a placeholder:')
    width = max(len(path) for _, path, _ in result.unresolved)
    current = None
    for file, path, markers in result.unresolved:
        if file != current:
            current = file
            # Override keys address the config, not its threshold file, so that one is fixed at its source.
            if result.threshold and file == result.threshold[1]:
                print(f'  {file}  (fix these in {result.threshold[0]})')
            else:
                print(f'  {file}  (answer each in --override_config)')
        print(f'    {path:<{width}}  {markers}')


class SuiteConfigJsonGenerator(GeneratorPlugin):
    """Generator plugin that resolves one suite config from detected facts and an override file."""

    def get_name(self):
        return 'suite_config_json'

    def get_cli_status(self):
        return 'beta'

    def get_description(self):
        return "Fill one suite config's placeholders from detected facts and an override file"

    def get_parser(self):
        parser = _ArgumentParser(
            description=self.get_description(),
            epilog='Exit status: 0 written with nothing left to fill, 2 written with placeholders left '
            '(each is listed), 1 nothing written.',
        )
        parser.add_argument(
            '--base_json',
            required=True,
            help='The suite config to resolve, for example a shipped config under cvs/input/config_file',
        )
        parser.add_argument(
            '--detected_config',
            help='Facts file from cvs generate detected_config_json; its facts fill placeholders only',
        )
        parser.add_argument(
            '--override_config',
            help='Your values, applied before the detected facts. A key without dots sets every field of '
            'that name; a dotted key (container.image, volumes[1]), a nested object, or a top-level name '
            'with a leading dot (.model) sets one field. An override may replace a value that is already '
            'set, null deletes a key, a list replaces the whole list, and a key that matches no field is '
            'an error',
        )
        parser.add_argument(
            '-o',
            '--output',
            help='Where to write the result (default: rewrite --base_json in place; never inside the '
            'CVS input tree that holds the shipped configs). A threshold file the config names is copied beside it as '
            f'<output stem>{THRESHOLD_SUFFIX}',
        )
        return parser

    def generate(self, args):
        try:
            result = generate_suite_config(args.base_json, args.detected_config, args.override_config, args.output)
        except GenerationError as exc:
            print(f'ERROR: {exc}', file=sys.stderr)
            sys.exit(EXIT_ERROR)
        print_summary(result)
        if result.unresolved:
            sys.exit(EXIT_UNRESOLVED)


def main():
    generator = SuiteConfigJsonGenerator()
    generator.generate(generator.get_parser().parse_args())


if __name__ == '__main__':
    main()
