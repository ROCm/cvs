'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Persistent environment check (test_host_persistent_env).

Source files are parsed, never sourced. A directory source means its ``*.sh`` files.
The last definition of a name wins.
'''

import re
import shlex

from cvs.core.scheduler import is_managed_compute
from cvs.lib.platform.host_readiness_base import HostReadinessCheck, new_found, parse_markers

# Names with these prefixes are compared across nodes even when the config does not list them.
DRIFT_PREFIXES = ('HIP_', 'HSA_', 'ROCM_', 'MIOPEN_')

_ASSIGN_RE = re.compile(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$')
_LINE_RE = re.compile(r'^(.*?):(\d+):(.*)$')
_SESSION_RE = re.compile(r'^(.*?):(set|unset):(.*)$')


def _without_unquoted_comment(raw):
    '''Drop a ``#`` comment that sits outside quotes. A ``#`` inside quotes is part of the value.'''
    quote = ''
    for index, char in enumerate(raw):
        if char in '"\'' and not quote:
            quote = char
        elif char == quote:
            quote = ''
        elif char == '#' and not quote and index > 0 and raw[index - 1].isspace():
            return raw[:index]
    return raw


def parse_env_value(raw):
    '''Return ``(value, dynamic)``. A dynamic value expands ``$`` or backticks, so it cannot be read statically.'''
    raw = _without_unquoted_comment(raw.strip()).strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in '"\'':
        inner = raw[1:-1]
        return inner, raw[0] == '"' and ('$' in inner or '`' in inner)
    return raw, '$' in raw or '`' in raw


def parse_env_definitions(markers):
    '''Return ``{name: [definition, ...]}`` in file order; a definition is ``{value, dynamic, source, line}``.'''
    definitions = {}
    for entry in markers.get('ENV_LINE', []):
        located = _LINE_RE.match(entry)
        if not located:
            continue
        assignment = _ASSIGN_RE.match(located.group(3))
        if not assignment:
            continue
        value, dynamic = parse_env_value(assignment.group(2))
        definitions.setdefault(assignment.group(1), []).append(
            {'value': value, 'dynamic': dynamic, 'source': located.group(1), 'line': int(located.group(2))}
        )
    return definitions


def parse_session(markers):
    '''Return ``{name: (state, value)}`` from the session probe, with state ``set`` or ``unset``.'''
    sessions = {}
    for entry in markers.get('ENV_SESSION', []):
        match = _SESSION_RE.match(entry)
        if match:
            sessions[match.group(1)] = (match.group(2), match.group(3))
    return sessions


def _where(definition):
    return f'{definition["source"]}:{definition["line"]}'


class PersistentEnvCheck(HostReadinessCheck):
    label = 'Host Persistent Environment'

    def __init__(self, orch, settings):
        super().__init__(orch, settings)
        self.required = dict(settings.required)
        self.optional = dict(settings.optional)
        self.sources = list(settings.sources)
        self.check_session = settings.check_session
        self.managed = is_managed_compute()
        self.container = getattr(getattr(orch, 'config', None), 'orchestrator', None) == 'container'
        self.container_outputs = {}

    def _name_pattern(self):
        alternatives = [f'{prefix}[A-Za-z0-9_]*' for prefix in DRIFT_PREFIXES] + sorted(
            {*self.required, *self.optional}
        )
        return shlex.quote(f'^[[:space:]]*(export[[:space:]]+)?({"|".join(alternatives)})[[:space:]]*=')

    def session_command(self):
        parts = []
        for name in sorted(self.required):
            parts.append(
                f'if printenv {name} >/dev/null 2>&1; then echo "ENV_SESSION={name}:set:$(printenv {name})"; '
                f'else echo "ENV_SESSION={name}:unset:"; fi'
            )
        return '; '.join(parts)

    def build_command(self):
        pattern = self._name_pattern()
        parts = []
        for source in self.sources:
            quoted = shlex.quote(source)
            parts.append(
                f'if [ -d {quoted} ]; then grep -Hn -E {pattern} {quoted}/*.sh 2>/dev/null | sed "s/^/ENV_LINE=/"; '
                f'elif [ -f {quoted} ]; then grep -Hn -E {pattern} {quoted} 2>/dev/null | sed "s/^/ENV_LINE=/"; '
                f'else echo "ENV_SOURCE_MISSING={source}"; fi'
            )
        if self.check_session and not self.managed:
            parts.append(self.session_command())
        return '; '.join(parts)

    def collect(self):
        outputs = super().collect()
        self.container_outputs = {}
        if self.check_session and self.container:
            self.container_outputs = self.orch.exec(self.session_command(), timeout=60, print_console=False)
        return outputs

    def _check_file(self, definitions, found, wanted, optional=False):
        '''Compare the sources with ``wanted``; an optional name only ever produces warnings.'''
        gaps = found['warnings'] if optional else found['mismatches']
        noun = 'Optional environment variable' if optional else 'Environment variable'
        sources_text = ', '.join(self.sources)
        for name, expected in sorted(wanted.items()):
            entries = definitions.get(name, [])
            if not entries:
                gaps.append(f'{noun} {name} is not set in {sources_text} (expected {expected})')
                continue
            last = entries[-1]
            if last['dynamic']:
                found['warnings'].append(
                    f'{noun} {name} expands a shell variable or command in {_where(last)}; '
                    'its value cannot be read statically'
                )
                continue
            static = [entry for entry in entries if not entry['dynamic']]
            distinct = []
            for entry in static:
                if entry['value'] not in [seen['value'] for seen in distinct]:
                    distinct.append(entry)
            if len(distinct) > 1:
                shown = ', '.join(f'{entry["value"]} ({_where(entry)})' for entry in distinct)
                gaps.append(f'{noun} {name} is defined with different values: {shown}')
            elif last['value'] != expected:
                gaps.append(f'{noun} {name} is {last["value"]} in {_where(last)}, expected {expected}')

    def _check_session(self, markers, definitions, found):
        if self.managed:
            found['details']['session_check'] = (
                'skipped under SPUR/Slurm: the job step does not go through pam_env, so it would compare the '
                'launching shell'
            )
            return
        sessions = parse_session(markers)
        for name, expected in sorted(self.required.items()):
            if name not in sessions:
                continue
            state, value = sessions[name]
            if state == 'set':
                if value != expected:
                    found['mismatches'].append(
                        f'Environment variable {name} is {value} in an SSH session, expected {expected}; '
                        'something overrides the persistent value'
                    )
            elif definitions.get(name):
                found['warnings'].append(
                    f'Environment variable {name} is set in {_where(definitions[name][-1])} '
                    'but not visible to an SSH session; check that pam_env reads it'
                )

    def _check_container(self, node, found):
        output = self.container_outputs.get(node)
        if output is None:
            return
        sessions = parse_session(parse_markers(output))
        for name, expected in sorted(self.required.items()):
            state, value = sessions.get(name, ('unset', ''))
            if state == 'unset' or value != expected:
                shown = value if state == 'set' else 'unset'
                found['mismatches'].append(
                    f'Environment variable {name} is {shown} inside the container, expected {expected}'
                )

    def _tracked(self, name):
        # DRIFT_PREFIXES is a tuple: str.startswith matches any one of its prefixes.
        return name in self.required or name in self.optional or name.startswith(DRIFT_PREFIXES)

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        for source in markers.get('ENV_SOURCE_MISSING', []):
            found['warnings'].append(f'Environment source {source} does not exist')
        definitions = parse_env_definitions(markers)

        self._check_file(definitions, found, self.required)
        self._check_file(definitions, found, self.optional, optional=True)
        if self.check_session:
            self._check_session(markers, definitions, found)
            self._check_container(node, found)

        effective = {name: entries[-1]['value'] for name, entries in definitions.items() if self._tracked(name)}
        found['details']['environment'] = effective
        found['signature'] = {f'Environment variable {name}': value for name, value in effective.items()}
        return found
