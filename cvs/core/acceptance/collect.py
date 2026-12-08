'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Check, before anything is installed or run, that every selected test exists.

A suite run asks pytest for its tests with ``-k``, which matches names as substrings, so it
can also select a test nobody planned (``test_smoke`` matches ``test_node_smoke_tier1``), and
a mistyped name silently selects nothing. Each selection is therefore collected first, with
the generated config, because parametrized test names come from the config.
'''

import os
import re

from cvs.core.acceptance.launcher import capture_cvs
from cvs.core.acceptance.outcome import matching
from cvs.core.acceptance.plan import selection_argument

# pytest exits 5 when the selection matches nothing; that is reported as missing tests.
COLLECT_OK = (0, 5)
OUTPUT_TAIL_LINES = 15
_NODE_ID_RE = re.compile(r'^\S+\.py::(\S+)$')


class CollectError(Exception):
    """A planned test is not collected, or collection failed; nothing has run."""


class Collected:
    """What a run's selection collects: the planned tests missing from it and the tests nobody planned."""

    def __init__(self, run, names):
        self.run = run
        self.names = names
        found = dict.fromkeys(names)
        self.missing = [test for test in run.tests if not matching(found, test)]
        self.missing_setup = [test for test in run.setup_tests if not matching(found, test)]
        planned = {name for test in run.selection for name in matching(found, test)}
        self.unplanned = [name for name in names if name not in planned]


def collect_command(run, attempt, cluster_file):
    return [
        'run',
        run.suite,
        '--cluster_file',
        os.path.abspath(cluster_file),
        '--config_file',
        run.config.output,
        '--workspace',
        attempt.collect_workspace(run.name),
        selection_argument(run.selection),
        '--collect-only',
        '-q',
        '-p',
        'no:cacheprovider',
        '--no-html',
        '--no-log-file',
    ]


def parse_collected(output):
    """The test names (with parameters) in ``pytest --collect-only -q`` output, in order."""
    names = []
    for line in output.splitlines():
        match = _NODE_ID_RE.match(line.strip())
        if match and match.group(1) not in names:
            names.append(match.group(1))
    return names


def check_selections(plan, attempt, cluster_file):
    """Collect every selecting run of ``plan``; return ``{run name: Collected}`` or raise CollectError."""
    collected, problems = {}, []
    for run in plan.suites:
        if run.selection is None:
            continue
        code, output = capture_cvs(*collect_command(run, attempt, cluster_file))
        if code not in COLLECT_OK:
            tail = '\n'.join(output.strip().splitlines()[-OUTPUT_TAIL_LINES:])
            problems.append(f'{run.name}: collecting its tests failed (exit {code}):\n{tail}')
            continue
        result = Collected(run, parse_collected(output))
        collected[run.name] = result
        if result.missing:
            problems.append(
                f'{run.name}: {", ".join(result.missing)} not collected with {run.inputs.config_file}; '
                'check the test names in guide_requirements'
            )
        if result.missing_setup:
            print(f'  note: {run.name} has no {", ".join(result.missing_setup)}; it runs without it', flush=True)
        print(
            f'Collected {run.name}: {len(result.names)} test(s)'
            + (
                f'; also matched, credited to no requirement: {", ".join(result.unplanned)}' if result.unplanned else ''
            ),
            flush=True,
        )
    if problems:
        raise CollectError('\n'.join(problems))
    return collected
