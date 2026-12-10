'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Before anything is installed or run, find the exact tests each suite run selects.

Each selecting suite is collected whole with its generated config, because parametrized test
names come from the config. The tests its requirements name are then matched exactly against
what was collected (a name selects the test and all its cases, ``name[case]`` one case) and
passed to cvs run by name, in file order, so setup tests still run before the tests that need
them. A name that is not collected stops the run before anything starts.
'''

import os
import re

from cvs.core.acceptance.launcher import capture_cvs, pytest_environment
from cvs.core.acceptance.outcome import matching

COLLECT_OK = (0, 5)
OUTPUT_TAIL_LINES = 15
_NODE_ID_RE = re.compile(r'^\S+?\.py::(.+)$')


class CollectError(Exception):
    """A planned test is not collected, or collection failed; nothing has run."""


class Collected:
    """A run's collected tests, the planned ones missing from them, and the names to run in file order."""

    def __init__(self, run, names):
        self.run = run
        self.names = names
        found = dict.fromkeys(names)
        self.missing = [test for test in run.named_tests if not matching(found, test)]
        self.missing_setup = [test for test in run.setup_tests if not matching(found, test)]
        self.selected = None
        # A whole-suite run runs every collected case, so a named test's case with no result
        # still fails its requirement when another requirement of the run names '*'.
        self.expected_cases = list(names)
        if run.selection is None:
            return
        planned = [t for t in run.selection if not ('[' in t and t.split('[', 1)[0] in run.selection)]
        self.selected = []
        for name in names:
            for test in planned:
                if test not in self.selected and name in matching({name: None}, test):
                    self.selected.append(test)
        self.expected_cases = [name for name in names if any(matching({name: None}, t) for t in planned)]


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
    """Collect every run of ``plan`` that selects or names tests; set its ``selected`` tests and expected cases.

    A run that runs its whole suite is still collected when a requirement names tests, so a
    mistyped name stops the run now rather than after hours. Raise CollectError when collection
    fails or a named test is not collected.
    """
    collected, problems = {}, []
    for run in plan.suites:
        if run.selection is None and not run.named_tests:
            continue
        code, output = capture_cvs(*collect_command(run, attempt, cluster_file), env=pytest_environment())
        if code not in COLLECT_OK:
            tail = '\n'.join(output.strip().splitlines()[-OUTPUT_TAIL_LINES:])
            problems.append(f'{run.name}: collecting its tests failed (exit {code}):\n{tail}')
            continue
        result = Collected(run, parse_collected(output))
        collected[run.name] = result
        run.selected, run.expected_cases = result.selected, result.expected_cases
        if result.missing:
            problems.append(
                f'{run.name}: {", ".join(result.missing)} not collected with {run.inputs.config_file}; '
                'check the test names in guide_requirements'
            )
        if result.missing_setup:
            print(f'  note: {run.name} has no {", ".join(result.missing_setup)}; it runs without it', flush=True)
        if result.selected is not None:
            print(f'Selected {run.name}: {", ".join(result.selected)}', flush=True)
    if problems:
        raise CollectError('\n'.join(problems))
    return collected
