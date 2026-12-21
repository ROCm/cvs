'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The execution plan: which suites cvs accept runs, in which order, for which requirements.

The operator never lists suites. An enabled requirement turns its suite on; each suite runs
once, at the position of its first enabled requirement in the check list, so a guide's
prerequisites and health checks run before burn-in and multi-node work, and it runs the
union of the tests its enabled requirements name. A requirement that names its own config
adds a run of the suite with that config. A suite with no enabled requirement does not run.
The installers the planned suites need run first.
'''

import functools
import os

from cvs.cli_plugins.run_plugin import resolve_test_function_name, resolve_test_function_names
from cvs.core.acceptance.installers import installers_for, installers_for_plan
from cvs.core.acceptance.manifest import WHOLE_SUITE, ManifestError, suite_modules

# Tests a suite needs around the ones it is asked for: setup (containers, firewall, host and
# network inventory, version checks) and the report built from the run. They run whenever the
# suite runs a selection, and are recorded with the suite but credited to no requirement.
_RCCL_SETUP = ('test_collect_hostinfo', 'test_collect_networkinfo', 'test_disable_firewall', 'test_print_env_once')
SETUP_TESTS = {
    'preflight_checks': ('test_generate_preflight_report',),
    'csp_qual_agfhc': ('test_version_check',),
    'rccl_perf': _RCCL_SETUP + ('test_gen_graph',),
    'rccl_regression': _RCCL_SETUP + ('test_gen_graph',),
    'rccl_pairwise': ('test_collect_hostinfo', 'test_collect_networkinfo', 'test_gen_graph'),
    'ib_perf_bw_test': (
        'test_launch_containers',
        'test_build_ib_bw_perf_chart',
        'test_build_ib_lat_perf_chart',
        'test_teardown_containers',
    ),
}
# Tests that read the results another test publishes, so selecting one brings in the other.
PREREQUISITES = {
    'preflight_checks': {'test_node_smoke_tier2': ('test_node_smoke_tier1',)},
}
# Training, inference and benchmark suites launch a workload once and check it in later tests,
# so a partial selection would only skip those checks; they always run whole.
WHOLE_SUITE_PACKAGES = ('cvs.tests.training.', 'cvs.tests.inference.', 'cvs.tests.benchmark.')


@functools.lru_cache(maxsize=None)
def runs_whole(suite):
    """True for a suite whose tests depend on a workload run earlier in the same suite."""
    return suite_modules().get(suite, '').startswith(WHOLE_SUITE_PACKAGES)


def resolved_tests(req):
    """The requirement's test names as cvs run resolves them, so legacy names still match."""
    return [test if test == WHOLE_SUITE else resolve_test_function_name(test) for test in req.tests]


class SuiteRun:
    """One ``cvs run`` of the plan.

    ``name`` labels the run's JUnit file and workspace: the suite name, or for a second config
    of the same suite ``<suite>__<config stem>``.
    """

    def __init__(self, suite, inputs, requirements=(), installer=False, skipped=False, name=None):
        self.name = name or suite
        self.suite = suite
        self.inputs = inputs
        self.requirements = list(requirements)
        self.installer = installer
        self.skipped = skipped
        self.config = None
        self.selected = None
        self.expected_cases = None

    @property
    def installers(self):
        return () if self.installer else installers_for(self.suite)

    @property
    def named_tests(self):
        """Every test the requirements of this run name, resolved, each once; checked even when the suite runs whole."""
        names = []
        for req in self.requirements:
            names.extend(test for test in resolved_tests(req) if test != WHOLE_SUITE and test not in names)
        return names

    @property
    def tests(self):
        """The tests this run selects for its requirements, in the order first named; None for the whole suite."""
        if self.installer or runs_whole(self.suite) or any(req.whole_suite for req in self.requirements):
            return None
        return self.named_tests

    @property
    def setup_tests(self):
        """The setup, report and prerequisite tests this run adds to its selection; none for a whole-suite run."""
        tests = self.tests
        if tests is None:
            return []
        needed = list(SETUP_TESTS.get(self.suite, ()))
        for test in tests:
            needed.extend(PREREQUISITES.get(self.suite, {}).get(test, ()))
        extra = []
        for test in needed:
            if test not in tests and test not in extra:
                extra.append(test)
        return extra

    @property
    def selection(self):
        """Every test this run needs, with the companion tests cvs run adds; None for the whole suite."""
        tests = self.tests
        return None if tests is None else resolve_test_function_names(tests + self.setup_tests)


class Plan:
    """The installers and suite runs of one attempt, in run order."""

    def __init__(self, manifest, installers, suites):
        self.manifest = manifest
        self.installers = installers
        self.suites = suites

    @property
    def runs(self):
        return self.installers + self.suites

    @property
    def active_runs(self):
        """The runs that start, so need a config: every run but the installers --skip_install leaves out."""
        return [run for run in self.runs if not run.skipped]

    @property
    def disabled(self):
        return [req for req in self.manifest.requirements if not req.enabled]

    def run_of(self, req):
        """The suite run that serves ``req``, or None when it is disabled."""
        return next((run for run in self.suites if req in run.requirements), None)

    def describe(self):
        """The plan as the dry run prints it: installers, then each suite run with its tests and requirements."""
        manifest = self.manifest
        lines = [
            f'Execution plan: {len(self.installers)} installer(s), {len(self.suites)} suite run(s), '
            f'{len(manifest.enabled_requirements)} of {len(manifest.requirements)} requirements enabled'
        ]
        if self.installers:
            lines.append('  Installers, run first, once each:')
            for index, run in enumerate(self.installers, 1):
                needed_by = ', '.join(s.name for s in self.suites if run.suite in s.installers)
                skipped = ', skipped: --skip_install' if run.skipped else ''
                lines.append(f'    {index}. {run.suite}  (for {needed_by}{skipped})')
        lines.append('  Suites, each judged per requirement:')
        for index, run in enumerate(self.suites, 1):
            tests = 'whole suite' if run.tests is None else ', '.join(run.tests)
            lines.append(f'    {index}. {run.name}  config {run.inputs.config_file}')
            lines.append(f'         tests: {tests}')
            if run.setup_tests:
                lines.append(f'         setup and report tests: {", ".join(run.setup_tests)}')
            for req in run.requirements:
                lines.append(f'         {req.req_id}: {", ".join(req.tests)}')
        if self.disabled:
            lines.append(f'  Disabled: {", ".join(req.req_id for req in self.disabled)}')
        return '\n'.join(lines)


def _run_name(suite, inputs, default, taken):
    """The bare suite name for the suite's own config, ``<suite>__<config stem>`` for any other."""
    if inputs.config_file == default and suite not in taken:
        return suite
    stem = os.path.splitext(os.path.basename(inputs.config_file))[0]
    name, count = f'{suite}__{stem}', 2
    while name in taken:
        name, count = f'{suite}__{stem}-{count}', count + 1
    return name


def build_plan(manifest, skip_install=False, only_requirements=None):
    """The plan for ``manifest``; raise ManifestError when a planned suite or installer cannot be configured.

    With ``skip_install`` the installers stay in the plan, to be reported as skipped, but need no
    inputs, because a cluster with the tools in place should not have to answer their fields.
    When ``only_requirements`` is given, only those enabled requirement IDs are planned.
    """
    runs, names, unconfigured = {}, set(), []
    selected = set(only_requirements) if only_requirements is not None else None
    for req in manifest.enabled_requirements:
        if selected is not None and req.req_id not in selected:
            continue
        default = manifest.suite_inputs[req.suite]
        inputs = default
        own = req.block.get('config_file')
        if own and own != default.config_file:
            inputs = default.with_config(own)
        if not inputs.config_file:
            unconfigured.append(f'suite_inputs.{req.suite}: needs a config_file (for {req.req_id})')
            continue
        key = (req.suite, os.path.realpath(inputs.config_path))
        if key not in runs:
            name = _run_name(req.suite, inputs, default.config_file, names)
            names.add(name)
            runs[key] = SuiteRun(req.suite, inputs, name=name)
        runs[key].requirements.append(req)
    if unconfigured:
        raise ManifestError(manifest.path, unconfigured)
    suites = list(runs.values())
    order = [run.suite for run in suites]

    installer_names = installers_for_plan(order)
    suite_entries = [(run.name, run.inputs) for run in suites]
    if skip_install:
        manifest.check_inputs(suite_entries)
    else:
        missing = [
            f'installer {name} (needed by {", ".join(s for s in order if name in installers_for(s))}) '
            'has no suite_inputs entry'
            for name in installer_names
            if name not in manifest.suite_inputs
        ]
        if missing:
            raise ManifestError(manifest.path, missing)
        manifest.check_inputs([(name, manifest.suite_inputs[name]) for name in installer_names] + suite_entries)

    installers = [
        SuiteRun(name, manifest.suite_inputs.get(name), installer=True, skipped=skip_install)
        for name in installer_names
    ]
    return Plan(manifest, installers, suites)
