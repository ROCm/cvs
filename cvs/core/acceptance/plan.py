'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The execution plan: which suites cvs accept runs, in which order, for which requirements.

The operator never lists suites. An enabled requirement turns its suite on; each suite runs
once, at the position of its first enabled requirement in the check list, so a guide's
prerequisites and health checks run before burn-in and multi-node work. A suite with no
enabled requirement does not run. The installers the planned suites need run first.
'''

from cvs.core.acceptance.installers import installers_for, installers_for_plan
from cvs.core.acceptance.manifest import ManifestError


class SuiteRun:
    """One ``cvs run`` of the plan.

    ``name`` labels the run's JUnit file and workspace. Each suite runs whole; its requirements
    are judged afterwards from their own tests in the results.
    """

    def __init__(self, suite, inputs, requirements=(), installer=False, skipped=False):
        self.name = suite
        self.suite = suite
        self.inputs = inputs
        self.requirements = list(requirements)
        self.installer = installer
        self.skipped = skipped
        self.config = None

    @property
    def installers(self):
        return () if self.installer else installers_for(self.suite)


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

    def describe(self):
        """The plan as the dry run prints it: installers, then each suite with the requirements it serves."""
        manifest = self.manifest
        lines = [
            f'Execution plan: {len(self.installers)} installer(s), {len(self.suites)} suite run(s), '
            f'{len(manifest.enabled_requirements)} of {len(manifest.requirements)} requirements enabled'
        ]
        if self.installers:
            lines.append('  Installers, run first, once each:')
            for index, run in enumerate(self.installers, 1):
                needed_by = ', '.join(s.suite for s in self.suites if run.suite in s.installers)
                skipped = ', skipped: --skip_install' if run.skipped else ''
                lines.append(f'    {index}. {run.suite}  (for {needed_by}{skipped})')
        lines.append('  Suites, each run whole and judged per requirement:')
        for index, run in enumerate(self.suites, 1):
            lines.append(f'    {index}. {run.suite}  config {run.inputs.config_file}')
            for req in run.requirements:
                lines.append(f'         {req.req_id}: {", ".join(req.tests)}')
        if self.disabled:
            lines.append(f'  Disabled: {", ".join(req.req_id for req in self.disabled)}')
        return '\n'.join(lines)


def build_plan(manifest, skip_install=False):
    """The plan for ``manifest``; raise ManifestError when a planned suite or installer cannot be configured.

    With ``skip_install`` the installers stay in the plan, to be reported as skipped, but need no
    inputs, because a cluster with the tools in place should not have to answer their fields.
    """
    order, served = [], {}
    for req in manifest.enabled_requirements:
        if req.suite not in served:
            order.append(req.suite)
            served[req.suite] = []
        served[req.suite].append(req)

    installer_names = installers_for_plan(order)
    if skip_install:
        manifest.check_suite_inputs(order)
    else:
        missing = [
            f'installer {name} (needed by {", ".join(s for s in order if name in installers_for(s))}) '
            'has no suite_inputs entry'
            for name in installer_names
            if name not in manifest.suite_inputs
        ]
        if missing:
            raise ManifestError(manifest.path, missing)
        manifest.check_suite_inputs(installer_names + order)

    installers = [
        SuiteRun(name, manifest.suite_inputs.get(name), installer=True, skipped=skip_install)
        for name in installer_names
    ]
    suites = [SuiteRun(suite, manifest.suite_inputs[suite], served[suite]) for suite in order]
    return Plan(manifest, installers, suites)
