'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Judge every requirement from the results of its own tests.

pytest exits 0 when every test is skipped, so a suite's exit code cannot tell "passed" from
"validated nothing". Each suite's JUnit file is read instead, and a requirement passes only if
every test case mapped to it passed: a skipped case means the requirement is not met. Suites
are only the vehicle; their own outcome is reported for coverage and never decides a
requirement.
'''

import xml.etree.ElementTree as ElementTree  # nosec B405 - parses only JUnit files this attempt's own cvs run wrote

from cvs.core.acceptance.execute import INTERRUPTED, NOT_RUN, SKIPPED
from cvs.core.acceptance.manifest import WHOLE_SUITE
from cvs.core.acceptance.plan import resolved_tests

CASE_PASSED, CASE_FAILED, CASE_ERROR, CASE_SKIPPED = 'passed', 'failed', 'error', 'skipped'
# When pytest reports one name twice (a test that passed and then errored in teardown), the
# worse outcome is the result.
_SEVERITY = {CASE_PASSED: 0, CASE_SKIPPED: 1, CASE_FAILED: 2, CASE_ERROR: 3}
MESSAGE_LIMIT = 500

REQ_PASSED, REQ_FAILED, REQ_SKIPPED, REQ_NOT_RUN, REQ_DISABLED = 'passed', 'failed', 'skipped', 'not_run', 'disabled'
# pytest exits 0 when every test passed and 1 when some failed; any other code (interrupted,
# internal error, usage error, nothing collected, killed) means the results may be incomplete.
NORMAL_EXITS = (0, 1)


class CaseResult:
    """One test case result: name with its parameters, outcome, message and run time."""

    def __init__(self, name, outcome, message=None, time=0.0):
        self.name = name
        self.outcome = outcome
        self.message = message
        self.time = time


def _case(element):
    outcome, message = CASE_PASSED, None
    for tag, kind in (('error', CASE_ERROR), ('failure', CASE_FAILED), ('skipped', CASE_SKIPPED)):
        child = element.find(tag)
        if child is not None:
            outcome = kind
            message = child.get('message') or (child.text or '').strip() or None
            break
    try:
        time = float(element.get('time') or 0)
    except ValueError:
        time = 0.0
    if message and len(message) > MESSAGE_LIMIT:
        message = message[:MESSAGE_LIMIT] + '...'
    return CaseResult(case_name(element), outcome, message, time)


def case_name(element):
    """A test case's name as pytest collects it: ``Class::test[case]`` for a test in a class.

    JUnit keeps the class only in ``classname`` (``package.module.Class``), so it is put back
    in front of the name, the form the collect step lists and a manifest names.
    """
    name = element.get('name', '')
    owner = (element.get('classname') or '').rsplit('.', 1)[-1]
    return f'{owner}::{name}' if owner[:1].isupper() else name


def read_junit(path):
    """``{case name: CaseResult}`` from a JUnit file, in file order; None when it is missing or unreadable."""
    if not path:
        return None
    try:
        root = ElementTree.parse(path).getroot()  # nosec B314 - a file this attempt's own cvs run wrote
    except (OSError, ElementTree.ParseError):
        return None
    cases = {}
    for element in root.iter('testcase'):
        case = _case(element)
        known = cases.get(case.name)
        if known is None:
            cases[case.name] = case
        elif _SEVERITY[case.outcome] > _SEVERITY[known.outcome]:
            case.time += known.time
            cases[case.name] = case
        else:
            known.time += case.time
    return cases


def matching(cases, test):
    """The case names a manifest test names: ``t`` matches ``t`` and every ``t[...]``; ``t[p]`` only itself."""
    if test == WHOLE_SUITE:
        return list(cases)
    if '[' in test:
        return [test] if test in cases else []
    return [name for name in cases if name == test or name.startswith(test + '[')]


class RequirementResult:
    """The status of one requirement and the results it was judged from."""

    def __init__(self, status, reason=None):
        self.status = status
        self.reason = reason
        self.verdict = {CASE_PASSED: 0, CASE_FAILED: 0, CASE_ERROR: 0, CASE_SKIPPED: 0}
        self.test_results = {}
        self.failure_messages = {}
        self.skip_reasons = {}
        self.run_time = 0.0


def judge_requirement(req, record, cases, expected=None):
    """Judge ``req`` from its suite's run ``record`` and that run's JUnit ``cases``.

    ``expected`` lists the cases the run's selection collected; one of them missing from the
    results means it did not run, which fails the requirement rather than shrinking it.
    """
    if not req.enabled:
        return RequirementResult(REQ_DISABLED, req.reason)
    if record is None or record.status in (NOT_RUN, SKIPPED):
        return RequirementResult(REQ_NOT_RUN, record.reason if record else 'its suite is not in the plan')
    if record.status == INTERRUPTED:
        return RequirementResult(REQ_NOT_RUN, record.reason)
    if cases is None:
        return RequirementResult(REQ_FAILED, f'{req.suite} wrote no result file (exit {record.exit_code})')

    result = RequirementResult(REQ_PASSED)
    missing, did_not_run = [], []
    expected = dict.fromkeys(expected or ())
    for test in resolved_tests(req):
        names = matching(cases, test)
        if not names:
            missing.append(test)
        did_not_run.extend(name for name in matching(expected, test) if name not in cases and name not in did_not_run)
        for name in names:
            case = cases[name]
            if name in result.test_results:
                continue
            result.test_results[name] = case.outcome
            result.verdict[case.outcome] += 1
            result.run_time += case.time
            if case.outcome in (CASE_FAILED, CASE_ERROR) and case.message:
                result.failure_messages[name] = case.message
            elif case.outcome == CASE_SKIPPED:
                result.skip_reasons[name] = case.message
    for test in missing:
        result.test_results[test] = 'not collected'
        result.failure_messages[test] = f'{test} was not collected in {req.suite}'
    for name in did_not_run:
        result.test_results[name] = 'did not run'
        result.failure_messages[name] = f'{name} was collected for this run but has no result'

    if record.exit_code not in NORMAL_EXITS:
        result.status = REQ_FAILED
        result.reason = f'{req.suite} ended abnormally (exit {record.exit_code}); its results may be incomplete'
    elif missing or did_not_run or result.verdict[CASE_FAILED] or result.verdict[CASE_ERROR]:
        result.status = REQ_FAILED
    elif result.verdict[CASE_SKIPPED]:
        result.status = REQ_SKIPPED
    return result


def suite_outcome(record, cases):
    """A suite's outcome for coverage: passed when one test passed and none failed."""
    if record is None or not record.started or record.status == INTERRUPTED:
        return REQ_NOT_RUN
    if cases is None or record.exit_code not in NORMAL_EXITS:
        return REQ_FAILED
    outcomes = [case.outcome for case in cases.values()]
    if any(o in (CASE_FAILED, CASE_ERROR) for o in outcomes):
        return REQ_FAILED
    if CASE_PASSED in outcomes:
        return REQ_PASSED
    return REQ_SKIPPED


class Judgement:
    """Every requirement's result and every run's cases and outcome."""

    def __init__(self, results, cases, outcomes):
        self.results = results
        self.cases = cases
        self.outcomes = outcomes


def judge(plan, execution):
    """Judge every requirement of ``plan`` from ``execution``; requirements keep their manifest order."""
    records = {record.run.name: record for record in execution.records}
    cases = {name: read_junit(record.junit) for name, record in records.items() if record.started}
    outcomes = {name: suite_outcome(record, cases.get(name)) for name, record in records.items()}
    results = {}
    for req in plan.manifest.requirements:
        run = plan.run_of(req)
        name = run.name if run else None
        expected = run.expected_cases if run else None
        results[req.req_id] = judge_requirement(req, records.get(name), cases.get(name), expected)
    return Judgement(results, cases, outcomes)


def guide_requirement_ids(manifest):
    """The requirements of the guide: the canonical manifest's, so deleting one from a copy does not shrink the guide."""
    if manifest.canonical is None:
        return [req.req_id for req in manifest.requirements]
    blocks = manifest.canonical.data.get('guide_requirements', {})
    return [req_id for req_id in blocks if not req_id.startswith('_')]


def gate(manifest, results):
    """True only if every enabled requirement that counts toward the gate passed, and there is one."""
    counted = [req for req in manifest.requirements if req.counts_toward_gate]
    return bool(counted) and all(results[req.req_id].status == REQ_PASSED for req in counted)


def readiness(manifest, results):
    """Requirement counts by status, the readiness and guide-coverage percentages and their display string.

    Readiness alone can mislead (a run that disables most of the guide and passes the rest
    scores 100 %), so guide coverage is always given beside it, except for a customer-defined
    manifest, which has no AMD guide behind it.
    """
    statuses = [results[req.req_id].status for req in manifest.requirements]
    enabled = sum(1 for req in manifest.requirements if req.enabled)
    passed = statuses.count(REQ_PASSED)
    guide = guide_requirement_ids(manifest)
    passed_in_guide = sum(1 for req_id in guide if req_id in results and results[req_id].status == REQ_PASSED)
    coverage = None
    if not manifest.is_custom:
        coverage = round(100.0 * passed_in_guide / len(guide), 1) if guide else 0.0
    counts = {
        'requirements_in_guide': len(guide),
        'requirements_enabled': enabled,
        'requirements_passed': passed,
        'requirements_failed': statuses.count(REQ_FAILED),
        'requirements_skipped': statuses.count(REQ_SKIPPED),
        'requirements_not_run': statuses.count(REQ_NOT_RUN),
        'requirements_disabled': statuses.count(REQ_DISABLED),
        'readiness_pct': round(100.0 * passed / enabled, 1) if enabled else 0.0,
        'guide_coverage_pct': coverage,
    }
    display = f'{passed}/{enabled} enabled requirements passed'
    if not manifest.is_custom:
        display += f' ({passed_in_guide} of {len(guide)} in the guide)'
    counts['display'] = display
    return counts
