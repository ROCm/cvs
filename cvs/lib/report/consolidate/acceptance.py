'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Read the ``acceptance_compliance_summary.json`` that ``cvs accept`` writes and shape it for the
overview page's acceptance section. The label, gate, verdict text and counts come from the summary as
written; nothing is recomputed here.
'''

import json
import shutil
from pathlib import Path, PurePosixPath

from cvs.core.acceptance.attempt import MANIFEST_COPY
from cvs.core.acceptance.manifest import is_pending
from cvs.lib.report.consolidate.warning_log import ACCEPTANCE_FILE_MISSING

SUPPORTED_SCHEMAS = (1, 2)
ACCEPTANCE_DIR = "acceptance"
SUMMARY_COPY = "acceptance_compliance_summary.json"
MAX_MESSAGE_CHARS = 2000
_OVERRIDE_KINDS = (
    ("swapped_configs", "Swapped config"),
    ("bar_changing_overrides", "Bar-changing override"),
    ("threshold_overrides", "Threshold override"),
    ("changed_mappings", "Changed mapping"),
    ("bkc_changes", "BKC change"),
    ("additional_requirements", "Additional requirement"),
)
_TEST_COUNTS = ("passed", "failed", "error", "skipped")
_REQUIREMENT_COUNTS = ("passed", "failed", "skipped", "not_run", "disabled")


class AcceptanceSummaryError(Exception):
    '''The acceptance summary cannot be read or is not one this CVS understands.'''


def load_summary(path):
    '''Parse the summary at ``path``. Raises AcceptanceSummaryError when it is unreadable or not a summary.'''
    path = Path(path).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AcceptanceSummaryError("Cannot read the acceptance summary %s: %s" % (path, exc)) from exc
    except ValueError as exc:
        raise AcceptanceSummaryError("The acceptance summary %s is not valid JSON: %s" % (path, exc)) from exc
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("results"), dict)
        or not isinstance(data.get("readiness"), dict)
    ):
        raise AcceptanceSummaryError(
            "%s is not an acceptance_compliance_summary.json: it has no results or readiness." % path
        )
    version = data.get("schema_version")
    if isinstance(version, bool) or version not in SUPPORTED_SCHEMAS:
        raise AcceptanceSummaryError(
            "%s has schema_version %r; this CVS reads %s." % (path, version, " and ".join(map(str, SUPPORTED_SCHEMAS)))
        )
    return data


def place_inputs(summary_path, summary, report_root, warnings):
    '''Copy the summary and the manifest it names into ``report_root/acceptance``; return links to them.

    The manifest copy sits next to the summary in the attempt folder. A manifest that cannot be found
    is a warning and gets no link, since the summary itself is complete.
    '''
    summary_path = Path(summary_path).expanduser().resolve()
    target = report_root / ACCEPTANCE_DIR
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(summary_path, target / SUMMARY_COPY)
    links = {"summaryUrl": "%s/%s" % (ACCEPTANCE_DIR, SUMMARY_COPY), "manifestUrl": None}
    manifest = _dict(summary.get("manifest"))
    name = PurePosixPath(str(manifest.get("copy") or "").replace("\\", "/")).name
    if not name:
        return links
    source = summary_path.parent / name
    if source.is_file():
        shutil.copyfile(source, target / MANIFEST_COPY)
        links["manifestUrl"] = "%s/%s" % (ACCEPTANCE_DIR, MANIFEST_COPY)
    else:
        warnings.add(
            ACCEPTANCE_FILE_MISSING,
            "The manifest copy %s was not found next to %s, so the report does not include it." % (name, summary_path),
            summary_path,
        )
    return links


def build_section(summary, suite_pages, bundle_suites, links):
    '''The acceptance section's page data.

    ``suite_pages`` maps a suite page's id to its URL; ``bundle_suites`` maps a run bundle's file name
    to the id of the suite page built from it, which is how a requirement finds its Run Deck page.
    '''

    def page_for(suite, bundle):
        variant = bundle_suites.get(_basename(bundle)) if bundle else None
        return suite_pages.get(variant) or suite_pages.get(suite)

    readiness = _dict(summary.get("readiness"))
    requirements = [
        _requirement(req_id, entry, page_for) for req_id, entry in summary["results"].items() if isinstance(entry, dict)
    ]
    failed = summary.get("failed_requirements")
    if not isinstance(failed, list):
        failed = [req["id"] for req in requirements if req["status"] == "failed"]
    return {
        "preview": bool(summary.get("preview")),
        "interrupted": bool(summary.get("interrupted")),
        "label": _text(summary.get("label")),
        "gate": summary.get("gate") is True,
        "verdict": _text(summary.get("display_verdict")) or _text(summary.get("label")),
        "readiness": _text(readiness.get("display")),
        "counts": {
            "inGuide": _number(readiness.get("requirements_in_guide")),
            "enabled": _number(readiness.get("requirements_enabled")),
            "passed": _number(readiness.get("requirements_passed")),
            "failed": _number(readiness.get("requirements_failed")),
            "skipped": _number(readiness.get("requirements_skipped")),
            "notRun": _number(readiness.get("requirements_not_run")),
            "disabled": _number(readiness.get("requirements_disabled")),
            "readinessPct": _number(readiness.get("readiness_pct")),
            "coveragePct": _number(readiness.get("guide_coverage_pct")),
        },
        "failedIds": [_text(item) for item in failed],
        "guide": _guide(summary),
        "requirements": requirements,
        "suites": _suites(summary, page_for),
        "deviations": _deviations(summary),
        "run": _run(summary),
        "links": links,
    }


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _text(value):
    return "" if value is None else str(value)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _basename(value):
    return PurePosixPath(_text(value).replace("\\", "/")).name


def _clip(message):
    message = _text(message)
    return message if len(message) <= MAX_MESSAGE_CHARS else message[:MAX_MESSAGE_CHARS] + "\u2026"


def _counts(value, keys):
    value = _dict(value)
    return {key: _number(value.get(key)) or 0 for key in keys}


def _pairs(value, clip=False):
    '''A ``{test: text}`` mapping, or a bare list of texts, as ``[{test, text}]``.'''
    if isinstance(value, dict):
        return [{"test": _text(k), "text": _clip(v) if clip else _text(v)} for k, v in value.items()]
    return [{"test": "", "text": _clip(v) if clip else _text(v)} for v in _list(value)]


def _requirement(req_id, entry, page_for):
    suite = _text(entry.get("test_suite_name"))
    bundle = entry.get("bundle")
    results = _dict(entry.get("test_results"))
    return {
        "id": _text(req_id),
        "category": _text(entry.get("category")),
        "title": _text(entry.get("title")),
        "kind": _text(entry.get("kind")),
        "criterion": _text(entry.get("pass_criterion")),
        "minRunTime": _text(entry.get("min_run_time")),
        "suite": suite,
        "suiteUrl": page_for(suite, bundle),
        "status": _text(entry.get("status")),
        "reason": _text(entry.get("reason")),
        "counts": _counts(entry.get("verdict"), _TEST_COUNTS),
        "tests": [{"name": _text(name), "status": _text(status)} for name, status in results.items()],
        "failures": _pairs(entry.get("failure_messages"), clip=True),
        "skips": _pairs(entry.get("skip_reasons")),
        "runTimeS": _number(entry.get("run_time_s")),
        "bundle": _basename(bundle) or None,
    }


def _suites(summary, page_for):
    rows = []
    for run, coverage in _dict(summary.get("suite_coverage")).items():
        if not isinstance(coverage, dict):
            continue
        suite = _text(coverage.get("suite")) or _text(run)
        rows.append(
            {
                "run": _text(run),
                "suite": suite,
                "suiteUrl": page_for(suite, coverage.get("bundle")),
                "status": _text(coverage.get("suite_status")),
                "tests": _counts(coverage.get("tests"), _TEST_COUNTS),
                "requirements": _requirement_counts(coverage.get("requirements")),
                "bundle": _basename(coverage.get("bundle")) or None,
            }
        )
    return rows


def _requirement_counts(requirements):
    counts = dict.fromkeys(_REQUIREMENT_COUNTS, 0)
    for status in _dict(requirements).values():
        if status in counts:
            counts[status] += 1
    return counts


def _guide(summary):
    guide = _dict(summary.get("guide"))
    approver = _text(guide.get("approved_by"))
    return {
        "title": _text(guide.get("title")),
        "version": _text(guide.get("guide_version")),
        "approvedBy": "" if is_pending(approver) else approver,
    }


def _skipped_test(entry):
    entry = _dict(entry)
    requirement = entry.get("REQ_ID") or ", ".join(_text(r) for r in _list(entry.get("requirements")))
    return {
        "suite": _text(entry.get("suite")),
        "test": _text(entry.get("test")),
        "requirement": _text(requirement),
        "reason": _text(entry.get("reason")),
    }


def _override(kind, entry):
    if not isinstance(entry, dict):
        return {"kind": kind, "suite": "", "detail": _text(entry)}
    detail = "; ".join("%s: %s" % (k, v) for k, v in entry.items() if k != "suite" and not str(k).startswith("_"))
    return {"kind": kind, "suite": _text(entry.get("suite")), "detail": detail}


def _pending(entry):
    return _text(_dict(entry).get("where")) if isinstance(entry, dict) else _text(entry)


def _deviations(summary):
    deviations = _dict(summary.get("deviations"))
    overrides = [_override(kind, entry) for key, kind in _OVERRIDE_KINDS for entry in _list(deviations.get(key))]
    return {
        "skippedTests": [_skipped_test(entry) for entry in _list(deviations.get("skipped_tests"))],
        "overrides": overrides,
        "pending": [_pending(entry) for entry in _list(deviations.get("amd_pending"))],
    }


def _cvs_version(environment):
    cvs = environment.get("cvs")
    if isinstance(cvs, dict):
        return _text(cvs.get("version"))
    value = environment.get("cvs_version")
    value = value[0] if isinstance(value, list) and value else value
    return _text(value).replace("cvs:", "").strip()


def _run(summary):
    environment = _dict(_dict(summary.get("evidence")).get("test_environment"))
    stamps = _dict(environment.get("timestamps"))
    duration = environment.get("duration_s")
    manifest = _dict(summary.get("manifest"))
    provenance = _dict(summary.get("detected_config_provenance"))
    return {
        "startedAt": _text(environment.get("started_at") or stamps.get("started_at")),
        "finishedAt": _text(environment.get("finished_at") or stamps.get("finished_at")),
        "duration": _text(stamps.get("duration")) if duration is None else "%s s" % duration,
        "cvsVersion": _cvs_version(environment),
        "nodes": [_text(n) for n in _list(_dict(environment.get("cluster")).get("nodes"))],
        "manifest": _basename(manifest.get("file")),
        "manifestSha256": _text(manifest.get("sha256")),
        "configSource": _text(provenance.get("source")),
        "configVerified": provenance.get("verified") is True,
    }
