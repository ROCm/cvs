'''Tests for reading a ``cvs accept`` summary into the overview's acceptance section.'''

import json
import tempfile
import unittest
from pathlib import Path

from cvs.lib.report.consolidate import acceptance
from cvs.lib.report.consolidate.acceptance import AcceptanceSummaryError
from cvs.lib.report.consolidate.unittests.deck_fixtures import acceptance_summary as summary
from cvs.lib.report.consolidate.warning_log import ACCEPTANCE_FILE_MISSING, WarningLog


def section(data=None, pages=None, bundles=None, links=None):
    pages = {"rvs_cvs": "suites/rvs_cvs.html"} if pages is None else pages
    links = links or {"summaryUrl": "acceptance/s.json", "manifestUrl": None}
    return acceptance.build_section(data or summary(), pages, bundles or {}, links)


class TestLoadSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, content):
        path = self.tmp / "s.json"
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return path

    def test_reads_both_schema_versions(self):
        for version in (1, 2):
            self.assertEqual(
                acceptance.load_summary(self.write(summary(schema_version=version)))["label"], "Customer Acceptance"
            )

    def test_missing_file(self):
        with self.assertRaisesRegex(AcceptanceSummaryError, "Cannot read the acceptance summary"):
            acceptance.load_summary(self.tmp / "missing.json")

    def test_invalid_json(self):
        with self.assertRaisesRegex(AcceptanceSummaryError, "not valid JSON"):
            acceptance.load_summary(self.write("{"))

    def test_not_a_summary(self):
        for content in ([], {"results": {}}, {"results": [], "readiness": {}}):
            with self.assertRaisesRegex(AcceptanceSummaryError, "not an acceptance_compliance_summary.json"):
                acceptance.load_summary(self.write(content))

    def test_unsupported_schema_version(self):
        for version in (0, 3, "1", True, None):
            with self.assertRaisesRegex(AcceptanceSummaryError, "schema_version"):
                acceptance.load_summary(self.write(summary(schema_version=version)))


class TestBuildSection(unittest.TestCase):
    def test_label_verdict_and_counts_are_taken_as_written(self):
        result = section(summary(gate=True, display_verdict="Whatever the summary says"))
        self.assertTrue(result["gate"])
        self.assertEqual(result["verdict"], "Whatever the summary says")
        self.assertEqual(result["label"], "Customer Acceptance")
        self.assertEqual(result["readiness"], "1/2 enabled requirements passed")
        self.assertEqual(result["counts"]["passed"], 1)
        self.assertEqual(result["counts"]["readinessPct"], 50.0)
        self.assertEqual(result["failedIds"], ["R-02"])
        self.assertTrue(result["preview"])

    def test_requirements_keep_their_order_and_fields(self):
        result = section()
        self.assertEqual([req["id"] for req in result["requirements"]], ["R-01", "R-02", "R-03"])
        first, failed, disabled = result["requirements"]
        self.assertEqual((first["criterion"], first["minRunTime"], first["runTimeS"]), ("Ubuntu", "5 min", 12.5))
        self.assertEqual(
            first["tests"], [{"name": "test_a", "status": "passed"}, {"name": "test_b", "status": "passed"}]
        )
        self.assertEqual(failed["counts"], {"passed": 0, "failed": 1, "error": 0, "skipped": 1})
        self.assertEqual(failed["failures"], [{"test": "test_mem", "text": "3T not matching 1T"}])
        self.assertEqual(failed["skips"], [{"test": "test_skip", "text": "a prior stage failed"}])
        self.assertEqual(
            (disabled["status"], disabled["reason"], disabled["bundle"]), ("disabled", "Needs a new test", None)
        )
        self.assertEqual(disabled["counts"], {"passed": 0, "failed": 0, "error": 0, "skipped": 0})

    def test_bundle_is_shown_by_file_name_only(self):
        self.assertEqual(section()["requirements"][0]["bundle"], "rvs_cvs_2026-12-08T195501.zip")

    def test_failed_ids_come_from_the_results_when_the_summary_lacks_them(self):
        data = summary()
        del data["failed_requirements"]
        self.assertEqual(section(data)["failedIds"], ["R-02"])

    def test_long_failure_messages_are_clipped(self):
        data = summary()
        data["results"]["R-02"]["failure_messages"] = {"test_mem": "x" * 5000}
        text = section(data)["requirements"][1]["failures"][0]["text"]
        self.assertEqual(len(text), acceptance.MAX_MESSAGE_CHARS + 1)
        self.assertTrue(text.endswith("\u2026"))

    def test_failure_messages_as_a_list(self):
        data = summary()
        data["results"]["R-02"]["failure_messages"] = ["first", "second"]
        failures = section(data)["requirements"][1]["failures"]
        self.assertEqual([f["text"] for f in failures], ["first", "second"])

    def test_suite_page_is_found_through_the_run_bundle_before_the_suite_name(self):
        pages = {"rvs_cvs": "suites/rvs_cvs.html", "rvs_other": "suites/rvs_other.html"}
        result = section(pages=pages, bundles={"rvs_cvs_2026-12-08T195501.zip": "rvs_other"})
        self.assertEqual(result["requirements"][0]["suiteUrl"], "suites/rvs_other.html")
        self.assertEqual(result["suites"][0]["suiteUrl"], "suites/rvs_other.html")

    def test_suite_page_falls_back_to_the_suite_name_and_may_be_absent(self):
        self.assertEqual(section()["requirements"][2]["suiteUrl"], "suites/rvs_cvs.html")
        self.assertIsNone(section(pages={})["requirements"][2]["suiteUrl"])

    def test_suite_coverage(self):
        row = section()["suites"][0]
        self.assertEqual((row["run"], row["suite"], row["status"]), ("rvs_cvs__rvs", "rvs_cvs", "failed"))
        self.assertEqual(row["tests"], {"passed": 2, "failed": 1, "error": 0, "skipped": 1})
        self.assertEqual(row["requirements"], {"passed": 1, "failed": 1, "skipped": 0, "not_run": 0, "disabled": 1})
        self.assertEqual(row["bundle"], "rvs_cvs_2026-12-08T195501.zip")

    def test_suite_coverage_ignores_comment_entries(self):
        data = summary()
        data["suite_coverage"]["_comment"] = "text"
        self.assertEqual(len(section(data)["suites"]), 1)

    def test_deviations(self):
        deviations = section()["deviations"]
        self.assertEqual(
            deviations["skippedTests"],
            [{"suite": "rvs_cvs", "test": "test_skip", "requirement": "R-02", "reason": "why"}],
        )
        self.assertEqual(deviations["pending"], ["bkc.release"])
        self.assertEqual(
            deviations["overrides"],
            [{"kind": "Swapped config", "suite": "rvs_cvs", "detail": "canonical: a.json; supplied: b.json"}],
        )

    def test_deviations_written_as_plain_strings(self):
        data = summary(deviations={"amd_pending": ["bkc.sbios"], "skipped_tests": [{"requirements": ["R-1", "R-2"]}]})
        deviations = section(data)["deviations"]
        self.assertEqual(deviations["pending"], ["bkc.sbios"])
        self.assertEqual(deviations["skippedTests"][0]["requirement"], "R-1, R-2")

    def test_run_details(self):
        run = section()["run"]
        self.assertEqual(
            (run["startedAt"], run["finishedAt"], run["duration"]),
            ("2026-12-08T19:55:04", "2026-12-08T19:57:14", "130 s"),
        )
        self.assertEqual((run["cvsVersion"], run["nodes"]), ("0.4.0", ["10.0.0.1", "10.0.0.2"]))
        self.assertEqual((run["manifest"], run["manifestSha256"]), ("manifest.json", "abc"))
        self.assertEqual((run["configSource"], run["configVerified"]), ("golden_node", True))

    def test_run_details_in_the_nested_layout(self):
        data = summary()
        data["evidence"]["test_environment"] = {
            "cvs": {"version": "0.4.0"},
            "timestamps": {"started_at": "a", "finished_at": "b", "duration": "2 d"},
        }
        run = section(data)["run"]
        self.assertEqual(
            (run["startedAt"], run["finishedAt"], run["duration"], run["cvsVersion"]), ("a", "b", "2 d", "0.4.0")
        )

    def test_guide_hides_an_approver_that_is_still_a_placeholder(self):
        self.assertEqual(section()["guide"], {"title": "Guide", "version": "G@1", "approvedBy": ""})
        data = summary(guide={"title": "Guide", "approved_by": "A. Person"})
        self.assertEqual(section(data)["guide"]["approvedBy"], "A. Person")

    def test_a_summary_with_little_in_it_still_builds(self):
        result = section({"schema_version": 1, "results": {}, "readiness": {}})
        self.assertEqual((result["requirements"], result["suites"], result["failedIds"]), ([], [], []))
        self.assertIsNone(result["counts"]["passed"])
        self.assertFalse(result["preview"])


class TestPlaceInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.attempt = Path(tmp.name) / "accept-1"
        self.attempt.mkdir()
        self.report = Path(tmp.name) / "report"
        self.report.mkdir()
        self.summary_path = self.attempt / acceptance.SUMMARY_COPY
        self.summary_path.write_text(json.dumps(summary()), encoding="utf-8")
        self.warnings = WarningLog()

    def test_copies_the_summary_and_the_manifest_next_to_it(self):
        (self.attempt / "acceptance_manifest.json").write_text('{"m": 1}', encoding="utf-8")
        links = acceptance.place_inputs(self.summary_path, summary(), self.report, self.warnings)
        self.assertEqual(
            links,
            {
                "summaryUrl": "acceptance/acceptance_compliance_summary.json",
                "manifestUrl": "acceptance/acceptance_manifest.json",
            },
        )
        self.assertEqual((self.report / links["manifestUrl"]).read_text(encoding="utf-8"), '{"m": 1}')
        self.assertEqual(
            json.loads((self.report / links["summaryUrl"]).read_text(encoding="utf-8"))["label"], "Customer Acceptance"
        )
        self.assertEqual(self.warnings.entries, [])

    def test_a_missing_manifest_is_a_warning_not_an_error(self):
        with self.assertLogs(level="WARNING"):
            links = acceptance.place_inputs(self.summary_path, summary(), self.report, self.warnings)
        self.assertIsNone(links["manifestUrl"])
        self.assertTrue((self.report / links["summaryUrl"]).is_file())
        self.assertEqual([w["code"] for w in self.warnings.entries], [ACCEPTANCE_FILE_MISSING])
        self.assertFalse((self.report / "acceptance" / "acceptance_manifest.json").exists())

    def test_a_summary_that_names_no_manifest_copy_has_nothing_to_include(self):
        links = acceptance.place_inputs(
            self.summary_path, summary(manifest={"file": "m.json"}), self.report, self.warnings
        )
        self.assertIsNone(links["manifestUrl"])
        self.assertEqual(self.warnings.entries, [])

    def test_the_manifest_name_cannot_point_outside_the_attempt_folder(self):
        (self.attempt.parent / "secret.json").write_text("{}", encoding="utf-8")
        data = summary(manifest={"copy": "../secret.json"})
        with self.assertLogs(level="WARNING"):
            links = acceptance.place_inputs(self.summary_path, data, self.report, self.warnings)
        self.assertIsNone(links["manifestUrl"])


if __name__ == "__main__":
    unittest.main()
