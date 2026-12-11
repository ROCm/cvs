'''End-to-end tests for building a consolidated report, without a cluster.'''

import json
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cvs.lib.report.auto_register import try_auto_register_suite_report
from cvs.lib.report.consolidate import report
from cvs.lib.report.consolidate.report import (
    ConsolidationError,
    consolidate,
    resolve_log_dirs,
    variant_id,
)
from cvs.lib.report.consolidate.unittests.deck_fixtures import (
    acceptance_summary,
    deck,
    found,
    status_matrix,
    write_run,
)
from cvs.lib.report.profiles.hooks.rccl_session import variant_from_config
from cvs.lib.report.rundeck.generate_rundeck import generate_rundeck
from cvs.lib.report.rundeck.unittests.test_rccl_payload import _graph
from cvs.lib.report_plugins import HtmlReportManager


class ReportCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "workspace"
        self.root.mkdir()
        self.out = Path(tmp.name) / "out"

    def consolidate(self, *args, **kwargs):
        with self.assertLogs(level="INFO") as logs:
            result = consolidate(*args, **kwargs)
        self.log_output = "\n".join(logs.output)
        return result

    def read_zip(self, zip_path):
        with zipfile.ZipFile(zip_path) as out:
            names = out.namelist()
            top = names[0].split("/")[0]
            return top, {name[len(top) + 1 :]: out.read(name) for name in names}


class TestConsolidate(ReportCase):
    def write_campaign(self):
        failing = status_matrix({"10.0.0.1_node-01": {"gst": "fail"}, "10.0.0.2_node-02": {"gst": "pass"}})
        write_run(self.root, "rvs_cvs", deck("rvs_cvs", "pass", generated_at="2026-11-09 08:00 UTC"), run_id="local-1")
        write_run(
            self.root,
            "rvs_cvs",
            deck("rvs_cvs", "fail", dataset=failing, generated_at="2026-11-10 08:00 UTC"),
            run_id="local-2",
            bundle="2026-11-10T080000",
        )
        write_run(
            self.root / "network",
            "rccl_perf",
            deck("rccl", "record", "series"),
            folder=False,
            bundle="2026-11-10T090000",
        )
        write_run(self.root, "agfhc_cvs", deck("agfhc_cvs", schema_version=2), run_id="local-3")

    def test_campaign_report_zip(self):
        self.write_campaign()
        result = self.consolidate(str(self.root))
        self.assertEqual(result.zip_path.parent, self.root.resolve())
        self.assertEqual((len(result.found), len(result.duplicates)), (5, 1))
        top, files = self.read_zip(result.zip_path)
        self.assertEqual(top, result.zip_path.stem)
        self.assertIn("index.html", files)

        summary = json.loads(files["summary.json"])
        self.assertEqual(summary["schema_version"], 1)
        self.assertFalse(summary["sample"])
        self.assertEqual(summary["verdict"], "needs_attention")
        suites = {suite["id"]: suite for suite in summary["suites"]}
        self.assertEqual(sorted(suites), ["agfhc_cvs", "rccl_perf", "rvs_cvs"])
        self.assertFalse(any(key.startswith("_") for suite in summary["suites"] for key in suite))

        rvs = suites["rvs_cvs"]
        self.assertEqual((rvs["status"], rvs["category"], rvs["failedNodes"]), ("fail", "Health", ["10.0.0.1_node-01"]))
        self.assertEqual(rvs["scope"], "2 nodes")
        self.assertEqual([run["status"] for run in rvs["history"]], ["pass"])
        self.assertIn(rvs["reportUrl"], files)
        self.assertIn(rvs["history"][0]["reportUrl"], files)
        self.assertIn(b"cvs-consolidated-report-link", files[rvs["reportUrl"]])

        self.assertEqual((suites["rccl_perf"]["status"], suites["rccl_perf"]["category"]), ("record", "Communication"))
        self.assertFalse(suites["agfhc_cvs"]["available"])
        self.assertEqual([warning["code"] for warning in summary["warnings"]], ["invalid_deck"])

        for suite_id in suites:
            detail = json.loads(files["data/details/%s.json" % suite_id])
            self.assertEqual(detail["schema_version"], 1)
            self.assertEqual(detail["summary"]["id"], suite_id)
        self.assertIn("Collection verdict: needs_attention", self.log_output)

    def test_each_readable_suite_gets_a_page_linked_into_the_report(self):
        self.write_campaign()
        result = self.consolidate(str(self.root))
        _, files = self.read_zip(result.zip_path)
        suites = {suite["id"]: suite for suite in result.summary["suites"]}
        self.assertEqual(suites["rvs_cvs"]["suiteUrl"], "suites/rvs_cvs.html")
        self.assertIsNone(suites["agfhc_cvs"]["suiteUrl"])
        page = files["suites/rvs_cvs.html"].decode("utf-8")
        data = json.loads(page.split('<script type="application/json" id="suite-data">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(data["deck"]["suite_id"], "rvs_cvs")
        self.assertEqual(data["links"]["overview"], "../index.html")
        for key in ("deck", "json"):
            with self.subTest(link=key):
                self.assertTrue(data["links"][key].startswith("../"))
                self.assertIn(data["links"][key][len("../") :], files)
        self.assertEqual(
            [(other["url"], other["current"]) for other in data["suites"]],
            [("rccl_perf.html", False), ("rvs_cvs.html", True)],
        )

    def test_originals_are_unchanged_and_no_temporary_folder_is_left(self):
        run = write_run(self.root, "rvs_cvs", deck("rvs_cvs"), bundle="2026-11-10T080000")
        original = (run / "rvs_cvs_html" / "rvs_cvs_run_deck.html").read_bytes()
        result = self.consolidate(str(self.root), output_dir=str(self.out))
        self.assertEqual((run / "rvs_cvs_html" / "rvs_cvs_run_deck.html").read_bytes(), original)
        self.assertEqual([path.name for path in self.out.iterdir()], [result.zip_path.name])

    def test_two_suite_variants_sharing_a_suite_id_stay_separate(self):
        write_run(self.root, "rccl_perf", deck("rccl", "record", "series"), run_id="a")
        pairwise = deck("rccl", "record", "series", generated_at="2026-11-10 21:00 UTC")
        write_run(self.root, "rccl_pairwise", pairwise, run_id="b")
        summary = self.consolidate(str(self.root)).summary
        self.assertEqual([suite["name"] for suite in summary["suites"]], ["rccl \u00b7 pairwise", "rccl \u00b7 perf"])
        self.assertEqual(summary["verdict"], "evaluation_incomplete")

    def test_rerun_with_a_renamed_pytest_report_is_the_same_suite(self):
        renamed = {"pytest_html_path": "/home/u/cvs_reports/rvs_rc2/rvs_rc2.html"}
        runs = {
            "rc2": deck("rvs_cvs", "pass", generated_at="2026-11-09 08:00 UTC", provenance=renamed),
            "preview": deck("rvs_cvs", "fail", generated_at="2026-11-10 08:00 UTC"),
        }
        for folder, data in runs.items():
            (self.root / folder).mkdir()
            (self.root / folder / "rvs_run_deck.json").write_bytes(json.dumps(data).encode("utf-8"))
        summary = self.consolidate(str(self.root)).summary
        self.assertEqual([suite["id"] for suite in summary["suites"]], ["rvs_cvs"])
        rvs = summary["suites"][0]
        self.assertEqual((rvs["status"], [run["status"] for run in rvs["history"]]), ("fail", ["pass"]))

    def test_several_directories_go_to_the_current_directory(self):
        write_run(self.root / "health", "rvs_cvs", deck("rvs_cvs"))
        write_run(self.root / "network", "rccl_perf", deck("rccl", "record", "series"))
        self.out.mkdir()
        with patch("pathlib.Path.cwd", return_value=self.out):
            result = self.consolidate("%s,%s" % (self.root / "health", self.root / "network"))
        self.assertEqual(result.zip_path.parent, self.out.resolve())
        self.assertEqual(len(result.summary["suites"]), 2)

    def test_suite_left_out_with_its_directory(self):
        write_run(self.root / "health", "rvs_cvs", deck("rvs_cvs"))
        write_run(self.root / "network", "rccl_perf", deck("rccl", "record", "series"))
        result = self.consolidate(str(self.root / "health"))
        self.assertEqual([suite["id"] for suite in result.summary["suites"]], ["rvs_cvs"])
        self.assertEqual(result.summary["verdict"], "all_passed")

    def test_unknown_suite_is_uncategorized_with_a_warning(self):
        write_run(self.root, "brand_new", deck("brand_new"))
        result = self.consolidate(str(self.root))
        self.assertEqual(result.summary["suites"][0]["category"], "Uncategorized")
        self.assertEqual([warning["code"] for warning in result.summary["warnings"]], ["unknown_suite_id"])
        _, files = self.read_zip(result.zip_path)
        page = files["index.html"].decode("utf-8")
        data = json.loads(
            page.split('<script type="application/json" id="report-data">', 1)[1].split("</script>", 1)[0]
        )
        self.assertEqual(data["areas"][-1], "Uncategorized")

    def test_deck_without_a_timestamp_still_counts(self):
        write_run(self.root, "rvs_cvs", deck("rvs_cvs", generated_at=""))
        summary = self.consolidate(str(self.root)).summary
        self.assertEqual(summary["suites"][0]["status"], "pass")
        self.assertEqual(summary["generated"], "Unavailable")
        self.assertEqual([warning["code"] for warning in summary["warnings"]], ["missing_field"])


class TestFailures(ReportCase):
    def test_missing_directory(self):
        with self.assertRaisesRegex(ConsolidationError, "Directory not found: .*missing"):
            consolidate(str(self.root / "missing"))

    def test_no_decks(self):
        with self.assertLogs(level="INFO"):
            with self.assertRaisesRegex(ConsolidationError, "No Run Decks found under"):
                consolidate(str(self.root))

    def test_output_that_cannot_be_written(self):
        write_run(self.root, "rvs_cvs", deck("rvs_cvs"))
        with patch.object(report.tempfile, "mkdtemp", side_effect=PermissionError("read-only")):
            with self.assertLogs(level="INFO"):
                with self.assertRaisesRegex(ConsolidationError, "Cannot write to"):
                    consolidate(str(self.root))

    def test_failure_while_writing_leaves_nothing_behind(self):
        write_run(self.root, "rvs_cvs", deck("rvs_cvs"))
        with patch.object(report.writer, "write_zip", side_effect=OSError("No space left on device")):
            with self.assertLogs(level="INFO"):
                with self.assertRaisesRegex(ConsolidationError, "No space left on device"):
                    consolidate(str(self.root), output_dir=str(self.out))
        self.assertEqual(list(self.out.iterdir()), [])


class TestHelpers(ReportCase):
    def test_resolve_log_dirs(self):
        (self.root / "a").mkdir()
        (self.root / "b").mkdir()
        dirs = resolve_log_dirs(" %s , %s,%s, " % (self.root / "a", self.root / "b", self.root / "a"))
        self.assertEqual(dirs, [(self.root / "a").resolve(), (self.root / "b").resolve()])
        self.assertEqual(resolve_log_dirs([self.root / "a"]), [(self.root / "a").resolve()])
        with self.assertRaisesRegex(ConsolidationError, "No directory given"):
            resolve_log_dirs(" , ")

    def test_variant_id_is_safe_for_file_names(self):
        self.assertEqual(variant_id(found(self.root, deck("rvs_cvs", suite_stem="../evil name"))), "evil_name")
        self.assertEqual(variant_id(found(self.root, None, "deck.json")), "unknown")


class TestPublishedDecks(ReportCase):
    '''Decks written by the Run Deck publisher, read from their run folders and their bundles.'''

    def setUp(self):
        super().setUp()
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.addCleanup(
            setattr, HtmlReportManager, "_current_instance", getattr(HtmlReportManager, "_current_instance", None)
        )
        patches.enter_context(
            patch("cvs.lib.report.rundeck.generate_rundeck.build_inference_report_provenance", return_value={})
        )
        patches.enter_context(patch("cvs.lib.report.rundeck.generate_rundeck.cvs_version", return_value="test"))
        patches.enter_context(patch("cvs.lib.report_plugins.sys.argv", ["cvs"]))

    def publish(self, run_dir, suite, store):
        run_dir.mkdir(parents=True)
        html_path = run_dir / ("%s.html" % suite)
        html_path.write_text('<html><body><table id="environment"></table></body></html>', encoding="utf-8")
        config = SimpleNamespace(
            _suite_name=suite,
            _test_html_dir="%s_html" % suite,
            _suite_report_config=None,
            option=SimpleNamespace(htmlpath=str(html_path), log_file=None, self_contained_html=True),
        )
        self.assertTrue(try_auto_register_suite_report(config))
        session, manager = SimpleNamespace(config=config), HtmlReportManager(config)
        with patch("cvs.lib.report.rundeck.generate_rundeck.get_session_results", return_value=store):
            self.assertIsNotNone(generate_rundeck(session, manager))
        manager.create_zip_bundle(session)

    def test_published_decks_are_consolidated_once_each(self):
        nodes = {
            "10.0.0.1_node-01": {"status": "pass"},
            "10.0.0.2_node-02": {"status": "fail", "items": [{"name": "fp8", "status": "fail", "message": "fp8 low"}]},
        }
        health = {"cvs_results_dict": {"_meta": {"cluster": "helios"}, "groups": {"gst": {"nodes": nodes}}}}
        rccl = {"cvs_results_dict": _graph(), "variant_config": variant_from_config({}, {}, "rccl_perf")}
        self.publish(self.root / "run-rvs", "rvs_cvs", health)
        self.publish(self.root / "run-rccl", "rccl_perf", rccl)

        result = self.consolidate(str(self.root))
        self.assertEqual((len(result.found), len(result.duplicates)), (4, 2))
        suites = {suite["id"]: suite for suite in result.summary["suites"]}
        self.assertEqual(sorted(suites), ["rccl_perf", "rvs_cvs"])
        rvs, rccl_suite = suites["rvs_cvs"], suites["rccl_perf"]
        self.assertEqual((rvs["name"], rvs["status"], rvs["cluster"]), ("RVS", "fail", "helios"))
        self.assertEqual(rvs["failedNodes"], ["10.0.0.2_node-02"])
        self.assertEqual(
            (rccl_suite["status"], rccl_suite["unit"], rccl_suite["total"]), ("record", "recorded result rows", 3)
        )
        self.assertEqual(result.summary["verdict"], "needs_attention")
        self.assertEqual(
            result.summary["manifest"]["hosts"][1], {"host": "node-02", "suites": ["RVS"], "failed_in": ["RVS"]}
        )

        _, files = self.read_zip(result.zip_path)
        for suite in suites.values():
            for key in ("reportUrl", "viewerUrl", "jsonUrl", "pytestUrl"):
                with self.subTest(suite=suite["id"], link=key):
                    self.assertIn(suite[key], files)
        detail = json.loads(files["data/details/rvs_cvs.json"])
        self.assertEqual(detail["evidence"][0]["message"], "fp8 low")
        for key in ("reportUrl", "viewerUrl"):
            with self.subTest(page=key):
                self.assertIn(b'<a id="cvs-consolidated-report-link" class="cvs-back"', files[rvs[key]])


class TestAcceptanceSummary(ReportCase):
    BUNDLE_NAME = "rvs_cvs_2026-12-08T195501.zip"

    def write_attempt(self, manifest=True, **fields):
        '''An attempt folder holding one run bundle and the summary that names it.'''
        attempt = self.root / "accept-1"
        write_run(
            attempt / "suites", "rvs_cvs", deck("rvs_cvs"), run_id="local-1", folder=False, bundle="2026-12-08T195501"
        )
        data = acceptance_summary(**fields)
        summary_path = attempt / "acceptance_compliance_summary.json"
        summary_path.write_text(json.dumps(data), encoding="utf-8")
        if manifest:
            (attempt / "acceptance_manifest.json").write_text("{}", encoding="utf-8")
        return attempt, summary_path

    def page_data(self, files):
        page = files["index.html"].decode("utf-8")
        payload = page.split('<script type="application/json" id="report-data">', 1)[1].split("</script>", 1)[0]
        return page, json.loads(payload)

    def test_the_section_and_the_summary_files_are_in_the_report(self):
        attempt, summary_path = self.write_attempt()
        result = self.consolidate(str(attempt), acceptance_summary=str(summary_path))
        _, files = self.read_zip(result.zip_path)
        page, data = self.page_data(files)
        self.assertIn(".acc-verdict", page)
        section = data["acceptance"]
        self.assertEqual(section["verdict"], "Customer Acceptance - FAILED (1 of 2 requirements failed)")
        self.assertEqual(section["links"]["summaryUrl"], "acceptance/acceptance_compliance_summary.json")
        self.assertIn("acceptance/acceptance_compliance_summary.json", files)
        self.assertIn("acceptance/acceptance_manifest.json", files)
        self.assertNotIn("acceptance", json.loads(files["summary.json"]))

    def test_a_requirement_links_to_the_suite_page_built_from_its_bundle(self):
        attempt, summary_path = self.write_attempt()
        result = self.consolidate(str(attempt), acceptance_summary=str(summary_path))
        _, files = self.read_zip(result.zip_path)
        _, data = self.page_data(files)
        urls = {req["id"]: req["suiteUrl"] for req in data["acceptance"]["requirements"]}
        self.assertEqual(urls, dict.fromkeys(("R-01", "R-02", "R-03"), "suites/rvs_cvs.html"))
        self.assertIn("suites/rvs_cvs.html", files)

    def test_without_the_flag_the_report_has_no_acceptance_section(self):
        attempt, _ = self.write_attempt()
        result = self.consolidate(str(attempt))
        _, files = self.read_zip(result.zip_path)
        page, data = self.page_data(files)
        self.assertNotIn("acceptance", data)
        self.assertNotIn(".acc-verdict", page)
        self.assertFalse([name for name in files if name.startswith("acceptance/")])

    def test_a_rerun_over_the_same_folder_reports_the_same_suites(self):
        attempt, summary_path = self.write_attempt()
        first = self.consolidate(str(attempt), acceptance_summary=str(summary_path))
        second = self.consolidate(str(attempt), acceptance_summary=str(summary_path))
        self.assertEqual([s["id"] for s in first.summary["suites"]], [s["id"] for s in second.summary["suites"]])
        self.assertEqual((len(first.found), len(second.found)), (1, 1))

    def test_a_missing_manifest_copy_warns_and_the_report_is_still_written(self):
        attempt, summary_path = self.write_attempt(manifest=False)
        result = self.consolidate(str(attempt), acceptance_summary=str(summary_path))
        self.assertEqual([w["code"] for w in result.summary["warnings"]], ["acceptance_file_missing"])
        _, files = self.read_zip(result.zip_path)
        self.assertNotIn("acceptance/acceptance_manifest.json", files)

    def test_an_unreadable_summary_stops_before_anything_is_written(self):
        attempt, summary_path = self.write_attempt()
        summary_path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ConsolidationError, "not valid JSON"):
            consolidate(str(attempt), output_dir=str(self.out), acceptance_summary=str(summary_path))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
