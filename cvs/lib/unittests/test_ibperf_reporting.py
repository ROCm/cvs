'''Unit tests for cvs/lib/ibperf_reporting.py: ibperf results in the status_matrix Run Deck shape.'''

import unittest

from cvs.lib.ibperf_reporting import (
    OUTLIER,
    RUN_STATUS_GROUP,
    UNAVAILABLE,
    record_bw_results,
    record_lat_results,
    record_path_gate,
    record_test_failure,
)
from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.payload import build_rundeck_payload
from cvs.lib.report.rundeck.render import render_rundeck_html

HOSTS = ["host-a", "host-b", "host-c", "host-d"]
VARIANT = {
    "hosts": HOSTS,
    "expected_results": {"ib_write_bw": {"8192": {"8": "180.0"}}},
    "verify_bw": "True",
    "ib_bw_test_list": ["ib_write_bw"],
}
WRITE = "ib_write_bw · client → server, 2 node pairs"
LAT = "ib_write_lat · client ↔ server, 2 node pairs"


def _bw(value_of):
    return {host: {nic: {"bw": str(value_of(host, nic))} for nic in (0, 1)} for host in HOSTS}


def _fleet():
    """host-a NIC 0 misses the 8 KiB QP 8 threshold; the host-c/host-d NIC 1 link runs at half rate at 64 KiB."""
    store = {}
    record_bw_results(
        store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 170.0 if (h, n) == ("host-a", 0) else 185.0), VARIANT
    )
    record_bw_results(store, "ib_write_bw", 8192, "16", _bw(lambda h, n: 200.0), VARIANT)
    for qp in ("16", "8"):
        record_bw_results(
            store, "ib_write_bw", 65536, qp, _bw(lambda h, n: 190.0 if n == 1 and h in ("host-c", "host-d") else 380.0)
        )
    for size in (2, 8192, 65536, 1 << 20):
        lat = {h: {n: {"t_avg": "2.0", "t_typical": "1.9", "t_99_pct": "2.0"} for n in (0, 1)} for h in HOSTS}
        if size == 2:
            lat["host-b"][0]["t_99_pct"] = "9.0"
        record_lat_results(store, "ib_write_lat", size, lat)
    return store


def _payload(store):
    return build_rundeck_payload(
        profile=load_json_profile("ib_perf_bw_test"),
        store={"cvs_results_dict": store, "variant_config": {"node_count": 4, **VARIANT}},
        cvs_version="1.0.0",
    )


class TestRecord(unittest.TestCase):
    def test_keeps_failed_instances_and_runs_as_unavailable(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 65536, "8", {"host-a": {0: {"bw": "390.5"}, 1: {}}})
        record_bw_results(store, "ib_write_bw", 2, "8", {"host-a": {0: {"bw": "N/A"}}})
        self.assertEqual(
            store["_ibperf"]["bw"],
            {
                "ib_write_bw|gpu_switch_gpu|8|65536": {"host-a": {"0": {"bw": 390.5}, "1": None}},
                "ib_write_bw|gpu_switch_gpu|8|2": {"host-a": {"0": None}},
            },
        )


class TestDeck(unittest.TestCase):
    def test_groups_are_titled_by_direction_with_qp_lines_and_split_latency(self):
        groups = _fleet()["groups"]
        self.assertEqual(list(groups), [WRITE, LAT, RUN_STATUS_GROUP])
        self.assertEqual(list(groups[WRITE]["nodes"]), ["QP 8", "QP 16"])
        qp8 = groups[WRITE]["nodes"]["QP 8"]
        self.assertEqual(qp8["series"][1]["points"], [["8K", 170.0], ["64K", 190.0]])
        worst = groups[LAT]["nodes"]["worst NIC p99"]
        self.assertEqual([s["name"] for s in worst["series"]], ["Latency, up to 32 KiB", "Latency, from 32 KiB"])
        self.assertEqual(groups[RUN_STATUS_GROUP]["nodes"], {"ib_write_bw · QP 8 · 8K": {"status": "fail"}})
        charts = [cell["status"] for name in (WRITE, LAT) for cell in groups[name]["nodes"].values()]
        self.assertEqual(set(charts), {"na"})

    def test_heatmap_flags_nics_below_95_percent_of_median(self):
        heat = _fleet()["_meta"]["nic_grid"]["heatmaps"][0]
        self.assertEqual(heat["rows"], ["node00 ↔ node01", "node01 ↔ node00", "node02 ↔ node03", "node03 ↔ node02"])
        self.assertEqual(heat["values"][2], [100.0, 50.0])
        self.assertEqual((heat["threshold"], heat["direction"]), (95, "higher"))

    def test_results_table_has_a_row_per_run_with_threshold_status(self):
        table = _fleet()["_meta"]["results_table"]
        rows = [dict(zip(table["headers"], row)) for row in table["rows"]]
        self.assertEqual(len(rows), 8)
        self.assertEqual(
            [rows[0][k] for k in ("Median BW", "Min BW", "Slowest NIC", "BW threshold", "Status")],
            [185.0, 170.0, "node00 NIC 0", "180", "fail"],
        )
        self.assertEqual([row["Status"] for row in rows[1:5]], [OUTLIER, "—", OUTLIER, OUTLIER])
        self.assertEqual(
            [rows[4][k] for k in ("Test", "Message size", "Median typical", "Median p99", "Worst p99")],
            ["ib_write_lat", "2B", 1.9, 2.0, 9.0],
        )

    def test_outliers_are_flagged_in_status_and_heatmap_but_do_not_fail(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 185.0), VARIANT)
        record_bw_results(
            store, "ib_write_bw", 65536, "8", _bw(lambda h, n: 190.0 if (h, n) == ("host-c", 1) else 380.0)
        )
        lat = {h: {n: {"t_avg": "2.0", "t_typical": "1.9", "t_99_pct": "2.0"} for n in (0, 1)} for h in HOSTS}
        lat["host-b"][0]["t_99_pct"] = "9.0"
        record_lat_results(store, "ib_write_lat", 2, lat)
        self.assertEqual([row[10] for row in store["_meta"]["results_table"]["rows"]], ["pass", OUTLIER, OUTLIER])
        self.assertEqual(store["_meta"]["nic_grid"]["heatmaps"][0]["values"][2], [100.0, 50.0])
        self.assertEqual(store["groups"][RUN_STATUS_GROUP]["nodes"], {"ib_write_bw · QP 8 · 8K": {"status": "pass"}})
        self.assertEqual(_payload(store)["overall_status"], "pass")

    def test_min_bw_and_worst_p99_round_like_the_medians(self):
        store = {}
        record_bw_results(
            store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 170.123456 if (h, n) == ("host-a", 0) else 185.0)
        )
        lat = {h: {n: {"t_avg": "2.0", "t_typical": "1.9", "t_99_pct": "2.0"} for n in (0, 1)} for h in HOSTS}
        lat["host-b"][0]["t_99_pct"] = "9.87654"
        record_lat_results(store, "ib_write_lat", 2, lat)
        bw_row, lat_row = store["_meta"]["results_table"]["rows"]
        self.assertEqual((bw_row[4], lat_row[8]), (170.12, 9.88))

    def test_threshold_misses_fail_only_when_verify_bw_is_on(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 170.0), {**VARIANT, "verify_bw": "False"})
        self.assertEqual(store["groups"][WRITE]["nodes"]["QP 8"]["status"], "na")
        self.assertEqual(store["_meta"]["results_table"]["rows"][0][9:11], ["180", "—"])
        self.assertEqual(_payload(store)["overall_status"], "na")

    def test_collection_failures_show_as_unavailable_and_fail_the_deck(self):
        variant = {**VARIANT, "verify_bw": "False"}
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", {h: {0: {}, 1: {}} for h in HOSTS}, variant)
        partial = _bw(lambda h, n: 380.0)
        partial["host-b"][1] = {}
        record_bw_results(store, "ib_write_bw", 65536, "8", partial, variant)
        self.assertEqual(store["_meta"]["nic_grid"]["heatmaps"][0]["values"][1], [100.0, UNAVAILABLE])
        rows = store["_meta"]["results_table"]["rows"]
        self.assertEqual([rows[0][k] for k in (3, 4, 10, 11)], ["—", "—", UNAVAILABLE, 0])
        self.assertEqual([rows[1][k] for k in (3, 10, 11)], [380.0, UNAVAILABLE, 7])
        self.assertEqual(
            store["groups"][RUN_STATUS_GROUP]["nodes"],
            {"ib_write_bw · QP 8 · 8K": {"status": "fail"}, "ib_write_bw · QP 8 · 64K": {"status": "fail"}},
        )
        self.assertEqual(_payload(store)["overall_status"], "fail")

    def test_instances_the_suite_did_not_return_are_unavailable(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 380.0), VARIANT)
        partial = _bw(lambda h, n: 380.0)
        del partial["host-b"][1]
        record_bw_results(store, "ib_write_bw", 65536, "8", partial, VARIANT)
        record_bw_results(store, "ib_write_bw", 1 << 20, "8", {h: {} for h in HOSTS}, VARIANT)
        self.assertEqual(
            [row[10] for row in store["_meta"]["results_table"]["rows"]], ["pass", UNAVAILABLE, UNAVAILABLE]
        )
        self.assertEqual(store["_meta"]["nic_grid"]["heatmaps"][0]["values"][1], [UNAVAILABLE, UNAVAILABLE])

    def test_a_missing_nic_fails_only_its_own_size(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 380.0), VARIANT)
        partial = _bw(lambda h, n: 380.0)
        del partial["host-b"][1]
        record_bw_results(store, "ib_write_bw", 65536, "8", partial, VARIANT)
        record_bw_results(store, "ib_write_bw", 1 << 20, "8", _bw(lambda h, n: 380.0), VARIANT)
        self.assertEqual([row[10] for row in store["_meta"]["results_table"]["rows"]], ["pass", UNAVAILABLE, "—"])
        self.assertEqual(
            store["groups"][RUN_STATUS_GROUP]["nodes"],
            {"ib_write_bw · QP 8 · 8K": {"status": "pass"}, "ib_write_bw · QP 8 · 64K": {"status": "fail"}},
        )
        self.assertEqual(store["groups"][WRITE]["nodes"]["QP 8"]["status"], "na")
        self.assertEqual(_payload(store)["overall_status"], "fail")

    def test_read_latency_server_side_is_not_unavailable(self):
        store = {}
        lat = {"t_avg": "2.0", "t_typical": "1.9", "t_99_pct": "2.0"}
        record_lat_results(store, "ib_write_lat", 2, {h: {0: lat, 1: lat} for h in HOSTS})
        record_lat_results(store, "ib_read_lat", 2, {"host-a": {}, "host-b": {0: lat, 1: lat}})
        rows = store["_meta"]["results_table"]["rows"]
        self.assertEqual(
            [(row[0], row[10], row[11]) for row in rows], [("ib_read_lat", "—", 2), ("ib_write_lat", "—", 8)]
        )

    def test_an_uncharted_failed_test_fails_the_deck_and_is_listed(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 8192, "8", _bw(lambda h, n: 380.0), VARIANT)
        self.assertEqual(_payload(store)["overall_status"], "pass")
        record_test_failure(
            store, "test_build_ib_lat_perf_chart", "call", "Failed: No latency results\nfor ib_read_lat"
        )
        payload = _payload(store)
        self.assertEqual(payload["overall_status"], "fail")
        self.assertEqual(
            payload["datasets"]["status_matrix"]["meta"]["failed_tests"]["rows"],
            [["test_build_ib_lat_perf_chart", "call", "Failed: No latency results for ib_read_lat"]],
        )
        self.assertIn("<section class='panel' id='failed-tests'><h2>Failed tests</h2>", render_rundeck_html(payload))

    def test_deck_renders_run_card_groups_and_heatmap(self):
        payload = _payload(_fleet())
        self.assertEqual(payload["overall_status"], "fail")
        document = render_rundeck_html(payload)
        for text in (
            "node00 = host-a, node01 = host-b",
            f"<h3 class='chart-group-title'>{WRITE}</h3>",
            f"<h3 class='chart-group-title'>{LAT}</h3>",
            "NIC bandwidth at 64 KiB, worst % of fleet median over every test and QP",
            "does not affect validation gates",
        ):
            self.assertIn(text, document)


def _paths_store(verify="False"):
    store = {}
    variant = {**VARIANT, "verify_bw": verify, "ib_bw_test_list": ["ib_write_bw"]}
    for path in ("loopback", "gpu_switch_gpu"):
        for size in (2, 8388608):
            hosts = {"host-a": {0: {"bw": "300"}, 1: {"bw": "310"}}}
            record_bw_results(store, "ib_write_bw", size, "8", hosts, variant, path)
        record_lat_results(
            store, "ib_write_lat", 2, {"host-a": {0: {"t_avg": "2", "t_typical": "2", "t_99_pct": "2"}}}, variant, path
        )
    return store


class TestPathDeck(unittest.TestCase):
    def test_raw_keys_carry_the_path(self):
        store = _paths_store()
        self.assertIn("ib_write_bw|loopback|8|2", store["_ibperf"]["bw"])
        self.assertIn("ib_write_lat|gpu_switch_gpu|2", store["_ibperf"]["lat"])

    def test_multiple_paths_get_separate_titled_groups(self):
        groups = _paths_store()["groups"]
        self.assertEqual(
            [name for name in groups if name.startswith("ib_write_")],
            [
                "ib_write_bw · GPU to adjacent NIC, 1 node",
                "ib_write_bw · GPU to switch to GPU, client → server, 0 node pairs",
                "ib_write_lat · GPU to adjacent NIC, 1 node",
                "ib_write_lat · GPU to switch to GPU, client ↔ server, 0 node pairs",
            ],
        )

    def test_results_table_gains_a_path_column_only_with_non_default_paths(self):
        table = _paths_store()["_meta"]["results_table"]
        self.assertEqual(table["headers"][:3], ["Test", "Path", "QP"])
        self.assertEqual(len(table["headers"]), len(table["units"]))
        self.assertEqual(len(table["headers"]), len(table["align"]))
        self.assertEqual(
            [row[1] for row in table["rows"]][:4], ["loopback", "loopback", "gpu_switch_gpu", "gpu_switch_gpu"]
        )
        self.assertTrue(all(len(row) == len(table["headers"]) for row in table["rows"]))
        default_only = _fleet()["_meta"]["results_table"]
        self.assertNotIn("Path", default_only["headers"])

    def test_one_heatmap_per_path_each_at_its_own_largest_size(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 4096, "8", {"host-a": {0: {"bw": "1"}}}, VARIANT, "loopback")
        record_bw_results(store, "ib_write_bw", 65536, "8", {"host-a": {0: {"bw": "1"}}}, VARIANT, "nic_switch_nic")
        names = [heat["name"] for heat in store["_meta"]["nic_grid"]["heatmaps"]]
        self.assertEqual(len(names), 2)
        self.assertIn("4 KiB on GPU to adjacent NIC", names[0])
        self.assertIn("64 KiB on NIC to switch to NIC", names[1])

    def test_status_labels_include_the_path(self):
        store = _paths_store(verify="True")
        record_bw_results(
            store,
            "ib_write_bw",
            8192,
            "8",
            {"host-a": {0: {"bw": "1"}}},
            {**VARIANT, "ib_bw_test_list": ["ib_write_bw"]},
            "loopback",
        )
        labels = list(store["groups"].get(RUN_STATUS_GROUP, {}).get("nodes", {}))
        self.assertTrue(all("loopback" in label or "gpu_switch_gpu" in label for label in labels))

    def test_missing_instances_are_filled_per_path_not_across_paths(self):
        store = {}
        record_bw_results(store, "ib_write_bw", 2, "8", {"host-a": {0: {"bw": "1"}}}, VARIANT, "loopback")
        record_bw_results(
            store, "ib_write_bw", 2, "8", {"host-b": {0: {"bw": "1"}, 1: {"bw": "1"}}}, VARIANT, "nic_switch_nic"
        )
        table = store["_meta"]["results_table"]
        rows = {row[1]: dict(zip(table["headers"], row)) for row in table["rows"]}
        self.assertEqual(rows["loopback"]["NICs"], 1)
        self.assertEqual(rows["loopback"]["Status"], "—")


class TestPathGate(unittest.TestCase):
    VERDICT = {
        "node": "host-a",
        "instance": 0,
        "speed": 400000,
        "bar": 390.0,
        "peak": 395.123,
        "size": 8388608,
        "ok": True,
    }

    def test_gate_adds_a_status_row_and_a_path_bars_table(self):
        store = _paths_store(verify="True")
        record_path_gate(store, "ib_write_bw", "loopback", "8", [self.VERDICT])
        label = "ib_write_bw · loopback · QP 8 · peak vs bar"
        self.assertEqual(store["groups"][RUN_STATUS_GROUP]["nodes"][label], {"status": "pass"})
        table = store["_meta"]["path_gates"]
        self.assertEqual(
            table["rows"], [["ib_write_bw", "loopback", "8", "node00", 0, "400G", 395.12, "8M", "390", "pass"]]
        )
        self.assertEqual(len(table["headers"]), len(table["rows"][0]))

    def test_a_failed_instance_fails_the_deck(self):
        store = _paths_store(verify="True")
        record_path_gate(
            store, "ib_write_bw", "loopback", "8", [self.VERDICT, {**self.VERDICT, "instance": 1, "ok": False}]
        )
        label = "ib_write_bw · loopback · QP 8 · peak vs bar"
        self.assertEqual(store["groups"][RUN_STATUS_GROUP]["nodes"][label], {"status": "fail"})
        self.assertEqual(_payload(store)["overall_status"], "fail")

    def test_instances_with_no_bar_or_speed_are_listed_as_failed(self):
        store = _paths_store(verify="True")
        record_path_gate(
            store,
            "ib_write_bw",
            "loopback",
            "8",
            [
                {**self.VERDICT, "speed": 200000, "bar": None, "ok": False},
                {**self.VERDICT, "instance": 1, "speed": None, "bar": None, "ok": False},
            ],
        )
        rows = store["_meta"]["path_gates"]["rows"]
        self.assertEqual(
            [(row[5], row[8], row[9]) for row in rows], [("200G", "none", "fail"), ("unreadable", "none", "fail")]
        )
        self.assertEqual(_payload(store)["overall_status"], "fail")

    def test_no_verdicts_records_nothing(self):
        store = _paths_store()
        record_path_gate(store, "ib_write_bw", "loopback", "8", None)
        self.assertNotIn("gates", store["_ibperf"])
        self.assertEqual(store["_meta"]["path_gates"], {})

    def test_deck_without_gates_has_no_path_bars_table(self):
        self.assertEqual(_fleet()["_meta"]["path_gates"], {})

    def test_profile_renders_the_path_bars_card(self):
        store = _paths_store(verify="True")
        record_path_gate(store, "ib_write_bw", "loopback", "8", [self.VERDICT])
        html = render_rundeck_html(_payload(store))
        self.assertIn("Path bars", html)


if __name__ == "__main__":
    unittest.main()
