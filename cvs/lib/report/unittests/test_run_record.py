'''Unit tests for the suite run record (start, finish, elapsed time, node set).'''

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from _pytest.stash import Stash

from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.provenance import provenance_run_card_rows
from cvs.lib.report.rundeck.dataset_builders import series  # noqa: F401
from cvs.lib.report.rundeck.payload import build_rundeck_payload
from cvs.lib.report.run_record import (
    cluster_file_nodes,
    elapsed_text,
    mark_run_started,
    run_record_fields,
    run_record_rows,
)

_START = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
_END = datetime(2026, 12, 2, 12, 3, 5, tzinfo=timezone.utc)


def _config():
    return SimpleNamespace(stash=Stash())


class _ClusterFile:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        with handle:
            handle.write(self.content)
        self.path = handle.name
        return self.path

    def __exit__(self, *exc):
        os.unlink(self.path)


class TestMarkRunStarted(unittest.TestCase):
    def test_first_call_wins(self):
        config = _config()
        mark_run_started(config, wall_clock=_START, monotonic=100.0)
        mark_run_started(config, wall_clock=_END, monotonic=900.0)
        fields = run_record_fields(config, wall_clock=_END, monotonic=200.0)
        self.assertEqual(fields["run_started_at"], "2026-12-02 10:00:00 UTC")
        self.assertEqual(fields["run_elapsed_s"], "100")


class TestRunRecordFields(unittest.TestCase):
    def test_timing_uses_monotonic_clock_for_elapsed(self):
        config = _config()
        mark_run_started(config, wall_clock=_START, monotonic=1000.0)
        fields = run_record_fields(config, wall_clock=_END, monotonic=1000.0 + 7385.4)
        self.assertEqual(
            fields,
            {
                "run_started_at": "2026-12-02 10:00:00 UTC",
                "run_finished_at": "2026-12-02 12:03:05 UTC",
                "run_elapsed_s": "7385",
            },
        )

    def test_negative_elapsed_clamps_to_zero(self):
        config = _config()
        mark_run_started(config, wall_clock=_START, monotonic=50.0)
        self.assertEqual(run_record_fields(config, wall_clock=_END, monotonic=10.0)["run_elapsed_s"], "0")

    def test_without_start_has_no_timing(self):
        self.assertEqual(run_record_fields(_config(), wall_clock=_END, monotonic=1.0), {})

    def test_config_without_stash_has_no_timing(self):
        self.assertEqual(run_record_fields(SimpleNamespace(), wall_clock=_END, monotonic=1.0), {})

    def test_nodes_come_from_cluster_file_sorted(self):
        config = _config()
        with _ClusterFile(json.dumps({"node_dict": {"node-b": {}, "node-a": {}, "node-c": {}}})) as path:
            fields = run_record_fields(config, cluster_file=path)
        self.assertEqual(fields["run_nodes"], "node-a,node-b,node-c")
        self.assertEqual(fields["run_node_count"], "3")

    def test_runtime_nodes_override_cluster_file_and_set_count(self):
        with _ClusterFile(json.dumps({"node_dict": {"node-a": {}, "node-b": {}, "node-c": {}}})) as path:
            fields = run_record_fields(_config(), cluster_file=path, nodes="node-b,node-a")
        self.assertEqual(fields["run_nodes"], "node-b,node-a")
        self.assertEqual(fields["run_node_count"], "2")

    def test_empty_runtime_nodes_fall_back_to_cluster_file(self):
        with _ClusterFile(json.dumps({"node_dict": {"node-a": {}}})) as path:
            fields = run_record_fields(_config(), cluster_file=path, nodes="")
        self.assertEqual(fields["run_nodes"], "node-a")
        self.assertEqual(fields["run_node_count"], "1")


class TestClusterFileNodes(unittest.TestCase):
    def test_missing_path_is_empty(self):
        self.assertEqual(cluster_file_nodes(""), [])
        self.assertEqual(cluster_file_nodes(None), [])

    def test_unreadable_file_is_empty(self):
        self.assertEqual(cluster_file_nodes("/nonexistent/cluster.json"), [])

    def test_invalid_json_is_empty(self):
        with _ClusterFile("{not json") as path:
            self.assertEqual(cluster_file_nodes(path), [])

    def test_non_object_json_is_empty(self):
        with _ClusterFile("[1, 2]") as path:
            self.assertEqual(cluster_file_nodes(path), [])

    def test_node_dict_not_a_dict_is_empty(self):
        with _ClusterFile(json.dumps({"node_dict": ["a", "b"]})) as path:
            self.assertEqual(cluster_file_nodes(path), [])


class TestElapsedText(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(elapsed_text(7385), "2 h 03 min 05 s")
        self.assertEqual(elapsed_text("125"), "2 min 05 s")
        self.assertEqual(elapsed_text(9), "9 s")
        self.assertEqual(elapsed_text(0), "0 s")

    def test_unparseable_is_returned_unchanged(self):
        self.assertEqual(elapsed_text("n/a"), "n/a")


class TestRunRecordRows(unittest.TestCase):
    _PROV = {
        "run_started_at": "2026-12-02 10:00:00 UTC",
        "run_finished_at": "2026-12-02 12:03:05 UTC",
        "run_elapsed_s": "7385",
        "run_nodes": "node-a,node-b",
        "run_node_count": "2",
    }

    def test_rows_for_all_fields(self):
        self.assertEqual(
            run_record_rows(self._PROV),
            [
                ("Started", "2026-12-02 10:00:00 UTC", False),
                ("Finished", "2026-12-02 12:03:05 UTC", False),
                ("Elapsed", "2 h 03 min 05 s", False),
                ("Node set", "2: node-a, node-b", False),
            ],
        )

    def test_no_fields_no_rows(self):
        self.assertEqual(run_record_rows({}), [])

    def test_large_node_set_shows_count_and_first_eight(self):
        nodes = [f"node-{index:04d}" for index in range(2000)]
        provenance = {"run_nodes": ",".join(nodes), "run_node_count": "2000"}
        self.assertEqual(
            run_record_rows(provenance),
            [("Node set", f"2000: {', '.join(nodes[:8])}, … +1992 more", False)],
        )
        self.assertEqual(provenance["run_nodes"], ",".join(nodes))

    def test_prefill_and_decode_nodes_follow_the_node_set(self):
        provenance = {"run_nodes": "node-a,node-b", "prefill_nodes": "node-a", "decode_nodes": "node-b"}
        self.assertEqual(
            run_record_rows(provenance),
            [
                ("Node set", "2: node-a, node-b", False),
                ("Prefill nodes", "node-a", False),
                ("Decode nodes", "node-b", False),
            ],
        )

    def test_role_nodes_are_capped_like_the_node_set(self):
        nodes = [f"node-{index:02d}" for index in range(10)]
        rows = dict((label, value) for label, value, _link in run_record_rows({"decode_nodes": ",".join(nodes)}))
        self.assertEqual(rows, {"Decode nodes": f"{', '.join(nodes[:8])}, … +2 more"})

    def test_no_role_rows_without_role_nodes(self):
        labels = [label for label, _value, _link in run_record_rows(self._PROV)]
        self.assertNotIn("Prefill nodes", labels)
        self.assertNotIn("Decode nodes", labels)

    def test_zero_elapsed_still_shown(self):
        self.assertIn(("Elapsed", "0 s", False), run_record_rows({"run_elapsed_s": "0"}))

    def test_provenance_rows_include_run_record(self):
        labels = [label for label, _value, _link in provenance_run_card_rows(dict(self._PROV, cvs_version="1.0"))]
        for label in ("Started", "Finished", "Elapsed", "Node set"):
            self.assertIn(label, labels)

    def test_ibperf_and_rccl_decks_show_run_record(self):
        rccl_variant = SimpleNamespace(
            framework="rccl",
            nnodes=2,
            mpi_params={"no_of_nodes": "2", "no_of_local_ranks": "8"},
            rccl_test_params={"rccl_collective": ["all_reduce_perf"]},
            cvs_params={},
            enforce_thresholds=False,
        )
        rccl_results = {"all_reduce_perf": {"1024": {"bus_bw": 1.0}}}
        ibperf_results = {"test_ib_bw_perf[ib_write_bw]": {"status": "fail", "reason": "x"}}
        for profile_name, store in (
            ("rccl", {"cvs_results_dict": rccl_results, "variant_config": rccl_variant}),
            ("ib_perf_bw_test", {"cvs_results_dict": ibperf_results, "variant_config": {"node_count": 2}}),
        ):
            with self.subTest(profile=profile_name):
                payload = build_rundeck_payload(
                    profile=load_json_profile(profile_name),
                    store=store,
                    provenance=dict(self._PROV),
                    cvs_version="1.0.0",
                )
                rows = {label: value for label, value, _link in payload["run_card_display"]}
                self.assertEqual(rows["Elapsed"], "2 h 03 min 05 s")
                self.assertEqual(rows["Node set"], "2: node-a, node-b")
                self.assertEqual(payload["provenance"]["run_elapsed_s"], "7385")


if __name__ == "__main__":
    unittest.main()
