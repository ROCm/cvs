'''Tests for reading the GPU model and ROCm version for Run Deck run cards.'''

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from cvs.lib.report import platform_info


def _handle(arch_texts, rocm_texts):
    '''A fake cluster handle: ``.exec(cmd)`` returns canned output per host; the arch probe mentions rocm-smi.'''
    handle = MagicMock()

    def run(cmd, *args, **kwargs):
        return dict(arch_texts) if "rocm-smi" in cmd else dict(rocm_texts)

    handle.exec.side_effect = run
    return handle


def _item(config, **funcargs):
    return SimpleNamespace(config=config, funcargs=funcargs)


class TestSummarize(unittest.TestCase):
    def test_a_value_every_node_shares(self):
        self.assertEqual(platform_info.summarize(["MI355X", "MI355X"]), "MI355X")

    def test_differing_values_are_listed_with_node_counts(self):
        self.assertEqual(platform_info.summarize(["7.0.0", "7.0.0", "6.4.1"]), "7.0.0 (2 nodes), 6.4.1 (1 node)")

    def test_values_that_could_not_be_read(self):
        self.assertEqual(platform_info.summarize([None, ""]), "unknown")
        self.assertEqual(platform_info.summarize(["7.0.0", None]), "7.0.0 (1 node), unknown (1 node)")
        self.assertEqual(platform_info.summarize([]), "unknown")


class TestCollectPlatform(unittest.TestCase):
    def test_reads_every_node(self):
        handle = _handle(
            {"n0": "Card series: AMD Instinct MI355X", "n1": "Card series: AMD Instinct MI355X"},
            {"n0": "7.0.0-42", "n1": "6.4.1"},
        )
        self.assertEqual(
            platform_info.collect_platform(handle),
            {"gpu_model": "MI355X", "rocm_version": "6.4.1 (1 node), 7.0.0 (1 node)"},
        )

    def test_unreadable_output(self):
        handle = _handle({"n0": ""}, {"n0": ""})
        self.assertEqual(platform_info.collect_platform(handle), {"gpu_model": "unknown", "rocm_version": "unknown"})


class TestAddPlatformRows(unittest.TestCase):
    def test_adds_the_recorded_rows_after_the_existing_ones(self):
        rows = platform_info.add_platform_rows(
            [("Cluster", "helios", False)], {"gpu_model": "MI355X", "rocm_version": "7.0.0"}
        )
        self.assertEqual(
            rows,
            [("Cluster", "helios", False), ("GPU model", "MI355X", False), ("ROCm version", "7.0.0", False)],
        )

    def test_a_row_the_deck_already_has_is_kept_as_it_is(self):
        rows = platform_info.add_platform_rows(
            [("GPU model", "MI300X (deck)", False)], {"gpu_model": "MI355X", "rocm_version": "7.0.0"}
        )
        self.assertEqual(rows, [("GPU model", "MI300X (deck)", False), ("ROCm version", "7.0.0", False)])

    def test_nothing_is_added_when_no_platform_was_read(self):
        self.assertEqual(
            platform_info.add_platform_rows([("Cluster", "helios", False)], {}), [("Cluster", "helios", False)]
        )


class TestRecordPlatformOnce(unittest.TestCase):
    def test_first_test_with_a_handle_records_the_platform_for_the_session(self):
        config = SimpleNamespace()
        platform_info.record_platform_once(_item(config, cluster_dict={}))
        self.assertEqual(platform_info.recorded_platform(config), {})
        with self.assertLogs(platform_info.log, level="INFO"):
            platform_info.record_platform_once(
                _item(config, orch=_handle({"n0": "AMD Instinct MI300X"}, {"n0": "7.0.0"}))
            )
        self.assertEqual(platform_info.recorded_platform(config), {"gpu_model": "MI300X", "rocm_version": "7.0.0"})

    def test_later_tests_do_not_read_it_again(self):
        config = SimpleNamespace()
        with self.assertLogs(platform_info.log, level="INFO"):
            platform_info.record_platform_once(
                _item(config, phdl=_handle({"n0": "AMD Instinct MI300X"}, {"n0": "7.0.0"}))
            )
        later = _handle({"n0": "AMD Instinct MI355X"}, {"n0": "7.1.0"})
        platform_info.record_platform_once(_item(config, orch=later))
        later.exec.assert_not_called()
        self.assertEqual(platform_info.recorded_platform(config)["gpu_model"], "MI300X")

    def test_a_failed_read_is_logged_once_and_never_raises(self):
        config = SimpleNamespace()
        broken = MagicMock()
        broken.exec.side_effect = OSError("connection reset")
        with self.assertLogs(platform_info.log, level="WARNING") as logs:
            platform_info.record_platform_once(_item(config, orch=broken))
        self.assertIn("connection reset", logs.output[0])
        self.assertEqual(platform_info.recorded_platform(config), {"gpu_model": "unknown", "rocm_version": "unknown"})
        retry = _handle({"n0": "AMD Instinct MI300X"}, {"n0": "7.0.0"})
        platform_info.record_platform_once(_item(config, orch=retry))
        retry.exec.assert_not_called()


if __name__ == "__main__":
    unittest.main()
