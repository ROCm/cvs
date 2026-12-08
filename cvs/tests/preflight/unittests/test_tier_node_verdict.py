"""Unit tests for the Node Smoke tier node roll-up verdict."""

import unittest
from unittest.mock import patch

import pytest

from cvs.tests.preflight import preflight_checks
from cvs.tests.preflight.preflight_checks import _report_tier_node_verdict


class TestReportTierNodeVerdict(unittest.TestCase):
    def _run(self, results):
        with patch.object(preflight_checks, 'preflight_update_test_result') as update:
            with patch.object(preflight_checks, 'log') as log:
                try:
                    _report_tier_node_verdict('Tier', results)
                    failure = None
                except pytest.fail.Exception as exc:
                    failure = str(exc)
        return failure, log, update

    def test_all_passing_logs_full_count(self):
        failure, log, update = self._run(
            {'total_nodes': 4, 'passing_nodes': ['a', 'b', 'c', 'd'], 'failed_nodes': [], 'unknown_nodes': []}
        )
        self.assertIsNone(failure)
        log.info.assert_called_once_with("%s PASS on %d/%d nodes", 'Tier', 4, 4)
        update.assert_called_once_with()

    def test_no_passing_nodes_with_nodes_reported_fails(self):
        failure, log, update = self._run(
            {'total_nodes': 4, 'passing_nodes': [], 'failed_nodes': [], 'unknown_nodes': []}
        )
        self.assertIn('no passing node (4 reported)', failure)
        log.info.assert_not_called()
        update.assert_called_once_with()

    def test_no_node_results_fail_the_row(self):
        failure, log, update = self._run(
            {'total_nodes': 0, 'passing_nodes': [], 'failed_nodes': [], 'unknown_nodes': []}
        )
        self.assertIn('no passing node (0 reported)', failure)
        log.info.assert_not_called()
        update.assert_called_once_with()

    def test_failed_nodes_fail_the_row(self):
        failure, _, _ = self._run(
            {'total_nodes': 2, 'passing_nodes': ['a'], 'failed_nodes': ['b'], 'unknown_nodes': []}
        )
        self.assertIn('failed on 1/2 node(s): b', failure)

    def test_unknown_nodes_fail_the_row(self):
        failure, _, _ = self._run(
            {'total_nodes': 2, 'passing_nodes': ['a'], 'failed_nodes': [], 'unknown_nodes': ['b']}
        )
        self.assertIn('failed on 1/2 node(s): b', failure)

    def test_every_node_failed_reports_the_failures(self):
        failure, _, _ = self._run(
            {'total_nodes': 2, 'passing_nodes': [], 'failed_nodes': ['a', 'b'], 'unknown_nodes': []}
        )
        self.assertIn('failed on 2/2 node(s): a, b', failure)


if __name__ == "__main__":
    unittest.main()
