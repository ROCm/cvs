# cvs/lib/preflight/unittests/test_rdma_connectivity.py
"""Unit tests for RDMA preflight connectivity (class-based implementation)."""

import os
import sys
import unittest
import warnings
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

# Add cvs package root (four levels up: unittests -> preflight -> lib -> cvs)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.base import partition_nodes_into_groups
from cvs.lib.preflight.rdma_connectivity import RdmaConnectivityCheck
from cvs.lib.preflight.report import PreflightReportGenerator
from cvs.parsers.schemas import PreflightConfigFile, normalize_legacy_preflight_rdma_config
from cvs.unittests.support import TMP


def _make_checker(
    phdl=None,
    node_list=None,
    *,
    expected_interfaces=None,
    parallel_group_size=2,
    **kwargs,
):
    """Build RdmaConnectivityCheck with sensible test defaults."""
    phdl = phdl or MagicMock()
    node_list = node_list or ['A', 'B', 'C', 'D']
    orch = MagicMock()
    orch.all = phdl
    return RdmaConnectivityCheck(
        orch,
        node_list,
        mode=kwargs.get('mode', 'full_mesh'),
        port_range=kwargs.get('port_range', '5000-6000'),
        timeout=kwargs.get('timeout', 30),
        expected_interfaces=expected_interfaces,
        gid_index=kwargs.get('gid_index', '3'),
        parallel_group_size=parallel_group_size,
        config_dict=kwargs.get('config_dict', {}),
    )


class TestPreflightRdmaConfigContract(unittest.TestCase):
    def test_gid_type_any_is_passed_to_checker(self):
        from cvs.tests.preflight import preflight_checks

        config = {
            'connectivity_check': {
                'rdma': {'connectivity_mode': 'basic', 'gid_index': '7', 'interfaces': ['enp4s0np0'], 'gid_type': 'any'}
            }
        }
        previous_results = dict(preflight_checks.preflight_results)
        try:
            with (
                patch.object(preflight_checks, 'GidConsistencyCheck') as gid_checker,
                patch.object(preflight_checks, 'preflight_update_test_result'),
            ):
                gid_checker.return_value.run.return_value = {
                    'nodeA': {'status': 'PASS', 'errors': [], 'interfaces': {}}
                }
                orch = MagicMock()
                preflight_checks.test_gid_consistency(orch, config)
                gid_checker.assert_called_once_with(orch, '7', ['enp4s0np0'], config, expected_gid_type='any')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_legacy_rdma_inventory_is_normalized_with_one_warning(self):
        legacy = {
            'node_check': {
                'expected_rocm_version': '7.15.0',
                'gid_index': '7',
                'rdma_interfaces': ['enp4s0np0'],
            },
            'connectivity_check': {'rdma': {'connectivity_mode': 'basic'}},
        }

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            config = PreflightConfigFile.model_validate(legacy)

        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, FutureWarning)
        self.assertIn('legacy paths will be removed in a future release', str(caught[0].message))
        self.assertEqual(config.connectivity_check.rdma.gid_index, '7')
        self.assertEqual(config.connectivity_check.rdma.interfaces, ['enp4s0np0'])
        self.assertNotIn('gid_index', config.node_check.model_dump())
        self.assertNotIn('rdma_interfaces', config.node_check.model_dump())

    def test_matching_legacy_and_canonical_rdma_values_are_accepted(self):
        with self.assertWarns(FutureWarning):
            config = PreflightConfigFile.model_validate(
                {
                    'node_check': {
                        'gid_index': '7',
                        'rdma_interfaces': ['enp4s0np0'],
                    },
                    'connectivity_check': {
                        'rdma': {
                            'gid_index': '7',
                            'interfaces': ['enp4s0np0'],
                        }
                    },
                }
            )

        self.assertEqual(config.connectivity_check.rdma.gid_index, '7')
        self.assertEqual(config.connectivity_check.rdma.interfaces, ['enp4s0np0'])

    def test_conflicting_legacy_and_canonical_rdma_values_are_rejected(self):
        with self.assertRaisesRegex(ValidationError, 'Conflicting preflight RDMA options'):
            PreflightConfigFile.model_validate(
                {
                    'node_check': {'gid_index': '3'},
                    'connectivity_check': {'rdma': {'gid_index': '7'}},
                }
            )

        with self.assertRaisesRegex(ValidationError, 'Conflicting preflight RDMA options'):
            PreflightConfigFile.model_validate(
                {
                    'node_check': {'rdma_interfaces': ['enp4s0np0']},
                    'connectivity_check': {'rdma': {'interfaces': ['mlx5_0']}},
                }
            )

    def test_invalid_legacy_interface_value_uses_canonical_validation(self):
        with self.assertWarns(FutureWarning):
            with self.assertRaises(ValidationError):
                PreflightConfigFile.model_validate(
                    {
                        'node_check': {'rdma_interfaces': 'enp4s0np0'},
                    }
                )

    def test_normalized_legacy_inventory_is_used_by_runtime_checks(self):
        from cvs.tests.preflight import preflight_checks

        config, warning_message = normalize_legacy_preflight_rdma_config(
            {
                'node_check': {
                    'gid_index': '7',
                    'rdma_interfaces': ['enp4s0np0'],
                },
                'connectivity_check': {'rdma': {'connectivity_mode': 'basic'}},
            }
        )
        self.assertIsNotNone(warning_message)

        phdl = MagicMock()
        phdl.reachable_hosts = ['nodeA', 'nodeB']
        orch = MagicMock()
        orch.all = phdl
        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'InterfaceConsistencyCheck') as interface_checker,
                patch.object(preflight_checks, 'GidConsistencyCheck') as gid_checker,
                patch.object(preflight_checks, 'preflight_update_test_result'),
                patch('cvs.lib.preflight.rdma_connectivity.RdmaConnectivityCheck') as rdma_checker,
            ):
                interface_checker.return_value.run.return_value = {
                    'nodeA': {'status': 'PASS', 'errors': [], 'interfaces': []}
                }
                gid_checker.return_value.run.return_value = {
                    'nodeA': {'status': 'PASS', 'errors': [], 'interfaces': {}}
                }
                rdma_checker.return_value.run.return_value = {
                    'mode': 'basic',
                    'skipped': False,
                    'total_pairs': 1,
                    'successful_pairs': 1,
                    'failed_pairs': 0,
                    'pair_results': {},
                    'node_status': {},
                }
                preflight_checks.test_interface_name_consistency(orch, config)
                preflight_checks.test_gid_consistency(orch, config)
                preflight_checks.test_rdma_connectivity(
                    orch,
                    {'node_dict': {'nodeA': {}, 'nodeB': {}}},
                    config,
                )

            interface_checker.assert_called_once_with(orch, ['enp4s0np0'], config)
            gid_checker.assert_called_once_with(orch, '7', ['enp4s0np0'], config, expected_gid_type='RoCE v2')
            rdma_args = rdma_checker.call_args.args
            self.assertEqual(rdma_args[5], ['enp4s0np0'])
            self.assertEqual(rdma_args[6], '7')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_schema_places_rdma_inventory_under_rdma(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            config = PreflightConfigFile.model_validate(
                {
                    'connectivity_check': {
                        'rdma': {
                            'connectivity_mode': 'skip',
                            'gid_index': '7',
                            'interfaces': ['enp4s0np0'],
                        }
                    },
                    'reporting': {
                        'generate_html_report': True,
                        'generate_rdma_pairs_csv': False,
                    },
                }
            )

        self.assertEqual(caught, [])
        self.assertEqual(config.connectivity_check.rdma.gid_index, '7')
        self.assertEqual(config.connectivity_check.rdma.interfaces, ['enp4s0np0'])
        self.assertIs(config.reporting.generate_html_report, True)
        self.assertIs(config.reporting.generate_rdma_pairs_csv, False)

    def test_skip_mode_skips_interface_and_gid_checks_and_reporting(self):
        from cvs.tests.preflight import preflight_checks

        config = {'connectivity_check': {'rdma': {'connectivity_mode': 'skip'}}}
        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'InterfaceConsistencyCheck') as interface_checker,
                patch.object(preflight_checks, 'GidConsistencyCheck') as gid_checker,
                patch.object(preflight_checks, 'preflight_update_test_result'),
                patch.object(RdmaConnectivityCheck, 'run') as rdma_run,
            ):
                preflight_checks.test_interface_name_consistency(MagicMock(), config)
                preflight_checks.test_gid_consistency(MagicMock(), config)
                phdl = MagicMock()
                phdl.reachable_hosts = ['nodeA']
                preflight_checks.test_rdma_connectivity(phdl, {'node_dict': {'nodeA': {}}}, config)

            interface_checker.assert_not_called()
            gid_checker.assert_not_called()
            rdma_run.assert_not_called()
            interface_result = preflight_checks.preflight_results['interface_names']
            gid_result = preflight_checks.preflight_results['gid_consistency']
            rdma_result = preflight_checks.preflight_results['rdma_connectivity']
            self.assertEqual(interface_result['status'], 'SKIPPED')
            self.assertEqual(gid_result['status'], 'SKIPPED')
            self.assertEqual(rdma_result['status'], 'SKIPPED')
            self.assertTrue(rdma_result['skipped'])

            report = PreflightReportGenerator(MagicMock(), {}, {})
            self.assertEqual(report._summarize_interface_results(interface_result)['status'], 'SKIPPED')
            self.assertEqual(report._summarize_gid_results(gid_result)['status'], 'SKIPPED')
            self.assertEqual(report._summarize_connectivity_results(rdma_result)['status'], 'SKIPPED')
            self.assertEqual(report._generate_interface_names_html(interface_result), '')
            self.assertEqual(report._generate_gid_consistency_html(gid_result), '')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_enabled_checks_use_nested_rdma_inventory(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        config = {
            'connectivity_check': {
                'rdma': {
                    'connectivity_mode': 'basic',
                    'gid_index': '7',
                    'interfaces': ['enp4s0np0'],
                }
            }
        }
        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'InterfaceConsistencyCheck') as interface_checker,
                patch.object(preflight_checks, 'GidConsistencyCheck') as gid_checker,
                patch.object(preflight_checks, 'preflight_update_test_result'),
            ):
                interface_checker.return_value.run.return_value = {
                    'nodeA': {'status': 'PASS', 'errors': [], 'interfaces': []}
                }
                gid_checker.return_value.run.return_value = {
                    'nodeA': {'status': 'PASS', 'errors': [], 'interfaces': {}}
                }

                preflight_checks.test_interface_name_consistency(phdl, config)
                preflight_checks.test_gid_consistency(phdl, config)

            interface_checker.assert_called_once_with(phdl, ['enp4s0np0'], config)
            gid_checker.assert_called_once_with(phdl, '7', ['enp4s0np0'], config, expected_gid_type='RoCE v2')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)


class TestPartitionNodesIntoGroups(unittest.TestCase):
    """Test node partitioning (PreflightCheck.partition_nodes_into_groups / base alias)."""

    def test_partition_4_nodes_group_size_2(self):
        nodes = ['A', 'B', 'C', 'D']
        groups = partition_nodes_into_groups(nodes, group_size=2)

        self.assertEqual(len(groups), 2)
        self.assertEqual(groups['group_1'], ['A', 'B'])
        self.assertEqual(groups['group_2'], ['C', 'D'])

    def test_partition_4_nodes_group_size_4(self):
        nodes = ['A', 'B', 'C', 'D']
        groups = partition_nodes_into_groups(nodes, group_size=4)

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups['group_1'], ['A', 'B', 'C', 'D'])

    def test_partition_6_nodes_group_size_4(self):
        nodes = ['A', 'B', 'C', 'D', 'E', 'F']
        groups = partition_nodes_into_groups(nodes, group_size=4)

        self.assertEqual(len(groups), 2)
        self.assertEqual(groups['group_1'], ['A', 'B', 'C', 'D'])
        self.assertEqual(groups['group_2'], ['E', 'F'])

    def test_partition_5_nodes_group_size_2(self):
        """Odd node count: last group is smaller (common with parallel_group_size=2)."""
        nodes = ['A', 'B', 'C', 'D', 'E']
        groups = partition_nodes_into_groups(nodes, group_size=2)

        self.assertEqual(len(groups), 3)
        self.assertEqual(groups['group_1'], ['A', 'B'])
        self.assertEqual(groups['group_2'], ['C', 'D'])
        self.assertEqual(groups['group_3'], ['E'])

    def test_partition_empty_list(self):
        groups = partition_nodes_into_groups([], group_size=2)
        self.assertEqual(len(groups), 0)

    def test_partition_single_node(self):
        groups = partition_nodes_into_groups(['A'], group_size=2)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups['group_1'], ['A'])


class TestCalculatePortAssignments(unittest.TestCase):
    """Test RdmaConnectivityCheck._calculate_port_assignments."""

    def setUp(self):
        self.interfaces = ['if1', 'if2', 'if3', 'if4', 'if5', 'if6', 'if7', 'if8']
        self.port_start = 5000

    def test_intragroup_assignments_2_nodes(self):
        checker = _make_checker(expected_interfaces=self.interfaces)
        test_groups = {'group_1': ['A', 'B']}

        assignments = checker._calculate_port_assignments(test_groups, 'intra_group', self.port_start)

        self.assertEqual(len(assignments), 128)

        a_to_b = [a for a in assignments if a['server_node'] == 'A' and a['client_node'] == 'B']
        b_to_a = [a for a in assignments if a['server_node'] == 'B' and a['client_node'] == 'A']

        self.assertEqual(len(a_to_b), 64)
        self.assertEqual(len(b_to_a), 64)

        a_to_b_interfaces = [(a['server_iface'], a['client_iface']) for a in a_to_b]
        expected_combinations = [(s_if, c_if) for s_if in self.interfaces for c_if in self.interfaces]
        self.assertEqual(len(a_to_b_interfaces), len(expected_combinations))
        for combo in expected_combinations:
            self.assertIn(combo, a_to_b_interfaces)

    def test_intragroup_assignments_4_nodes(self):
        checker = _make_checker(expected_interfaces=self.interfaces)
        test_groups = {'group_1': ['A', 'B', 'C', 'D']}

        assignments = checker._calculate_port_assignments(test_groups, 'intra_group', self.port_start)

        self.assertEqual(len(assignments), 768)

        self_connections = [a for a in assignments if a['server_node'] == a['client_node']]
        self.assertEqual(len(self_connections), 0)

        node_pairs = {(a['server_node'], a['client_node']) for a in assignments}
        self.assertEqual(len(node_pairs), 12)

    def test_intergroup_assignments(self):
        checker = _make_checker(expected_interfaces=self.interfaces)
        test_groups = {'group_1_to_group_2': {'group1': ['A', 'B'], 'group2': ['C', 'D']}}

        assignments = checker._calculate_port_assignments(test_groups, 'inter_group', self.port_start)

        self.assertEqual(len(assignments), 256)

        for assignment in assignments:
            self.assertIn(assignment['server_node'], ['A', 'B'])
            self.assertIn(assignment['client_node'], ['C', 'D'])

    def test_port_assignment_uniqueness_per_server(self):
        checker = _make_checker(expected_interfaces=self.interfaces)
        test_groups = {'group_1': ['A', 'B']}

        assignments = checker._calculate_port_assignments(test_groups, 'intra_group', self.port_start)

        a_assignments = [a for a in assignments if a['server_node'] == 'A']
        a_ports = [a['port'] for a in a_assignments]

        self.assertEqual(len(set(a_ports)), 64)
        self.assertEqual(min(a_ports), self.port_start)
        self.assertEqual(max(a_ports), self.port_start + 63)

        b_assignments = [a for a in assignments if a['server_node'] == 'B']
        b_ports = [a['port'] for a in b_assignments]

        self.assertEqual(len(set(b_ports)), 64)
        self.assertEqual(min(b_ports), self.port_start)
        self.assertEqual(max(b_ports), self.port_start + 63)


class TestConnectivityMathInvariant(unittest.TestCase):
    """Total mocked tests should be invariant to parallel_group_size when mesh is full."""

    def setUp(self):
        self.nodes = ['A', 'B', 'C', 'D']
        self.interfaces = ['if1', 'if2', 'if3', 'if4', 'if5', 'if6', 'if7', 'if8']

    @patch.object(RdmaConnectivityCheck, '_execute_test_round_with_retries')
    def test_execute_full_mesh_group_size_invariant(self, mock_execute_round):
        def make_side_effect(checker):
            invocation = [0]

            def mock_execute_side_effect(test_groups, round_type, port_start, **kwargs):
                assignments = checker._calculate_port_assignments(test_groups, round_type, port_start)
                n = invocation[0]
                invocation[0] += 1
                return {f'assignment_{n}_{i}': f'mock_result_{n}_{i}' for i in range(len(assignments))}

            return mock_execute_side_effect

        mock_phdl = MagicMock()
        mock_phdl.reachable_hosts = self.nodes

        c2 = _make_checker(
            phdl=mock_phdl,
            node_list=self.nodes,
            expected_interfaces=self.interfaces,
            parallel_group_size=2,
        )
        mock_execute_round.side_effect = make_side_effect(c2)
        results_group2, _, _ = c2._execute_full_mesh(5000)

        c4 = _make_checker(
            phdl=mock_phdl,
            node_list=self.nodes,
            expected_interfaces=self.interfaces,
            parallel_group_size=4,
        )
        mock_execute_round.side_effect = make_side_effect(c4)
        results_group4, _, _ = c4._execute_full_mesh(5000)

        self.assertEqual(len(results_group2), len(results_group4))

        expected_total = 4 * 3 * 8 * 8
        self.assertEqual(len(results_group2), expected_total)
        self.assertEqual(len(results_group4), expected_total)

    @patch.object(RdmaConnectivityCheck, '_execute_test_round_with_retries')
    def test_full_mesh_five_nodes_eight_ifaces_parallel_group_size_2(self, mock_execute_round):
        """
        Full mesh total tests = N × (N − 1) × I²; parallel_group_size only batches work, not totals.

        With N=5, I=8: 5 × 4 × 64 = 1280. (If a live run shows 768 with five hosts, that is 4×3×8×8 —
        typically only four reachable nodes participated in RDMA, or a stale report.)
        """
        nodes = ['A', 'B', 'C', 'D', 'E']
        interfaces = ['if1', 'if2', 'if3', 'if4', 'if5', 'if6', 'if7', 'if8']
        n, i = len(nodes), len(interfaces)
        expected_total = n * (n - 1) * i * i

        def make_side_effect(checker):
            invocation = [0]

            def mock_execute_side_effect(test_groups, round_type, port_start, **kwargs):
                assignments = checker._calculate_port_assignments(test_groups, round_type, port_start)
                inv = invocation[0]
                invocation[0] += 1
                return {f'assignment_{inv}_{j}': f'mock_{inv}_{j}' for j in range(len(assignments))}

            return mock_execute_side_effect

        mock_phdl = MagicMock()
        mock_phdl.reachable_hosts = nodes

        checker = _make_checker(
            phdl=mock_phdl,
            node_list=nodes,
            expected_interfaces=interfaces,
            parallel_group_size=2,
        )
        mock_execute_round.side_effect = make_side_effect(checker)

        results, _, _ = checker._execute_full_mesh(5000)

        self.assertEqual(len(results), expected_total)
        self.assertEqual(expected_total, 1280)

    @patch.object(RdmaConnectivityCheck, '_execute_test_round_with_retries')
    def test_execute_full_mesh_completeness(self, mock_execute_round):
        generated_assignments = []

        mock_phdl = MagicMock()
        mock_phdl.reachable_hosts = self.nodes

        checker = _make_checker(
            phdl=mock_phdl,
            node_list=self.nodes,
            expected_interfaces=self.interfaces,
            parallel_group_size=2,
        )

        def capture_assignments(test_groups, round_type, port_start, **kwargs):
            assignments = checker._calculate_port_assignments(test_groups, round_type, port_start)
            generated_assignments.extend(assignments)
            return {f'result_{i}': f'mock_{i}' for i in range(len(assignments))}

        mock_execute_round.side_effect = capture_assignments

        checker._execute_full_mesh(5000)

        connections = {(a['server_node'], a['client_node']) for a in generated_assignments}

        expected_connections = {
            ('A', 'B'),
            ('A', 'C'),
            ('A', 'D'),
            ('B', 'A'),
            ('B', 'C'),
            ('B', 'D'),
            ('C', 'A'),
            ('C', 'B'),
            ('C', 'D'),
            ('D', 'A'),
            ('D', 'B'),
            ('D', 'C'),
        }

        self.assertEqual(connections, expected_connections, 'Algorithm should test all directed node pairs')


class TestAlgorithmBugDetection(unittest.TestCase):
    """Inter-group port assignments for one round (same helper as production)."""

    def test_incomplete_connectivity_with_2_groups(self):
        nodes = ['A', 'B', 'C', 'D']
        interfaces = ['if1', 'if2']

        groups = partition_nodes_into_groups(nodes, group_size=2)
        checker = _make_checker(expected_interfaces=interfaces, node_list=nodes)
        # Round 1 is the first inter-group round used by _execute_intergroup (range(1, num_groups))
        inter_group_tests = checker._generate_intergroup_pairs(groups, round_num=1)
        all_inter_assignments = checker._calculate_port_assignments(inter_group_tests, 'inter_group', 5000)

        # Two directed inter-group tests (g1→g2 and g2→g1) × 2×2 nodes × 2×2 iface pairs = 2×16 = 32
        self.assertEqual(len(all_inter_assignments), 32)


class TestGenerateIntergroupPairs(unittest.TestCase):
    """RdmaConnectivityCheck._generate_intergroup_pairs round-robin behavior."""

    def setUp(self):
        self.groups_2 = {'group_1': ['A', 'B'], 'group_2': ['C', 'D']}
        self.groups_3 = {'group_1': ['A', 'B'], 'group_2': ['C', 'D'], 'group_3': ['E', 'F']}

    def test_round_2_with_2_groups(self):
        checker = _make_checker()
        # For 2 groups, round_num=2 yields no pairs (group2_idx == i for both i); round 1 is used in practice.
        pairs_empty = checker._generate_intergroup_pairs(self.groups_2, round_num=2)
        self.assertEqual(pairs_empty, {})
        pairs_r1 = checker._generate_intergroup_pairs(self.groups_2, round_num=1)
        self.assertTrue(pairs_r1)

    def test_all_rounds_with_2_groups(self):
        checker = _make_checker()
        all_pairs = {}
        num_groups = len(self.groups_2)

        # Match _execute_intergroup: range(1, num_groups) → only round 1 when num_groups == 2
        for round_num in range(1, num_groups):
            round_pairs = checker._generate_intergroup_pairs(self.groups_2, round_num)
            all_pairs.update(round_pairs)

        connections = set()
        for _test_name, test_config in all_pairs.items():
            group1_nodes = test_config['group1']
            group2_nodes = test_config['group2']
            for node1 in group1_nodes:
                for node2 in group2_nodes:
                    connections.add((node1, node2))

        expected_connections = {
            ('A', 'C'),
            ('A', 'D'),
            ('B', 'C'),
            ('B', 'D'),
            ('C', 'A'),
            ('C', 'B'),
            ('D', 'A'),
            ('D', 'B'),
        }

        self.assertEqual(
            connections,
            expected_connections,
            'Round-robin algorithm should generate all inter-group directed pairs',
        )

    def test_round_generation_with_3_groups(self):
        checker = _make_checker()
        all_pairs = {}
        num_groups = len(self.groups_3)

        for round_num in range(2, num_groups + 1):
            round_pairs = checker._generate_intergroup_pairs(self.groups_3, round_num)
            all_pairs.update(round_pairs)

        self.assertTrue(all_pairs)


class TestExecuteIntragroup(unittest.TestCase):
    """RdmaConnectivityCheck._execute_intragroup delegates to coordination."""

    @patch.object(RdmaConnectivityCheck, '_execute_test_round_with_retries')
    def test_execute_intragroup(self, mock_execute_round):
        mock_execute_round.return_value = {'test1': 'result1'}

        groups = {'group_1': ['A', 'B'], 'group_2': ['C', 'D']}
        mock_phdl = MagicMock()
        checker = _make_checker(phdl=mock_phdl, node_list=['A', 'B', 'C', 'D'], expected_interfaces=['if1', 'if2'])

        result = checker._execute_intragroup(groups, 5000)

        mock_execute_round.assert_called_once_with(groups, 'intra_group', 5000, work_segment='intra_group')
        self.assertEqual(result, {'test1': 'result1'})


class TestExecuteIntergroup(unittest.TestCase):
    """RdmaConnectivityCheck._execute_intergroup runs all ordered group pairs in one coordination round."""

    @patch.object(RdmaConnectivityCheck, '_execute_test_round_with_retries')
    def test_execute_intergroup_with_2_groups(self, mock_execute_round):
        mock_execute_round.return_value = {'test1': 'result1'}

        groups = {'group_1': ['A', 'B'], 'group_2': ['C', 'D']}
        mock_phdl = MagicMock()
        checker = _make_checker(phdl=mock_phdl, node_list=['A', 'B', 'C', 'D'], expected_interfaces=['if1', 'if2'])

        checker._execute_intergroup(groups, 5000)

        self.assertEqual(mock_execute_round.call_count, 1)
        test_groups, round_type, port = mock_execute_round.call_args[0]
        self.assertEqual(mock_execute_round.call_args.kwargs.get('work_segment'), 'inter_group_legacy')
        self.assertEqual(round_type, 'inter_group')
        self.assertEqual(port, 5000)
        self.assertIn('group_1_to_group_2', test_groups)
        self.assertIn('group_2_to_group_1', test_groups)


class TestIntraPeerPrune(unittest.TestCase):
    """Round 1 prune: peer failure fraction ≥ threshold (default 50%)."""

    def test_prunes_nodes_at_half_threshold_three_node_group(self):
        """One failed pair A–B: A and B each have 1/2 peers failed → prune; C has 0/2 → keep."""
        groups = {'group_1': ['A', 'B', 'C']}
        intra_results = {
            't1': {'status': 'FAIL', 'server_node': 'A', 'client_node': 'B'},
        }
        checker = _make_checker(config_dict={'connectivity_check': {'rdma': {'prune_failure_threshold': 0.5}}})
        pruned_set, records, new_g = checker._apply_intra_prune(intra_results, groups)
        self.assertEqual(pruned_set, {'A', 'B'})
        self.assertEqual(new_g['group_1'], ['C'])
        self.assertEqual(len(records), 2)

    def test_no_prune_when_below_threshold(self):
        groups = {'group_1': ['A', 'B', 'C']}
        intra_results = {
            't1': {'status': 'FAIL', 'server_node': 'A', 'client_node': 'B'},
        }
        checker = _make_checker(config_dict={'connectivity_check': {'rdma': {'prune_failure_threshold': 0.6}}})
        pruned_set, _records, new_g = checker._apply_intra_prune(intra_results, groups)
        self.assertEqual(pruned_set, set())
        self.assertEqual(new_g['group_1'], ['A', 'B', 'C'])


class TestGenerateServerCommandsScriptletDebug(unittest.TestCase):
    """Server scriptlet lines: optional strace when scriptlet is set."""

    def test_default_no_strace(self):
        checker = _make_checker(expected_interfaces=['if1'], config_dict={})
        groups = {'group_1': ['A', 'B']}
        cmds = checker._generate_ibv_server_commands('A', groups, 'intra_group', 5000, f'{TMP}/preflight')
        self.assertTrue(cmds)
        self.assertTrue(all('strace' not in c for c in cmds))

    def test_scriptlet_debug_adds_strace(self):
        checker = _make_checker(expected_interfaces=['if1'], config_dict={'debug': {'scriptlet': True}})
        groups = {'group_1': ['A', 'B']}
        cmds = checker._generate_ibv_server_commands('A', groups, 'intra_group', 5000, f'{TMP}/preflight')
        self.assertTrue(cmds)
        for c in cmds:
            with self.subTest(cmd=c[:80]):
                self.assertIn('strace', c)
                self.assertIn('-e trace=bind,socket,setsockopt,listen,accept', c)
                self.assertIn('-o /tmp/preflight/strace_server_', c)

    def test_scriptlet_debug_accepts_string_true(self):
        checker = _make_checker(expected_interfaces=['if1'], config_dict={'debug': {'scriptlet': 'true'}})
        groups = {'group_1': ['A', 'B']}
        cmds = checker._generate_ibv_server_commands('A', groups, 'intra_group', 5000, f'{TMP}/preflight')
        self.assertTrue(any('strace' in c for c in cmds))


class TestEdgeCases(unittest.TestCase):
    """Edge cases for port assignments."""

    def setUp(self):
        self.interfaces = ['if1', 'if2']
        self.port_start = 5000

    def test_single_node_group(self):
        checker = _make_checker(expected_interfaces=self.interfaces)
        test_groups = {'group_1': ['A']}

        assignments = checker._calculate_port_assignments(test_groups, 'intra_group', self.port_start)
        self.assertEqual(len(assignments), 0)

    def test_empty_interfaces(self):
        checker = _make_checker(expected_interfaces=[])
        test_groups = {'group_1': ['A', 'B']}

        assignments = checker._calculate_port_assignments(test_groups, 'intra_group', self.port_start)
        self.assertEqual(len(assignments), 0)


class TestPortListenRetry(unittest.TestCase):
    """PORT_LISTEN_FAILED pairs are retried on new ports in basic mode as well as full_mesh."""

    @staticmethod
    def _listen_failed():
        return {'status': 'FAIL', 'error_details': ['Server: PORT_LISTEN_FAILED']}

    @patch.object(RdmaConnectivityCheck, '_execute_test_assignments')
    def test_basic_mode_retries_port_listen_failures_on_new_ports(self, mock_execute):
        checker = _make_checker(
            node_list=['A', 'B'],
            expected_interfaces=['if1', 'if2'],
            mode='basic',
            config_dict={'connectivity_check': {'rdma': {'port_retry_gap': 100}}},
        )
        first_batch = checker._create_test_assignments([('A', 'B')], 5000)
        busy_key = checker._generate_test_pair_key(first_batch[0])

        def run_batch(assignments, round_type, work_segment):
            out = {}
            for a in assignments:
                key = checker._generate_test_pair_key(a)
                if key == busy_key and a['port'] == first_batch[0]['port']:
                    out[key] = self._listen_failed()
                else:
                    out[key] = {'status': 'PASS', 'error_details': []}
            return out

        mock_execute.side_effect = run_batch

        results = checker._execute_basic(5000)

        self.assertEqual(mock_execute.call_count, 2)
        first_call, retry_call = mock_execute.call_args_list
        self.assertEqual(first_call.args[1:], ('basic_mode', 'basic_single'))
        self.assertEqual(retry_call.args[1:], ('basic_mode', 'basic_single_plretry1'))
        retried = retry_call.args[0]
        self.assertEqual(len(retried), 1)
        self.assertEqual(retried[0]['port'], max(a['port'] for a in first_batch) + 100)
        self.assertEqual(results[busy_key]['status'], 'PASS')
        self.assertEqual(results[busy_key]['port_retry_attempt'], 1)
        self.assertEqual(results[busy_key]['port_retries_max'], 3)
        for key, res in results.items():
            if key != busy_key:
                self.assertEqual(res['port_retry_attempt'], 0)
                self.assertEqual(res['port_retries_max'], 3)
        self.assertEqual(len(results), len(first_batch))

    @patch.object(RdmaConnectivityCheck, '_execute_test_assignments')
    def test_persistent_port_listen_failure_stops_after_port_retry_max(self, mock_execute):
        checker = _make_checker(
            node_list=['A', 'B'],
            expected_interfaces=['if1'],
            mode='basic',
            config_dict={'connectivity_check': {'rdma': {'port_retry_max': 1}}},
        )
        mock_execute.side_effect = lambda assignments, *_: {
            checker._generate_test_pair_key(a): self._listen_failed() for a in assignments
        }

        results = checker._execute_basic(5000)

        self.assertEqual(mock_execute.call_count, 2)
        self.assertTrue(all(r['status'] == 'FAIL' for r in results.values()))
        self.assertTrue(all(r['port_retry_attempt'] == 1 and r['port_retries_max'] == 1 for r in results.values()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
