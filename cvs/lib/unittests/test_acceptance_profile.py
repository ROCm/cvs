'''Unit tests for the acceptance profile loader.'''

import json
import unittest
from pathlib import Path

from cvs.lib import acceptance_profile as ap

_SHIPPED_CONFIG = Path(__file__).resolve().parents[2] / 'input' / 'config_file' / 'rccl' / 'rccl_acceptance_config.json'


def _rccl_config(**overrides):
    config = {
        'profile': 'acceptance',
        'mpi_params': {'no_of_local_ranks': '8'},
        'rccl_test_params': {'rccl_tests_dir': '/opt/rccl-tests/build', 'data_types': ['float']},
        'cvs_params': {'cvs_exec_timeout': '2400'},
    }
    config.update(overrides)
    return config


class TestIsAcceptance(unittest.TestCase):
    def test_absent_or_empty_is_not_acceptance(self):
        self.assertFalse(ap.is_acceptance({}))
        self.assertFalse(ap.is_acceptance({'profile': ''}))
        self.assertFalse(ap.is_acceptance(None))

    def test_case_and_space_insensitive(self):
        self.assertTrue(ap.is_acceptance({'profile': ' Acceptance '}))

    def test_unknown_profile_fails(self):
        with self.assertRaisesRegex(ap.AcceptanceProfileError, "Unknown profile 'quick'"):
            ap.is_acceptance({'profile': 'quick'})


class TestApplyPins(unittest.TestCase):
    def test_sets_missing_keys_and_creates_sections(self):
        pinned = ap.apply_pins({'a': {'x': 1}}, {('a', 'y'): '2', ('b', 'z'): ['p', 'q']})
        self.assertEqual(pinned, {'a': {'x': 1, 'y': '2'}, 'b': {'z': ['p', 'q']}})

    def test_does_not_modify_input(self):
        config = {'a': {'x': 1}}
        ap.apply_pins(config, {('a', 'y'): '2'})
        self.assertEqual(config, {'a': {'x': 1}})

    def test_equal_values_after_normalising_are_accepted(self):
        pinned = ap.apply_pins(
            {'a': {'n': 36000, 'b': 'FALSE', 'l': ['X ']}},
            {('a', 'n'): '36000', ('a', 'b'): 'False', ('a', 'l'): ['x']},
        )
        self.assertEqual(pinned['a'], {'n': '36000', 'b': 'False', 'l': ['x']})

    def test_conflicts_are_all_listed(self):
        with self.assertRaises(ap.AcceptanceProfileError) as ctx:
            ap.apply_pins({'a': {'x': '1', 'y': ['p']}}, {('a', 'x'): '2', ('a', 'y'): ['p', 'q']})
        message = str(ctx.exception)
        self.assertIn("a.x is '1'; the acceptance profile requires '2'", message)
        self.assertIn("a.y is ['p']; the acceptance profile requires ['p', 'q']", message)

    def test_non_dict_section_is_replaced(self):
        self.assertEqual(ap.apply_pins({'a': 'oops'}, {('a', 'x'): '1'}), {'a': {'x': '1'}})


class TestApplyRcclProfile(unittest.TestCase):
    def test_pins_guide_values_and_full_cluster(self):
        pinned = ap.apply_rccl_profile(_rccl_config(), 16)
        self.assertEqual(pinned['mpi_params']['no_of_nodes'], '16')
        self.assertEqual(pinned['rccl_test_params']['rccl_collective'], list(ap.RCCL_GUIDE_COLLECTIVES))
        self.assertEqual(pinned['rccl_test_params']['start_msg_size'], '8')
        self.assertEqual(pinned['rccl_test_params']['end_msg_size'], '16g')
        self.assertEqual(pinned['cvs_params']['verify_bus_bw'], 'False')
        self.assertEqual(pinned['acceptance']['duration_s'], '36000')
        self.assertEqual(pinned['cvs_params']['cvs_exec_timeout'], '2400')
        self.assertEqual(pinned['rccl_test_params']['data_types'], ['float'])

    def test_requires_profile(self):
        with self.assertRaisesRegex(ap.AcceptanceProfileError, 'needs "profile": "acceptance"'):
            ap.apply_rccl_profile(_rccl_config(profile=''), 4)

    def test_requires_more_than_one_node(self):
        with self.assertRaisesRegex(ap.AcceptanceProfileError, 'full cluster; got 1 node'):
            ap.apply_rccl_profile(_rccl_config(), 1)

    def test_operator_override_of_pinned_key_fails(self):
        config = _rccl_config(rccl_test_params={'end_msg_size': '8g'}, acceptance={'duration_s': '600'})
        with self.assertRaises(ap.AcceptanceProfileError) as ctx:
            ap.apply_rccl_profile(config, 4)
        self.assertIn('rccl_test_params.end_msg_size', str(ctx.exception))
        self.assertIn('acceptance.duration_s', str(ctx.exception))

    def test_node_count_mismatch_fails(self):
        config = _rccl_config(mpi_params={'no_of_nodes': '2'})
        with self.assertRaisesRegex(ap.AcceptanceProfileError, "mpi_params.no_of_nodes is '2'"):
            ap.apply_rccl_profile(config, 4)

    def test_shipped_config_applies_cleanly(self):
        config = json.loads(_SHIPPED_CONFIG.read_text(encoding='utf-8'))['rccl']
        pinned = ap.apply_rccl_profile(config, 4)
        self.assertEqual(pinned['mpi_params']['no_of_nodes'], '4')


_IBPERF_SHIPPED = _SHIPPED_CONFIG.parent.parent / 'ibperf' / 'ibperf_acceptance_config.json'


class TestApplyIbperfProfile(unittest.TestCase):
    def test_non_acceptance_config_is_returned_unchanged(self):
        config = {'sweep_mode': 'list', 'qp_count_list': ['8', '16']}
        self.assertIs(ap.apply_ibperf_profile(config), config)

    def test_pins_guide_values(self):
        pinned = ap.apply_ibperf_profile({'profile': 'acceptance', 'install_dir': '/x', 'gid_index': 'auto'})
        self.assertEqual(pinned['ib_bw_test_list'], ['ib_write_bw', 'ib_send_bw'])
        self.assertEqual(pinned['ib_lat_test_list'], ['ib_write_lat', 'ib_send_lat', 'ib_read_lat'])
        self.assertEqual(pinned['path_type_list'], ['loopback', 'nic_switch_nic', 'gpu_switch_gpu'])
        self.assertEqual(pinned['path_bars']['loopback'], {'400000': '390'})
        self.assertEqual(pinned['path_bars']['gpu_switch_gpu'], {'400000': '770'})
        self.assertEqual((pinned['sweep_mode'], pinned['qp_count_list'], pinned['verify_bw']), ('all', ['1'], 'True'))
        self.assertEqual(pinned['acceptance']['test_duration_s'], '7200')
        self.assertEqual((pinned['install_dir'], pinned['gid_index']), ('/x', 'auto'))

    def test_pinned_bars_are_a_copy(self):
        pinned = ap.apply_ibperf_profile({'profile': 'acceptance'})
        pinned['path_bars']['loopback']['400000'] = '1'
        self.assertEqual(ap.IBPERF_GUIDE_PATH_BARS['loopback']['400000'], '390')

    def test_equal_bars_written_differently_are_accepted(self):
        bars = {'gpu_switch_gpu': {'400000': 770}, 'loopback': {'400000': ' 390'}, 'nic_switch_nic': {'400000': '770'}}
        ap.apply_ibperf_profile({'profile': 'acceptance', 'path_bars': bars})

    def test_conflicts_fail(self):
        config = {'profile': 'acceptance', 'qp_count_list': ['8'], 'path_bars': {'loopback': {'400000': '300'}}}
        with self.assertRaises(ap.AcceptanceProfileError) as ctx:
            ap.apply_ibperf_profile(config)
        self.assertIn('qp_count_list', str(ctx.exception))
        self.assertIn('path_bars', str(ctx.exception))

    def test_shipped_config_applies_cleanly(self):
        config = json.loads(_IBPERF_SHIPPED.read_text(encoding='utf-8'))['ibperf']
        self.assertEqual(ap.apply_ibperf_profile(config)['sweep_mode'], 'all')


class TestNormalize(unittest.TestCase):
    def test_dict_order_and_spacing_do_not_matter(self):
        self.assertEqual(ap._normalize({'b': ' X', 'a': [1]}), ap._normalize({'a': ['1'], 'b': 'x'}))


class TestSweepDuration(unittest.TestCase):
    def test_configured_duration(self):
        self.assertEqual(ap.sweep_duration({'acceptance': {'duration_s': '36000'}}, environ={}), (36000, False))

    def test_default_when_absent(self):
        self.assertEqual(ap.sweep_duration({}, environ={}), (ap.RCCL_SWEEP_DURATION_S, False))

    def test_override_shortens_and_is_flagged(self):
        env = {ap.DURATION_OVERRIDE_ENV: '120'}
        self.assertEqual(ap.sweep_duration({'acceptance': {'duration_s': '36000'}}, environ=env), (120, True))

    def test_blank_override_is_ignored(self):
        self.assertEqual(ap.sweep_duration({}, environ={ap.DURATION_OVERRIDE_ENV: ' '}), (36000, False))

    def test_ibperf_test_duration_key(self):
        config = {'acceptance': {'test_duration_s': '7200'}}
        self.assertEqual(ap.sweep_duration(config, environ={}, key='test_duration_s', default=1), (7200, False))
        self.assertEqual(ap.sweep_duration({}, environ={}, key='test_duration_s', default=7200), (7200, False))

    def test_invalid_override_fails(self):
        for value in ('abc', '0', '-5'):
            with self.subTest(value=value), self.assertRaises(ap.AcceptanceProfileError):
                ap.sweep_duration({}, environ={ap.DURATION_OVERRIDE_ENV: value})


if __name__ == '__main__':
    unittest.main()
