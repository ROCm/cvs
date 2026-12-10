'''Unit tests for the persistent environment check.'''

import unittest
from unittest.mock import MagicMock, patch

from cvs.lib.platform.host_env import PersistentEnvCheck, parse_env_definitions, parse_env_value, parse_session
from cvs.lib.platform.host_readiness_base import parse_markers
from cvs.parsers.schemas import HostEnvConfig


def _probe(lines=(), session=None, missing=()):
    """``lines`` are ``(source, number, text)``; ``session`` maps a name to ``(state, value)``."""
    out = [f'ENV_LINE={source}:{number}:{text}' for source, number, text in lines]
    out += [f'ENV_SOURCE_MISSING={source}' for source in missing]
    for name, (state, value) in (session or {}).items():
        out.append(f'ENV_SESSION={name}:{state}:{value}')
    return '\n'.join(out) + '\n'


GOOD_LINES = [
    ('/etc/environment', 1, 'HIP_FORCE_DEV_KERNARG=1'),
    ('/etc/environment', 2, 'HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0'),
]
GOOD_SESSION = {
    'HIP_FORCE_DEV_KERNARG': ('set', '1'),
    'HSA_OVERRIDE_CPU_AFFINITY_DEBUG': ('set', '0'),
}


def _check(managed=False, container=False, orch=None, **settings):
    orch = orch or MagicMock()
    orch.config.orchestrator = 'container' if container else 'baremetal'
    with patch('cvs.lib.platform.host_env.is_managed_compute', return_value=managed):
        return PersistentEnvCheck(orch, HostEnvConfig.model_validate(settings))


class TestParsing(unittest.TestCase):
    def test_values_are_unquoted_and_comments_stripped(self):
        self.assertEqual(parse_env_value('1'), ('1', False))
        self.assertEqual(parse_env_value('"1"'), ('1', False))
        self.assertEqual(parse_env_value("'a b'"), ('a b', False))
        self.assertEqual(parse_env_value('1 # note'), ('1', False))
        self.assertEqual(parse_env_value('"1" # note'), ('1', False))
        self.assertEqual(parse_env_value("'0' # note"), ('0', False))
        self.assertEqual(parse_env_value('"1 # not a comment"'), ('1 # not a comment', False))
        self.assertEqual(parse_env_value('"$X" # note'), ('$X', True))

    def test_expansion_marks_a_value_dynamic(self):
        self.assertEqual(parse_env_value('$HOME/x'), ('$HOME/x', True))
        self.assertEqual(parse_env_value('"$(id -u)"'), ('$(id -u)', True))
        self.assertEqual(parse_env_value('`id`'), ('`id`', True))

    def test_single_quotes_do_not_expand(self):
        self.assertEqual(parse_env_value("'$HOME'"), ('$HOME', False))

    def test_definitions_keep_file_order_and_location(self):
        markers = parse_markers(
            _probe([('/etc/environment', 3, 'export HIP_X = 2'), ('/etc/profile.d/a.sh', 9, 'HIP_X=3')])
        )
        definitions = parse_env_definitions(markers)
        self.assertEqual(
            definitions['HIP_X'],
            [
                {'value': '2', 'dynamic': False, 'source': '/etc/environment', 'line': 3},
                {'value': '3', 'dynamic': False, 'source': '/etc/profile.d/a.sh', 'line': 9},
            ],
        )

    def test_lines_that_are_not_assignments_are_ignored(self):
        markers = parse_markers(_probe([('/etc/environment', 1, 'echo HIP_X=1'), ('/etc/environment', 2, 'garbage')]))
        self.assertEqual(parse_env_definitions(markers), {})

    def test_session(self):
        markers = parse_markers(_probe(session={'A': ('set', '1'), 'B': ('unset', '')}))
        self.assertEqual(parse_session(markers), {'A': ('set', '1'), 'B': ('unset', '')})


class TestSettings(unittest.TestCase):
    def test_settings_reach_the_check(self):
        check = _check(
            required={'HSA_X': '2'},
            optional={'HIP_Y': '1'},
            sources=['/etc/profile.d'],
            check_session=False,
            on_mismatch='warn',
            drift='fail',
        )
        self.assertEqual(
            (check.required, check.optional, check.sources, check.check_session, check.on_mismatch, check.drift),
            ({'HSA_X': '2'}, {'HIP_Y': '1'}, ['/etc/profile.d'], False, 'warn', 'fail'),
        )

    def test_defaults_come_from_the_schema(self):
        check = _check()
        self.assertEqual(check.required, {'HIP_FORCE_DEV_KERNARG': '1', 'HSA_OVERRIDE_CPU_AFFINITY_DEBUG': '0'})
        self.assertEqual((check.optional, check.sources, check.check_session), ({}, ['/etc/environment'], True))


class TestFileCheck(unittest.TestCase):
    def test_defaults_pass(self):
        found = _check().evaluate_node('n1', _probe(GOOD_LINES, GOOD_SESSION))
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_missing_name(self):
        found = _check().evaluate_node('n1', _probe(GOOD_LINES[:1], GOOD_SESSION))
        self.assertEqual(
            found['mismatches'],
            ['Environment variable HSA_OVERRIDE_CPU_AFFINITY_DEBUG is not set in /etc/environment (expected 0)'],
        )

    def test_wrong_value_names_the_file_and_line(self):
        lines = [('/etc/environment', 4, 'HIP_FORCE_DEV_KERNARG=0'), GOOD_LINES[1]]
        found = _check().evaluate_node('n1', _probe(lines, GOOD_SESSION))
        self.assertEqual(
            found['mismatches'], ['Environment variable HIP_FORCE_DEV_KERNARG is 0 in /etc/environment:4, expected 1']
        )

    def test_last_definition_wins(self):
        lines = [
            ('/etc/environment', 1, 'HIP_FORCE_DEV_KERNARG=1'),
            ('/etc/environment', 5, 'HIP_FORCE_DEV_KERNARG=1'),
            GOOD_LINES[1],
        ]
        self.assertEqual(_check().evaluate_node('n1', _probe(lines, GOOD_SESSION))['mismatches'], [])

    def test_two_different_static_values_fail(self):
        lines = [
            ('/etc/environment', 1, 'HIP_FORCE_DEV_KERNARG=0'),
            ('/etc/environment', 5, 'HIP_FORCE_DEV_KERNARG=1'),
            GOOD_LINES[1],
        ]
        found = _check().evaluate_node('n1', _probe(lines, GOOD_SESSION))
        self.assertEqual(
            found['mismatches'],
            [
                'Environment variable HIP_FORCE_DEV_KERNARG is defined with different values: '
                '0 (/etc/environment:1), 1 (/etc/environment:5)'
            ],
        )

    def test_dynamic_value_is_a_warning_and_not_compared(self):
        lines = [('/etc/environment', 1, 'HIP_FORCE_DEV_KERNARG=$X'), GOOD_LINES[1]]
        found = _check().evaluate_node('n1', _probe(lines, GOOD_SESSION))
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'],
            [
                'Environment variable HIP_FORCE_DEV_KERNARG expands a shell variable or command in '
                '/etc/environment:1; its value cannot be read statically'
            ],
        )

    def test_missing_source_is_a_warning(self):
        found = _check(sources=['/etc/environment', '/etc/profile.d']).evaluate_node(
            'n1', _probe(GOOD_LINES, GOOD_SESSION, missing=['/etc/profile.d'])
        )
        self.assertEqual(found['warnings'], ['Environment source /etc/profile.d does not exist'])

    def test_required_names_are_configurable(self):
        check = _check(required={'HSA_X': '2'}, check_session=False)
        found = check.evaluate_node('n1', _probe([('/etc/environment', 1, 'HSA_X=3')]))
        self.assertEqual(found['mismatches'], ['Environment variable HSA_X is 3 in /etc/environment:1, expected 2'])

    def test_a_number_in_the_config_is_compared_as_text(self):
        check = _check(required={'HSA_X': 2}, check_session=False)
        self.assertEqual(check.evaluate_node('n1', _probe([('/etc/environment', 1, 'HSA_X=2')]))['mismatches'], [])


class TestOptionalNames(unittest.TestCase):
    def _check(self, **settings):
        settings.setdefault('check_session', False)
        return _check(required={}, optional={'HIP_OPT': '1'}, **settings)

    def test_a_set_optional_name_passes_quietly(self):
        found = self._check().evaluate_node('n1', _probe([('/etc/environment', 1, 'HIP_OPT=1')]))
        self.assertEqual((found['mismatches'], found['errors'], found['warnings']), ([], [], []))

    def test_a_missing_optional_name_is_a_warning(self):
        found = self._check().evaluate_node('n1', _probe())
        self.assertEqual(
            found['warnings'], ['Optional environment variable HIP_OPT is not set in /etc/environment (expected 1)']
        )
        self.assertEqual((found['mismatches'], found['errors']), ([], []))

    def test_a_different_value_is_a_warning(self):
        found = self._check().evaluate_node('n1', _probe([('/etc/environment', 4, 'HIP_OPT=0')]))
        self.assertEqual(
            found['warnings'], ['Optional environment variable HIP_OPT is 0 in /etc/environment:4, expected 1']
        )
        self.assertEqual(found['mismatches'], [])

    def test_two_different_values_are_a_warning(self):
        lines = [('/etc/environment', 1, 'HIP_OPT=0'), ('/etc/environment', 2, 'HIP_OPT=1')]
        found = self._check().evaluate_node('n1', _probe(lines))
        self.assertEqual(len(found['warnings']), 1)
        self.assertIn('Optional environment variable HIP_OPT is defined with different values', found['warnings'][0])
        self.assertEqual(found['mismatches'], [])

    def test_a_dynamic_value_is_a_warning(self):
        found = self._check().evaluate_node('n1', _probe([('/etc/environment', 1, 'HIP_OPT=$X')]))
        self.assertEqual(len(found['warnings']), 1)
        self.assertIn('Optional environment variable HIP_OPT expands', found['warnings'][0])

    def test_the_node_passes_whatever_on_mismatch_says(self):
        check = self._check(on_mismatch='fail', drift='off')
        check.orch.all.exec.return_value = {'n1': _probe()}
        result = check.run()['n1']
        self.assertEqual((result['status'], result['errors']), ('PASS', []))
        self.assertEqual(len(result['warnings']), 1)

    def test_the_session_is_not_compared_for_an_optional_name(self):
        check = self._check(check_session=True)
        self.assertNotIn('printenv HIP_OPT', check.build_command())

    def test_the_probe_reads_optional_names(self):
        self.assertIn('HIP_OPT', self._check().build_command())
        self.assertIn('MY_OPT', _check(required={}, optional={'MY_OPT': '1'}).build_command())

    def test_a_name_in_both_lists_is_rejected(self):
        with self.assertRaises(ValueError) as error:
            HostEnvConfig(required={'HIP_X': '1'}, optional={'HIP_X': '1'})
        self.assertIn('HIP_X cannot be in both required and optional', str(error.exception))


class TestSessionCheck(unittest.TestCase):
    def test_different_session_value_is_a_mismatch(self):
        session = dict(GOOD_SESSION, HIP_FORCE_DEV_KERNARG=('set', '0'))
        found = _check().evaluate_node('n1', _probe(GOOD_LINES, session))
        self.assertEqual(
            found['mismatches'],
            [
                'Environment variable HIP_FORCE_DEV_KERNARG is 0 in an SSH session, expected 1; '
                'something overrides the persistent value'
            ],
        )

    def test_unset_in_session_while_the_file_sets_it_points_at_pam_env(self):
        session = dict(GOOD_SESSION, HIP_FORCE_DEV_KERNARG=('unset', ''))
        found = _check().evaluate_node('n1', _probe(GOOD_LINES, session))
        self.assertEqual(found['mismatches'], [])
        self.assertEqual(
            found['warnings'],
            [
                'Environment variable HIP_FORCE_DEV_KERNARG is set in /etc/environment:1 '
                'but not visible to an SSH session; check that pam_env reads it'
            ],
        )

    def test_unset_everywhere_is_only_the_file_mismatch(self):
        session = dict(GOOD_SESSION, HIP_FORCE_DEV_KERNARG=('unset', ''))
        found = _check().evaluate_node('n1', _probe(GOOD_LINES[1:], session))
        self.assertEqual(len(found['mismatches']), 1)
        self.assertEqual(found['warnings'], [])

    def test_session_check_can_be_turned_off(self):
        check = _check(check_session=False)
        self.assertNotIn('printenv', check.build_command())
        session = dict(GOOD_SESSION, HIP_FORCE_DEV_KERNARG=('set', '0'))
        self.assertEqual(check.evaluate_node('n1', _probe(GOOD_LINES, session))['mismatches'], [])

    def test_managed_compute_skips_the_session_probe_and_says_so(self):
        check = _check(managed=True)
        self.assertNotIn('printenv', check.build_command())
        found = check.evaluate_node('n1', _probe(GOOD_LINES))
        self.assertEqual(found['mismatches'], [])
        self.assertIn('skipped under SPUR/Slurm', found['details']['session_check'])

    def test_managed_compute_still_runs_the_file_check(self):
        found = _check(managed=True).evaluate_node('n1', _probe(GOOD_LINES[:1]))
        self.assertEqual(len(found['mismatches']), 1)

    def test_probe_asks_printenv_for_each_required_name(self):
        command = _check().build_command()
        self.assertIn('printenv HIP_FORCE_DEV_KERNARG', command)
        self.assertIn('printenv HSA_OVERRIDE_CPU_AFFINITY_DEBUG', command)


class TestContainer(unittest.TestCase):
    def _run(self, container_output):
        check = _check(container=True)
        check.orch.all.exec.return_value = {'n1': _probe(GOOD_LINES, GOOD_SESSION)}
        check.orch.exec.return_value = {'n1': container_output}
        return check, check.run()['n1']

    def test_container_value_is_checked_with_orch_exec(self):
        check, result = self._run(_probe(session=GOOD_SESSION))
        self.assertEqual(result['status'], 'PASS')
        check.orch.exec.assert_called_once()
        self.assertIn('printenv', check.orch.exec.call_args.args[0])

    def test_wrong_value_inside_the_container_is_a_mismatch(self):
        _, result = self._run(_probe(session=dict(GOOD_SESSION, HIP_FORCE_DEV_KERNARG=('set', '0'))))
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(
            result['errors'], ['Environment variable HIP_FORCE_DEV_KERNARG is 0 inside the container, expected 1']
        )

    def test_unset_inside_the_container_is_a_mismatch(self):
        _, result = self._run(_probe(session={}))
        self.assertEqual(len(result['errors']), 2)
        self.assertIn('is unset inside the container', result['errors'][0])

    def test_baremetal_orch_does_not_run_inside_a_container(self):
        check = _check()
        check.orch.all.exec.return_value = {'n1': _probe(GOOD_LINES, GOOD_SESSION)}
        check.run()
        check.orch.exec.assert_not_called()

    def test_container_is_detected_from_the_orchestrator_config(self):
        self.assertTrue(_check(container=True).container)
        self.assertFalse(_check(container=False).container)


class TestDrift(unittest.TestCase):
    def test_a_name_set_on_one_node_only_is_reported_even_when_not_required(self):
        check = _check(drift='warn', check_session=False)
        odd = _probe(GOOD_LINES + [('/etc/environment', 3, 'HIP_VISIBLE_DEVICES=0')])
        check.orch.all.exec.return_value = {'a': _probe(GOOD_LINES), 'b': _probe(GOOD_LINES), 'c': odd}
        results = check.run()
        self.assertEqual(results['c']['status'], 'PASS')
        self.assertEqual(
            results['c']['warnings'],
            ['Environment variable HIP_VISIBLE_DEVICES 0 differs from 2/3 nodes in the cluster (absent)'],
        )

    def test_names_outside_the_prefixes_are_not_read_or_compared(self):
        check = _check(drift='warn', check_session=False)
        command = check.build_command()
        self.assertIn('HIP_[A-Za-z0-9_]*', command)
        self.assertIn('MIOPEN_[A-Za-z0-9_]*', command)
        found = check.evaluate_node('n1', _probe(GOOD_LINES + [('/etc/environment', 3, 'PATH=/x')]))
        self.assertNotIn('Environment variable PATH', found['signature'])

    def test_a_listed_name_is_compared_even_without_a_prefix(self):
        check = _check(required={'MY_FLAG': '1'}, drift='warn', check_session=False)
        good = _probe([('/etc/environment', 1, 'MY_FLAG=1')])
        odd = _probe([('/etc/environment', 1, 'MY_FLAG=2')])
        check.orch.all.exec.return_value = {'a': good, 'b': good, 'c': odd}
        self.assertEqual(
            check.run()['c']['warnings'][-1], 'Environment variable MY_FLAG 2 differs from 2/3 nodes in the cluster (1)'
        )

    def test_drift_fail(self):
        check = _check(drift='fail', check_session=False)
        odd = _probe(GOOD_LINES + [('/etc/environment', 3, 'ROCM_X=1')])
        check.orch.all.exec.return_value = {'a': _probe(GOOD_LINES), 'b': _probe(GOOD_LINES), 'c': odd}
        self.assertEqual(check.run()['c']['status'], 'FAIL')

    def test_drift_off_compares_nothing(self):
        check = _check(drift='off', check_session=False)
        odd = _probe(GOOD_LINES + [('/etc/environment', 3, 'ROCM_X=1')])
        check.orch.all.exec.return_value = {'a': _probe(GOOD_LINES), 'b': odd}
        self.assertEqual([result['warnings'] for result in check.run().values()], [[], []])

    def test_a_directory_source_reads_its_sh_files(self):
        command = _check(sources=['/etc/profile.d']).build_command()
        self.assertIn('/etc/profile.d/*.sh', command)


if __name__ == '__main__':
    unittest.main()
