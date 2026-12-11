'''Unit tests for the OS tuning check.'''

import unittest
from unittest.mock import MagicMock

from cvs.lib.platform.host_os_tuning import OsTuningCheck, parse_governors, parse_idle_states
from cvs.lib.platform.host_readiness_base import parse_markers
from cvs.parsers.schemas import HostOsTuningConfig

_CPU = '/sys/devices/system/cpu'


def _probe(disabled=(), enabled=(), cpus=2, names=None, driver='intel_idle', governor=None, cmdline='ro quiet'):
    '''Build probe output. ``disabled`` and ``enabled`` list the state indexes in each position.'''
    lines = [f'CPUIDLE_DRIVER={driver}']
    for cpu in range(cpus):
        for state in disabled:
            lines.append(f'IDLE_DISABLE={_CPU}/cpu{cpu}/cpuidle/state{state}/disable:1')
        for state in enabled:
            lines.append(f'IDLE_DISABLE={_CPU}/cpu{cpu}/cpuidle/state{state}/disable:0')
    for state, name in (names or {}).items():
        lines.append(f'IDLE_NAME={_CPU}/cpu0/cpuidle/state{state}/name:{name}')
    for cpu in range(cpus):
        if governor:
            gov = governor[cpu] if isinstance(governor, list) else governor
            lines.append(f'GOVERNOR={_CPU}/cpu{cpu}/cpufreq/scaling_governor:{gov}')
    lines.append(f'CMDLINE={cmdline}')
    return '\n'.join(lines) + '\n'


def _check(**settings):
    return OsTuningCheck(MagicMock(), HostOsTuningConfig.model_validate(settings))


def _evaluate(output, **settings):
    return _check(**settings).evaluate_node('n1', output)


class TestParsers(unittest.TestCase):
    def test_idle_states_group_by_state_then_cpu(self):
        markers = parse_markers(_probe(disabled=[2], enabled=[1], cpus=2, names={1: 'C1', 2: 'C2'}))
        states, names = parse_idle_states(markers)
        self.assertEqual(states, {2: {0: '1', 1: '1'}, 1: {0: '0', 1: '0'}})
        self.assertEqual(names, {1: 'C1', 2: 'C2'})

    def test_governors(self):
        markers = parse_markers(_probe(governor=['performance', 'ondemand']))
        self.assertEqual(parse_governors(markers), {0: 'performance', 1: 'ondemand'})


class TestSettings(unittest.TestCase):
    def test_settings_reach_the_check(self):
        check = _check(
            disable_idle_states_from=1,
            max_cstate_params=['processor.max_cstate=1'],
            cpu_governor='performance',
            on_mismatch='warn',
            drift='fail',
        )
        self.assertEqual(
            (
                check.disable_idle_states_from,
                check.max_cstate_params,
                check.cpu_governor,
                check.on_mismatch,
                check.drift,
            ),
            (1, ['processor.max_cstate=1'], 'performance', 'warn', 'fail'),
        )

    def test_defaults_come_from_the_schema(self):
        check = _check()
        self.assertEqual((check.disable_idle_states_from, check.max_cstate_params, check.cpu_governor), (2, [], None))
        self.assertEqual((check.on_mismatch, check.drift), ('fail', 'warn'))


class TestIdleStates(unittest.TestCase):
    def test_state_two_and_deeper_disabled_passes(self):
        found = _evaluate(_probe(disabled=[2, 3], enabled=[0, 1]))
        self.assertEqual((found['mismatches'], found['errors']), ([], []))

    def test_enabled_deep_state_names_the_state_and_the_command(self):
        found = _evaluate(_probe(disabled=[3], enabled=[2], cpus=4, names={2: 'C2'}))
        self.assertEqual(
            found['mismatches'],
            ['CPU idle state 2 (C2) is enabled on 4 of 4 CPUs; disable it with: cpupower idle-set -d 2'],
        )

    def test_a_state_enabled_on_one_cpu_only_is_reported_with_the_count(self):
        output = _probe(disabled=[2], cpus=3).replace('cpu1/cpuidle/state2/disable:1', 'cpu1/cpuidle/state2/disable:0')
        found = _evaluate(output)
        self.assertEqual(
            found['mismatches'], ['CPU idle state 2 is enabled on 1 of 3 CPUs; disable it with: cpupower idle-set -d 2']
        )

    def test_shallow_states_may_stay_enabled(self):
        self.assertEqual(_evaluate(_probe(disabled=[2], enabled=[0, 1]))['mismatches'], [])

    def test_index_is_configurable(self):
        found = _evaluate(_probe(enabled=[1], disabled=[2]), disable_idle_states_from=1)
        self.assertEqual(len(found['mismatches']), 1)
        self.assertIn('state 1 ', found['mismatches'][0])

    def test_no_cpuidle_driver_passes_with_a_note(self):
        found = _evaluate(_probe(driver='none'))
        self.assertEqual((found['mismatches'], found['errors']), ([], []))
        self.assertEqual(found['details']['note'], 'No cpuidle driver; idle states not checked')

    def test_driver_without_readable_states_is_an_error(self):
        found = _evaluate(_probe(driver='intel_idle'))
        self.assertEqual(
            found['errors'],
            [
                'cpuidle driver intel_idle is loaded but its state files cannot be read; '
                'set disable_idle_states_from to null to skip the idle-state check'
            ],
        )

    def test_null_skips_the_idle_state_check(self):
        found = _evaluate(_probe(enabled=[2, 3]), disable_idle_states_from=None)
        self.assertEqual((found['mismatches'], found['errors']), ([], []))


class TestOptionalChecks(unittest.TestCase):
    def test_governor_off_by_default(self):
        self.assertEqual(_evaluate(_probe(disabled=[2], governor='ondemand'))['mismatches'], [])

    def test_wrong_governor_names_the_count(self):
        found = _evaluate(
            _probe(disabled=[2], cpus=4, governor=['performance'] + ['ondemand'] * 3), cpu_governor='performance'
        )
        self.assertEqual(found['mismatches'], ['CPU governor is ondemand on 3 of 4 CPUs, expected performance'])

    def test_unreadable_governor_is_a_mismatch(self):
        found = _evaluate(_probe(disabled=[2]), cpu_governor='performance')
        self.assertEqual(len(found['mismatches']), 1)
        self.assertIn('not readable', found['mismatches'][0])

    def test_max_cstate_params(self):
        found = _evaluate(_probe(disabled=[2], cmdline='ro quiet'), max_cstate_params=['processor.max_cstate=1'])
        self.assertEqual(found['mismatches'], ['Kernel parameter processor.max_cstate=1 is not set (found: absent)'])
        found = _evaluate(
            _probe(disabled=[2], cmdline='ro processor.max_cstate=1'), max_cstate_params=['processor.max_cstate=1']
        )
        self.assertEqual(found['mismatches'], [])

    def test_max_cstate_params_need_a_readable_cmdline(self):
        found = _evaluate(_probe(disabled=[2], cmdline=''), max_cstate_params=['processor.max_cstate=1'])
        self.assertEqual(found['errors'], ['Cannot read /proc/cmdline: it is empty or missing'])

    def test_a_mismatch_is_a_warning_under_on_mismatch_warn(self):
        check = _check(on_mismatch='warn', drift='off')
        check.orch.all.exec.return_value = {'n1': _probe(enabled=[2])}
        result = check.run()['n1']
        self.assertEqual((result['status'], result['errors']), ('PASS', []))
        self.assertEqual(len(result['warnings']), 1)


class TestDrift(unittest.TestCase):
    def test_governor_left_unset_still_drifts(self):
        check = _check(drift='warn')
        good = _probe(disabled=[2], governor='performance')
        odd = _probe(disabled=[2], governor='ondemand')
        check.orch.all.exec.return_value = {'a': good, 'b': good, 'c': odd}
        results = check.run()
        self.assertEqual(results['c']['status'], 'PASS')
        self.assertEqual(
            results['c']['warnings'], ['CPU governor ondemand differs from 2/3 nodes in the cluster (performance)']
        )

    def test_a_node_with_a_different_set_of_disabled_states_drifts(self):
        check = _check(drift='warn', disable_idle_states_from=None)
        good = _probe(disabled=[2, 3])
        odd = _probe(disabled=[3], enabled=[2])
        check.orch.all.exec.return_value = {'a': good, 'b': good, 'c': odd}
        warnings = check.run()['c']['warnings']
        self.assertEqual(warnings, ['CPU idle state 2 enabled differs from 2/3 nodes in the cluster (disabled)'])

    def test_drift_off_compares_nothing(self):
        check = _check(drift='off', disable_idle_states_from=None)
        check.orch.all.exec.return_value = {'a': _probe(disabled=[2]), 'b': _probe(enabled=[2])}
        self.assertEqual([result['warnings'] for result in check.run().values()], [[], []])

    def test_probe_reads_the_documented_files(self):
        command = _check().build_command()
        for fragment in (
            'cpuidle/current_driver',
            'cpu*/cpuidle/state*/disable',
            'cpu0/cpuidle/state*/name',
            'cpu*/cpufreq/scaling_governor',
            '/proc/cmdline',
        ):
            self.assertIn(fragment, command)


if __name__ == '__main__':
    unittest.main()
