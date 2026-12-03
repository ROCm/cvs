'''Unit tests for the RCCL acceptance sweep helpers.'''

import unittest

from cvs.lib import rccl_acceptance as ra


def _row(size, bus_bw, name='all_reduce_perf', dtype='float', in_place=1):
    return {'name': name, 'size': size, 'type': dtype, 'inPlace': in_place, 'busBw': bus_bw}


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TestSweepSchedule(unittest.TestCase):
    def test_first_cycle_always_runs(self):
        clock = _Clock()
        schedule = ra.SweepSchedule(10, clock=clock)
        clock.now += 50
        self.assertTrue(schedule.should_start('all_reduce_perf', 0))

    def test_later_cycle_runs_only_if_last_run_fits(self):
        clock = _Clock()
        schedule = ra.SweepSchedule(100, clock=clock)
        schedule.record('all_reduce_perf', 30)
        clock.now += 70
        self.assertTrue(schedule.should_start('all_reduce_perf', 1))
        clock.now += 1
        self.assertFalse(schedule.should_start('all_reduce_perf', 1))

    def test_unknown_collective_runs_while_time_remains(self):
        clock = _Clock()
        schedule = ra.SweepSchedule(100, clock=clock)
        clock.now += 100
        self.assertTrue(schedule.should_start('gather_perf', 1))
        clock.now += 1
        self.assertFalse(schedule.should_start('gather_perf', 1))

    def test_elapsed(self):
        clock = _Clock()
        schedule = ra.SweepSchedule(100, clock=clock)
        clock.now += 42.5
        self.assertEqual(schedule.elapsed(), 42.5)


class TestMonotonicViolations(unittest.TestCase):
    def test_rising_then_flat_passes(self):
        rows = [_row(8, 0.0), _row(1024, 5.0), _row(1 << 30, 300.0), _row(8 << 30, 360.0), _row(16 << 30, 360.0)]
        self.assertEqual(ra.monotonic_violations(rows, 1.0), [])

    def test_small_fall_within_tolerance_passes(self):
        self.assertEqual(ra.monotonic_violations([_row(1, 100.0), _row(2, 99.5)], 1.0), [])

    def test_fall_beyond_tolerance_fails(self):
        violations = ra.monotonic_violations([_row(1, 100.0), _row(2, 90.0), _row(4, 120.0)], 1.0)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0]['size'], 2)
        self.assertEqual(violations[0]['best_size'], 1)
        self.assertEqual(violations[0]['best_bus_bw'], 100.0)

    def test_slow_decline_is_caught_against_running_max(self):
        rows = [_row(1, 100.0), _row(2, 99.5), _row(4, 99.0), _row(8, 98.5)]
        violations = ra.monotonic_violations(rows, 1.0)
        self.assertEqual([v['size'] for v in violations], [8])

    def test_zero_tolerance_is_strict(self):
        self.assertEqual(len(ra.monotonic_violations([_row(1, 100.0), _row(2, 99.99)], 0.0)), 1)

    def test_series_are_separate_and_order_independent(self):
        rows = [
            _row(2, 50.0, in_place=0),
            _row(1, 100.0, in_place=1),
            _row(2, 150.0, in_place=1),
            _row(1, 40.0, in_place=0),
            _row(1, 10.0, dtype='half'),
        ]
        self.assertEqual(ra.monotonic_violations(rows, 0.0), [])

    def test_rows_without_size_or_bus_bw_are_ignored(self):
        self.assertEqual(ra.monotonic_violations([_row(1, 100.0), {'size': 2}, {'busBw': 1.0}, None or {}], 0.0), [])
        self.assertEqual(ra.monotonic_violations(None), [])


class TestMonotonicVerdicts(unittest.TestCase):
    def test_single_pass_verdict(self):
        verdicts = ra.monotonic_verdicts([_row(1, 1.0), _row(2, 2.0)])
        self.assertEqual([(v['check'], v['status']) for v in verdicts], [(ra.MONOTONIC_CHECK, 'pass')])

    def test_fail_verdict_names_sizes_and_bandwidth(self):
        (verdict,) = ra.monotonic_verdicts([_row(1024, 100.0), _row(2048, 80.0, in_place=1)], 1.0)
        self.assertEqual(verdict['status'], 'fail')
        self.assertEqual(
            (verdict['size'], verdict['dtype'], verdict['actual'], verdict['threshold']), (2048, 'float', 80.0, 100.0)
        )
        self.assertEqual(
            verdict['message'],
            'all_reduce_perf float in-place: bus bandwidth fell to 80.00 GB/s at 2048 bytes, '
            'below 100.00 GB/s at 1024 bytes by more than 1%',
        )

    def test_out_of_place_label(self):
        (verdict,) = ra.monotonic_verdicts([_row(1, 100.0, in_place=0), _row(2, 50.0, in_place=0)])
        self.assertIn('out-of-place', verdict['message'])


class TestMonotonicTolerance(unittest.TestCase):
    def test_default_and_configured(self):
        self.assertEqual(ra.monotonic_tolerance({}), ra.DEFAULT_MONOTONIC_TOLERANCE_PCT)
        self.assertEqual(ra.monotonic_tolerance({'acceptance': {'monotonic_tolerance_pct': '2.5'}}), 2.5)

    def test_invalid_values_fail(self):
        for value in ('abc', '-1', '100', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ra.monotonic_tolerance({'acceptance': {'monotonic_tolerance_pct': value}})


class TestCycleResultFile(unittest.TestCase):
    def test_cycle_suffix(self):
        self.assertEqual(
            ra.cycle_result_file('/runs/r1/rccl_result_file.json', 7), '/runs/r1/rccl_result_file_cycle007.json'
        )


class TestSweepSummary(unittest.TestCase):
    def test_counts(self):
        runs = [
            {'cycle': 0, 'collective': 'a', 'status': 'pass'},
            {'cycle': 0, 'collective': 'b', 'status': 'fail'},
            {'cycle': 1, 'collective': 'a', 'status': 'pass'},
        ]
        summary = ra.sweep_summary(36000, False, 36001.26, runs, 'duration reached')
        self.assertEqual(
            {k: v for k, v in summary.items() if k != 'runs'},
            {
                'target_duration_s': 36000,
                'duration_overridden': False,
                'elapsed_s': 36001.3,
                'cycles_started': 2,
                'collective_runs': 3,
                'failed_runs': 1,
                'stopped_reason': 'duration reached',
            },
        )


if __name__ == '__main__':
    unittest.main()
