'''Unit tests for the ibperf acceptance time-boxing helpers.'''

import unittest

from cvs.lib import ibperf_acceptance as ia


class _Clock:
    def __init__(self):
        self.now = 50.0

    def __call__(self):
        return self.now


class TestPathSlice(unittest.TestCase):
    def test_equal_split(self):
        self.assertEqual(ia.path_slice_s(7200, 3), 2400)
        self.assertEqual(ia.path_slice_s(7200, 1), 7200)

    def test_needs_a_path(self):
        with self.assertRaises(ValueError):
            ia.path_slice_s(7200, 0)


class TestSwappedPairs(unittest.TestCase):
    def test_swaps_each_pair(self):
        self.assertEqual(ia.swapped_pairs([('a', 'b'), ('c', 'd')]), [('b', 'a'), ('d', 'c')])
        self.assertEqual(ia.swapped_pairs([]), [])


class TestTimeBoxedPairs(unittest.TestCase):
    def _sweeps(self, slice_s, step_s, pairs=(('s', 'c'),)):
        clock = _Clock()
        seen = []
        for sweep_pairs, swapped in ia.time_boxed_pairs(slice_s, list(pairs), clock=clock):
            seen.append((sweep_pairs, swapped))
            clock.now += step_s
            self.assertLess(len(seen), 100)
        return seen

    def test_repeats_until_slice_and_swaps_in_second_half(self):
        self.assertEqual(
            self._sweeps(400, 100),
            [([('s', 'c')], False), ([('s', 'c')], False), ([('c', 's')], True), ([('c', 's')], True)],
        )

    def test_first_sweep_always_runs_even_if_longer_than_slice(self):
        self.assertEqual(self._sweeps(10, 100), [([('s', 'c')], False)])

    def test_zero_slice_runs_once(self):
        self.assertEqual(len(self._sweeps(0, 1)), 1)

    def test_empty_pairs_for_loopback(self):
        self.assertEqual(self._sweeps(200, 100, pairs=()), [([], False), ([], True)])


class TestKeepPeak(unittest.TestCase):
    def test_first_sweep_is_kept(self):
        new = {'n1': {0: {'bw': '380'}}}
        self.assertEqual(ia.keep_peak(None, new), new)

    def test_keeps_highest_bw_per_instance(self):
        best = {'n1': {0: {'bw': '380'}, 1: {'bw': '395'}}}
        new = {'n1': {0: {'bw': '391'}, 1: {'bw': '370'}}, 'n2': {0: {'bw': '360'}}}
        merged = ia.keep_peak(best, new)
        self.assertEqual(merged, {'n1': {0: {'bw': '391'}, 1: {'bw': '395'}}, 'n2': {0: {'bw': '360'}}})
        self.assertEqual(best, {'n1': {0: {'bw': '380'}, 1: {'bw': '395'}}})

    def test_unreadable_bw_never_replaces_readable(self):
        best = {'n1': {0: {'bw': '380'}}}
        self.assertEqual(ia.keep_peak(best, {'n1': {0: {'bw': 'nan'}}}), best)
        self.assertEqual(ia.keep_peak(best, {'n1': {0: {}}}), best)

    def test_readable_bw_replaces_unreadable(self):
        merged = ia.keep_peak({'n1': {0: {'bw': 'garbage'}}}, {'n1': {0: {'bw': '12'}}})
        self.assertEqual(merged, {'n1': {0: {'bw': '12'}}})
        merged = ia.keep_peak({'n1': {0: {'bw': 'nan'}}}, {'n1': {0: {'bw': '12'}}})
        self.assertEqual(merged, {'n1': {0: {'bw': '12'}}})

    def test_unreadable_kept_when_nothing_else(self):
        self.assertEqual(ia.keep_peak({}, {'n1': {0: {'bw': None}}}), {'n1': {0: {'bw': None}}})

    def test_empty_inputs(self):
        self.assertEqual(ia.keep_peak(None, None), {})


class TestPeakRange(unittest.TestCase):
    def test_range_over_instance_peaks_for_one_qp(self):
        results = {
            2: {'1': {'n1': {0: {'bw': '100'}, 1: {'bw': '700'}}}, '8': {'n1': {0: {'bw': '999'}}}},
            8388608: {'1': {'n1': {0: {'bw': '760'}, 1: {'bw': '650'}}, 'n2': {0: {'bw': 'nan'}}}},
        }
        self.assertEqual(ia.peak_range(results, '1'), (2, 700.0, 760.0))
        self.assertEqual(ia.peak_range(results, '8'), (1, 999.0, 999.0))

    def test_none_without_readable_bw(self):
        self.assertIsNone(ia.peak_range({2: {'1': {'n1': {0: {'bw': None}}}}}, '1'))
        self.assertIsNone(ia.peak_range({}, '1'))
        self.assertIsNone(ia.peak_range({2: {'8': {}}}, '1'))


if __name__ == '__main__':
    unittest.main()
