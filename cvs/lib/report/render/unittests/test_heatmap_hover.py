'''Unit tests for the shared heatmap per-cell grid rule.'''

import unittest

from cvs.lib.report.render.heatmap_hover import normalize_cell_grid


class TestNormalizeHover(unittest.TestCase):
    def test_absent_hover_is_not_a_problem(self):
        # Distinct from a malformed one: nothing was supplied, so a caller
        # that refuses bad grids has nothing to refuse.
        self.assertEqual(normalize_cell_grid(None, 2, 2), (None, ''))

    def test_a_well_shaped_grid_is_returned_as_strings(self):
        hover, problem = normalize_cell_grid([['a', 1], [2.5, True]], 2, 2)
        self.assertEqual(problem, '')
        self.assertEqual(hover, [['a', '1'], ['2.5', 'True']])

    def test_a_none_cell_becomes_empty_not_the_text_none(self):
        # The defect this rule was extracted to fix: one caller printed the
        # literal tooltip "None" where the other printed nothing.
        hover, problem = normalize_cell_grid([[None, 'x']], 1, 2)
        self.assertEqual(problem, '')
        self.assertEqual(hover, [['', 'x']])

    def test_a_wrong_row_count_is_reported_not_silently_dropped(self):
        hover, problem = normalize_cell_grid([['a', 'b']], 2, 2)
        self.assertIsNone(hover)
        self.assertIn('needs 2x2', problem)

    def test_a_wrong_row_width_names_the_width(self):
        hover, problem = normalize_cell_grid([['a']], 1, 2)
        self.assertIsNone(hover)
        self.assertIn('1 wide but needs 2', problem)

    def test_a_non_list_is_refused_with_its_type(self):
        for raw in ('nope', {'a': 1}, 7):
            with self.subTest(raw=raw):
                hover, problem = normalize_cell_grid(raw, 1, 1)
                self.assertIsNone(hover)
                self.assertIn(type(raw).__name__, problem)

    def test_a_non_list_row_is_refused(self):
        hover, problem = normalize_cell_grid([['a', 'b'], 'nope'], 2, 2)
        self.assertIsNone(hover)
        self.assertIn('str', problem)

    def test_an_empty_grid_is_a_shape_problem_when_rows_are_expected(self):
        hover, problem = normalize_cell_grid([], 1, 1)
        self.assertIsNone(hover)
        self.assertIn('0x?', problem)

    def test_the_problem_names_the_grid_it_describes(self):
        # Two grids share this rule now, so a caller raising on a bad one has
        # to be able to say which of them was wrong.
        _grid, problem = normalize_cell_grid([['a']], 2, 1, label='cell_status')
        self.assertTrue(problem.startswith('cell_status is'), problem)


if __name__ == '__main__':
    unittest.main()
