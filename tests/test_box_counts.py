import unittest

import numpy as np

import hundun as hd


class TestBoxCounts(unittest.TestCase):
    def test_sparse_grid_in_coordinate_order(self):
        points = [[3, -1], [-1, 4], [3, -1], [-1, -1], [-1, 4], [-1, 4]]
        counts = hd.box_counts(points, epsilon=0.5)
        self.assertTrue(np.issubdtype(counts.dtype, np.integer))
        np.testing.assert_array_equal(counts, [1, 3, 2])
        self.assertEqual(counts.sum(), len(points))

    def test_vector_column_and_constant_input(self):
        x = np.array([-2, -1.5, -1.25, 8])
        for samples in (x, x[:, None]):
            np.testing.assert_array_equal(hd.box_counts(samples, 0.5),
                                          [1, 2, 1])
        np.testing.assert_array_equal(hd.box_counts([4, 4], 0.5), [2])

    def test_input_precision(self):
        x = [0, 1 - 1e-9, 1]
        np.testing.assert_array_equal(hd.box_counts(x, 1), [2, 1])
        counts = hd.box_counts(x, 1, dtype=np.float32)
        np.testing.assert_array_equal(counts, [1, 2])

    def test_invalid_inputs(self):
        for width in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                hd.box_counts([1], width)
        for width in (True, [1], 1j, "1"):
            with self.assertRaises(TypeError):
                hd.box_counts([1], width)
        for samples in ([], [1, np.nan], [[[1]]]):
            with self.assertRaises(ValueError):
                hd.box_counts(samples, 1)
        with self.assertRaises(ValueError):
            hd.box_counts([0, 10], 1e-310)
