import unittest
from unittest.mock import patch

import numpy as np

import hundun as hd
from hundun import exploration as ex


class TestRecurrence(unittest.TestCase):
    def test_absolute_radius_includes_boundary_and_diagonal(self):
        points = [[0, 0], [3, 4], [6, 8]]
        matrix = hd.recurrence_matrix(points, radius=5)
        self.assertEqual(matrix.dtype, np.bool_)
        np.testing.assert_array_equal(matrix, [[1, 1, 0],
                                               [1, 1, 1],
                                               [0, 1, 1]])
        pixels = ex.calc_recurrence_plot(points, theta=0.5)
        self.assertEqual(pixels.dtype, np.float64)
        np.testing.assert_array_equal(pixels, (~matrix) * 255)

    def test_zero_radius_and_precision(self):
        x = [1, 1, 1 + 1e-9]
        np.testing.assert_array_equal(ex.recurrence_matrix(x, 0),
                                      np.equal.outer(x, x))
        self.assertTrue(ex.recurrence_matrix(x, 0, dtype=np.float32).all())
        self.assertFalse(ex.calc_recurrence_plot([1, 1, 1]).any())

    def test_one_sample(self):
        np.testing.assert_array_equal(ex.recurrence_matrix([2], 0), [[True]])
        np.testing.assert_array_equal(ex.calc_recurrence_plot([2]), [[0.]])

    def test_custom_rule_receives_condensed_distances_and_arguments(self):
        def rule(ds, factor, offset):
            np.testing.assert_array_equal(ds, [1, 3, 2])
            return factor * ds + offset

        with patch('hundun.utils.Drawing.show'):
            pixels = ex.show_recurrence_plot([0, 1, 3], rule, True, None,
                                             2, offset=1)
        np.testing.assert_array_equal(pixels, [[0, 3, 7],
                                               [3, 0, 5],
                                               [7, 5, 0]])

    def test_invalid_radius_and_samples(self):
        for radius in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                ex.recurrence_matrix([1], radius)
        for radius in (True, "1", [1], 1j):
            with self.assertRaises(TypeError):
                ex.recurrence_matrix([1], radius)
        for samples in ([], [np.nan], [[np.inf]], [[[1]]]):
            with self.assertRaises(ValueError):
                ex.recurrence_matrix(samples, 1)
            with self.assertRaises(ValueError):
                ex.calc_recurrence_plot(samples)
