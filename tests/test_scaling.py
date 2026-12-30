import unittest

import numpy as np

import hundun as hd


class TestScalingFit(unittest.TestCase):
    def test_overlapping_windows_preserve_input_order(self):
        fit = hd.scaling_fit([3, 2, 1, 0], [7, 5, 3, 4], window=3)
        np.testing.assert_array_equal(fit.intervals, [[0, 3], [1, 4]])
        np.testing.assert_allclose(fit.slopes, [2, 0.5])
        np.testing.assert_allclose(fit.intercepts, [1, 3.5])
        np.testing.assert_allclose(fit.correlations, [1, 0.5])

    def test_full_length_column_and_negative_slope(self):
        x = np.arange(10)
        fit = hd.scaling_fit(x[:, None], 4 - 3 * x)
        np.testing.assert_array_equal(fit.intervals, [[0, 10]])
        np.testing.assert_allclose(fit.slopes, [-3])
        np.testing.assert_allclose(fit.intercepts, [4])
        np.testing.assert_allclose(fit.correlations, [-1])

    def test_constant_coordinate_retains_interval(self):
        fit = hd.scaling_fit([0, 0, 1], [1, 2, 3], window=2)
        np.testing.assert_array_equal(fit.intervals, [[0, 2], [1, 3]])
        np.testing.assert_allclose(fit.slopes, [np.nan, 1])
        np.testing.assert_allclose(fit.intercepts, [np.nan, 2])
        np.testing.assert_allclose(fit.correlations, [np.nan, 1])

    def test_input_precision(self):
        x = [1, 1 + 1e-8]
        self.assertTrue(np.isfinite(hd.scaling_fit(x, [1, 2], 2).slopes[0]))
        fit = hd.scaling_fit(x, [1, 2], 2, dtype=np.float32)
        self.assertTrue(np.isnan(fit.slopes[0]))

    def test_invalid_inputs(self):
        x = [1, 2]
        for y in ([], [1], [[1, 2], [3, 4]], [1, np.nan], [np.inf, 1]):
            with self.assertRaises(ValueError):
                hd.scaling_fit(x, y, 2)
        for window in (0, 1, 3):
            with self.assertRaises(ValueError):
                hd.scaling_fit(x, x, window)
        for window in (True, 2.0):
            with self.assertRaises(TypeError):
                hd.scaling_fit(x, x, window)
