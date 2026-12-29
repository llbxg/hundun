import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from hundun.exploration import acf, bartlett, est_lag_w_acf


class TestAutocorrelation(unittest.TestCase):
    def test_last_lag_uses_the_only_pair(self):
        # Centered values are -1, 0, 1. The zero-lag variance is 2/3.
        assert_allclose(acf([0, 1, 2], 3), [[1], [0], [-1.5]])

    def test_all_pairs_per_column(self):
        x = np.array([[1, 2], [3, 4], [2, 6], [6, 4]])
        # Centered columns are (-2, 0, -1, 3) and (-2, 0, 2, 0).
        expected = [[1, 1], [-2/7, 0], [2/7, -1], [-12/7, 0]]
        for dtype in (np.float32, np.float64):
            result = acf(x, np.int64(4), dtype=dtype)
            self.assertEqual(result.dtype, np.float64)
            assert_allclose(result, expected)
        assert_array_equal(acf(x, 1), [[1, 1]])

    def test_constant_column_is_undefined(self):
        result = acf([[0, 3], [1, 3], [2, 3]], 3)
        self.assertTrue(np.isnan(result[:, 1]).all())
        assert_allclose(result[:, 0], [1, 0, -1.5])

    def test_lag_count_bounds(self):
        for tau in (0, -1, 4):
            with self.assertRaises(ValueError):
                acf([0, 1, 2], tau)
        for tau in (True, 1.5):
            with self.assertRaises(TypeError):
                acf([0, 1, 2], tau)

    def test_lag_estimator_plot(self):
        with patch("hundun.exploration._autocorrelation._Drawing.show"):
            result = est_lag_w_acf([0, 1, 2, 3], tau_max=4)
        self.assertEqual(result, [1])


class TestBartlett(unittest.TestCase):
    def test_use_only_previous_positive_lags(self):
        rho = np.array([[1, 1], [0.5, -0.25], [0.25, 0.5], [1, 0]])
        z = 1.6448536269514722
        expected = [[1, 1], [1, 1], [1.5, 1.125], [1.625, 1.625]]
        assert_allclose(bartlett(rho, n_samples=100),
                        z * np.sqrt(np.array(expected) / 100))

    def test_scan_length_does_not_change_earlier_thresholds(self):
        x = np.arange(100)
        short = bartlett(acf(x, 20), n_samples=len(x))
        full = bartlett(acf(x, 100))
        assert_allclose(short, full[:20])
        for count in (20, 50, 100):
            self.assertEqual(est_lag_w_acf(x, count, plot=False), [13])

    def test_full_scan_preserves_positional_alpha(self):
        rho = np.array([[1.], [0.5]])
        assert_allclose(bartlett(rho, 0.975), 1.959963984540054 / np.sqrt(2))

    def test_short_scans(self):
        self.assertEqual(est_lag_w_acf([0, 1], 1, plot=False), [None])
        self.assertEqual(est_lag_w_acf([0, 1], 2, plot=False), [1])

    def test_missing_crossing_in_one_column(self):
        with patch("hundun.exploration._autocorrelation._Drawing.show"):
            result = est_lag_w_acf([[0, 1], [1, 1], [2, 1]], 3)
        self.assertEqual(result, [1, None])

    def test_invalid_sample_count(self):
        rho = np.ones((3, 1))
        with self.assertRaises(ValueError):
            bartlett(rho, n_samples=2)
        with self.assertRaises(TypeError):
            bartlett(rho, n_samples=3.5)
