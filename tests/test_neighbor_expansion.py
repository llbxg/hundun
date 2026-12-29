import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from hundun.exploration import est_dimension_w_afn, est_dimension_w_fnn


def exhaustive_pairs(x, lag, dim, window, norm):
    """Measure both distances directly on the selected pair of rows."""
    full = [x[i:i + dim * lag + 1:lag] for i in range(len(x) - dim * lag)]
    pairs = []
    for i, row in enumerate(full):
        distance, neighbor = min(
            (np.linalg.norm(row[:-1] - other[:-1], ord=norm), j)
            for j, other in enumerate(full) if abs(i - j) > window
        )
        difference = row - full[neighbor]
        pairs.append((distance, np.linalg.norm(difference, ord=norm),
                      abs(difference[-1])))
    return np.array(pairs).T


class TestNeighborExpansion(unittest.TestCase):
    def test_exclude_tail_without_next_coordinate(self):
        # Only [0, 10] and [10, 1] can be compared. Both distances
        # in dimension one are 10, and the added difference is 9.
        dimension, percentages = est_dimension_w_fnn(
            [0, 10, 1], T=1, D_max=1, threshold_R=1, threshold_A=0,
            plot=False)
        self.assertEqual(dimension, 1)
        assert_array_equal(percentages, [0])

    def test_fnn_requires_strict_amplitude_crossing(self):
        # Two coincident points separate by 1, exactly twice the signal std.
        x = [0, 0, 1, 1]
        for threshold, expected in [(2.0, 0), (1.99, 200 / 3)]:
            _, scores = est_dimension_w_fnn(
                x, T=1, D_max=1, threshold_A=threshold, plot=False)
            assert_allclose(scores, [expected])

    def test_fnn_against_exhaustive_search(self):
        x = np.random.default_rng(12).normal(size=36)
        for window in (0, 3):
            expected = []
            for m in range(1, 5):
                r, extended, delta = exhaustive_pairs(x, 2, m, window, 2)
                false = (delta / r > 1.5) & (extended / x.std() > 1.2)
                expected.append(100 * false.mean())
            _, actual = est_dimension_w_fnn(
                x, T=2, D_max=4, theiler=window, threshold_R=1.5,
                threshold_A=1.2, plot=False)
            assert_allclose(actual, expected)

    def test_afn_against_exhaustive_search(self):
        x = np.random.default_rng(43).normal(size=32)
        for window in (0, 2):
            means = []
            for m in range(1, 6):
                r, extended, delta = exhaustive_pairs(x, 2, m, window, np.inf)
                means.append([(extended / r).mean(), delta.mean() / x.std()])
            means = np.array(means)
            _, actual = est_dimension_w_afn(
                x, T=2, D_max=4, theiler=window, plot=False)
            assert_allclose(actual, (means[1:] / means[:-1]).T)

    def test_no_threshold_crossing_preserves_curves(self):
        x = np.arange(12) * 20000
        dim, scores = est_dimension_w_fnn(
            x, T=1, D_max=2, threshold_percent=0, plot=False)
        self.assertIsNone(dim)
        assert_array_equal(scores, [0, 0])
        dims, scores = est_dimension_w_afn(
            x, T=1, D_max=2, threshold_E1=1, threshold_E2=1, plot=False)
        self.assertEqual(dims, [None, None])
        assert_allclose(scores, np.ones((2, 2)))

    def test_duplicate_coordinates(self):
        _, scores = est_dimension_w_fnn(
            [0, 0, 1], T=1, D_max=1, threshold_A=0, plot=False)
        assert_array_equal(scores, [100])
        dims, scores = est_dimension_w_afn(
            [0, 1] * 8, T=1, D_max=2, plot=False)
        self.assertEqual(dims, [None, None])
        self.assertTrue(np.isnan(scores).all())

    def test_invalid_scan(self):
        for scan in (est_dimension_w_fnn, est_dimension_w_afn):
            for options in (dict(D_max=0), dict(D_max=2, theiler=3)):
                with self.assertRaises(ValueError):
                    scan(np.arange(8), T=1, plot=False, **options)
            with self.assertRaises(ValueError):
                scan(np.ones(12), T=1, D_max=2, plot=False)
