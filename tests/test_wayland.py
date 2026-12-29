import random
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from hundun.exploration import est_dimension_w_wayland


def exhaustive_scores(x, rng, T, D_max, tau, K, Q, M, theiler):
    """Compute trial medians directly from the original sample rows."""
    scores = []
    for d in range(1, D_max + 1):
        span = (d - 1) * T
        points = [x[i:i + span + 1:T] for i in range(len(x) - span)]
        rows = range(len(points) - tau)
        medians = []
        for _ in range(Q):
            errors = []
            for i in rng.sample(rows, M):
                nearest = sorted(
                    (np.linalg.norm(points[j] - points[i]), j)
                    for j in rows if abs(i - j) > theiler
                )[:K]
                group = [i] + [j for _, j in nearest]
                vectors = [points[j + tau] - points[j] for j in group]
                mean = sum(vectors) / (K + 1)
                deviations = [np.linalg.norm(v - mean) for v in vectors]
                errors.append(np.mean(deviations) / np.linalg.norm(mean))
            medians.append(np.median(errors))
        scores.append(np.mean(medians))
    return scores


class TestWayland(unittest.TestCase):
    def test_constant_translation_has_zero_error(self):
        dim, scores = est_dimension_w_wayland(
            np.arange(15), T=2, D_max=3, tau=3, K=2, M=8, Q=2, plot=False)
        self.assertEqual(dim, 1)
        assert_array_equal(scores, np.zeros(3))

    def test_reference_and_neighbor_both_contribute(self):
        # Displacements 1 and 3 have mean 2 and relative deviation 1/2.
        _, scores = est_dimension_w_wayland(
            [0, 1, 4], T=1, D_max=1, tau=1, K=1, M=2, Q=1, plot=False)
        assert_allclose(scores, [0.5])

    def test_matches_exhaustive_search(self):
        samples = np.random.default_rng(7).normal(size=(37, 2))
        for x in (samples, samples[:, 0]):
            for window in (0, 3):
                options = dict(T=2, tau=3, K=4, Q=3, M=8, D_max=4,
                               theiler=window)
                expected = exhaustive_scores(x, random.Random(5), **options)
                with patch('hundun.exploration._wayland._sample',
                           random.Random(5).sample):
                    dim, scores = est_dimension_w_wayland(
                        x, plot=False, **options)
                assert_allclose(scores, expected)
                self.assertEqual(dim, np.argmin(expected) + 1)

    def test_zero_mean_displacement_is_undefined(self):
        dim, scores = est_dimension_w_wayland(
            [0, 1, 0], T=1, D_max=1, tau=1, K=1, M=2, Q=1, plot=False)
        self.assertIsNone(dim)
        self.assertTrue(np.isnan(scores[0]))

    def test_omit_undefined_local_error_from_median(self):
        # The last two references have cancelling displacements.
        dim, scores = est_dimension_w_wayland(
            [0, 2, 3, 2], T=1, D_max=1, tau=1, K=1, M=3, Q=1, plot=False)
        self.assertEqual(dim, 1)
        assert_allclose(scores, [1 / 3])

    def test_sample_count_and_precision(self):
        result = est_dimension_w_wayland(
            np.arange(10), T=1, M=3, D_max=2, tau=1, Q=1, K=2,
            theiler=1, dtype=np.float32, plot=False)
        dimension, scores = result
        self.assertEqual(result.dimension, dimension)
        self.assertIs(result.scores, scores)
        self.assertEqual(scores.dtype, np.float32)
        assert_array_equal(scores, [0, 0])

    def test_invalid_parameters_and_insufficient_history(self):
        options = dict(T=2, tau=3, K=2, Q=1, M=3, D_max=3, theiler=0)
        for key in options:
            with self.subTest(key=key):
                invalid = {**options, key: -1 if key == 'theiler' else 0}
                with self.assertRaises(ValueError):
                    est_dimension_w_wayland(
                        np.arange(15), plot=False, **invalid)
                with self.assertRaises(TypeError):
                    est_dimension_w_wayland(np.arange(15), plot=False,
                                            **{**options, key: True})
        # Four rows have a future observation at the largest dimension.
        for overrides in (dict(M=5), dict(K=4), dict(theiler=1)):
            with self.assertRaises(ValueError):
                est_dimension_w_wayland(np.arange(11), plot=False,
                                        **{**options, **overrides})
