import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import hundun as hd
from hundun.exploration import knn


class TestNearestNeighbors(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        points = np.random.default_rng(7).normal(size=(45, 4))
        for metric, order in [('euclidean', 2), ('chebyshev', np.inf)]:
            for window in (0, 2, 15):
                with self.subTest(metric=metric, theiler=window):
                    distances, indices = knn(points, k=4, metric=metric,
                                             theiler=window)
                    for i, point in enumerate(points):
                        expected = sorted(
                            (np.linalg.norm(point - other, ord=order), j)
                            for j, other in enumerate(points)
                            if abs(i - j) > window
                        )[:4]
                        ds, js = zip(*expected)
                        assert_allclose(distances[i], ds)
                        assert_array_equal(indices[i], js)

    def test_scalar_default_and_equal_distance_order(self):
        self.assertIs(hd.knn, knn)
        distances, indices = knn([1, 0, 2])
        assert_array_equal(indices, [[1], [0], [0]])
        assert_array_equal(distances, [[1], [1], [1]])

    def test_duplicates_exclude_by_index(self):
        x = np.zeros((24, 2))
        distances, indices = knn(x, k=2, theiler=1, query_indices=[1, 8, 0])
        assert_array_equal(indices, [[3, 4], [0, 1], [2, 3]])
        assert_array_equal(distances, np.zeros((3, 2)))

    def test_query_order_and_window_at_edges(self):
        distances, indices = knn(np.arange(6), k=2, theiler=3,
                                 query_indices=[5, 0, 5])
        assert_array_equal(indices, [[1, 0], [4, 5], [1, 0]])
        assert_array_equal(distances, [[4, 5]] * 3)
        with self.assertRaises(ValueError):
            knn(np.arange(6), k=2, theiler=3)

    def test_precision(self):
        x = np.array([1, 2, 4], dtype=np.float32)
        self.assertEqual(knn(x)[0].dtype, np.float64)
        distances, indices = knn(x, dtype=np.float32)
        self.assertEqual(distances.dtype, np.float32)
        self.assertEqual(indices.dtype, np.intp)

    def test_invalid_parameters(self):
        for options in (dict(k=0), dict(k=3), dict(theiler=-1),
                        dict(theiler=2), dict(metric='cosine'),
                        dict(query_indices=[-1]), dict(query_indices=[3]),
                        dict(query_indices=[]), dict(query_indices=[[0]])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                knn([1, 2, 3], **options)
        for options in (dict(k=True), dict(theiler=0.5),
                        dict(query_indices=[1.0]), dict(query_indices=[True])):
            with self.subTest(options=options), self.assertRaises(TypeError):
                knn([1, 2, 3], **options)

    def test_distance_overflow(self):
        with self.assertRaises(ValueError):
            knn([-3e38, 3e38], dtype=np.float32)

    def test_invalid_samples(self):
        for x in ([], [1, np.nan], np.zeros((2, 3, 4))):
            with self.assertRaises(ValueError):
                knn(x)
        with self.assertRaises(TypeError):
            knn([1j, 2j])
