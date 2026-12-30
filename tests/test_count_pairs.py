import unittest
from itertools import combinations

import numpy as np

import hundun as hd
from hundun.exploration._measures import _count_pairs


class TestCountPairs(unittest.TestCase):
    def test_time_exclusion_across_blocks(self):
        points = np.array([[0, 0], [0, 0], [3, 4], [2, 1], [0, 0], [4, 1]])
        radii = [5., 0., 0.1, 6., 5.]
        for window in range(len(points) + 1):
            distances = [np.linalg.norm(points[i] - points[j])
                         for i, j in combinations(range(len(points)), 2)
                         if j - i > window]
            expected = [sum(d < r for d in distances) for r in radii]
            result = hd.count_pairs(points, radii, theiler=window)
            self.assertEqual(result.dtype, np.int64)
            np.testing.assert_array_equal(result, expected)
            for size in (1, 2, 4, 10):
                counts = _count_pairs(points, radii, window, size)
                np.testing.assert_array_equal(counts, expected)

    def test_input_precision_and_singleton(self):
        values = [1, 1 + 1e-9]
        np.testing.assert_array_equal(hd.count_pairs(values, [1e-10]), [0])
        counts = hd.count_pairs(values, [1e-10], dtype=np.float32)
        np.testing.assert_array_equal(counts, [1])
        np.testing.assert_array_equal(hd.count_pairs([1], [0, 1]), [0, 0])

    def test_invalid_inputs(self):
        for radii in ([], 1, [[1]], [-1], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                hd.count_pairs([1, 2], radii)
        for radii in ([True], [1j], ["1"]):
            with self.assertRaises(TypeError):
                hd.count_pairs([1, 2], radii)
        with self.assertRaises(ValueError):
            hd.count_pairs([1, 2], [1], theiler=-1)
        with self.assertRaises(TypeError):
            hd.count_pairs([1, 2], [1], theiler=1.5)
