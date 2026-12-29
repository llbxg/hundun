import unittest

import numpy as np
from numpy.testing import assert_array_equal

import hundun as hd
from hundun.exploration import embedding


class TestEmbedding(unittest.TestCase):
    def test_uniform_delays_and_imports(self):
        x = np.arange(6)
        expected = [[0, 2, 4], [1, 3, 5]]
        self.assertIs(hd.embedding, embedding)
        assert_array_equal(embedding(x, 2, 3), expected)
        assert_array_equal(embedding(x[:, None], T=2, D=3), expected)
        assert_array_equal(embedding(x.tolist(), delays=[0, 2, 4]), expected)

    def test_nonuniform_delays_preserve_variable_order(self):
        x = np.arange(30).reshape(5, 6)[:, ::3]
        result = embedding(x, delays=np.array([0, 1, 3]))
        assert_array_equal(result, [[x[0], x[1], x[3]], [x[1], x[2], x[4]]])

    def test_positive_initial_offset(self):
        result = embedding([0, 1, 2, 3, 4], delays=(1, 3))
        assert_array_equal(result, [[1, 3], [2, 4]])

    def test_single_row_and_single_coordinate(self):
        assert_array_equal(embedding([1, 2, 3], 2, 2), [[1, 3]])
        assert_array_equal(embedding([7], delays=(0,)), [[7]])
        self.assertEqual(embedding([[1, 2]], 1, 1).shape, (1, 1, 2))

    def test_precision_and_independent_output(self):
        x = np.arange(6, dtype=np.float32)
        self.assertEqual(embedding(x, 1, 2).dtype, np.float64)
        result = embedding(x, delays=[0, 1], dtype=np.float32)
        self.assertEqual(result.dtype, np.float32)
        result[0, 1] = -1
        self.assertEqual(result[1, 0], 1)
        self.assertEqual(x[1], 1)

    def test_exclusive_arguments(self):
        for options in ({}, dict(T=1), dict(D=2), dict(T=1, delays=[0]),
                        dict(D=2, delays=[0, 1])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                embedding([1, 2], **options)

    def test_invalid_uniform_delays(self):
        for t, d in [(0, 2), (-1, 1), (1, 0), (1, -1), (3, 2)]:
            with self.assertRaises(ValueError):
                embedding([1, 2, 3], t, d)
        for t, d in [(True, 1), (1, np.bool_(True)), (1.0, 2), (1, 2.5)]:
            with self.assertRaises(TypeError):
                embedding([1, 2, 3], t, d)

    def test_invalid_explicit_delays(self):
        for offsets in ([], [0, -1], [0, 1, 1], [0, 2, 1], [0, 3]):
            with self.assertRaises(ValueError):
                embedding([1, 2, 3], delays=offsets)
        for offsets in ([0, 1.5], [0, True], [0, '1']):
            with self.assertRaises(TypeError):
                embedding([1, 2, 3], delays=offsets)
