import unittest

import numpy as np
from numpy.testing import assert_array_equal

import hundun as hd
from hundun import exploration as ex


class TestLaggedPair(unittest.TestCase):
    def test_align_all_pairs(self):
        self.assertIs(hd.lagged_pair, ex.lagged_pair)
        left, right = hd.lagged_pair([0, 1, 2, 3, 4, 5], lag=2)
        assert_array_equal(left, [0, 1, 2, 3])
        assert_array_equal(right, [2, 3, 4, 5])
        assert_array_equal(np.column_stack((left, right)),
                           hd.embedding(np.arange(6), T=2, D=2))

    def test_zero_lag_includes_every_sample(self):
        for x in ([1], [1, 2, 3], [[1], [2]]):
            left, right = ex.lagged_pair(x, 0)
            assert_array_equal(left, x)
            assert_array_equal(right, x)

    def test_maximum_lag_keeps_one_pair(self):
        left, right = ex.lagged_pair([0, 1, 2], np.int64(2))
        assert_array_equal(left, [0])
        assert_array_equal(right, [2])

    def test_column_and_multivariate_inputs_match_embedding(self):
        samples = np.arange(36, dtype=np.float64).reshape(12, 3)
        for x in (samples[::2, :1], samples[::-1]):
            left, right = ex.lagged_pair(x, 2)
            self.assertEqual(left.shape, (len(x) - 2, x.shape[1]))
            self.assertEqual(right.shape, left.shape)
            assert_array_equal(left, x[:-2])
            assert_array_equal(right, x[2:])
            self.assertTrue(np.shares_memory(x, left))
            self.assertTrue(np.shares_memory(x, right))
            if x.shape[1] > 1:
                paired = np.stack((left, right), axis=1)
                assert_array_equal(paired, ex.embedding(x, T=2, D=2))

    def test_precision(self):
        x = np.arange(5, dtype=np.float32)
        for result in ex.lagged_pair(x, 1):
            self.assertEqual(result.dtype, np.float64)
        for result in ex.lagged_pair(x, 1, dtype=np.float32):
            self.assertEqual(result.dtype, np.float32)
            self.assertTrue(np.shares_memory(x, result))

    def test_invalid_lags(self):
        for lag in (-1, 3, 4):
            with self.assertRaises(ValueError):
                ex.lagged_pair([1, 2, 3], lag)
        for lag in (True, np.bool_(False), 1.0, "1", None):
            with self.assertRaises(TypeError):
                ex.lagged_pair([1, 2, 3], lag)

    def test_validate_entire_input_before_slicing(self):
        for x in ([], 1, [0, np.nan, 2], np.zeros((3, 1, 1))):
            with self.assertRaises(ValueError):
                ex.lagged_pair(x, 2)
        with self.assertRaises(TypeError):
            ex.lagged_pair([1j, 2j], 1)
