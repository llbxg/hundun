import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from hundun.exploration import delay, mutual_info


class TestMutualInformation(unittest.TestCase):
    def test_normalize_by_pair_count(self):
        # At each lag every observation labels a distinct occupied bin.
        expected = np.log2([4, 3, 2, 1])
        for dtype in (np.float32, np.float64):
            result = mutual_info(np.arange(5), np.int64(4), dtype=dtype)
            self.assertEqual(result.shape, (4, 1))
            assert_allclose(result[:, 0], expected)

    def test_independent_pairs_and_constant_column(self):
        # At lag two each of the four binary pairs occurs once.
        x = [0, 1, 0, 1, 1, 0]
        samples = np.column_stack((x, np.ones(len(x))))
        result = mutual_info(samples, 3)
        assert_allclose(result[:, 0], [0.419973094, 0, 0.251629167])
        assert_array_equal(result[:, 1], np.zeros(3))
        self.assertEqual(delay.mi(samples, 3, plot=False), [2, None])

    def test_no_interior_minimum(self):
        self.assertEqual(delay.mi([0, 1], 1, plot=False), [None])
        self.assertEqual(delay.mi(np.arange(5), 4, plot=False), [None])

    def test_plot_uses_sample_lags_and_skips_missing_minima(self):
        samples = np.column_stack(([0, 1, 0, 1, 1, 0], np.ones(6)))
        with patch("hundun.exploration.delay._Drawing") as drawing:
            self.assertEqual(delay.mi(samples, 3, plot=True), [2, None])
        axes = drawing.return_value.__enter__.return_value[0, 0]
        assert_array_equal(axes.plot.call_args.args[0], [1, 2, 3])
        axes.scatter.assert_called_once()
        self.assertEqual(axes.scatter.call_args.args[:2], (2, 0.0))

    def test_lag_bounds(self):
        for tau in (0, -1, 3, 4):
            with self.assertRaises(ValueError):
                mutual_info([0, 1, 2], tau)
        for tau in (True, 1.5):
            with self.assertRaises(TypeError):
                mutual_info([0, 1, 2], tau)
