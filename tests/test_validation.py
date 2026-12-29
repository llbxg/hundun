import unittest

import numpy as np

from hundun._validation import as_samples, as_timeseries


class TestInputValidation(unittest.TestCase):
    def test_vector_shape_depends_on_converter(self):
        for x in ([1, 2, 3], (1, 2, 3), np.arange(1, 4)):
            with self.subTest(container=type(x)):
                samples = as_samples(x)
                series = as_timeseries(x)
                self.assertEqual(samples.dtype, np.float64)
                self.assertEqual(series.dtype, np.float64)
                np.testing.assert_array_equal(samples, [1, 2, 3])
                np.testing.assert_array_equal(series, [[1], [2], [3]])

    def test_preserve_rows_and_columns(self):
        for convert in (as_samples, as_timeseries):
            for x in ([[1], [2]], ((1, 2), (3, 4), (5, 6)), [[1, 2]]):
                with self.subTest(convert=convert.__name__, x=x):
                    np.testing.assert_array_equal(convert(x), x)

    def test_default_is_float64_even_for_float32_input(self):
        for convert in (as_samples, as_timeseries):
            for dtype in (np.int16, np.uint32, np.float16, np.float32, np.float64):
                with self.subTest(convert=convert.__name__, dtype=dtype):
                    x = np.array([[1], [2]], dtype=dtype)
                    result = convert(x)
                    self.assertEqual(result.dtype, np.float64)
                    np.testing.assert_array_equal(result, x)

    def test_explicit_precision(self):
        for convert in (as_samples, as_timeseries):
            for dtype in (np.float32, np.float64):
                with self.subTest(convert=convert.__name__, dtype=dtype):
                    x = np.array([[0.1, -0.2], [1.5, 3.0]])
                    original = x.copy()
                    result = convert(x, dtype=dtype)
                    self.assertEqual(result.dtype, dtype)
                    np.testing.assert_array_equal(result, original.astype(dtype))
                    np.testing.assert_array_equal(x, original)

    def test_reuse_matching_precision_for_strided_views(self):
        for dtype in (np.float32, np.float64):
            data = np.arange(24, dtype=dtype).reshape(6, 4)
            for x in (data[:, 0], data[:, :1], data[::2, ::2]):
                for convert in (as_samples, as_timeseries):
                    with self.subTest(convert=convert.__name__, shape=x.shape,
                                      dtype=dtype):
                        result = convert(x, dtype=dtype)
                        self.assertTrue(np.shares_memory(x, result))
                        np.testing.assert_array_equal(result.ravel(), x.ravel())

    def test_allow_constant_and_single_sample_series(self):
        for convert in (as_samples, as_timeseries):
            for x in ([[0]], [[3], [3], [3]]):
                with self.subTest(convert=convert.__name__, x=x):
                    np.testing.assert_array_equal(convert(x), x)

    def test_reject_invalid_shapes(self):
        for convert in (as_samples, as_timeseries):
            for shape in ((), (0,), (0, 2), (3, 0), (4, 1, 1), (2, 3, 4, 5)):
                with self.subTest(convert=convert.__name__, shape=shape):
                    with self.assertRaises(ValueError):
                        convert(np.zeros(shape))

    def test_reject_non_real_and_non_numeric_inputs(self):
        for convert in (as_samples, as_timeseries):
            for x in ([True, False], [1+0j], ["1", "2"], np.array([1], object)):
                with self.subTest(convert=convert.__name__, x=x):
                    with self.assertRaises(TypeError):
                        convert(x)

    def test_reject_nonfinite_values(self):
        for convert in (as_samples, as_timeseries):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(convert=convert.__name__, value=value):
                    with self.assertRaises(ValueError):
                        convert([[1, 2], [3, value]])

    def test_reject_overflow_in_requested_precision(self):
        x = np.array([np.finfo(np.float64).max])
        for convert in (as_samples, as_timeseries):
            with self.subTest(convert=convert.__name__):
                with self.assertRaises(ValueError):
                    convert(x, dtype=np.float32)

    def test_reject_unsupported_precision(self):
        for convert in (as_samples, as_timeseries):
            for dtype in (int, bool, np.float16, np.complex64, object):
                with self.subTest(convert=convert.__name__, dtype=dtype):
                    with self.assertRaises(TypeError):
                        convert([1, 2], dtype=dtype)
