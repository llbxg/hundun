import unittest

import numpy as np
from numpy.testing import assert_allclose

import hundun as hd


class TestSynchronizationMeasures(unittest.TestCase):
    def test_phase_lock_without_complete_synchronization(self):
        theta = np.arange(256) * (2 * np.pi / 32)
        x = np.column_stack((np.cos(theta), np.sin(theta)))
        y = 2 * x
        a = hd.phase(*x.T)
        b = hd.phase(*y.T)
        assert_allclose(a, theta, atol=1e-12)
        self.assertAlmostEqual(hd.phase_locking_value(a, b), 1)
        assert_allclose(hd.synchronization_error(x, y), 1)
        assert_allclose(hd.synchronization_error(x, x), 0)

    def test_hilbert_phase(self):
        theta = np.arange(256) * (2 * np.pi / 32)
        phi = hd.phase(3 + np.cos(theta + 0.4))
        assert_allclose(phi, theta + 0.4, atol=1e-12)
        self.assertAlmostEqual(hd.phase_locking_value(theta, phi), 1)
        self.assertAlmostEqual(hd.phase_locking_value(theta, 2 * theta), 0)

    def test_scalar_error(self):
        assert_allclose(hd.synchronization_error([1, 2], [4, 1]), [3, 1])

    def test_array_precision(self):
        x = np.array([1, 0, -1, 0], dtype=np.float32)
        y = np.roll(x, 1)
        for func, args in [(hd.phase, (x,)), (hd.phase, (x, y)),
                           (hd.synchronization_error, (x, y)),
                           (hd.synchronization_error, (x[:, None], y[:, None]))]:
            with self.subTest(func=func.__name__, shape=args[0].shape):
                result = func(*args)
                self.assertEqual(result.dtype, np.float64)
                single = func(*args, dtype=np.float32)
                self.assertEqual(single.dtype, np.float32)
                assert_allclose(single, result, atol=1e-6)

    def test_plv_precision_and_scalar_return(self):
        a = [1e8, 1e8]
        b = [1e8, 1e8 + np.pi]
        self.assertAlmostEqual(hd.phase_locking_value(a, b), 0, places=7)
        # The two phases round to the same value at single precision.
        single = hd.phase_locking_value(a, b, dtype=np.float32)
        self.assertIsInstance(single, float)
        self.assertEqual(single, 1.0)

    def test_phase_functions_require_vectors(self):
        for func in (hd.phase, hd.phase_locking_value):
            with self.assertRaises(ValueError):
                func([[1], [2]], [[3], [4]])

    def test_shared_validation(self):
        for func in (hd.phase, hd.phase_locking_value, hd.synchronization_error):
            with self.subTest(func=func.__name__):
                with self.assertRaises(TypeError):
                    func([1, 2], [1, 2], dtype=np.float16)
                with self.assertRaises(TypeError):
                    func([1, 2], [True, False])
                with self.assertRaises(ValueError):
                    func([1, 2], [0, np.inf])
                with self.assertRaises(ValueError):
                    func([1, 2], [0, 1e40], dtype=np.float32)

    def test_invalid_samples(self):
        for x in [[], [0, 0], [1, np.nan], [[1], [2]]]:
            with self.assertRaises(ValueError):
                hd.phase(x)
        with self.assertRaises(ValueError):
            hd.phase([0], [0])
        for metric in [hd.phase, hd.phase_locking_value, hd.synchronization_error]:
            with self.assertRaises(ValueError):
                metric([1, 2], [1])
