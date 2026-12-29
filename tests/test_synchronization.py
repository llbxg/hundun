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

    def test_invalid_samples(self):
        for x in [[], [0, 0], [1, np.nan], [[1], [2]]]:
            with self.assertRaises(ValueError):
                hd.phase(x)
        with self.assertRaises(ValueError):
            hd.phase([0], [0])
        for metric in [hd.phase, hd.phase_locking_value, hd.synchronization_error]:
            with self.assertRaises(ValueError):
                metric([1, 2], [1])
