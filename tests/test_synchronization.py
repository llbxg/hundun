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
        for func, args in [
            (hd.phase, (x,)), (hd.phase, (x, y)),
            (hd.synchronization_error, (x, y)),
            (hd.synchronization_error, (x[:, None], y[:, None])),
        ]:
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
        for func in (hd.phase, hd.phase_locking_value,
                     hd.synchronization_error):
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
        for metric in (hd.phase, hd.phase_locking_value,
                       hd.synchronization_error):
            with self.assertRaises(ValueError):
                metric([1, 2], [1])


class Ramp(hd.Differential, hd.Synchronization):
    """A unit ramp driving a second oscillator through a held sample."""

    def parameter(self):
        self.dim = 1

    def signal(self):
        return self.u[0]

    def equation(self, t, u):
        return 1

    def leading(self, t, u):
        return self.equation(t, u)

    def supporting(self, t, u, received):
        return received


class TestSampledCoupling(unittest.TestCase):
    def test_signal_is_sampled_before_stepping_and_held_across_stages(self):
        drive, response = Ramp(u=2, h=0.5), Ramp(u=0, h=0.5)
        first, second = hd.coupling_oneway(drive, response, N=3)
        self.assertIs(first, drive)
        self.assertIs(second, response)
        assert_allclose(drive.signal_seq, [2, 2.5, 3])
        assert_allclose(response.signal_seq, [0, 1, 2.25])
        assert_allclose(drive.u_seq, [[2.5], [3], [3.5]])
        assert_allclose(response.u_seq, [[1], [2.25], [3.75]])
        assert_allclose(response.t_seq, drive.t_seq)

    def test_recording_signals_is_independent_of_trajectory_recording(self):
        drive, response = Ramp(u=1, h=1), Ramp(u=0, h=1)
        hd.coupling_oneway(drive, response, N=2, record_trajectory=False)
        self.assertEqual(response.u_seq.size, 0)
        assert_allclose(drive.signal_seq, [1, 2])
        assert_allclose(response.u, [3])

    def test_rotated_signal_roles(self):
        model = Ramp()
        with self.assertRaisesRegex(AttributeError, "set_model"):
            _ = model.sync
        model.set_model(shift=1)
        self.assertEqual(model.sync, model.supporting)
        self.assertEqual(model.sync, model.leading)
        self.assertEqual(model.sync, model.supporting)

    def test_rejects_missing_signal_interface_before_advancing(self):
        drive = Ramp()
        with self.assertRaises(TypeError):
            hd.coupling_oneway(drive, object(), N=1)
        self.assertEqual(drive.t, 0)
