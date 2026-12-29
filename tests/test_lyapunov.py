import unittest

import numpy as np

import hundun as hd
from hundun import lyapunov
from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz
from hundun.systems import Differential


class Growth(Differential):
    def parameter(self):
        self.dim = 1

    def equation(self, t, u):
        return u

    def jacobian(self):
        return [[1.]]


class Shear(Differential):
    def parameter(self):
        self.dim = 2

    def equation(self, t, u):
        return [-10 * u[1], 0.]


class TestLyapunov(unittest.TestCase):
    def test_explicit_methods_require_instances(self):
        for module in (hd, lyapunov):
            self.assertFalse(hasattr(module, 'calc_les'))
        for method in (lyapunov.qr, lyapunov.perturbation, lyapunov.maximum):
            with self.assertRaises(TypeError):
                method(Lorenz, N=2)
            with self.assertRaises(ValueError):
                method(Lorenz(), N=0)
        with self.assertRaises(ValueError):
            lyapunov.qr(Shear(), N=2)

    def test_preserve_current_state_and_history(self):
        for dtype in (np.float32, np.float64):
            model = Lorenz(t=3, u=[1, 2, 3], h=0.005, dtype=dtype)
            model.solve_n_times(4)
            t, u = model.internal_state
            initial = u.copy()
            times, states = model.t_seq.copy(), model.u_seq.copy()
            for method in (lyapunov.qr, lyapunov.perturbation,
                           lyapunov.maximum):
                result = method(model, N=8)
                self.assertEqual(model.t, t)
                self.assertIs(model.u, u)
                np.testing.assert_array_equal(model.u, initial)
                np.testing.assert_array_equal(model.t_seq, times)
                np.testing.assert_array_equal(model.u_seq, states)
                np.testing.assert_allclose(result.times, np.arange(1, 9)*0.005)
                np.testing.assert_array_equal(result.history[-1],
                                              result.exponents)

    def test_logistic_uses_current_jacobian(self):
        model = Logistic(u=0.2)
        model.solve_n_times(1)
        result = lyapunov.qr(model, N=1)
        np.testing.assert_allclose(result.exponents, np.log(abs(model.j())))
        self.assertEqual(result.history.shape, (1, 1))
        self.assertEqual(lyapunov.qr(Logistic(u=0.5), 1).exponents[0], -np.inf)

    def test_henon_volume(self):
        result = lyapunov.qr(Henon(u=[0, 0]), N=200)
        self.assertEqual(result.history.shape, (200, 2))
        np.testing.assert_array_equal(result.times, np.arange(1, 201))
        np.testing.assert_allclose(result.history.sum(axis=1), np.log(0.3))

    def test_flow_normalized_by_elapsed_time(self):
        for h in (0.01, 0.005):
            model = Growth(u=[1.], h=h)
            np.testing.assert_allclose(lyapunov.qr(model, 10).history, 1,
                                       atol=1e-10, rtol=0)
            for method in (lyapunov.perturbation, lyapunov.maximum):
                result = method(model, 10, epsilon=1e-5)
                self.assertEqual(result.history.shape, (10, 1))
                np.testing.assert_allclose(result.history, 1, atol=1e-8)

    def test_time_dependent_jacobian_uses_stage_time(self):
        class GrowthInTime(Growth):
            def equation(self, t, u):
                return t * u

            def jacobian(self):
                return [[self.t]]

        result = lyapunov.qr(GrowthInTime(t=2, h=0.001), N=10)
        np.testing.assert_allclose(result.history[:, 0], 2 + result.times / 2)

    def test_shear_preserves_area_and_column_order(self):
        result = lyapunov.perturbation(Shear(u=[0, 0]), 10)
        np.testing.assert_allclose(result.history.sum(axis=1), 0, atol=1e-10)
        np.testing.assert_array_equal(result.exponents, result.history[-1])

    def test_reproducible_maximum(self):
        model = Lorenz(u=[1, 1, 1])
        a = lyapunov.maximum(model, 20, seed=2)
        b = lyapunov.maximum(model, 20, seed=2)
        np.testing.assert_array_equal(a.history, b.history)

    def test_kaplan_yorke(self):
        for rates, dimension in (([-1.6, 0.4], 1.25), ([0, -1], 1),
                                 ([0.5, 0.1], 2), ([-1], 0), ([0, 0], 2),
                                 ([0.5, -0.5, -1], 2), ([1, -np.inf], 1)):
            self.assertEqual(lyapunov.kaplan_yorke(rates), dimension)
