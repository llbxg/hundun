import unittest

import numpy as np

import hundun as hd
from hundun import lyapunov
from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz
from hundun.systems import Difference, Differential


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
    def test_public_api(self):
        self.assertCountEqual(lyapunov.__all__, [
            'LyapunovResult', 'qr', 'perturbation', 'maximum',
            'scaled_epsilon', 'kaplan_yorke',
        ])
        retired = (
            'calc_les', 'calc_les_difference', 'calc_les_differential',
            'calc_les_differential_w_qr', 'calc_les_differential_w_orth',
            'calc_max_le_differential', 'calc_lyapunov_dimension',
        )
        for module in (hd, lyapunov):
            for name in retired:
                self.assertNotIn(name, module.__all__)
                self.assertFalse(hasattr(module, name))

    def test_explicit_methods_require_instances(self):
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

    def test_logistic_long_run_at_four(self):
        result = lyapunov.qr(Logistic(a=4, u=0.2), N=5000)
        self.assertAlmostEqual(result.exponents[0], np.log(2), delta=0.002)

    def test_lorenz_volume_converges_at_rk4_order(self):
        # Constant divergence makes the sum known even at finite time.
        errors = []
        for steps in (50, 100, 200):
            model = Lorenz(u=[1, 1, 1], h=1 / steps)
            result = lyapunov.qr(model, N=steps)
            self.assertEqual(result.times[-1], 1)
            errors.append(abs(result.exponents.sum() + 41 / 3))
        self.assertLess(errors[-1], 2e-5)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertTrue(12 * fine < coarse < 20 * fine)

    def test_lorenz_perturbations_with_explicit_offset(self):
        for dtype, offset, tolerance in ((np.float64, 1e-6, 1e-5),
                                         (np.float32, 0.005, 0.05)):
            with self.subTest(dtype=dtype):
                model = Lorenz(u=[1, 1, 1], h=0.01, dtype=dtype)
                reference = lyapunov.qr(model, N=100)
                estimate = lyapunov.perturbation(model, N=100, epsilon=offset)
                np.testing.assert_allclose(estimate.exponents,
                                           reference.exponents,
                                           rtol=0, atol=tolerance)

    def test_final_order_is_applied_to_every_history_row(self):
        class Diagonal(Difference):
            def parameter(self):
                self.dim = 2

            def equation(self, t, u):
                return self.jacobian() @ u

            def jacobian(self):
                return np.diag([2, 1] if self.t == 0 else [1, 4])

        result = lyapunov.qr(Diagonal(), N=2)
        # The second direction overtakes the first on the final step.
        expected = np.log(2) * np.array([[0, 1], [1, 0.5]])
        np.testing.assert_allclose(result.history, expected)
        np.testing.assert_allclose(result.exponents, expected[-1])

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


class TestPerturbationOffset(unittest.TestCase):
    def test_default_scale_and_precision(self):
        for dtype in (np.float32, np.float64):
            unit = np.cbrt(np.finfo(dtype).eps)
            for values, scale in (([0.1, 0.2], 1), ([-4, 3], 4)):
                u = np.array(values, dtype=dtype)
                self.assertAlmostEqual(lyapunov.scaled_epsilon(7, u),
                                       scale * unit)

    def test_callback_sees_reference_before_each_step(self):
        model = Lorenz(u=[1, 1, 1], t=3, h=0.005)
        model.solve_n_times(2)
        expected = Lorenz(t=model.t, u=model.u.copy(), h=model.h)
        times, states = [], []
        for _ in range(4):
            times.append(expected.t)
            states.append(expected.u.copy())
            expected.solve(*expected.internal_state)

        for method in (lyapunov.perturbation, lyapunov.maximum):
            seen = []

            def offset(t, u):
                self.assertFalse(u.flags.writeable)
                seen.append((t, u.copy()))
                return 1e-5 * t

            method(model, N=4, epsilon=offset)
            self.assertEqual([t for t, u in seen], times)
            np.testing.assert_array_equal([u for t, u in seen], states)

    def test_central_difference_on_quadratic_map(self):
        model = Logistic(u=0.2)
        exact = lyapunov.qr(model, N=5)
        for method in (lyapunov.perturbation, lyapunov.maximum):
            for offset in (0.05, lambda t, u: 0.01 * (t + 1)):
                result = method(model, N=5, epsilon=offset)
                np.testing.assert_allclose(result.history, exact.history,
                                           atol=1e-12, rtol=0)

    def test_invalid_offsets(self):
        model = Logistic(u=0.2, dtype=np.float32)
        for method in (lyapunov.perturbation, lyapunov.maximum):
            for value in (0, -1, np.nan, np.inf, 1e-50, 1e-10):
                for offset in (value, lambda t, u: value):
                    with self.assertRaises(ValueError):
                        method(model, N=1, epsilon=offset)
            for value in (True, 1j, '1', [1]):
                with self.assertRaises(TypeError):
                    method(model, N=1, epsilon=lambda t, u: value)
            with self.assertRaises(ValueError):
                method(model, N=3, epsilon=lambda t, u: 0.01 if t == 0 else 0)

    def test_each_offset_controls_the_central_difference(self):
        class Cubic(Difference):
            def parameter(self):
                self.dim = 1

            def equation(self, t, u):
                return u**3

        # The reference stays at one, and the central slope is 3 + eps**2.
        model = Cubic(u=1)
        offsets = [0.1, 0.2, 0.3]
        expected = np.cumsum(np.log(3 + np.square(offsets))) / np.arange(1, 4)
        for method in (lyapunov.perturbation, lyapunov.maximum):
            result = method(model, N=3, epsilon=lambda t, u: offsets[t])
            np.testing.assert_allclose(result.history[:, 0], expected)
