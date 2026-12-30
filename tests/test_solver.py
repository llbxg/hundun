import unittest

import numpy as np

from hundun.models.odes import Lorenz
from hundun.systems import RK2Midpoint, RK4Classical, Solver
from hundun.systems._solver import rk_step


class TestSolverRepr(unittest.TestCase):
    def test_callable_instance_uses_class_name(self):
        self.assertEqual(repr(RK4Classical(Lorenz())),
                         "RK4Classical(f=Lorenz, *, h=0.01)")

    def test_function_keeps_its_name(self):
        def rhs(t, u):
            return u

        self.assertEqual(repr(RK2Midpoint(rhs, h=0.1)),
                         "RK2Midpoint(f=rhs, *, h=0.1)")


class TestIntegerInitialState(unittest.TestCase):
    def test_fractional_stages_for_exponential_growth(self):
        # One step of u' = u from u = 1, using each method's polynomial.
        h = 0.1
        midpoint = 1 + h + h**2 / 2
        rk4 = midpoint + h**3 / 6 + h**4 / 24
        for method, expected in [(RK2Midpoint, midpoint), (RK4Classical, rk4)]:
            with self.subTest(method=method):
                solver = method(lambda t, u: u, h=h)
                result = solver(0, np.array([1]))
                np.testing.assert_allclose(result, [expected], rtol=1e-14)

    def test_lorenz_matches_float_input_from_first_step(self):
        for method in (RK4Classical, RK2Midpoint):
            with self.subTest(method=method):
                model = Lorenz(u=np.array([1, 2, 3]))
                reference = Lorenz(u=np.array([1., 2., 3.]))
                model.solve(*model.internal_state, solver=method)
                reference.solve(*reference.internal_state, solver=method)
                np.testing.assert_array_equal(model.u_seq, reference.u_seq)


class TestRungeKuttaStages(unittest.TestCase):
    def test_convergence_for_time_dependent_equation(self):
        # u' = u + t, u(0) = 1 has solution 2 exp(t) - t - 1.
        for method, order in [(RK4Classical, 4), (RK2Midpoint, 2)]:
            with self.subTest(method=method):
                self.assertEqual(method.order, order)
                errors = []
                for n in (20, 40):
                    solver = method(lambda t, u: u + t, h=1 / n)
                    u = np.array([1.0])
                    for i in range(n):
                        u = solver(i / n, u)
                    errors.append(abs(u[0] - (2 * np.e - 2)))
                self.assertAlmostEqual(np.log2(errors[0] / errors[1]),
                                       method.order, delta=0.05)

    def test_custom_table_with_multiple_nonzero_coefficients(self):
        class Kutta3(Solver):
            A = np.array([[0, 0, 0], [0.5, 0, 0], [-1, 2, 0]])
            B = np.array([1, 4, 1]) / 6
            n_stages = 3

        times = []

        def rhs(t, u, scale):
            times.append(t)
            return scale * u

        solver = Kutta3(rhs, h=0.25, scale=2)
        result = solver(1, np.ones(1))
        self.assertEqual(times, [1, 1.125, 1.25])
        np.testing.assert_allclose(result, [1 + 0.5 + 0.5**2 / 2 + 0.5**3 / 6])

    def test_direct_step_matches_prepared_stages(self):
        for method in (RK4Classical, RK2Midpoint):
            with self.subTest(method=method):
                solver = method(Lorenz(), h=0.02)
                u = np.array([1., 2., 3.])
                K = np.full((method.n_stages, 3), np.nan)
                result = rk_step(solver.f, 0, u, method.A, method.B, K, 0.02)
                np.testing.assert_array_equal(result, solver(0, u))
                self.assertTrue(np.isfinite(K).all())

    def test_custom_mutable_table_uses_updated_time_offsets(self):
        class CustomMethod(RK2Midpoint):
            A = RK2Midpoint.A.copy()

        solver = CustomMethod(lambda t, u: t, h=1)
        np.testing.assert_allclose(solver(0, np.zeros(1)), [0.5])
        CustomMethod.A[1, 0] = 1.0
        np.testing.assert_allclose(solver(0, np.zeros(1)), [1.0])
