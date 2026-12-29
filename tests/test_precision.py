import unittest

import numpy as np

from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz
from hundun.systems import RK2Midpoint, RK4Classical


class TestPrecision(unittest.TestCase):
    def test_default_is_double_even_with_single_precision_input(self):
        model = Lorenz(u=np.ones(3, dtype=np.float32))
        self.assertEqual(model.dtype, np.dtype(np.float64))
        self.assertEqual(model.u.dtype, np.float64)
        self.assertEqual(model.solve_n_times(3)[1].dtype, np.float64)

    def test_precision_applies_across_state_changes(self):
        for cls, u in [(Logistic, 0.25), (Henon, [0, 0]), (Lorenz, [1, 2, 3])]:
            with self.subTest(model=cls):
                model = cls(dtype=np.float32)
                self.assertEqual(model.u.dtype, np.float32)
                self.assertEqual(model.u_seq.dtype, np.float32)
                model.u = u
                self.assertEqual(model.u.dtype, np.float32)
                self.assertEqual(model.j().dtype, np.float32)
                state = model.solve(0, u)
                self.assertEqual(state.u.dtype, np.float32)
                times, states = model.solve_n_times(5)
                self.assertEqual(states.dtype, np.float32)
                if cls is Lorenz:
                    self.assertEqual(times.dtype, np.float64)
                else:
                    self.assertTrue(np.issubdtype(times.dtype, np.integer))

    def test_class_methods_preserve_precision(self):
        model = Lorenz.on_attractor(u0=[1, 2, 3], dtype='float32', T_0=2)
        self.assertEqual(model.u.dtype, np.float32)
        states = Lorenz.get_u_seq(4, u0=[1, 2, 3], dtype=np.float32, T_0=2)
        np.testing.assert_array_equal(states, model.solve_n_times(4)[1])
        self.assertEqual(states.dtype, np.float32)

    def test_precision_is_local_and_read_only(self):
        a = Lorenz(dtype=np.float32)
        b = Lorenz()
        with self.assertRaises(AttributeError):
            a.dtype = np.float64
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(b.dtype, np.float64)

    def test_reject_unsupported_precision(self):
        for dtype in (int, np.float16, np.complex64, 'bad'):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                Lorenz(dtype=dtype)

    def test_runge_kutta_stage_inputs_and_output(self):
        for method in (RK2Midpoint, RK4Classical):
            for dtype in (np.float32, np.float64):
                with self.subTest(method=method, dtype=dtype):
                    stages = []

                    def rhs(t, u):
                        stages.append(u.dtype)
                        return u

                    u = np.ones(1, dtype=dtype)
                    result = method(rhs, h=0.1)(0, u)
                    self.assertEqual(stages, [dtype] * method.n_stages)
                    self.assertEqual(result.dtype, dtype)
                    expected = (1.105 if method is RK2Midpoint
                                else 1.1051708333333332)
                    np.testing.assert_allclose(result, [expected],
                                               rtol=2 * np.finfo(dtype).eps)

    def test_single_precision_retains_complex_components(self):
        model = Lorenz(u=[1j, 2, 3], dtype=np.float32)
        self.assertEqual(model.u[0], 1j)
        self.assertEqual(model.solve_n_times(2)[1].dtype, np.complex64)

    def test_clock_is_double_precision_even_for_single_precision_states(self):
        model = Lorenz(t=np.float32(1e7), h=0.01, dtype=np.float32)
        times, _ = model.solve_n_times(2)
        self.assertEqual(times.dtype, np.float64)
        self.assertAlmostEqual(times[1] - times[0], 0.01, places=8)
