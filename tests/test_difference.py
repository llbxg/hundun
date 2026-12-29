import unittest

import numpy as np

from hundun.models.maps import Henon, Logistic
from hundun.systems import Difference, TimeState


class TestDifference(unittest.TestCase):
    def test_logistic_step_returns_updated_state(self):
        model = Logistic(t=3, u=np.array([0.25]))
        result = model.solve(*model.internal_state)

        self.assertIsInstance(result, TimeState)
        self.assertEqual(result.t, 4)
        np.testing.assert_allclose(result.u, [0.75])
        self.assertEqual(model.t, result.t)
        np.testing.assert_array_equal(model.u, result.u)

    def test_henon_applies_map_once_per_step(self):
        model = Henon.on_attractor(t0=1, u0=np.array([0.5, 0.25]),
                                  T_0=0)
        times, states = model.solve_n_times(2)

        np.testing.assert_allclose(times, [2, 3])
        np.testing.assert_allclose(states, [[0.9, 0.15], [0.016, 0.27]])

    def test_time_dependent_map_uses_time_before_increment(self):
        class TimeDependentMap(Difference):
            def parameter(self):
                self.dim = 1

            def equation(self, t, u):
                return u + t

        model = TimeDependentMap(t=2, u=np.array([1.0]))
        model.solve(*model.internal_state)
        model.solve(*model.internal_state)
        np.testing.assert_array_equal(model.t_seq, [3, 4])
        np.testing.assert_allclose(model.u_seq, [[3.0], [6.0]])

    def test_unit_step_is_fixed(self):
        model = Logistic(u=np.array([0.25]), h=1.0)
        self.assertEqual(model.h, 1)
        model.solve(*model.internal_state, h=1)
        self.assertEqual(model.t, 1)
        with self.assertRaisesRegex(ValueError, "h"):
            model.h = 2
        self.assertEqual(model.h, 1)

    def test_discrete_maps_reject_nonunit_steps(self):
        model = Logistic(u=np.array([0.25]))
        with self.assertRaisesRegex(ValueError, "h"):
            model.solve(*model.internal_state, h=0.5)
        with self.assertRaisesRegex(ValueError, "h"):
            Logistic.on_attractor(T_0=0, h=0.5)
        with self.assertRaisesRegex(ValueError, "h"):
            Henon.get_u_seq(2, T_0=0, h=0.5)
        with self.assertRaisesRegex(ValueError, "h"):
            model.settle_on_attractor(t0=1, u0=np.array([0.5]), T_0=0, h=2)
        self.assertEqual(model.t, 0)
        np.testing.assert_array_equal(model.u, [0.25])
