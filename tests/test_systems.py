import unittest

import numpy as np

from hundun.equations import Logistic


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.model = Logistic(u=np.array([0.2]))

    def test_reset_clears_both_histories_and_preserves_current_state(self):
        self.model.solve_n_times(2)
        self.model.reset_u_seq()

        self.assertEqual(len(self.model.t_seq), 0)
        self.assertEqual(len(self.model.u_seq), 0)
        times, states = self.model.solve_n_times(1)
        np.testing.assert_array_equal(times, [3])
        np.testing.assert_allclose(states, [[0.28901376]])

    def test_mutating_current_state_preserves_saved_sample(self):
        self.model.solve_n_times(1)
        self.model.u[0] = 0.0

        np.testing.assert_allclose(self.model.u_seq, [[0.64]])


class TestInitialization(unittest.TestCase):
    def test_parameters_set_once_before_allocating_state(self):
        calls = []

        class VariableDimension(Logistic):
            def parameter(self, dim=1):
                calls.append(dim)
                self.dim = dim

        model = VariableDimension(dim=3)
        self.assertEqual(calls, [3])
        np.testing.assert_array_equal(model.u, np.zeros(3))

    def test_on_attractor_sets_parameters_once_before_first_step(self):
        calls = []

        class TrackedLogistic(Logistic):
            def parameter(self, a=4.0):
                calls.append(a)
                super().parameter(a=a)

        model = TrackedLogistic.on_attractor(
            u0=np.array([0.5]), T_0=1, a=3.0
        )
        self.assertEqual(calls, [3.0])
        np.testing.assert_allclose(model.u, [0.75])
