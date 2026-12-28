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
