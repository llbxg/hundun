import unittest

import numpy as np

from hundun.models.maps import Logistic
from hundun.models.odes import Lorenz
from hundun.systems import TimeState


class TestTimeState(unittest.TestCase):
    def test_original_public_name_is_an_alias(self):
        import hundun
        from hundun.systems import TU

        self.assertIs(TU, TimeState)
        self.assertIs(hundun.TU, hundun.TimeState)

    def test_internal_state_can_be_unpacked(self):
        for model in (Logistic(u=0.25), Lorenz(u=[1, 2, 3], dtype=np.float32)):
            with self.subTest(model=type(model)):
                state = model.internal_state
                self.assertIsInstance(state, TimeState)
                t, u = state
                self.assertEqual(t, model.t)
                self.assertIs(u, model.u)
                self.assertEqual(u.dtype, model.dtype)

    def test_returned_state_shares_array_but_recording_is_independent(self):
        model = Logistic(u=0.25)
        state = model.solve(*model.internal_state)
        self.assertIs(state.u, model.u)
        state.u[0] = 0.5
        np.testing.assert_array_equal(model.u, [0.5])
        np.testing.assert_array_equal(model.u_seq, [[0.75]])

    def test_transient_returns_current_state(self):
        model = Lorenz()
        state = model.settle_on_attractor(t0=0, u0=[1, 2, 3], T_0=2)
        self.assertIsInstance(state, TimeState)
        self.assertAlmostEqual(state.t, 0.02)
        self.assertIs(state.u, model.u)
