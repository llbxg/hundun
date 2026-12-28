import unittest

import numpy as np

from hundun.equations import Lorenz
from hundun.systems._solver import RK4, Runge2


class TestIntegerInitialState(unittest.TestCase):
    def test_fractional_stages_for_exponential_growth(self):
        # One step of u' = u from u = 1, using each method's polynomial.
        h = 0.1
        midpoint = 1 + h + h**2 / 2
        rk4 = midpoint + h**3 / 6 + h**4 / 24
        for method, expected in [(Runge2, midpoint), (RK4, rk4)]:
            with self.subTest(method=method):
                solver = method(lambda t, u: u, h=h)
                result = solver(0, np.array([1]))
                np.testing.assert_allclose(result, [expected], rtol=1e-14)

    def test_lorenz_matches_float_input_from_first_step(self):
        for method in (RK4, Runge2):
            with self.subTest(method=method):
                model = Lorenz(u=np.array([1, 2, 3]))
                reference = Lorenz(u=np.array([1., 2., 3.]))
                model.solve(*model.internal_state, solver=method)
                reference.solve(*reference.internal_state, solver=method)
                np.testing.assert_array_equal(model.u_seq, reference.u_seq)
