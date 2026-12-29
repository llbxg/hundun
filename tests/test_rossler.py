import unittest

import numpy as np
from numpy.testing import assert_allclose

from hundun.models.odes import Rossler


class TestRossler(unittest.TestCase):
    def test_rossler_equation_and_jacobian(self):
        m = Rossler(u=[1, 2, 3], omega=2)
        assert_allclose(m(0, m.u), [-7, 2.3, -26.8])
        approx = [(m(0, m.u + d) - m(0, m.u - d)) / 2e-6
                  for d in np.eye(3) * 1e-6]
        assert_allclose(m.j(), np.array(approx).T, atol=1e-8)

    def test_precision(self):
        for dtype in (np.float32, np.float64):
            model = Rossler(u=[1, 0, 0], dtype=dtype)
            self.assertEqual(model(0, model.u).dtype, dtype)
            self.assertEqual(model.j().dtype, dtype)
            self.assertEqual(model.solve_n_times(5)[1].dtype, dtype)
