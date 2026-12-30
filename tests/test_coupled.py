import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import hundun as hd
from hundun.models.maps import Logistic
from hundun.models.odes import Rossler


class Stationary(hd.Differential):
    def parameter(self):
        self.dim = 1

    def equation(self, t, u):
        return 0


class TestCoupledSystem(unittest.TestCase):
    def test_one_way_rk4(self):
        models = [Stationary(u=i, h=1) for i in (1, 0)]
        pair = hd.CoupledSystem(models, coupling=hd.DiffusiveCoupling(1),
                                adjacency=[[0, 0], [1, 0]])
        times, states = pair.solve_n_times(1)
        # y' = 1-y, y(0)=0. RK4 gives 1 - (1 - 1 + 1/2 - 1/6 + 1/24).
        # The weighted sum can round one float64 step below 0.625.
        assert_array_equal(states[:, 0], [[1]])
        assert_allclose(states[:, 1], [[0.625]], rtol=0,
                        atol=np.spacing(0.625))
        assert_array_equal(times, [1])
        self.assertEqual(models[1].t, 0)
        assert_array_equal(models[1].u, [0])

    def test_mutual_recording(self):
        models = [Stationary(u=i, h=0.5, dtype=np.float32) for i in (1, 0)]
        pair = hd.CoupledSystem(models, coupling=hd.DiffusiveCoupling(1),
                                adjacency=[[0, 1], [1, 0]])
        pair.solve_n_times(1, record_trajectory=False)
        assert_allclose(pair.u, [[0.6875], [0.3125]])
        self.assertEqual(pair.u_seq.shape, (0, 2, 1))
        pair.solve_n_times(1)
        times, states = pair.solve_n_times(2)
        assert_array_equal(times, [1, 1.5, 2])
        assert_allclose(states.sum(axis=1), 1)
        self.assertEqual(states.dtype, np.float32)
        pair.clear_trajectory()
        self.assertEqual(pair.t, 2)
        self.assertEqual(pair.t_seq.size, 0)

    def test_custom_coupling(self):
        stages = []

        def forcing(t, states, adjacency):
            stages.append(t)
            return np.full_like(states, t)

        pair = hd.CoupledSystem([Stationary(h=1)] * 2, coupling=forcing,
                                adjacency=np.eye(2))
        pair.solve_n_times(1)
        self.assertEqual(stages, [0, 0.5, 0.5, 1])
        assert_allclose(pair.u, 0.5)

    def test_uncoupled_rossler(self):
        models = [Rossler(u=[1, 2, 0], omega=w) for w in (0.985, 1.015)]
        pair = hd.CoupledSystem(models, coupling=hd.DiffusiveCoupling(0),
                                adjacency=[[0, 1], [1, 0]])
        _, states = pair.solve_n_times(10)
        for i, model in enumerate(models):
            assert_allclose(states[:, i], model.solve_n_times(10)[1])

    def test_component(self):
        terms = hd.DiffusiveCoupling(0.5, component=1)(
            0, np.array([[1., 2.], [2., 5.]]), np.array([[0, 2], [0, 0]]))
        assert_array_equal(terms, [[0, 3], [0, 0]])

    def test_invalid_inputs(self):
        def pair(other, weights=np.eye(2)):
            return hd.CoupledSystem([Rossler(), other], adjacency=weights,
                                    coupling=hd.DiffusiveCoupling(1))

        with self.assertRaises(TypeError):
            pair(Logistic())
        for other in [Stationary(), Rossler(h=1), Rossler(t=1), Rossler(dtype=np.float32)]:
            with self.assertRaises(ValueError):
                pair(other)
        for weights in [np.eye(3), [[0, 1], [np.nan, 0]]]:
            with self.assertRaises(ValueError):
                pair(Rossler(), weights)
