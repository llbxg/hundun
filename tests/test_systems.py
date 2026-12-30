import unittest

import numpy as np

from hundun.models.maps import Logistic
from hundun.models.odes import Lorenz
from hundun.systems import RK2Midpoint


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.model = Logistic(u=np.array([0.2]))

    def test_reset_clears_both_histories_and_preserves_current_state(self):
        self.model.solve_n_times(2)
        self.model.clear_trajectory()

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


class TestStepSize(unittest.TestCase):
    def test_changing_step_size_is_local_to_one_instance(self):
        first = Lorenz()
        second = Lorenz()
        first.h = 0.05
        self.assertEqual(first.h, 0.05)
        self.assertEqual(second.h, 0.01)
        self.assertEqual(Lorenz().h, 0.01)

    def test_step_defaults_and_assignment(self):
        self.assertEqual(Logistic().h, 1)
        self.assertEqual(Lorenz().h, 0.01)
        model = Lorenz(u=np.ones(3), h=0.02)
        model.solve_n_times(1)
        model.h = 0.03
        model.solve_n_times(1)
        np.testing.assert_allclose(model.t_seq, [0.02, 0.05])

    def test_custom_solver_and_rhs_use_the_same_step_as_the_clock(self):
        model = Lorenz(h=0.2)
        state = model.solve(2, np.ones(3), h=0.5, solver=RK2Midpoint,
                            f=lambda t, u: u)
        np.testing.assert_allclose(state.u, np.full(3, 1.625))
        self.assertEqual(state.t, 2.5)
        self.assertEqual(model.h, 0.2)

    def test_solver_step_mismatch_does_not_advance_system(self):
        class HalfStep(RK2Midpoint):
            def __call__(self, t, u):
                self.h /= 2
                return super().__call__(t, u)

        model = Lorenz(u=np.ones(3))
        with self.assertRaisesRegex(ValueError, "step size"):
            model.solve(*model.internal_state, solver=HalfStep)
        self.assertEqual(model.t, 0)
        np.testing.assert_array_equal(model.u, np.ones(3))
        self.assertEqual(len(model.t_seq), 0)

    def test_solving_state_alone_does_not_mutate_system(self):
        for cls, u in [(Logistic, [0.25]), (Lorenz, [1., 2., 3.])]:
            with self.subTest(model=cls):
                model = cls(u=np.array(u))
                next_u = model._solve(0, model.u, h=model.h)
                self.assertEqual(model.t, 0)
                np.testing.assert_array_equal(model.u, u)
                result = model.solve(*model.internal_state)
                np.testing.assert_array_equal(next_u, result.u)

    def test_get_u_seq_uses_same_step_after_transient(self):
        u0 = np.array([1., 2., 3.])
        model = Lorenz(u=u0)
        expected = [model.solve(*model.internal_state, h=0.05).u
                    for _ in range(3)]
        actual = Lorenz.get_u_seq(2, u0=u0, h=0.05, T_0=1)
        np.testing.assert_allclose(actual, expected[1:])

    def test_discrete_default_step_is_one_during_transient(self):
        model = Logistic.on_attractor(t0=0, u0=np.array([0.2]), T_0=2)
        times, _ = model.solve_n_times(2)
        np.testing.assert_array_equal(times, [3, 4])

    def test_explicit_step_overrides_default_for_one_call(self):
        model = Lorenz.on_attractor(u0=np.ones(3), h=0.02, T_0=0)
        model.solve(*model.internal_state, h=0.005)
        times, _ = model.solve_n_times(2)
        np.testing.assert_allclose(times, [0.005, 0.025, 0.045])


class TestTransientTime(unittest.TestCase):
    def test_saved_transient_continues_from_last_time(self):
        model = Logistic()
        state = model.settle_on_attractor(
            u0=np.array([0.2]), T_0=2, record_trajectory=True
        )
        self.assertEqual(state.t, 2)
        times, _ = model.solve_n_times(1)
        np.testing.assert_array_equal(times, [1, 2, 3])

    def test_discarded_transient_resets_only_implicit_start_time(self):
        for t0, expected in [(None, 0), (0, 2), (5, 7)]:
            with self.subTest(t0=t0):
                model = Logistic.on_attractor(t0=t0, u0=np.array([0.2]), T_0=2)
                self.assertEqual(model.t, expected)
                self.assertEqual(len(model.t_seq), 0)

    def test_saved_transient_preserves_fractional_time(self):
        model = Lorenz()
        model.settle_on_attractor(u0=np.ones(3), T_0=2, record_trajectory=True)
        times, _ = model.solve_n_times(1)
        np.testing.assert_allclose(times, [0.01, 0.02, 0.03])


class TestTransientStorage(unittest.TestCase):
    def test_discarded_steps_do_not_accumulate_history(self):
        sizes = []

        class TrackedLogistic(Logistic):
            def equation(self, t, u):
                sizes.append((len(self.t_seq), len(self.u_seq)))
                return super().equation(t, u)

        model = TrackedLogistic.on_attractor(u0=np.array([0.2]), T_0=3)
        self.assertEqual(sizes, [(0, 0)] * 3)
        np.testing.assert_allclose(model.u, [0.28901376])

    def test_discarding_history_preserves_final_state(self):
        for cls, u0 in [(Logistic, np.array([0.2])), (Lorenz, np.ones(3))]:
            with self.subTest(model=cls):
                saved, discarded = cls(), cls()
                saved.settle_on_attractor(
                    t0=0, u0=u0, T_0=5, record_trajectory=True
                )
                discarded.settle_on_attractor(t0=0, u0=u0, T_0=5)
                self.assertEqual(len(saved.u_seq), 5)
                self.assertEqual(len(discarded.u_seq), 0)
                self.assertEqual(discarded.t, saved.t)
                np.testing.assert_array_equal(discarded.u, saved.u)


class TestTrajectoryRecording(unittest.TestCase):
    def setUp(self):
        self.model = Logistic(u=np.array([0.2]))

    def test_unrecorded_step_still_advances_state(self):
        state = self.model.solve(*self.model.internal_state,
                                 record_trajectory=False)
        self.assertEqual(state.t, 1)
        np.testing.assert_allclose(state.u, [0.64])
        self.assertEqual(len(self.model.t_seq), 0)
        self.assertEqual(len(self.model.u_seq), 0)

    def test_pause_and_resume_recording(self):
        self.model.solve_n_times(1)
        times, states = self.model.solve_n_times(2, record_trajectory=False)
        np.testing.assert_array_equal(times, [1])
        np.testing.assert_allclose(states, [[0.64]])
        self.assertEqual(self.model.t, 3)
        self.model.solve_n_times(1)
        np.testing.assert_array_equal(self.model.t_seq, [1, 4])

    def test_old_names_still_work(self):
        self.model.settle_on_attractor(u0=self.model.u, T_0=2, notsave=False)
        self.model.solve(*self.model.internal_state, save=False)
        np.testing.assert_array_equal(self.model.t_seq, [1, 2])
        self.model.reset_u_seq()
        self.assertEqual(len(self.model.t_seq), 0)
        self.assertEqual(len(self.model.u_seq), 0)

    def test_mixed_names_fail_before_changing_state(self):
        with self.assertRaises(TypeError):
            self.model.solve(*self.model.internal_state,
                             record_trajectory=True, save=False)
        with self.assertRaises(TypeError):
            self.model.settle_on_attractor(record_trajectory=True,
                                           notsave=True, T_0=1)
        self.assertEqual(self.model.t, 0)
        np.testing.assert_array_equal(self.model.u, [0.2])


class TestStateVector(unittest.TestCase):
    def test_integer_inputs_are_float_before_first_step(self):
        for u in ([1, 2, 3], np.array([1, 2, 3], dtype=np.uint8)):
            with self.subTest(u=u):
                model = Lorenz(u=u)
                self.assertEqual(model.u.dtype, np.float64)
                np.testing.assert_array_equal(model.u, [1., 2., 3.])

    def test_assignment_uses_default_double_precision(self):
        model = Lorenz()
        for dtype in (np.float32, np.float64, np.complex128):
            with self.subTest(dtype=dtype):
                model.u = np.ones(3, dtype=dtype)
                expected = np.result_type(dtype, np.float64)
                self.assertEqual(model.u.dtype, expected)
        model.u = [1, 2, 3]
        self.assertEqual(model.u.dtype, np.float64)

    def test_scalar_initial_state_and_trajectory_shapes(self):
        model = Logistic(u=1)
        self.assertEqual(model.u.shape, (1,))
        self.assertEqual(model.u.dtype, np.float64)
        self.assertEqual(model.u_seq.shape, (0, 1))
        model.settle_on_attractor(u0=0.25, T_0=0)
        self.assertEqual(model.u.shape, (1,))
        model.solve_n_times(2)
        self.assertEqual(model.u_seq.shape, (2, 1))
        model.clear_trajectory()
        self.assertEqual(model.u_seq.shape, (0, 1))

    def test_solve_accepts_external_state(self):
        model = Logistic()
        state = model.solve(0, [0.25])
        np.testing.assert_allclose(state.u, [0.75])
        self.assertEqual(model.solve(1, 0.5).u.shape, (1,))

    def test_invalid_shape_does_not_change_state_or_trajectory(self):
        model = Lorenz(t=2, u=[1., 2., 3.])
        for u in (1, [], [1, 2], [[1, 2, 3]], [[1], [2], [3]]):
            with self.subTest(u=u):
                with self.assertRaises(ValueError):
                    Lorenz(u=u)
                with self.assertRaises(ValueError):
                    model.u = u
                with self.assertRaises(ValueError):
                    model.solve(10, u)
                with self.assertRaises(ValueError):
                    model.settle_on_attractor(t0=0, u0=u, T_0=0)
                self.assertEqual(model.t, 2)
                np.testing.assert_array_equal(model.u, [1., 2., 3.])
                self.assertEqual(model.u_seq.shape, (0, 3))

    def test_nonnumeric_input_is_rejected(self):
        with self.assertRaises(TypeError):
            Logistic(u=["0.25"])

    def test_invalid_map_output_does_not_advance_time(self):
        class InvalidMap(Logistic):
            def equation(self, t, u):
                return [1, 2]

        model = InvalidMap(t=3, u=0.25)
        with self.assertRaises(ValueError):
            model.solve(*model.internal_state)
        self.assertEqual(model.t, 3)
        np.testing.assert_array_equal(model.u, [0.25])
        self.assertEqual(len(model.t_seq), 0)


class TestInitialState(unittest.TestCase):
    def test_initial_state_hooks(self):
        class Legacy(Logistic):
            def make_inital(self):
                return [0.25]

        class Current(Logistic):
            def make_initial(self):
                return [0.75]

        for model, expected in [(Legacy(), 0.25), (Current(), 0.75)]:
            state = model.settle_on_attractor(T_0=0)
            np.testing.assert_array_equal(state.u, [expected])
            explicit = model.settle_on_attractor(T_0=0, u0=0.5)
            np.testing.assert_array_equal(explicit.u, [0.5])

    def test_default_initializer_preserves_precision(self):
        model = Lorenz(dtype=np.float32)
        initial = model.make_initial()
        self.assertEqual(initial.shape, (3,))
        self.assertEqual(initial.dtype, np.float32)
        self.assertTrue(np.all((initial >= 0) & (initial < 1)))
