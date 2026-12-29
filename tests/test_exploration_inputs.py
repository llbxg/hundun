import unittest

import numpy as np

from hundun import exploration as ex


class TestExplorationInputs(unittest.TestCase):
    def test_lag_scans_accept_vectors_and_columns(self):
        x = np.arange(20, dtype=np.float32)
        for scan in (ex.acf, ex.mutual_info):
            with self.subTest(scan=scan.__name__):
                expected = scan(x[:, None], 4)
                self.assertEqual(expected.shape, (4, 1))
                np.testing.assert_allclose(scan(x.tolist(), 4), expected)
                result = scan(np.column_stack((x, x)), 4, dtype=np.float32)
                np.testing.assert_allclose(result, np.tile(expected, (1, 2)))

    def test_shared_validation_and_precision_forwarding(self):
        for func, kwargs in (
            (ex.embedding, dict(T=1, D=1)),
            (ex.est_dimension_w_fnn, dict(T=1, plot=False)),
            (ex.est_dimension_w_afn, dict(T=1, plot=False)),
            (ex.acf, dict(tau=2)),
            (ex.mutual_info, dict(tau=2)),
            (ex.est_lag_w_acf, dict(tau_max=2, plot=False)),
            (ex.est_lag_w_mi, dict(tau_max=2, plot=False)),
            (ex.wayland, {}),
            (ex.est_dimension_w_wayland, dict(T=1, plot=False)),
            (ex.calc_dimension_capacity, dict(plot=False)),
            (ex.calc_dimension_information, dict(plot=False)),
            (ex.calc_dimension_correlation, dict(plot=False)),
        ):
            with self.subTest(func=func.__name__):
                for x in ([], [1, np.nan], [1, np.inf], np.zeros((5, 1, 1))):
                    with self.assertRaises(ValueError):
                        func(x, **kwargs)
                with self.assertRaises(TypeError):
                    func([1j, 2j], **kwargs)
                with self.assertRaises(ValueError):
                    func([1, 1e40], dtype=np.float32, **kwargs)

    def test_neighbor_estimators_require_one_variable(self):
        x = np.random.default_rng(42).normal(size=40)
        for scan in (ex.est_dimension_w_fnn, ex.est_dimension_w_afn):
            options = dict(T=1, D_max=3, plot=False)
            if scan is ex.est_dimension_w_fnn:
                options.update(threshold_percent=101)
            else:
                options.update(threshold_E1=0, threshold_E2=0)
            with self.subTest(scan=scan.__name__):
                with self.assertRaises(ValueError):
                    scan(np.column_stack((x, x)), **options)
                _, curve = scan(x.tolist(), **options)
                _, other = scan(x[:, None], **options)
                np.testing.assert_allclose(curve, other)

    def test_wayland_without_reshape_requires_a_valid_matrix(self):
        options = dict(T=1, D_max=2, K=2, M=3, Q=1, tau=1, plot=False)
        x = np.arange(20, dtype=np.float32)
        _, scores = ex.est_dimension_w_wayland(x, **options)
        self.assertEqual(scores.dtype, np.float64)
        _, other = ex.est_dimension_w_wayland(
            x[:, None].tolist(), reshape=False, dtype=np.float32, **options)
        np.testing.assert_allclose(scores, other, rtol=1e-6)
        for invalid in (x, [[np.nan]], x[:, None, None]):
            with self.assertRaises(ValueError):
                ex.est_dimension_w_wayland(invalid, reshape=False, **options)

    def test_dimension_estimators_accept_four_coordinates(self):
        x = np.arange(100).reshape(25, 4)
        options = dict(base=2, loop=6, depsilon=0.2, batch_ave=3,
                       min_correlation=0.5, plot=False)
        for func in (ex.calc_dimension_capacity, ex.calc_dimension_information,
                     ex.calc_dimension_correlation):
            with self.subTest(func=func.__name__):
                result = func(x.tolist(), **options)
                self.assertTrue(np.isfinite(result))
