import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import hundun as hd
from hundun import exploration as ex
from hundun.exploration._selection import _first_match


class TestExplorationAPI(unittest.TestCase):
    @patch('hundun.utils.Drawing.show')
    def test_estimators_do_not_plot_by_default(self, show):
        x = np.arange(24)
        for estimator in (ex.delay.acf, ex.delay.mi):
            estimator(x, tau_max=4)
        for estimator in (ex.dimension.fnn, ex.dimension.afn):
            estimator(x, T=1, D_max=2)
        ex.dimension.wayland(x, T=1, M=4, D_max=2)
        for estimator in (ex.fractal.capacity, ex.fractal.information,
                          ex.fractal.correlation):
            estimator(x, loop=4, batch_ave=2, base=2)
        show.assert_not_called()

    def test_public_namespaces(self):
        for name in ('delay', 'dimension', 'fractal', 'recurrence',
                     'acf', 'bartlett', 'mutual_info'):
            self.assertIn(name, ex.__all__)
            self.assertFalse(hasattr(hd, name))
        for name in ('embedding', 'lagged_pair', 'knn', 'box_counts',
                     'count_pairs', 'scaling_fit', 'recurrence_matrix'):
            self.assertIs(getattr(hd, name), getattr(ex, name))

    def test_delay_estimates_are_distinct_from_scans(self):
        x = [0, 1, 0, 1, 1, 0]
        self.assertEqual(ex.acf(x, tau=3).shape, (3, 1))
        self.assertEqual(ex.delay.acf(x, tau_max=3, plot=False), [1])
        self.assertEqual(ex.mutual_info(x, tau=3).shape, (3, 1))
        self.assertEqual(ex.delay.mi(x, tau_max=3, plot=False), [2])

    def test_retired_names_are_not_exported(self):
        retired = ('fnn', 'afn', 'wayland', 'calc_correlation_dimention_w_gp',
                   'get_bottom', 'get_minidx_below_seq', 'simple_threshold',
                   'est_lag_w_acf', 'est_lag_w_mi', 'est_dimension_w_fnn',
                   'est_dimension_w_afn', 'est_dimension_w_wayland',
                   'calc_dimension_capacity', 'calc_dimension_information',
                   'calc_dimension_correlation', 'calc_recurrence_plot',
                   'show_recurrence_plot')
        for module in (hd, ex):
            for name in retired:
                self.assertNotIn(name, module.__all__)
                self.assertFalse(hasattr(module, name))

    def test_first_match_distinguishes_zero_from_missing(self):
        self.assertEqual(_first_match([True, False]), 0)
        self.assertIsNone(_first_match([False, False]))

    @patch('hundun.utils.Drawing.show')
    def test_result_fields_and_figure_cleanup(self, show):
        before = plt.get_fignums()
        x = np.arange(12)
        fnn = ex.dimension.fnn(x, T=1, D_max=2, plot=True)
        dimension, percentages = fnn
        self.assertIs(type(dimension), int)
        self.assertEqual(fnn.dimension, dimension)
        self.assertIs(fnn.percentages, percentages)
        self.assertEqual(plt.get_fignums(), before)
        afn = ex.dimension.afn(x, T=1, D_max=2, plot=True)
        dimensions, ratios = afn
        self.assertEqual(afn.dimensions, dimensions)
        self.assertIs(afn.ratios, ratios)
        self.assertEqual(plt.get_fignums(), before)
        self.assertEqual(show.call_count, 2)

    def test_result_types_are_importable_and_unpackable(self):
        x = np.arange(24)
        scans = ex.dimension
        results = [
            (scans.fnn(x, T=1, D_max=2), scans.FNNResult,
             ('dimension', 'percentages')),
            (scans.afn(x, T=1, D_max=2), scans.AFNResult,
             ('dimensions', 'ratios')),
            (scans.wayland(x, T=1, D_max=2, M=4), scans.WaylandResult,
             ('dimension', 'scores')),
            (ex.scaling_fit(x, x), ex.ScalingFit,
             ('slopes', 'intercepts', 'correlations', 'intervals')),
        ]
        for result, cls, fields in results:
            with self.subTest(cls=cls):
                self.assertIsInstance(result, cls)
                self.assertIsInstance(result, tuple)
                self.assertEqual(result._fields, fields)
                for field, value in zip(fields, result):
                    self.assertIs(getattr(result, field), value)
