import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import hundun as hd
from hundun import exploration as ex
from hundun.exploration._selection import _first_match


class TestExplorationAPI(unittest.TestCase):
    def test_grouped_estimators_preserve_existing_calls(self):
        from hundun.exploration import delay, dimension, fractal

        for module in (delay, dimension, fractal):
            self.assertFalse(hasattr(hd, module.__name__.split('.')[-1]))
        for grouped, original in (
            (delay.acf, ex.est_lag_w_acf),
            (delay.mi, ex.est_lag_w_mi),
            (dimension.fnn, ex.est_dimension_w_fnn),
            (dimension.afn, ex.est_dimension_w_afn),
            (dimension.wayland, ex.est_dimension_w_wayland),
            (fractal.capacity, ex.calc_dimension_capacity),
            (fractal.information, ex.calc_dimension_information),
            (fractal.correlation, ex.calc_dimension_correlation),
        ):
            self.assertIs(grouped, original)

    def test_delay_estimates_are_distinct_from_scans(self):
        x = [0, 1, 0, 1, 1, 0]
        self.assertEqual(ex.acf(x, tau=3).shape, (3, 1))
        self.assertEqual(ex.delay.acf(x, tau_max=3, plot=False), [1])
        self.assertEqual(ex.mutual_info(x, tau=3).shape, (3, 1))
        self.assertEqual(ex.delay.mi(x, tau_max=3, plot=False), [2])

    def test_retired_names_are_not_exported(self):
        retired = ('fnn', 'afn', 'wayland', 'calc_correlation_dimention_w_gp',
                   'get_bottom', 'get_minidx_below_seq')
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
        fnn = ex.est_dimension_w_fnn(x, T=1, D_max=2)
        dimension, percentages = fnn
        self.assertIs(type(dimension), int)
        self.assertEqual(fnn.dimension, dimension)
        self.assertIs(fnn.percentages, percentages)
        self.assertEqual(plt.get_fignums(), before)
        afn = ex.est_dimension_w_afn(x, T=1, D_max=2)
        dimensions, ratios = afn
        self.assertEqual(afn.dimensions, dimensions)
        self.assertIs(afn.ratios, ratios)
        self.assertEqual(plt.get_fignums(), before)
        self.assertEqual(show.call_count, 2)
