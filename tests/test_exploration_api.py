import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import hundun as hd
from hundun import exploration as ex
from hundun.exploration._selection import _first_match


class TestExplorationAPI(unittest.TestCase):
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
