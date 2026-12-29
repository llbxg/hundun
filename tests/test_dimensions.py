import unittest
from itertools import combinations

import numpy as np

from hundun import exploration as ex
from hundun.exploration._measures import box_counts, correlation_integrals
from hundun.exploration._scaling import scaling_fits


class TestDimensions(unittest.TestCase):
    def test_box_boundaries_and_repeated_points_on_every_axis(self):
        for axis in range(4):
            points = np.zeros((6, 4))
            points[:, axis] = [-1, -0.75, -0.5, 0, 0, 0]
            counts = box_counts(points, 0.5)
            np.testing.assert_array_equal(counts, [2, 1, 3])

    def test_box_ratios_with_one_full_window(self):
        # At both widths (1/2 and 1/4) the occupied boxes have mass 3/4, 1/4.
        points = [0, 0, 0, 0.75]
        options = dict(base=np.log(4), depsilon=np.log(2), loop=1,
                       batch_ave=2, scale_down=False, plot=False)
        entropy = -0.75 * np.log2(0.75) + 0.5
        self.assertAlmostEqual(ex.calc_dimension_capacity(points, **options),
                               0.75)
        self.assertAlmostEqual(
            ex.calc_dimension_information(points, **options),
            0.75 * entropy)

    def test_block_counts_against_all_pairs(self):
        points = np.array([[0, 0], [3, 4], [0, 0], [1, 1], [2, 3]])
        radii = [5, 0, 0.1, 6, 5, np.nextafter(5., np.inf)]
        distances = [np.linalg.norm(a - b) for a, b in combinations(points, 2)]
        expected = [2 * sum(d < r for d in distances) / 25 for r in radii]
        for size in (1, 2, 10):
            actual = correlation_integrals(points, radii, block_size=size)
            np.testing.assert_allclose(actual, expected)

    def test_last_window_can_be_the_only_fit(self):
        correlations, slopes = scaling_fits(np.arange(4), [0, 0, 0, 2], 2)
        np.testing.assert_allclose(correlations, [np.nan, np.nan, 1])
        np.testing.assert_allclose(slopes, [np.nan, np.nan, 2])

    def test_correlation_uses_last_window_and_excludes_self(self):
        # Radii 3, 1.5, 0.75 contain 3, 3, 1 unordered pairs.
        options = dict(base=-np.log(0.75), depsilon=np.log(2), loop=2,
                       batch_ave=2, plot=False, scale_down=False)
        points = [0, 0, 1]
        result = ex.calc_dimension_correlation(points, **options)
        self.assertAlmostEqual(result, np.log2(3))
        with self.assertWarns(UserWarning):
            slope, radii, integrals = ex.calc_correlation_dimention_w_gp(
                points, base=options['base'], h_r=np.log(2), loop=3,
                batch_ave=2, normalize=False)
        self.assertAlmostEqual(slope, result)
        np.testing.assert_allclose(radii, [3, 1.5, 0.75])
        np.testing.assert_allclose(integrals, np.array([6, 6, 2]) / 9)

    def test_zero_counts_give_no_fit(self):
        with np.errstate(all="raise"):
            result = ex.calc_dimension_correlation(
                [0, 1], base=3, loop=2, batch_ave=2, plot=False)
        self.assertTrue(np.isnan(result))

    def test_invalid_scan(self):
        for options in (dict(batch_ave=1), dict(batch_ave=252),
                        dict(depsilon=0), dict(base=np.inf)):
            with self.assertRaises(ValueError):
                ex.calc_dimension_capacity([0, 1], plot=False, **options)
        with self.assertRaises(ValueError):
            ex.calc_dimension_capacity([1, 1], plot=False)
