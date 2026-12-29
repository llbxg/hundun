import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import hundun as hd
from hundun import exploration as ex
from hundun.exploration import recurrence
from hundun.utils._draw import config_drawing


class TestRecurrence(unittest.TestCase):
    def test_absolute_radius_includes_boundary_and_diagonal(self):
        points = [[0, 0], [3, 4], [6, 8]]
        matrix = hd.recurrence_matrix(points, radius=5)
        self.assertEqual(matrix.dtype, np.bool_)
        np.testing.assert_array_equal(matrix, [[1, 1, 0],
                                               [1, 1, 1],
                                               [0, 1, 1]])
        pixels = recurrence.image(points, theta=0.5)
        self.assertEqual(pixels.dtype, np.float64)
        np.testing.assert_array_equal(pixels, (~matrix) * 255)

    def test_zero_radius_and_precision(self):
        x = [1, 1, 1 + 1e-9]
        np.testing.assert_array_equal(ex.recurrence_matrix(x, 0),
                                      np.equal.outer(x, x))
        self.assertTrue(ex.recurrence_matrix(x, 0, dtype=np.float32).all())
        self.assertFalse(recurrence.image([1, 1, 1]).any())

    def test_one_sample(self):
        np.testing.assert_array_equal(ex.recurrence_matrix([2], 0), [[True]])
        np.testing.assert_array_equal(recurrence.image([2]), [[0.]])

    def test_custom_rule_receives_condensed_distances_and_arguments(self):
        def rule(ds, factor, offset):
            np.testing.assert_array_equal(ds, [1, 3, 2])
            return factor * ds + offset

        with patch('hundun.utils.Drawing.show'):
            pixels = recurrence.show([0, 1, 3], rule=rule, colorbar=True,
                                     factor=2, offset=1)
        np.testing.assert_array_equal(pixels, [[0, 3, 7],
                                               [3, 0, 5],
                                               [7, 5, 0]])

    def test_invalid_radius_and_samples(self):
        for radius in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                ex.recurrence_matrix([1], radius)
        for radius in (True, "1", [1], 1j):
            with self.assertRaises(TypeError):
                ex.recurrence_matrix([1], radius)
        for samples in ([], [np.nan], [[np.inf]], [[[1]]]):
            with self.assertRaises(ValueError):
                ex.recurrence_matrix(samples, 1)
            with self.assertRaises(ValueError):
                recurrence.image(samples)


class TestGroupedRecurrence(unittest.TestCase):
    def test_same_boundaries_and_default_as_existing_image(self):
        x = [0, 1, 2]
        expected = hd.recurrence_matrix(x, radius=1)
        for options in ({}, dict(radius=1), dict(theta=0.5)):
            matrix = recurrence.matrix(x, **options)
            pixels = recurrence.image(x, **options)
            np.testing.assert_array_equal(matrix, expected)
            np.testing.assert_array_equal(pixels, (~expected) * 255)
            np.testing.assert_array_equal(
                pixels, recurrence.image(x, rule=recurrence.simple_threshold))

    def test_relative_threshold_and_zero_distances(self):
        for x in ([0], [1, 1, 1]):
            self.assertTrue(recurrence.matrix(x, theta=0).all())
            self.assertFalse(recurrence.image(x, theta=0).any())
        x = [0, 0, 3]
        self.assertTrue(recurrence.matrix(x, theta=1).all())
        np.testing.assert_array_equal(recurrence.matrix(x, theta=0),
                                      np.equal.outer(x, x))

    def test_input_and_image_precision(self):
        x = [1, 1 + 1e-9]
        self.assertEqual(recurrence.image(x, 0)[0, 1], 255)
        pixels = recurrence.image(x, 0, dtype=np.float32)
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(pixels[0, 1], 0)

    def test_custom_rule(self):
        def graded(ds, factor):
            return ds * factor

        x = [0, 1, 3]
        pixels = recurrence.image(x, rule=graded, factor=2)
        np.testing.assert_array_equal(pixels, [[0, 2, 6],
                                               [2, 0, 4],
                                               [6, 4, 0]])

    def test_threshold_rule(self):
        ds = np.array([0., 1., 2.])
        np.testing.assert_array_equal(recurrence.simple_threshold(ds),
                                      [0, 0, 255])

    @patch.dict(config_drawing, {"font.family": ["DejaVu Sans"]})
    @plt.rc_context()
    def test_plot_options_save_and_close(self):
        before = plt.get_fignums()

        def inspect_figure():
            fig = plt.gcf()
            self.assertEqual(len(fig.axes), 2)
            self.assertEqual(fig.axes[0].images[0].get_cmap().name, 'magma')

        with TemporaryDirectory() as folder, patch(
                'hundun.utils.Drawing.show', side_effect=inspect_figure):
            path = Path(folder) / 'recurrence.png'
            pixels = recurrence.show([1, 2, 4], radius=1, cmap='magma',
                                     colorbar=True, path_save_plot=path)
            self.assertGreater(path.stat().st_size, 0)
            np.testing.assert_array_equal(
                pixels, recurrence.image([1, 2, 4], radius=1))
        self.assertEqual(plt.get_fignums(), before)

    def test_invalid_options(self):
        for func in (recurrence.matrix, recurrence.image, recurrence.show):
            for options in (dict(radius=0, theta=0), dict(theta=1.1),
                            dict(theta=-1), dict(theta=np.nan)):
                with self.assertRaises(ValueError):
                    func([1], **options)
            with self.assertRaises(TypeError):
                func([1], theta=True)
        with self.assertRaises(ValueError):
            recurrence.image([1], rule=np.exp, radius=1)
        with self.assertRaises(TypeError):
            recurrence.image([1], unknown=3)
