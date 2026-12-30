import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from hundun import Drawing
from hundun.exploration import dimension
from hundun.utils import config_drawing, plot_style


class TestDrawing(unittest.TestCase):
    def test_external_style_and_per_figure_overrides(self):
        with TemporaryDirectory() as folder, plt.rc_context():
            path = Path(folder) / 'journal.mplstyle'
            path.write_text('lines.linewidth: 2.5\nfigure.figsize: 4, 3\n'
                            'savefig.dpi: 80\n')
            plt.rcParams['lines.linewidth'] = 4
            with plot_style(path):
                with Drawing(config={'axes.labelsize': 11}) as d:
                    line, = d[0, 0].plot([0, 1])
                    self.assertEqual(line.get_linewidth(), 2.5)
                    self.assertEqual(d[0, 0].xaxis.label.get_size(), 11)
                    self.assertEqual(d[0, 0].get_xticklabels()[0].get_size(),
                                     config_drawing['xtick.labelsize'])
                    d.save(Path(folder) / 'paper.png')
                self.assertFalse(plt.fignum_exists(d.fig.number))
                self.assertEqual(plt.rcParams['lines.linewidth'], 2.5)
            self.assertEqual(plt.rcParams['lines.linewidth'], 4)
            saved = plt.imread(Path(folder) / 'paper.png')
            self.assertEqual(saved.shape[:2], (240, 320))

    def test_analysis_plot_uses_context_and_closes_on_error(self):
        before = plt.get_fignums()
        width = plt.rcParams['lines.linewidth']

        def check_plot():
            self.assertEqual(plt.gca().lines[0].get_linewidth(), 2.7)
            raise RuntimeError('display failed')

        with self.assertRaisesRegex(RuntimeError, 'display failed'):
            with plot_style({'lines.linewidth': 2.7}):
                with patch('matplotlib.pyplot.show', side_effect=check_plot):
                    dimension.fnn(np.arange(15), T=1, D_max=3, plot=True)
        self.assertEqual(plt.get_fignums(), before)
        self.assertEqual(plt.rcParams['lines.linewidth'], width)

    def test_save_and_close_target_the_correct_figure(self):
        before = plt.rcParams['font.family']
        first = Drawing(1, 2, config={'font.family': 'monospace'})
        self.addCleanup(first.close)
        self.assertEqual(plt.rcParams['font.family'], before)
        np.testing.assert_allclose(first.fig.get_size_inches(), (7, 2.6))
        other = Drawing()
        self.addCleanup(other.close)
        with patch.object(first.fig, 'savefig') as save:
            first.save('figure.pdf', dpi=400)
            save.assert_called_once_with('figure.pdf', dpi=400)
        first.close()
        self.assertTrue(plt.fignum_exists(other.fig.number))

    def test_animation_preserves_config(self):
        defaults = config_drawing.copy()
        d, animation = Drawing.trajectory_3d(
            np.arange(30).reshape(10, 3), config={'axes.labelsize': 13})
        self.addCleanup(d.close)
        self.assertEqual(d[0, 0].xaxis.label.get_size(), 13)
        self.assertEqual(config_drawing, defaults)

    def test_animation_keeps_intermediate_samples_and_last_point(self):
        path = np.arange(24).reshape(8, 3)
        d, animation = Drawing.trajectory_3d(path, steps_per_frame=3)
        self.addCleanup(d.close)
        self.assertEqual(list(animation.new_frame_seq()), [1, 4, 7, 8])
        for stop in animation.new_frame_seq():
            animation._draw_next_frame(stop, blit=False)
            trace, tip, *shadows = d[0, 0].lines
            np.testing.assert_array_equal(np.array(trace.get_data_3d()).T,
                                          path[:stop])
            np.testing.assert_array_equal(np.array(tip.get_data_3d()).T,
                                          path[stop-1:stop])
            for line in shadows:
                self.assertEqual(len(line.get_data_3d()[0]), stop)

    def test_animation_rejects_invalid_steps(self):
        for steps in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                Drawing.trajectory_3d(np.zeros((3, 3)), steps_per_frame=steps)
