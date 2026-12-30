from functools import partial as _partial

from matplotlib import rcParams as _rcParams
from matplotlib.ticker import MaxNLocator as _MaxNLocator
import matplotlib.animation as _anm
import matplotlib.pyplot as _plt
import numpy as _np

import string as _string
from itertools import cycle as _cycle

from ._style import _settings, plot_style


def _set_axis_label(ax, *xyz_labels, tex=True):
    for axis, label in zip(['x', 'y', 'z'], xyz_labels):
        method = getattr(ax, f'set_{axis}label')
        if tex:
            label = f'${label}$'
        method(label)


class Drawing(object):
    """Create a grid of Matplotlib axes with a shared publication style.

    Use as a context manager to style artists added to the axes and
    close the figure on exit. Pass a dictionary or local .mplstyle path
    as config to override individual settings for this drawing.
    """

    def __init__(self, rows=1, cols=1, number=False, three=False,
                 figsize=None, dpi=None, space=None, config=None,
                 number_place=None, number_size=None):

        self.config = _settings(config)
        if space is not None:
            self.config['figure.constrained_layout.use'] = False
        with plot_style(self.config):
            self._create(rows, cols, number, three, figsize, dpi, space,
                         number_place, number_size)

    def _create(self, rows, cols, number, three, figsize, dpi, space,
                number_place, number_size):
        if figsize is None:
            w, h = _rcParams['figure.figsize']
            figsize = (w * cols, h * rows)
        cycle = _rcParams['axes.prop_cycle'].by_key()
        self.colors = cycle.get('color', ['black'])
        alphabets = _cycle(_string.ascii_lowercase)

        if three is True:
            three = tuple(range(1, rows*cols+1))
        elif isinstance(three, int):
            three = tuple([three])
        three = three or ()

        fig = _plt.figure(dpi=dpi, figsize=figsize)

        if space is not None:
            fig.subplots_adjust(wspace=space[0], hspace=space[1])

        axis = []
        for j in range(1, rows*cols+1):
            s = (rows, cols, j)
            kwargs = dict()

            if j in three:
                kwargs['projection'] = '3d'

            ax = fig.add_subplot(*s, **kwargs)
            if j in three:
                ax.grid(_rcParams['axes.grid'])
                ax.set_proj_type('ortho')
                ax.view_init(elev=22, azim=-56)
                ax.set_box_aspect((1, 1, 1), zoom=0.80)
                for coord in (ax.xaxis, ax.yaxis, ax.zaxis):
                    coord.pane.fill = False
                    coord.pane.set_edgecolor(_rcParams['axes.edgecolor'])
                    coord.pane.set_alpha(0.2)
                    coord.line.set_linewidth(_rcParams['axes.linewidth'])
                    coord.set_major_locator(_MaxNLocator(nbins=4))
                    coord.set_tick_params(pad=0)
                    coord.labelpad = 0
            axis.append(ax)

        axis = _np.array(axis).reshape((rows, cols))

        if number:
            x = 0.95 if number_place is None else number_place[0]
            y = 0.92 if number_place is None else number_place[1]
            size = number_size or _rcParams['axes.titlesize']
            for ax in _np.ravel(axis):
                ax.set_title(f'({next(alphabets)})', x=x, y=y, fontsize=size)

        for ax in axis.flatten():
            ax.set_axis_label = _partial(_set_axis_label, ax)

        self.fig, self.ax = fig, axis

    def __enter__(self):
        self._style = plot_style(self.config)
        self._style.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self.close()
        finally:
            self._style.__exit__(*exc)

    def __getitem__(self, key):
        return self.ax[key]

    def cmap(self, cmap='viridis'):
        """Look up a named Matplotlib color map."""
        return _plt.get_cmap(cmap)

    def legend(self, **params):
        """Add a legend to this figure's active axes."""
        with plot_style(self.config):
            self.fig.gca().legend(**params)

    def show(self):
        """Display open figures using the active Matplotlib backend."""
        with plot_style(self.config):
            _plt.show()

    def save(self, path, dpi=None):
        """Save this figure using the style's resolution unless overridden."""
        with plot_style(self.config):
            self.fig.savefig(path, dpi=dpi)

    def close(self):
        """Close only this drawing's figure."""
        _plt.close(self.fig)

    @classmethod
    def plot_a_and_b(cls, u_seq_a, u_seq_b=None, /, legend=True,
                     color=None, name=None, u_seq_more=(), *args, **kwargs):
        """Return a Drawing comparing one or more trajectories.

        Supply one or two positional arrays with at least three columns.
        With a second trajectory, u_seq_more adds further arrays. The
        color and name sequences cycle across trajectories. Set legend
        to False to hide the key. Extra options configure the drawing.
        """
        d = cls(1, 2, *args, **kwargs)
        with plot_style(d.config):
            ax_label = ['x', 'y', 'z']
            for i, (a, b) in enumerate(zip([0, 2], [1, 1])):
                color_cycle = _cycle(color or d.colors)
                name_cycle = _cycle(name or ['a', 'b'])
                new_seq_list = ([u_seq_a] if u_seq_b is None
                                else [u_seq_a, u_seq_b, *u_seq_more])
                for u_seq in new_seq_list:
                    c, n = next(color_cycle), next(name_cycle)
                    d[0, i].plot(u_seq[:, a], u_seq[:, b],
                                 color=c, label=f'${n}$')
                    d[0, i].scatter(u_seq[0, a], u_seq[0, b],
                                    color=c, s=40, marker='o',
                                    zorder=10, edgecolor='white')
                    d[0, i].scatter(u_seq[-1, a], u_seq[-1, b],
                                    color=c, s=40, marker='s',
                                    zorder=10, edgecolor='white')

                d[0, i].set_axis_label(ax_label[a], ax_label[b])

            if legend:
                d[0, 0].legend()

        return d

    @classmethod
    def trajectory_3d(cls, u_seq, shadow=True, interval=30, *args,
                      steps_per_frame=1, **kargs):
        """Return a Drawing and a Matplotlib FuncAnimation.

        Pass a nonempty trajectory of shape (N, 3). Set shadow to False
        to omit the three projected traces. The frame interval is in
        milliseconds. Increase steps_per_frame to advance faster while
        retaining every sample along the curve.
        """
        if (not isinstance(steps_per_frame, (int, _np.integer))
                or steps_per_frame < 1):
            raise ValueError("steps_per_frame must be a positive integer")
        xyz = _np.asarray(u_seq).T
        low, high = xyz.min(axis=1), xyz.max(axis=1)
        pad = _np.where(high > low, (high - low) * 0.08, 0.5)
        low, high = low - pad, high + pad
        d = cls(1, 1, three=True, *args, **kargs)
        ax = d[0, 0]
        with plot_style(d.config):
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
                   zlim=(low[2], high[2]))
            ax.set_axis_label('x', 'y', 'z')
            trace, = ax.plot([], [], [], color=d.colors[0], zorder=3)
            tip, = ax.plot([], [], [], color=d.colors[1 % len(d.colors)],
                           marker='o', linestyle='', zorder=4)
            projections = []
            if shadow:
                for axis, plane in enumerate((low[0], high[1], low[2])):
                    line, = ax.plot([], [], [],
                                    color=_rcParams['axes.edgecolor'],
                                    alpha=0.22, lw=_rcParams['grid.linewidth'])
                    projections.append((line, axis, plane))

            def update(stop):
                path = xyz[:, :stop]
                trace.set_data_3d(*path)
                tip.set_data_3d(*path[:, -1:])
                for line, axis, plane in projections:
                    coords = list(path)
                    coords[axis] = _np.full(stop, plane)
                    line.set_data_3d(*coords)
                return trace, tip, *(line for line, _, _ in projections)

            n = xyz.shape[1]
            frames = [*range(1, n, steps_per_frame), n]
            ani = _anm.FuncAnimation(d.fig, update, frames=frames,
                                     init_func=lambda: update(0),
                                     blit=True, interval=interval)
        return d, ani
