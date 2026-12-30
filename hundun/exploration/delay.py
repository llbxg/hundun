"""Estimate a delay in samples for each observed signal."""

from itertools import cycle as _cycle

import numpy as _np

from ._autocorrelation import acf as _acf, bartlett as _bartlett
from ._mutualinfo import mutual_info as _mutual_info
from ._selection import _first_match, _first_minimum
from ..utils import Drawing as _Drawing

__all__ = ['acf', 'mi']


def acf(u_seq, tau_max, alpha=0.95,
        plot=False, path_save_plot=None, *, dtype=_np.float64):
    """Return the first positive Bartlett crossing per column or None."""
    rho_seq = _acf(u_seq, tau_max, dtype=dtype)
    thresholds = _bartlett(rho_seq, alpha, n_samples=len(u_seq))
    crossings = rho_seq[1:] < thresholds[1:]
    idx_list = [_first_match(column, offset=1) for column in crossings.T]

    if plot:
        with _Drawing() as d:
            color = _cycle(d.colors)
            for i, idx in enumerate(idx_list):
                c = next(color)
                d[0, 0].plot(thresholds[:, i],
                             label=f'Bartlett ({i + 1})', color=c,
                             linestyle='dashed')
                markers, stems, _ = d[0, 0].stem(
                    rho_seq[:, i], label=f'ACF ({i + 1})',
                    markerfmt='.', basefmt='k-')
                markers.set_color(c)
                stems.set_color(c)
                if idx is not None:
                    d[0, 0].scatter(idx, rho_seq[idx, i],
                                    zorder=10, marker='o', color='C1', s=20)

            d[0, 0].legend()
            d[0, 0].set(xlabel='Lag (samples)', ylabel='Autocorrelation')
            if tau_max > 1:
                d[0, 0].set_xlim(0, tau_max-1)
            if path_save_plot is not None:
                d.save(path_save_plot)
            d.show()

    return idx_list


def mi(u_seq, tau_max, plot=False, path_save_plot=None,
       *, dtype=_np.float64):
    """Return the first strict interior minimum per signal as a lag in samples.

    Scan lags 1 through ``tau_max`` with
    :func:`~hundun.exploration.mutual_info`. The result is a list with
    one integer per column, or None if no minimum exists.
    With fewer than three lags there are no interior points. Set
    ``plot=True`` to display the scan. With plotting enabled, supply
    ``path_save_plot`` to save the figure before display.

    >>> from hundun.exploration import delay
    >>> delay.mi([0, 1, 0, 1, 1, 0], tau_max=3)
    [2]
    """
    mi_seq = _mutual_info(u_seq, tau_max, dtype=dtype)
    lags = [_first_minimum(column, offset=1) for column in mi_seq.T]

    if plot:
        with _Drawing() as d:
            axis = d[0, 0]
            steps = _np.arange(1, len(mi_seq) + 1)
            for i, lag in enumerate(lags):
                axis.plot(steps, mi_seq[:, i], label=f'Signal {i + 1}',
                          marker='.', zorder=5)
                if lag is not None:
                    axis.scatter(lag, mi_seq[lag - 1, i], s=22, color='C1',
                                 zorder=10)

            axis.set(xlabel='Lag (samples)',
                     ylabel='Mutual information (bits)')
            if len(steps) > 1:
                axis.set_xlim(1, len(steps))
            axis.legend()
            if path_save_plot is not None:
                d.save(path_save_plot)
            d.show()

    return lags
