"""Estimate a delay in samples for each observed signal."""

from itertools import cycle as _cycle

import matplotlib as _mpl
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
        color = _cycle(_mpl.rcParams['axes.prop_cycle'])
        d = _Drawing()
        for i, idx in enumerate(idx_list):
            c = next(color)['color']
            d[0, 0].plot(thresholds[:, i],
                         label=f'Bartlett threshold - {i}', color=c,
                         linestyle='dashed')
            d[0, 0].stem(rho_seq[:, i], label=f'acf - {i}',
                         markerfmt='.', linefmt=c)
            if idx is not None:
                d[0, 0].scatter(idx, rho_seq[idx, i],
                                zorder=10, marker='o', color='red', s=20)

        d[0, 0].legend()
        d[0, 0].set_axis_label('Time~lag', 'Correlation~coefficient')
        if tau_max > 1:
            d[0, 0].set_xlim(0, tau_max-1)
        if path_save_plot is not None:
            d.save(path_save_plot)
        d.show()
        d.close()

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
        d = _Drawing()
        axis = d[0, 0]
        steps = _np.arange(1, len(mi_seq) + 1)
        for i, lag in enumerate(lags):
            axis.plot(steps, mi_seq[:, i], label=f'{i}',
                      marker='.', markersize=5, zorder=5)
            if lag is not None:
                axis.scatter(lag, mi_seq[lag - 1, i], s=70, color='red',
                             zorder=10)

        axis.set_axis_label('Time~lag', 'Mutual~Information~[bit]')
        if len(steps) > 1:
            axis.set_xlim(1, len(steps))
        axis.legend()
        if path_save_plot is not None:
            d.save(path_save_plot)
        d.show()
        d.close()

    return lags
