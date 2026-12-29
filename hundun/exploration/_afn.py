# Averaged False Neighbors - Algorithm

import warnings as _warnings

import numpy as _np

from ._neighbors import _neighbor_expansions
from ..utils import Drawing as _Drawing


def afn(u_seq, T=1, D_max=10, *, theiler=0, dtype=_np.float64):
    """Legacy interface for averaged false neighbors."""
    msg = 'It will not be available after version 0.2. ' \
          'Use `est_dimension_w_afn` instead.'
    _warnings.warn(msg)
    return est_dimension_w_afn(u_seq, T=T, D_max=D_max,
                               theiler=theiler, dtype=dtype)[1]


def est_dimension_w_afn(u_seq, T, D_max=10,
                        threshold_E1=0.9, threshold_E2=1,
                        plot=True, path_save_plot=None,
                        *, theiler=0, dtype=_np.float64):
    """Estimate embedding dimensions from two distance ratios."""
    expansions = _neighbor_expansions(
        u_seq, T, D_max, metric="chebyshev", theiler=theiler, dtype=dtype,
        extra=1)
    means = []
    for r, extended, delta, scale in expansions:
        valid = r > 0
        growth = _np.nan
        if valid.any():
            growth = (extended[valid] / r[valid]).mean(dtype=_np.float64)
        means.append((growth, delta.mean() / scale))

    means = _np.asarray(means)
    ratios = _np.full_like(means[1:], _np.nan)
    _np.divide(means[1:], means[:-1], out=ratios, where=means[:-1] != 0)
    E_list = list(ratios.T)
    dranges = _np.arange(1, len(ratios) + 1)
    dimension_list = []
    for E, threshold in zip(E_list, [threshold_E1, threshold_E2]):
        matches = dranges[E > threshold]
        dimension_list.append(matches[0] if matches.size else None)

    if plot:
        d = _Drawing()
        for E, threshold, label, dim in zip(E_list,
                                            [threshold_E1, threshold_E2],
                                            ['E1', 'E2'],
                                            dimension_list):
            if dim is not None:
                d[0, 0].scatter(dim, E[dim-1],
                                s=70, color='red', zorder=10)

            d[0, 0].plot(dranges, E, label=label,
                         marker='.', markersize=5, zorder=5)

            d[0, 0].axhline(threshold,
                            color='black', linestyle='dashed', linewidth=0.5,
                            zorder=0)
        d[0, 0].legend()
        d[0, 0].set_axis_label('Embedding~Dimension', r'E1~&~E2')
        if path_save_plot is not None:
            d.save(path_save_plot)
        d.show()

    return dimension_list, E_list
