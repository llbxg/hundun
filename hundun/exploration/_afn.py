# Averaged False Neighbors - Algorithm

from typing import List, NamedTuple, Optional

import numpy as _np

from ._neighbors import _neighbor_expansions
from ._selection import _first_match
from ..utils import Drawing as _Drawing


class AFNResult(NamedTuple):
    dimensions: List[Optional[int]]
    ratios: List[_np.ndarray]


def afn(u_seq, T, D_max=10,
        threshold_E1=0.9, threshold_E2=1,
        plot=False, path_save_plot=None,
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
        dimension_list.append(_first_match(E > threshold, offset=1))

    if plot:
        with _Drawing() as d:
            axis = d[0, 0]
            thresholds = [threshold_E1, threshold_E2]
            for i, (E, dim) in enumerate(zip(E_list, dimension_list)):
                line, = axis.plot(dranges, E, label=f'$E_{i+1}$',
                                  marker=['.', 's'][i], zorder=5)
                if dim is not None:
                    axis.scatter(dim, E[dim-1], s=42, facecolors='none',
                                 edgecolors=line.get_color(), zorder=10)
                axis.axhline(thresholds[i], color=line.get_color(),
                             linestyle='dashed', linewidth=0.6, zorder=0)
            axis.legend()
            axis.set(xlabel='Embedding dimension', ylabel=r'$E_1, E_2$')
            if path_save_plot is not None:
                d.save(path_save_plot)
            d.show()

    return AFNResult(dimension_list, E_list)
