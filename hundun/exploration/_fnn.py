# False Nearest Neighbors - Algorithm

from typing import NamedTuple, Optional

import numpy as _np

from ._neighbors import _neighbor_expansions
from ._selection import _first_match
from ..utils import Drawing as _Drawing


class FNNResult(NamedTuple):
    dimension: Optional[int]
    percentages: _np.ndarray


def est_dimension_w_fnn(u_seq, T, D_max=10,
                        threshold_R=10, threshold_A=2, threshold_percent=1,
                        plot=True, path_save_plot=None,
                        *, theiler=0, dtype=_np.float64):
    """Estimate embedding dimension from false neighbor percentages."""
    expansions = _neighbor_expansions(
        u_seq, T, D_max, metric="euclidean", theiler=theiler, dtype=dtype)
    percentages = []
    for r, extended, delta, scale in expansions:
        # The added coordinate gives the numerator directly, even at r=0.
        false = ((delta > threshold_R * r) &
                 (extended / scale > threshold_A))
        percentages.append(100 * false.mean())

    percentages = _np.asarray(percentages)
    dranges = _np.arange(1, len(percentages) + 1)
    dimension = _first_match(percentages < threshold_percent, offset=1)

    if plot:
        d = _Drawing()
        d[0, 0].plot(dranges, percentages,
                     marker='.', markersize=5, color='tab:blue', zorder=5)
        d[0, 0].axhline(threshold_percent,
                        color='black', linestyle='dashed', linewidth=0.5,
                        zorder=0)
        if dimension is not None:
            d[0, 0].scatter(dimension, percentages[dimension-1],
                            s=70, color='red', zorder=10)

        d[0, 0].set_axis_label('Embedding~Dimension',
                               r'False~NN~Percentage~[\%]')
        if path_save_plot is not None:
            d.save(path_save_plot)
        d.show()
        d.close()

    return FNNResult(dimension, percentages)
