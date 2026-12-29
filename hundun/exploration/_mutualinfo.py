"""Lag estimation from histogram-based mutual information."""

import numpy as _np

from ._embedding import _lagged_pair
from ._utils import get_bottom as _get_bottom
from .._validation import as_integer, as_timeseries
from ..utils import Drawing as _Drawing


def _mutual_information(x, y):
    """Compute information in bits from the occupied joint bins."""
    counts, _, _ = _np.histogram2d(x, y, bins=32)
    i, j = counts.nonzero()
    joint = counts[i, j]
    marginal_product = counts.sum(axis=1)[i] * counts.sum(axis=0)[j]
    ratio = joint * len(x) / marginal_product
    return _np.sum((joint / len(x)) * _np.log2(ratio))


def mutual_info(u_seq, tau, *, dtype=_np.float64):
    r"""Estimate mutual information at positive lags for each signal.

    At lag :math:`k`, form a 32 by 32 histogram of the :math:`N-k`
    pairs :math:`(x_i,x_{i+k})`. Normalize the bin counts by the number
    of pairs and obtain both marginals from the joint distribution.

    .. math::

        I_k = \sum_{p_{ij}>0} p_{ij}
              \log_2 \frac{p_{ij}}{p_{i\cdot}p_{\cdot j}}.

    Parameters
    ----------
    u_seq : array_like of shape (N,) or (N, P)
        Finite real samples in time order.
    tau : int
        Largest lag in samples, from 1 through N - 1.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Input precision. Histogram counts use double precision.

    Returns
    -------
    numpy.ndarray of shape (tau, P)
        Mutual information in bits. Row zero corresponds to lag one.

    Examples
    --------
    At lag two the four pairs are equally frequent, so the two binary
    variables are independent in this sample.

    >>> from hundun.exploration import mutual_info
    >>> mutual_info([0, 1, 0, 1, 1, 0], tau=3).ravel().round(4).tolist()
    [0.42, 0.0, 0.2516]
    """
    samples = as_timeseries(u_seq, dtype=dtype)
    tau = as_integer(tau, "tau")
    if not 1 <= tau < len(samples):
        raise ValueError("tau must satisfy 1 <= tau < sample count")

    result = _np.empty((tau, samples.shape[1]), dtype=_np.float64)
    for lag in range(1, tau + 1):
        left, right = _lagged_pair(samples, lag)
        for col in range(samples.shape[1]):
            result[lag - 1, col] = _mutual_information(
                left[:, col], right[:, col])
    return result


def est_lag_w_mi(u_seq, tau_max, plot=True, path_save_plot=None,
                 *, dtype=_np.float64):
    """Return the first strict interior minimum per signal as a lag in samples.

    Scan lags 1 through ``tau_max`` with :func:`mutual_info`. The result is
    a list with one integer per column, or None if no minimum exists.
    With fewer than three lags there are no interior points. Set
    ``plot=False`` to skip drawing or supply ``path_save_plot`` to save
    the figure before display.

    >>> from hundun.exploration import est_lag_w_mi
    >>> est_lag_w_mi([0, 1, 0, 1, 1, 0], tau_max=3, plot=False)
    [2]
    """
    mi_seq = mutual_info(u_seq, tau_max, dtype=dtype)
    lags = [None if i is None else int(i) + 1 for i in _get_bottom(mi_seq)]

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
