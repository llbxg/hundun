import numpy as _np
from scipy import signal as _signal
from scipy.stats import norm as _norm

from .._validation import as_integer


def get_bottom(seq, threshold=float('inf')):
    """Find the first qualifying local minimum in each column."""
    _, dim = seq.shape

    lags = []
    for i in range(dim):
        us = seq[:, i]
        min_idx = _signal.argrelmin(us, order=1)[0]
        candidate = min_idx[us[min_idx] <= threshold]
        if len(candidate):
            lags.append(candidate[0])
        else:
            lags.append(None)
    return tuple(lags)


def bartlett(seq, alpha=0.95, *, n_samples=None):
    r"""Compute Bartlett thresholds for autocorrelations starting at lag zero.

    For positive lag :math:`h` and original sample count :math:`N`,

    .. math::

        B_h = \Phi^{-1}(\alpha)
              \sqrt{\frac{1+2\sum_{j=1}^{h-1}\rho_j^2}{N}}.

    Parameters
    ----------
    seq : array_like of shape (L, P)
        Autocorrelations for lags zero through L - 1, one column per signal.
    alpha : float, default=0.95
        Probability used for the standard normal quantile.
    n_samples : int, optional
        Number of observations in the original series. Supply this for
        a truncated scan. Omitting it assumes all N lags are present.

    Returns
    -------
    numpy.ndarray of shape (L, P)
        Thresholds aligned with the input. Row zero repeats the lag-one
        baseline for plotting. Lag estimation starts at lag one.

    Examples
    --------
    >>> import numpy as np
    >>> from hundun.exploration import acf, bartlett
    >>> x = np.arange(100)
    >>> bartlett(acf(x, 5), n_samples=len(x))[1].round(4).tolist()
    [0.1645]
    """
    rho = _np.asarray(seq, dtype=_np.float64)
    if rho.ndim != 2 or not rho.size:
        raise ValueError("Expected a nonempty matrix of autocorrelations")
    if n_samples is None:
        n_samples = len(rho)
    n_samples = as_integer(n_samples, "n_samples")
    if n_samples < len(rho):
        raise ValueError("n_samples must be at least the number of lags")

    sums = _np.zeros_like(rho)
    sums[2:] = _np.cumsum(rho[1:-1] ** 2, axis=0)
    return _norm.ppf(alpha) * _np.sqrt((1 + 2 * sums) / n_samples)


def get_minidx_below_seq(rho_seq, var_seq):
    """Return first crossing indices for aligned threshold arrays."""
    _, dim = rho_seq.shape
    return [(rho_seq[:, i] < var_seq[:, i]).argmax() for i in range(dim)]
