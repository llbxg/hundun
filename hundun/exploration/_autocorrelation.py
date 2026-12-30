import numpy as _np
from scipy.stats import norm as _norm

from ._embedding import _lagged_pair
from .._validation import as_integer, as_timeseries


def acf(u_seq, tau, *, dtype=_np.float64):
    r"""Compute normalized autocovariances for each signal.

    For lag :math:`k`, use all :math:`N-k` pairs and the full-column mean.

    .. math::

        g_k = \frac{1}{N-k}\sum_{i=0}^{N-k-1}
            (x_i-\bar{x})(x_{i+k}-\bar{x}),\qquad \rho_k=g_k/g_0.

    Parameters
    ----------
    u_seq : array_like of shape (N,) or (N, P)
        Real samples in time order.
    tau : int
        Number of lags, from 1 to N inclusive. The first lag is zero.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Input precision. Products are averaged in double precision.

    Returns
    -------
    numpy.ndarray of shape (tau, P)
        One column per signal. Constant columns give NaN. The number of
        pairs varies by lag, so estimates can exceed one in magnitude.

    Examples
    --------
    >>> from hundun.exploration import acf
    >>> acf([0, 1, 2], tau=3).ravel().tolist()
    [1.0, 0.0, -1.5]
    """
    samples = as_timeseries(u_seq, dtype=dtype)
    tau = as_integer(tau, "tau")
    if not 1 <= tau <= len(samples):
        raise ValueError("tau must be between 1 and the sample count")

    centered = samples - samples.mean(axis=0)
    cov = _np.empty((tau, samples.shape[1]), dtype=_np.float64)
    for lag in range(tau):
        left, right = _lagged_pair(centered, lag)
        cov[lag] = (left * right).mean(axis=0, dtype=_np.float64)

    variance = cov[0].copy()
    variance[(samples == samples[0]).all(axis=0) | (variance == 0)] = _np.nan
    return cov / variance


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
