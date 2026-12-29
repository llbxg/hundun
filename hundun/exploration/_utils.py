from itertools import accumulate as _accumulate
from operator import add as _add

import numpy as _np
from scipy import signal as _signal
from scipy.stats import norm as _norm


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


def bartlett(seq, alpha=0.95):
    """Compute a lag-dependent threshold for each correlation column."""
    _, dim = seq.shape
    N = len(seq)
    var = [_np.ones(dim)/N,
           *[(1+2*rho)/N for rho in _accumulate(seq[1:, ]**2, _add)]]
    z = _norm.ppf(alpha)
    return z*_np.array(var)**(1/2)


def get_minidx_below_seq(rho_seq, var_seq):
    """Return first crossing indices for aligned threshold arrays."""
    _, dim = rho_seq.shape
    return [(rho_seq[:, i] < var_seq[:, i]).argmax() for i in range(dim)]
