# Grassberger-Procaccia Algorithm (グラスバーガー - プロカッチャ アルゴリズム)

import warnings as _warnings

import numpy as _np

from .._validation import as_timeseries
from ._measures import correlation_integrals
from ._scaling import _scaling_fit


def calc_correlation_dimention_w_gp(e_seq,
                                    base=8, h_r=0.05, loop=200, batch_ave=10,
                                    normalize=True):
    """Estimate a slope from the legacy Grassberger-Procaccia scan."""
    msg = 'It will not be available after version 0.2. ' \
          'Use `calc_dimension_correlation` instead.'
    _warnings.warn(msg)

    e_seq = as_timeseries(e_seq)
    if normalize:
        v_max = e_seq.max(axis=0, keepdims=True)
        v_min = e_seq.min(axis=0, keepdims=True)
        if _np.any(v_max == v_min):
            raise ValueError("normalize requires nonconstant columns")
        e_seq = (e_seq-v_min)/(v_max-v_min)

    rs = _np.exp(_np.arange(loop - 1, -1, -1) * h_r - base)
    crs = correlation_integrals(e_seq, rs)
    log_cr = _np.full_like(crs, _np.nan)
    _np.log(crs, out=log_cr, where=crs > 0)
    fit = _scaling_fit(_np.log(rs), log_cr, batch_ave)
    correlations, slopes = fit.correlations, fit.slopes
    valid = correlations >= 0.999
    slope = slopes[_np.nanargmax(correlations)] if valid.any() else None
    return slope, rs, crs
