"""Local linear fits on consecutive scales."""

from typing import NamedTuple

import numpy as np

from .._validation import as_integer, as_timeseries


class ScalingFit(NamedTuple):
    """Local fit statistics and corresponding half-open index intervals."""

    slopes: np.ndarray
    intercepts: np.ndarray
    correlations: np.ndarray
    intervals: np.ndarray


def scaling_fit(x, y, window=10, *, dtype=np.float64):
    """Fit a line to each consecutive window of paired observations.

    Supply finite vectors or single columns of equal length in the desired
    coordinates. Apply any logarithms before calling this function. Input
    precision defaults to float64 and can be set to float32. Statistics
    use double precision.

    The result contains one slope, intercept and Pearson correlation per
    complete window, including the last. Each row of ``intervals`` gives
    the start and exclusive stop indices. Windows with either coordinate
    constant keep their indices and have NaN statistics.
    """
    x = as_timeseries(x, dtype=dtype)
    y = as_timeseries(y, dtype=dtype)
    if x.shape != y.shape or x.shape[1] != 1:
        raise ValueError("x and y must be single series of equal length")
    return _scaling_fit(x[:, 0].astype(float, copy=False),
                        y[:, 0].astype(float, copy=False), window)


def _scaling_fit(x, y, window):
    """Keep gaps from zero correlation integrals in their original rows."""
    window = as_integer(window, "window")
    if not 2 <= window <= len(x):
        raise ValueError("window must be between 2 and the number of samples")

    starts = np.arange(len(x) - window + 1)
    intervals = np.column_stack((starts, starts + window))
    correlations = np.full(len(starts), np.nan)
    slopes = np.full_like(correlations, np.nan)
    intercepts = np.full_like(correlations, np.nan)
    for i, stop in intervals:
        xs, ys = x[i:stop], y[i:stop]
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            continue
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        correlations[i] = np.corrcoef(xs, ys)[0, 1]
        slopes[i], intercepts[i] = np.polyfit(xs, ys, 1)
    return ScalingFit(slopes, intercepts, correlations, intervals)
