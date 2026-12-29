"""Local linear fits on consecutive log scales."""

import numpy as np

from .._validation import as_integer


def scaling_fits(x, y, window):
    """Return correlations and slopes indexed by the window's first row."""
    window = as_integer(window, "batch_ave")
    if not 2 <= window <= len(x):
        raise ValueError("batch_ave must span 2 or more available scales")

    correlations = np.full(len(x) - window + 1, np.nan)
    slopes = np.full_like(correlations, np.nan)
    for i in range(len(slopes)):
        xs, ys = x[i:i + window], y[i:i + window]
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            continue
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        correlations[i] = np.corrcoef(xs, ys)[0, 1]
        slopes[i] = np.polyfit(xs, ys, 1)[0]
    return correlations, slopes
