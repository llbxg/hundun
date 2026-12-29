"""Occupancy and distance measures for generalized dimensions."""

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .._validation import as_integer, as_timeseries


def box_counts(X, epsilon, *, dtype=np.float64):
    """Count samples in each occupied box of side length ``epsilon``.

    Pass a scalar series or one point per row. The grid starts at each
    coordinate minimum and uses the original units without rescaling.
    The width must be a finite positive scalar. Samples default to
    float64. Pass ``dtype=np.float32`` for single-precision input.

    Return a one-dimensional integer array in lexicographic order of
    box coordinates. Empty boxes are omitted.
    """
    points = as_timeseries(X, dtype=dtype)
    epsilon = np.asarray(epsilon)
    if epsilon.ndim or epsilon.dtype.kind not in "iuf":
        raise TypeError("epsilon must be a real scalar")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    return _box_counts(points, epsilon)


def _box_counts(points, epsilon):
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            cells = np.floor((points - points.min(axis=0)) / epsilon)
        except FloatingPointError as error:
            raise ValueError("Box coordinates exceed numeric range") from error
    return np.unique(cells, axis=0, return_counts=True)[1]


def correlation_integrals(points, radii, *, block_size=1024):
    """Compute 2/N² times the number of unordered pairs strictly inside r."""
    counts = _count_pairs(points, radii, 0, block_size)
    return 2.0 * counts / len(points)**2


def count_pairs(X, radii, *, theiler=0, dtype=np.float64):
    """Count unordered pairs strictly inside each Euclidean radius.

    X contains scalar samples or one point per row. Supply a nonempty
    vector of finite, nonnegative radii. The integer result follows the
    input order, including repeated radii. Theiler exclusion keeps only
    pairs whose row indices differ by more than ``theiler``.
    Input samples use ``dtype``. Distances use double precision.
    """
    points = as_timeseries(X, dtype=dtype)
    window = as_integer(theiler, "theiler")
    if window < 0:
        raise ValueError("theiler must be nonnegative")
    radii = np.asarray(radii)
    if radii.ndim != 1 or not radii.size:
        raise ValueError("radii must be a nonempty vector")
    if radii.dtype.kind not in "iuf":
        raise TypeError("radii must contain real numbers")
    if not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("radii must be finite and nonnegative")
    return _count_pairs(points, radii, window, 1024)


def _count_pairs(points, radii, window, block_size):
    order = np.argsort(radii)
    sorted_radii = np.asarray(radii)[order]
    bins = np.zeros(len(radii) + 1, dtype=np.int64)

    def accumulate(distances):
        # Each pair starts contributing at the first strictly larger radius.
        first = np.searchsorted(sorted_radii, distances, side="right")
        bins[:] += np.bincount(first, minlength=len(bins))

    n = len(points)
    for i in range(0, n, block_size):
        block = points[i:i + block_size]
        if window == 0:
            accumulate(pdist(block))
        # At row i + a, the last eligible column is i + a - window - 1.
        stop = i if window == 0 else i + len(block) - window - 1
        for j in range(0, stop, block_size):
            distances = cdist(block, points[j:j + block_size])
            offset = i - j - window - 1
            if offset < distances.shape[1] - 1:
                mask = np.tri(*distances.shape, k=offset, dtype=bool)
                accumulate(distances[mask])
            else:
                accumulate(distances.ravel())

    result = np.empty(len(radii), dtype=np.int64)
    result[order] = bins[:-1].cumsum()
    return result
