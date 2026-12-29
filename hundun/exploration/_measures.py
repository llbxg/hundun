"""Occupancy and distance measures for generalized dimensions."""

import numpy as np
from scipy.spatial.distance import cdist, pdist


def box_counts(points, epsilon):
    """Count occupied half-open boxes relative to the coordinate minima."""
    cells = np.floor((points - points.min(axis=0)) / epsilon)
    return np.unique(cells, axis=0, return_counts=True)[1]


def correlation_integrals(points, radii, *, block_size=1024):
    """Compute 2/N² times the number of unordered pairs strictly inside r."""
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
        accumulate(pdist(block))
        for j in range(0, i, block_size):
            accumulate(cdist(block, points[j:j + block_size]).ravel())

    result = np.empty(len(radii))
    result[order] = 2.0 * bins[:-1].cumsum() / n**2
    return result
