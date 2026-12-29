"""Spatial neighbors with temporal exclusion."""

import numpy as np
from scipy.spatial import cKDTree

from ._embedding import _delay_vectors
from .._validation import as_integer, as_timeseries


def _query_rows(query_indices, n):
    if query_indices is None:
        return np.arange(n, dtype=np.intp)
    rows = np.asarray(query_indices)
    if rows.ndim != 1 or not rows.size:
        raise ValueError("query_indices must be a nonempty vector")
    if rows.dtype.kind not in "iu":
        raise TypeError("query_indices must contain integers")
    if np.any(rows < 0) or np.any(rows >= n):
        raise ValueError("query_indices must be valid row indices")
    return rows.astype(np.intp, copy=False)


def knn(X, k=1, *, metric="euclidean", theiler=0, query_indices=None,
        dtype=np.float64):
    r"""Find the k nearest eligible rows for each query in a time series.

    A query at row :math:`i` can use row :math:`j` only when
    :math:`|i-j|>W`, where :math:`W` is the Theiler window. At zero
    only the query itself is excluded. Distinct rows with identical
    coordinates can be neighbors at distance zero.

    Parameters
    ----------
    X : array_like of shape (N,) or (N, D)
        Finite real samples with one point per row.
    k : int, default=1
        Positive number of neighbors per query.
    metric : {'euclidean', 'chebyshev'}, default='euclidean'
        Use the Euclidean norm or the maximum absolute coordinate difference.
    theiler : int, default=0
        Nonnegative exclusion radius in rows of X.
    query_indices : array_like of int, optional
        Query these rows in the given order, including repetitions.
        All rows remain candidates. By default query every row.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Input and output distance precision. The tree uses double precision
        internally.

    Returns
    -------
    distances, indices : numpy.ndarray
        Arrays of shape (number of queries, k), even for k=1. Neighbors
        are sorted by distance, then by ascending row index in X.

    Raises
    ------
    ValueError
        If any requested row has fewer than k eligible neighbors.

    Examples
    --------
    >>> from hundun import knn
    >>> d, j = knn([0, 1, 2, 3, 4], k=2, theiler=1, query_indices=[2])
    >>> d.tolist(), j.tolist()
    ([[2.0, 2.0]], [[0, 4]])
    """
    points = as_timeseries(X, dtype=dtype)
    n = len(points)
    k = as_integer(k, "k")
    window = as_integer(theiler, "theiler")
    if k < 1 or window < 0:
        raise ValueError("k must be positive and theiler nonnegative")
    if metric not in ("euclidean", "chebyshev"):
        raise ValueError("metric must be 'euclidean' or 'chebyshev'")
    p = 2 if metric == "euclidean" else np.inf
    rows = _query_rows(query_indices, n)
    if window >= n or k >= n:
        raise ValueError("Too few neighbors outside the Theiler window")
    excluded = 1 + np.minimum(rows, window) + np.minimum(n - 1 - rows, window)
    if np.any(n - excluded < k):
        raise ValueError("Too few neighbors outside the Theiler window")

    tree = cKDTree(points)
    distances = np.empty((len(rows), k), dtype=points.dtype)
    indices = np.empty((len(rows), k), dtype=np.intp)
    max_distance = np.finfo(points.dtype).max
    pending = np.arange(len(rows))
    width = min(n, k + 2)
    while pending.size:
        # Limit temporary storage even for long windows or many tied points.
        batch_size = max(1, 131072 // width)
        retry = []
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            queries = rows[batch]
            d, j = tree.query(points[queries], k=width, p=p)
            farthest = d[:, -1].copy()
            d[np.abs(j - queries[:, None]) <= window] = np.inf
            order = np.lexsort((j, d), axis=1)[:, :k]
            nearest = np.take_along_axis(d, order, axis=1)
            # A tie at the search boundary may hide a smaller row index.
            incomplete = (width < n) & (nearest[:, -1] >= farthest)
            if incomplete.any():
                retry.append(batch[incomplete])
                keep = ~incomplete
                batch, nearest = batch[keep], nearest[keep]
                j, order = j[keep], order[keep]
            if np.any(nearest[:, -1] > max_distance):
                raise ValueError("Neighbor distances exceed the numeric range")
            distances[batch] = nearest
            indices[batch] = np.take_along_axis(j, order, axis=1)
        if not retry:
            break
        pending = np.concatenate(retry)
        width = min(n, 2 * width)
    return distances, indices


def _neighbor_expansions(u_seq, T, D_max, *, metric, theiler, dtype,
                         extra=0):
    """Yield paired distances, coordinate changes and signal scale."""
    samples = as_timeseries(u_seq, dtype=dtype)
    if samples.shape[1] != 1:
        raise ValueError("Expected a single variable for neighbor expansion")
    x = samples[:, 0]
    step = as_integer(T, "T")
    limit = as_integer(D_max, "D_max")
    window = as_integer(theiler, "theiler")
    if step < 1 or limit < 1 or window < 0:
        raise ValueError("Require T > 0, D_max > 0 and theiler >= 0")

    # AFN compares successive means, so it needs one extra expansion.
    last = limit + extra
    if len(x) - last * step < 2 * window + 2:
        raise ValueError("Too few delay vectors outside the Theiler window")
    if np.all(x == x[0]):
        raise ValueError("Neighbor expansion requires a nonconstant signal")
    scale = x.std(dtype=np.float64)

    for m in range(1, last + 1):
        full = _delay_vectors(x, step, m + 1)
        distances, indices = knn(full[:, :-1], metric=metric, theiler=window,
                                 dtype=x.dtype)
        r = distances[:, 0]
        added = full[:, -1]
        delta = np.abs(added - added[indices[:, 0]])
        if metric == "euclidean":
            extended = np.hypot(r, delta)
        else:
            extended = np.maximum(r, delta)
        yield r, extended, delta, scale
