"""Wayland translation error for scalar and multivariate time series."""

from random import sample as _sample

import numpy as _np

from ._embedding import _delay_vectors, _lagged_pair
from ._neighbors import knn as _knn
from .._validation import as_integer, as_samples, as_timeseries
from ..utils import Drawing as _Drawing


def wayland(u_seq, K=4, tau=5, Q=10, M=51, D_max=10, reshapemode=True,
            *, theiler=0, dtype=_np.float64):
    """Return only the translation error curve at unit embedding delay."""
    _, scores = est_dimension_w_wayland(
        u_seq, T=1, D_max=D_max, tau=tau, K=K, Q=Q, M=M,
        reshape=reshapemode, plot=False, theiler=theiler, dtype=dtype)
    return scores


def _translation_score(points, tau, k, trials, count, window):
    current, future = _lagged_pair(points, tau)
    draws = [_sample(range(len(current)), count) for _ in range(trials)]

    # Search once per distinct reference, preserving the original trial groups.
    rows, inverse = _np.unique(_np.ravel(draws), return_inverse=True)
    _, neighbors = _knn(current, k=k, theiler=window, query_indices=rows,
                        dtype=points.dtype)
    groups = _np.column_stack((rows, neighbors))
    vectors = future[groups] - current[groups]
    mean = vectors.mean(axis=1)
    scale = _np.linalg.norm(mean, axis=1)
    deviations = _np.linalg.norm(vectors - mean[:, None, :], axis=2)
    errors = _np.full_like(scale, _np.nan)
    _np.divide(deviations.mean(axis=1), scale, out=errors, where=scale > 0)

    by_trial = errors[inverse].reshape(trials, count)
    if _np.isnan(by_trial).all(axis=1).any():
        return _np.nan
    return _np.nanmedian(by_trial, axis=1).mean()


def est_dimension_w_wayland(u_seq, T, D_max=10,
                            tau=5, K=4, Q=10, M=51,
                            reshape=True,
                            plot=True, path_save_plot=None,
                            *, theiler=0, dtype=_np.float64):
    """Find the dimension minimizing the average trial median error.

    Parameters
    ----------
    u_seq : array_like of shape (N,) or (N, P)
        Real observations in time order.
    T : int
        Positive embedding delay in samples.
    D_max : int, default=10
        Largest embedding dimension to test, starting at one.
    tau : int, default=5
        Positive displacement horizon in original samples, independent of T.
    K : int, default=4
        Number of Euclidean neighbors in addition to the reference.
    Q : int, default=10
        Number of trials per dimension.
    M : int, default=51
        Distinct reference rows sampled per trial using Python's random module.
    reshape : bool, default=True
        Accept vectors as single-column series. False requires a matrix.
    plot : bool, default=True
        Display the translation error curve.
    path_save_plot : path-like, optional
        Save the plot before displaying it.
    theiler : int, default=0
        Exclude neighbors within this many rows of the reference.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of samples and scores.

    Returns
    -------
    dimension : int or None
        First dimension with the smallest finite score, or None if no
        dimension has a finite score.
    scores : numpy.ndarray of shape (D_max,)
        Mean of trial medians per dimension. Zero mean displacement gives
        an undefined local error. Omit these errors from the median and
        report NaN for a dimension if any trial has no defined errors.
    """
    if reshape:
        samples = as_timeseries(u_seq, dtype=dtype)
    else:
        samples = as_samples(u_seq, dtype=dtype)
        if samples.ndim != 2:
            raise ValueError("Expected shape (N, D) when reshape=False")

    T = as_integer(T, "T")
    D_max = as_integer(D_max, "D_max")
    tau = as_integer(tau, "tau")
    K = as_integer(K, "K")
    Q = as_integer(Q, "Q")
    M = as_integer(M, "M")
    theiler = as_integer(theiler, "theiler")
    if min(T, D_max, tau, K, Q, M) < 1 or theiler < 0:
        raise ValueError("Require positive counts and delays and theiler >= 0")

    # Every possible draw must have a future value and enough neighbors.
    available = len(samples) - (D_max - 1) * T - tau
    if available < M:
        raise ValueError("Too few reference rows with future observations")
    if available < K + 2 * theiler + 1:
        raise ValueError("Too few neighbors outside the Theiler window")

    scores = _np.empty(D_max, dtype=samples.dtype)
    for dim in range(1, D_max + 1):
        vectors = _delay_vectors(samples, T, dim)
        points = vectors.reshape(len(vectors), -1)
        scores[dim - 1] = _translation_score(points, tau, K, Q, M, theiler)

    valid = _np.flatnonzero(_np.isfinite(scores))
    dimension = None
    if valid.size:
        dimension = int(valid[scores[valid].argmin()]) + 1

    if plot:
        d = _Drawing()
        axis = d[0, 0]
        axis.plot(range(1, D_max + 1), scores, marker='.', markersize=5,
                  color='tab:blue', zorder=5)
        if dimension is not None:
            axis.scatter(dimension, scores[dimension - 1],
                         s=70, color='red', zorder=10)
            if scores[dimension - 1] > 0:
                axis.set_yscale('log')
        axis.set_axis_label('Dimension', r'\mathrm{Mean~median}~E_{trans}')
        if path_save_plot is not None:
            d.save(path_save_plot)
        d.show()
        d.close()

    return dimension, scores


if __name__ == '__main__':
    from ..models.odes import Lorenz

    u_seq = Lorenz.get_u_seq(5000)[::5, 0]

    est_dimension_w_wayland(u_seq, T=1)
