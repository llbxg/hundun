"""Synchronization measures for aligned samples."""

import numpy as np
from scipy.signal import hilbert


def _samples(values, ndim=(1,)):
    x = np.asarray(values)
    if x.dtype.kind not in "iuf":
        raise TypeError("Expected real samples")
    if x.ndim not in ndim or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite samples with valid dimensions")
    return x.astype(np.result_type(x.dtype, np.float32), copy=False)


def _aligned(x, y, ndim=(1,)):
    x, y = _samples(x, ndim), _samples(y, ndim)
    if x.shape != y.shape:
        raise ValueError("Samples must have matching shapes")
    return x, y


def phase(x, y=None):
    """Return unwrapped phase in radians for a real 1D signal.

    With x alone, use the analytic signal of the mean-centered series.
    Use evenly spaced samples of a single oscillatory mode and allow for
    edge effects. With x and y, measure the angle about the origin in
    the (x, y) plane. Phase is unreliable near zero amplitude.
    """
    if y is None:
        x = _samples(x)
        if np.all(x == x[0]):
            raise ValueError("A constant signal has no oscillatory phase")
        analytic = hilbert(x - x.mean())
        x, y = analytic.real, analytic.imag
    else:
        x, y = _aligned(x, y)
    if np.any((x == 0) & (y == 0)):
        raise ValueError("Phase is undefined at zero amplitude")
    return np.unwrap(np.arctan2(y, x))


def phase_locking_value(phi1, phi2):
    """Return the 1:1 phase locking value for aligned 1D phases in radians.

    The magnitude of the mean unit phasor of the phase difference ranges
    from zero to one. A constant phase offset gives one.
    """
    a, b = _aligned(phi1, phi2)
    return min(float(abs(np.mean(np.exp(1j * (a - b))))), 1.0)


def synchronization_error(x, y):
    """Return the Euclidean distance at each sample for complete synchrony.

    Both trajectories must have shape (N, D) or both have shape (N,).
    Scalar signals give the absolute difference at each sample.
    """
    a, b = _aligned(x, y, (1, 2))
    return np.abs(a - b) if a.ndim == 1 else np.linalg.norm(a - b, axis=1)
