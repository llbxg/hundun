"""Shared input validation for time series analysis."""

import numpy as np


def as_integer(value, name):
    """Accept Python and NumPy integers without coercing floats or bools."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def as_samples(x, *, dtype=np.float64):
    """Return finite real samples with the original vector or matrix shape.

    Use float64 by default, even for float32 input. The result can share
    memory with the input when the requested precision already matches.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be numpy.float32 or numpy.float64")

    samples = np.asarray(x)
    if samples.ndim not in (1, 2) or not samples.size:
        raise ValueError("Expected nonempty samples of shape (N,) or (N, D)")
    if samples.dtype.kind not in "iuf":
        raise TypeError("Samples must contain real numbers")

    # Check after casting so overflow in the requested precision is caught.
    with np.errstate(over="ignore"):
        samples = samples.astype(dtype, copy=False)
    if not np.isfinite(samples).all():
        raise ValueError("Samples must be finite in the requested precision")
    return samples


def as_timeseries(x, *, dtype=np.float64):
    """Return validated samples as (time, variable), including scalar series."""
    samples = as_samples(x, dtype=dtype)
    if samples.ndim == 1:
        return samples[:, None]
    return samples
