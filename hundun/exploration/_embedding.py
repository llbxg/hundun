"""Forward delay coordinates for scalar and multivariate time series."""

import numpy as np

from .._validation import as_timeseries


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _delay_vectors(samples, T, D, *, delays=None):
    """Insert the delay axis after time in already validated samples."""
    if delays is None:
        if T is None or D is None:
            raise ValueError("Specify both T and D or supply delays")
        step = _integer(T, "T")
        dimension = _integer(D, "D")
        if step < 1 or dimension < 1:
            raise ValueError("T and D must be positive")
        offsets = range(0, step * dimension, step)
    else:
        if T is not None or D is not None:
            raise ValueError("Use delays without T or D")
        offsets = tuple(_integer(d, "Delay") for d in delays)
        if not offsets or offsets[0] < 0:
            raise ValueError("Expected at least one nonnegative delay")
        if any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Delays must be strictly increasing")

    count = len(samples) - offsets[-1]
    if count <= 0:
        raise ValueError("Largest delay must be smaller than the sample count")
    return np.stack([samples[d:d + count] for d in offsets], axis=1)


def embedding(u_seq, T=None, D=None, *, delays=None, dtype=np.float64):
    r"""Build forward delay vectors at uniform or explicit offsets.

    For offsets :math:`d_0 < \cdots < d_{D-1}`, row :math:`i` contains

    .. math::

        E_i = (x_{i+d_0}, \ldots, x_{i+d_{D-1}}), \qquad M=N-d_{D-1}.

    Parameters
    ----------
    u_seq : array_like of shape (N,) or (N, P)
        Finite real samples in time order.
    T : int, optional
        Positive lag in samples. Supply together with D.
    D : int, optional
        Positive number of coordinates. Uniform offsets are
        :math:`0,T,\ldots,(D-1)T`.
    delays : sequence of int, optional
        Strictly increasing nonnegative offsets in samples, each less
        than N. Use instead of T and D. Include zero for the current sample.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the returned coordinates.

    Returns
    -------
    numpy.ndarray
        Independent array of shape (M, D) for a single variable or
        (M, D, P) for P > 1. Explicit offsets set D to their count.

    Examples
    --------
    >>> import numpy as np
    >>> from hundun.exploration import embedding
    >>> x = np.arange(6)
    >>> embedding(x, T=2, D=3).tolist()
    [[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]
    >>> embedding(x, delays=[0, 1, 4]).tolist()
    [[0.0, 1.0, 4.0], [1.0, 2.0, 5.0]]
    >>> embedding(np.arange(12).reshape(6, 2), T=2, D=3).shape
    (2, 3, 2)
    """
    samples = as_timeseries(u_seq, dtype=dtype)
    if samples.shape[1] == 1:
        samples = samples[:, 0]
    return _delay_vectors(samples, T, D, delays=delays)
