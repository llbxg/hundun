"""Synchronization measures for aligned samples."""

import numpy as np
from scipy.signal import hilbert

from ._validation import as_samples

__all__ = ['phase', 'phase_locking_value', 'synchronization_error']


def _aligned(x, y, *, dtype):
    x = as_samples(x, dtype=dtype)
    y = as_samples(y, dtype=dtype)
    if x.shape != y.shape:
        raise ValueError("Samples must have matching shapes")
    return x, y


def phase(x, y=None, *, dtype=np.float64):
    r"""Return the unwrapped phase of an oscillation in radians.

    With one signal, subtract the sample mean and form the analytic
    signal using the Hilbert transform :math:`\mathcal{H}`:

    .. math::

        \tilde{x}_n = x_n - \bar{x}, \qquad
        z_n = \tilde{x}_n + \mathrm{i}\,\mathcal{H}[\tilde{x}]_n.

    With two coordinates, use :math:`z_n=x_n+\mathrm{i}y_n` directly.
    This gives the geometric angle about the origin without centering.
    In either case, unwrap the sequence of angles along the time axis:

    .. math::

        \phi = \operatorname{unwrap}\left(
            \operatorname{atan2}(\Im z, \Re z)\right).

    Parameters
    ----------
    x : array_like of shape (N,)
        Real signal or first coordinate. For the Hilbert method use
        evenly spaced samples of a single oscillatory mode. Estimates
        near the ends of the recording may be distorted.
    y : array_like of shape (N,), optional
        Second coordinate sampled at the same times as x.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision used for the input samples and computation.

    Returns
    -------
    numpy.ndarray of shape (N,)
        Phase in radians. Sample fast enough that the phase advances
        by less than half a turn between successive samples.

    Raises
    ------
    ValueError
        If a single signal is constant or the amplitude is zero at
        any sample. Phase estimates are unreliable near zero amplitude.

    Examples
    --------
    Follow a unit circle across the angle discontinuity at π.

    >>> import numpy as np
    >>> import hundun as hd
    >>> phi = hd.phase([1, 0, -1, 0], [0, 1, 0, -1])
    >>> (phi / np.pi).tolist()
    [0.0, 0.5, 1.0, 1.5]
    """
    if y is None:
        x = as_samples(x, dtype=dtype)
    else:
        x, y = _aligned(x, y, dtype=dtype)
    if x.ndim != 1:
        raise ValueError("Phase requires one-dimensional signals")

    if y is None:
        if np.all(x == x[0]):
            raise ValueError("A constant signal has no oscillatory phase")
        analytic = hilbert(x - x.mean())
        x, y = analytic.real, analytic.imag
    if np.any((x == 0) & (y == 0)):
        raise ValueError("Phase is undefined at zero amplitude")
    return np.unwrap(np.arctan2(y, x)).astype(x.dtype, copy=False)


def phase_locking_value(phi1, phi2, *, dtype=np.float64):
    r"""Measure 1:1 phase locking over an aligned recording.

    .. math::

        \mathrm{PLV} = \left|\frac{1}{N}\sum_{n=0}^{N-1}
        \exp\left(\mathrm{i}(\phi_{1,n}-\phi_{2,n})\right)\right|.

    Parameters
    ----------
    phi1, phi2 : array_like of shape (N,)
        Real phases in radians sampled at the same times. Wrapped and
        unwrapped phases give the same PLV.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision used for the input samples and computation.

    Returns
    -------
    float
        Magnitude of the mean unit phasor, between zero and one.
        A constant phase offset gives one. Opposite offsets can cancel.

    Examples
    --------
    A constant half-turn offset gives perfect phase locking.

    >>> import numpy as np
    >>> import hundun as hd
    >>> phi = np.arange(4) * np.pi / 2
    >>> hd.phase_locking_value(phi, phi + np.pi)
    1.0
    """
    a, b = _aligned(phi1, phi2, dtype=dtype)
    if a.ndim != 1:
        raise ValueError("Phase locking requires one-dimensional phases")
    return min(float(abs(np.mean(np.exp(1j * (a - b))))), 1.0)


def synchronization_error(x, y, *, dtype=np.float64):
    r"""Measure the state difference at each sample.

    .. math::

        e_n = \|\mathbf{x}_n-\mathbf{y}_n\|_2
            = \sqrt{\sum_{q=0}^{D-1}(x_{n,q}-y_{n,q})^2}.

    Parameters
    ----------
    x, y : array_like of shape (N, D) or (N,)
        Real trajectories of identical shape with matching sample times,
        coordinate order and units.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision used for the input samples and computation.

    Returns
    -------
    numpy.ndarray of shape (N,)
        Euclidean distance at each time. For scalar signals this is
        the absolute difference. Use all state components to assess
        complete synchronization.

    Examples
    --------
    Two oscillators can have equal phase and different amplitudes.

    >>> import hundun as hd
    >>> hd.synchronization_error([[1, 0], [0, 1]], [[2, 0], [0, 2]]).tolist()
    [1.0, 1.0]
    """
    a, b = _aligned(x, y, dtype=dtype)
    return np.abs(a - b) if a.ndim == 1 else np.linalg.norm(a - b, axis=1)
