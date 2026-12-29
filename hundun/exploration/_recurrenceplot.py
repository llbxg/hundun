import numpy as _np
from scipy.spatial.distance import pdist, squareform

from .._validation import as_timeseries
from ..utils._draw import Drawing as _Drawing


def recurrence_matrix(X, radius, *, dtype=_np.float64):
    """Return a boolean matrix of pairs within an absolute Euclidean radius.

    Accept a scalar series or one point per row. The diagonal is True.
    At radius zero only identical states recur. The input precision
    defaults to float64. SciPy computes distances in double precision.
    """
    points = as_timeseries(X, dtype=dtype)
    radius = _np.asarray(radius)
    if radius.ndim or radius.dtype.kind not in "iuf":
        raise TypeError("radius must be a real scalar")
    if not _np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    matrix = squareform(pdist(points) <= radius)
    _np.fill_diagonal(matrix, True)
    return matrix


def simple_threshold(ds, theta=0.5):
    """Map relative distances to near and far pixel values."""
    if (d_max := _np.max(ds)) != 0:
        pv = (ds/d_max > theta)*255
        return pv
    return ds


def calc_recurrence_plot(u_seq, rule=simple_threshold, *params, **kargs):
    """Build a square recurrence image from a point sequence."""
    points = as_timeseries(u_seq)
    if len(points) == 1:
        return _np.zeros((1, 1))
    distances = pdist(points)
    pixels = _np.asarray(rule(distances, *params, **kargs), dtype=float)
    return squareform(_np.broadcast_to(pixels, distances.shape))


def show_recurrence_plot(u_seq, rule=simple_threshold, cmap=False,
                         path_save_plot=None,
                         *params, **kargs):
    """Show a recurrence image and return its pixel values."""
    rp = calc_recurrence_plot(u_seq, rule, *params, **kargs)

    d = _Drawing()
    im = d[0, 0].imshow(rp, origin='lower')
    if cmap:
        d.fig.colorbar(im)

    if path_save_plot is not None:
        d.save(path_save_plot)

    d.show()
    d.close()

    return rp
