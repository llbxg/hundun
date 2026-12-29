"""Recurrence matrices, pixel values and visualization."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

from .._validation import as_timeseries
from ..utils._draw import Drawing

__all__ = ['matrix', 'image', 'show']


def _near(X, radius, theta, dtype):
    if radius is not None and theta is not None:
        raise ValueError("Specify either radius or theta")
    if radius is None and theta is None:
        theta = 0.5
    name = "theta" if radius is None else "radius"
    limit = np.asarray(theta if radius is None else radius)
    if limit.ndim or limit.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real scalar")
    if not np.isfinite(limit) or limit < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if radius is None and limit > 1:
        raise ValueError("theta must be between zero and one")

    distances = pdist(as_timeseries(X, dtype=dtype))
    if radius is None:
        maximum = distances.max(initial=0)
        if maximum:
            distances /= maximum
    return distances <= limit


def matrix(X, radius=None, *, theta=None, dtype=np.float64):
    """Return a symmetric boolean recurrence matrix with a true diagonal.

    Use an absolute Euclidean radius or a relative threshold theta in
    [0, 1]. With neither specified, theta defaults to 0.5. Equality counts
    as recurrence. Input samples use dtype and distances use float64.
    """
    result = squareform(_near(X, radius, theta, dtype))
    np.fill_diagonal(result, True)
    return result


def _rule_image(points, rule, args, kwargs, dtype):
    if len(points) == 1:
        return np.zeros((1, 1), dtype=dtype)
    distances = pdist(points)
    pixels = np.asarray(rule(distances, *args, **kwargs), dtype=dtype)
    return squareform(np.broadcast_to(pixels, distances.shape))


def image(X, radius=None, *, theta=None, rule=None, dtype=np.float64,
          **rule_kwargs):
    """Return pixel values without drawing. The diagonal is zero.

    Use the same thresholds as matrix. Nearby pairs give 0 and distant
    pairs give 255. A custom rule replaces thresholding and receives the
    condensed distances and extra keywords. The input and image use dtype.
    """
    if rule is not None:
        if radius is not None or theta is not None:
            raise ValueError("Use a custom rule without radius or theta")
        if not callable(rule):
            raise TypeError("rule must be callable")
        points = as_timeseries(X, dtype=dtype)
        return _rule_image(points, rule, (), rule_kwargs, points.dtype)
    if rule_kwargs:
        raise TypeError("Extra keyword arguments require a custom rule")
    far = ~_near(X, radius, theta, dtype)
    return squareform(np.multiply(far, 255, dtype=dtype))


def _display(pixels, cmap, colorbar, path_save_plot):
    drawing = Drawing()
    try:
        im = drawing[0, 0].imshow(pixels, origin='lower', cmap=cmap)
        if colorbar:
            drawing.fig.colorbar(im)
        if path_save_plot is not None:
            drawing.save(path_save_plot)
        drawing.show()
    finally:
        plt.close(drawing.fig)
    return pixels


def show(X, radius=None, *, theta=None, rule=None, dtype=np.float64,
         cmap="gray", colorbar=False, path_save_plot=None, **rule_kwargs):
    """Display and return the image, optionally saving it before display.

    Choose a Matplotlib color map with cmap and add a scale with
    colorbar=True. Thresholds and custom rules work as in image.
    """
    pixels = image(X, radius, theta=theta, rule=rule, dtype=dtype,
                   **rule_kwargs)
    return _display(pixels, cmap, colorbar, path_save_plot)


# Existing entry points retain their positional arguments and rule keywords.
def recurrence_matrix(X, radius, *, dtype=np.float64):
    """Return a boolean matrix of pairs within an absolute Euclidean radius."""
    if radius is None:
        raise TypeError("radius must be a real scalar")
    return matrix(X, radius, dtype=dtype)


def simple_threshold(ds, theta=0.5):
    """Map relative distances to near and far pixel values."""
    if (d_max := np.max(ds)) != 0:
        return (ds / d_max > theta) * 255
    return ds


def calc_recurrence_plot(u_seq, rule=simple_threshold, *params, **kargs):
    """Build a square recurrence image from a point sequence."""
    return _rule_image(as_timeseries(u_seq), rule, params, kargs, np.float64)


def show_recurrence_plot(u_seq, rule=simple_threshold, cmap=False,
                         path_save_plot=None, *params, **kargs):
    """Show a recurrence image and return its pixel values."""
    pixels = calc_recurrence_plot(u_seq, rule, *params, **kargs)
    return _display(pixels, None, cmap, path_save_plot)
