from typing import NamedTuple as _NamedTuple

import numpy as _np

from .._validation import as_integer, as_timeseries
from ..utils import Drawing as _Drawing
from ._measures import _box_counts, correlation_integrals
from ._scaling import _scaling_fit


class _DimensionResult(_NamedTuple):
    dimension: float  # 次元
    idx_dimension: int  # 最も相関係数が高かった時のインデックス

    min_correlation: float
    correlations: _np.ndarray  # 相関係数
    slopes: _np.ndarray  # 1次関数によるフィッテイング時の傾き
    log_frac_1_eps: _np.ndarray
    log_Ns: _np.ndarray
    dimensions: _np.ndarray  # 定義に沿った容量次元


def _box_measure(points, epsilon, q):
    counts = _box_counts(points, epsilon)
    if q == 0:
        return _np.log(len(counts))
    probabilities = counts / len(points)
    return -_np.sum(probabilities * _np.log2(probabilities))


def _estimate(u_seq, q, depsilon, base, loop, min_correlation, scale_down,
              batch_ave, plot, path_save_plot, dtype):
    points = as_timeseries(u_seq, dtype=dtype)
    loop = as_integer(loop, "loop")
    batch_ave = as_integer(batch_ave, "batch_ave")
    if loop < 1 or not 2 <= batch_ave <= loop + 1:
        raise ValueError("batch_ave must be between 2 and loop + 1")
    if not _np.isfinite(depsilon) or depsilon <= 0:
        raise ValueError("depsilon must be finite and positive")
    if not _np.isfinite(base):
        raise ValueError("base must be finite")
    if scale_down:
        extent = _np.ptp(points, axis=0).max()
        if extent == 0:
            raise ValueError("scale_down requires a positive coordinate range")
        points = points / extent

    x = base - _np.arange(loop, -1, -1, dtype=float) * depsilon
    with _np.errstate(over="ignore", under="ignore"):
        scales = _np.exp(-x)
    if not _np.isfinite(scales).all() or _np.any(scales == 0):
        raise ValueError("Scales must be finite and positive")

    if q == 2:
        integrals = correlation_integrals(points, scales)
        y = _np.full_like(x, _np.nan)
        positive = integrals > 0
        y[positive] = -_np.log(integrals[positive])
    else:
        if q == 1:
            x = x / _np.log(2)
        y = _np.array([_box_measure(points, eps, q) for eps in scales])

    ratios = _np.full_like(x, _np.nan)
    _np.divide(y, x, out=ratios, where=x != 0)
    fit = _scaling_fit(x, y, batch_ave)
    correlations, slopes = fit.correlations, fit.slopes
    valid = correlations >= min_correlation
    idx = int(_np.argmax(_np.where(valid, correlations, -_np.inf)))
    if q == 2:
        dimension = slopes[valid].mean() if valid.any() else _np.nan
    else:
        dimension = ratios[idx:idx + batch_ave].mean()

    if plot:
        result = _DimensionResult(dimension, idx, min_correlation,
                                  correlations, slopes, x, y, ratios)
        _plot(result, batch_ave, path_save_plot, q)
    return float(dimension)


def calc_dimension_capacity(u_seq, depsilon=0.02, base=7, loop=250,
                            min_correlation=0.999, scale_down=True,
                            batch_ave=10, plot=True, path_save_plot=None,
                            *, dtype=_np.float64):
    """Estimate capacity dimension from occupied boxes."""
    return _estimate(u_seq, 0, depsilon, base, loop, min_correlation,
                     scale_down, batch_ave, plot, path_save_plot, dtype)


def calc_dimension_information(u_seq, depsilon=0.02, base=7, loop=250,
                               min_correlation=0.999, scale_down=True,
                               batch_ave=10, plot=True, path_save_plot=None,
                               *, dtype=_np.float64):
    """Estimate information dimension from box probabilities."""
    return _estimate(u_seq, 1, depsilon, base, loop, min_correlation,
                     scale_down, batch_ave, plot, path_save_plot, dtype)


def calc_dimension_correlation(u_seq, depsilon=0.02, base=7, loop=250,
                               min_correlation=0.999, scale_down=True,
                               batch_ave=10, plot=True, path_save_plot=None,
                               *, dtype=_np.float64):
    """Estimate correlation dimension from close point pairs."""
    return _estimate(u_seq, 2, depsilon, base, loop, min_correlation,
                     scale_down, batch_ave, plot, path_save_plot, dtype)


def _plot(result, batch, path_save_plot, q):
    color = {'b': 'tab:blue', 'o': 'tab:orange', 'g': 'tab:green'}
    label_vertical_list = [r'$\ln N(\epsilon)$', r'$H(\epsilon)$',
                           r'$- \ln C(\epsilon)$']
    label_eq_list = [
        r'$\frac{\ln {N(\epsilon)}}{\ln \frac{1}{\epsilon}}$',
        r'$\frac{ {H}}{\log_2 \frac{1}{\epsilon}}$',
        r'$\frac{-\ln {C(\epsilon)}}{\ln \frac{1}{\epsilon}}$']

    x = result.log_frac_1_eps
    log_Ns = result.log_Ns
    idx = result.idx_dimension
    a = result.dimension

    def poly(_x):
        b = log_Ns[idx] - a*x[idx]
        return _np.poly1d((a, b))(_x)

    slopes = result.slopes
    dimensions = result.dimensions
    correlations = result.correlations
    min_correlation = result.min_correlation

    x_lr = [x[0], x[-1]]
    y = poly(x_lr)

    s_batch = slice(idx, idx+batch)

    d = _Drawing(3, 2, number=True, figsize=(3.14*1.7*2, 3.14*2),
                 number_place=(0.96, 0.04), number_size=10)

    label_D = f'$D_{q}$'

    d[0, 0].scatter(x, log_Ns, s=3, color=color['b'])
    d[0, 0].scatter(x[s_batch], log_Ns[s_batch], s=3, color=color['o'])
    d[0, 0].plot(x_lr, y, color=color['o'], linewidth=0.5)

    if q != 2:
        d[1, 0].scatter(x, dimensions, s=3, color=color['b'],
                        label=label_eq_list[q])

    d[1, 0].scatter(x[:len(slopes)], slopes, s=3, color=color['g'],
                    label='slope')
    d[1, 0].axhline(a, color=color['o'], linewidth=0.5, linestyle='dashed')

    d[2, 0].scatter(x[:len(slopes)], correlations, s=3, color=color['b'])
    d[2, 0].scatter(x[idx], correlations[idx], color=color['o'])

    d[2, 0].axhline(1, color='black', linestyle='dashed', linewidth=0.5)
    d[2, 0].axhline(min_correlation, color='black', linestyle='dashed',
                    linewidth=0.5)

    d[0, 0].set_ylabel(label_vertical_list[q])
    d[1, 0].set_ylabel(label_D)
    d[1, 0].legend(loc='lower left')
    d[2, 0].set_ylim(min_correlation-(1-min_correlation)/10, 1.0001)
    if q != 1:
        d[2, 0].set_axis_label(r'\ln \frac{1}{\epsilon}', r'correlation')
    else:
        d[2, 0].set_axis_label(r'\log_2 \frac{1}{\epsilon}', r'correlation')
    for i in range(3):
        d[i, 0].set_xlim(min(x), max(x))

    start = max(0, idx - batch)
    stop = min(len(slopes), idx + 2 * batch)
    s = slice(start, stop)
    s2 = slice(start, stop + batch - 1)

    x_lr = [x[s2][0], x[s2][-1]]

    d[0, 1].scatter(x[s2], log_Ns[s2])
    d[0, 1].scatter(x[s_batch], log_Ns[s_batch])
    d[0, 1].plot(x_lr, poly(x_lr), color=color['o'])

    if q != 2:
        d[1, 1].scatter(x[s2], dimensions[s2], color=color['b'])
    d[1, 1].scatter(x[s], slopes[s], color='tab:green')
    d[1, 1].axhline(a, color=color['o'], linestyle='dashed')

    d[2, 1].scatter(x[s], correlations[s])
    d[2, 1].scatter(x[idx], correlations[idx])
    d[2, 1].axhline(1, color='black', linestyle='dashed')
    d[2, 1].axhline(min_correlation, color='black', linestyle='dashed')

    d[0, 1].set_ylabel(label_vertical_list[q])
    d[1, 1].set_ylabel(label_D)
    if q != 1:
        d[2, 1].set_axis_label(r'\ln \frac{1}{\epsilon}', r'correlation')
    else:
        d[2, 1].set_axis_label(r'\log_2 \frac{1}{\epsilon}', r'correlation')
    d[2, 1].set_ylim(min_correlation-(1-min_correlation), 1.0001)
    for i in range(3):
        d[i, 1].set_xlim(min(x_lr), max(x_lr))

    if path_save_plot is not None:
        d.save(path_save_plot)

    d.show()
    d.close()
