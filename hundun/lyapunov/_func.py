import numpy as np


def kaplan_yorke(exponents):
    """Compute the Kaplan–Yorke dimension from a complete real spectrum."""
    values = np.asarray(exponents)
    if values.ndim != 1 or not values.size or values.dtype.kind not in 'iuf':
        raise ValueError("Expected a nonempty vector of real exponents")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("Exponents cannot contain NaN or positive infinity")
    rates = np.sort(values.astype(float))[::-1]
    totals = np.cumsum(rates)
    negative = np.flatnonzero(totals < 0)
    if not negative.size:
        return float(len(rates))
    j = int(negative[0])
    if j == 0:
        return 0.0
    return float(j + totals[j - 1] / abs(rates[j]))


calc_lyapunov_dimension = kaplan_yorke
