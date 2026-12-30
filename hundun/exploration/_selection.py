"""Select the first matching sample without conflating zero and missing."""

import numpy as np
from scipy.signal import argrelmin


def _first_match(mask, *, offset=0):
    indices = np.flatnonzero(mask)
    return int(indices[0]) + offset if indices.size else None


def _first_minimum(values, *, offset=0):
    indices = argrelmin(values)[0]
    return int(indices[0]) + offset if indices.size else None
