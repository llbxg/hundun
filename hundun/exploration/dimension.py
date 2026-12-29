"""Estimate an embedding dimension and return the diagnostic curves."""

from ._fnn import est_dimension_w_fnn as fnn
from ._afn import est_dimension_w_afn as afn
from ._wayland import est_dimension_w_wayland as wayland

__all__ = ['fnn', 'afn', 'wayland']
