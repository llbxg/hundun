"""Estimate an embedding dimension and return the diagnostic curves."""

from ._fnn import FNNResult, fnn
from ._afn import AFNResult, afn
from ._wayland import WaylandResult, wayland

__all__ = ['fnn', 'afn', 'wayland', 'FNNResult', 'AFNResult', 'WaylandResult']
