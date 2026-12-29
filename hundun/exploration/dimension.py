"""Estimate an embedding dimension and return the diagnostic curves."""

from ._fnn import fnn
from ._afn import afn
from ._wayland import wayland

__all__ = ['fnn', 'afn', 'wayland']
