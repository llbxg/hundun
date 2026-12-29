"""
% Using any of these subpackages requires an explicit import.
models.maps
models.odes
utils
"""
from .systems import *  # noqa:
from .systems import CoupledSystem, DiffusiveCoupling
from .synchronization import phase, phase_locking_value, synchronization_error
from .exploration import *  # noqa:
from .exploration import (box_counts, count_pairs, embedding, knn, lagged_pair,
                          recurrence_matrix, scaling_fit)
from .lyapunov import calc_les, calc_lyapunov_dimension
from .utils._draw import Drawing

__version__ = "0.1.39"

__all__ = ['__version__', 'embedding', 'knn', 'lagged_pair',
           'recurrence_matrix', 'count_pairs', 'box_counts', 'calc_les',
           'scaling_fit', 'calc_lyapunov_dimension',
           'Drawing', 'CoupledSystem', 'DiffusiveCoupling', 'phase',
           'phase_locking_value', 'synchronization_error']
