"""
% Using any of these subpackages requires an explicit import.
models.maps
models.odes
utils
"""
from .systems import *  # noqa:
from .systems import CoupledSystem, DiffusiveCoupling
from .synchronization import phase, phase_locking_value, synchronization_error
# Keep grouped modules under exploration and preserve direct imports.
from .exploration import (  # noqa: F401
    acf, bartlett, mutual_info, est_lag_w_acf, est_lag_w_mi,
    est_dimension_w_fnn, est_dimension_w_afn, est_dimension_w_wayland,
    calc_dimension_capacity, calc_dimension_information,
    calc_dimension_correlation, calc_recurrence_plot, show_recurrence_plot,
    simple_threshold,
)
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
