from ._systems import DynamicalSystems as _DynamicalSystems


class Difference(_DynamicalSystems):
    r"""Base class for discrete dynamical systems.

    Each call to :meth:`~hundun.systems.DynamicalSystems.solve` applies
    the map once at the current time and then advances the clock.

    .. math::

        \mathbf{u}_{n+1} = f(t_n, \mathbf{u}_n),
        \qquad t_{n+1} = t_n + 1.

    For an autonomous map such as :class:`~hundun.models.maps.Henon`,
    :math:`f` depends only on the state, so the update reduces to
    :math:`\mathbf{u}_{n+1} = f(\mathbf{u}_n)`.

    Here ``t`` counts iterations. Each step advances the index
    by one, including steps in the transient. To express a sampling
    interval in physical units, scale the recorded indices separately.

    Parameters
    ----------
    t : int, optional
        Initial iteration index. Defaults to zero.
    u : array_like, optional
        Initial state. Defaults to the zero vector.
    h : int, optional
        Fixed at 1. Other values raise ValueError.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    **params
        Parameters of the map.

    Notes
    -----
    To define a map, implement ``parameter`` to set ``self.dim`` and any
    model parameters. Implement ``equation(t, u)`` to return the next state.

    Examples
    --------
    Iterate the Hénon map twice starting at index 1.

    >>> import numpy as np
    >>> from hundun.models.maps import Henon
    >>> model = Henon(t=1, u=np.array([0.5, 0.25]))
    >>> indices, states = model.solve_n_times(2)
    >>> indices.tolist()
    [2, 3]
    >>> states.round(3).tolist()
    [[0.9, 0.15], [0.016, 0.27]]
    """

    _default_h = 1
    _fixed_step = True

    def _solve(self, t, u, *, h, **params):
        return self(t, u, **params)
