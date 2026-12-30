import numpy as _np

from ._systems import DynamicalSystems as _DynamicalSystems
from ._solver import RK4Classical as _RK4Classical


class Differential(_DynamicalSystems):
    r"""Base class for continuous systems of ordinary differential equations.

    Given an initial state, the trajectory satisfies

    .. math::

        \frac{d\mathbf{u}}{dt} = f(t, \mathbf{u}(t)),
        \qquad \mathbf{u}(t_0) = \mathbf{u}_0.

    The solver uses the vector field :math:`f` to approximate the state
    at the next time. For step size :math:`h` and numerical update
    :math:`\Phi_h`,

    .. math::

        t_{n+1} &= t_n + h, \\
        \mathbf{u}_{n+1} &= \Phi_h(t_n, \mathbf{u}_n)
            \approx \mathbf{u}(t_{n+1}).

    Parameters
    ----------
    t : float, default=0
        Initial time.
    u : array_like, optional
        Initial state. Defaults to the zero vector.
    h : float, default=0.01
        Integration step size.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    **params
        Parameters of the vector field.

    Notes
    -----
    Implement ``parameter`` to set ``self.dim`` and the model parameters.
    Implement ``equation(t, u)`` to return the time derivative at the
    supplied time and state. The solver may evaluate it at several
    intermediate points within one step.

    Set ``h`` at construction or assign
    ``model.h`` between steps. Pass ``h`` to ``solve`` for a single step.
    The default solver is ``RK4Classical``. Custom solvers must
    advance by the requested step size and expose it as ``solver.h``.

    Examples
    --------
    Evaluate the Lorenz vector field at the initial state, then take
    one step and inspect the new state.

    >>> from hundun.models.odes import Lorenz
    >>> model = Lorenz(u=[1, 1, 1])
    >>> model(model.t, model.u).round(4).tolist()
    [0.0, 26.0, -1.6667]
    >>> t, u = model.solve(*model.internal_state)
    >>> t, u.round(4).tolist()
    (0.01, [1.0126, 1.2599, 0.9849])
    """

    _default_h = 0.01
    _fixed_step = False

    def _solve(self, t, u, *, h, solver=_RK4Classical, f=None, **params):
        sol = solver(f or self, h=h, **params)
        next_u = sol(t, _np.array(u))
        if sol.h != h:
            raise ValueError("The solver must use the requested step size h")
        return next_u
