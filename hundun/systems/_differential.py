import numpy as _np

from ._systems import DynamicalSystems as _DynamicalSystems
from ._solver import RK4Classical as _RK4Classical


class Differential(_DynamicalSystems):
    """Continuous system with a configurable integration step.

    The default step size is 0.01. Set ``h`` at construction or assign
    ``model.h`` between steps. Pass ``h`` to ``solve`` for a single step.
    The default solver is ``RK4Classical``. Custom solvers must
    advance by the requested step size and expose it as ``solver.h``.
    """

    _default_h = 0.01
    _fixed_step = False

    def _solve(self, t, u, *, h, solver=_RK4Classical, f=None, **params):
        sol = solver(f or self, h=h, **params)
        next_u = sol(t, _np.array(u))
        if sol.h != h:
            raise ValueError("The solver must use the requested step size h")
        return next_u
