from functools import partial as _partial

import numpy as _np


def _prepare_stages(A):
    """Collect the coefficients and time offset for each explicit stage."""
    stages = []
    for s, row in enumerate(A[1:], start=1):
        coefficients = row[:s]
        stages.append((s, coefficients, float(sum(coefficients))))
    return tuple(stages)


class Solver(object):
    """Explicit Runge-Kutta solver.

    Define A, B and n_stages on the subclass. Read-only coefficient
    matrices allow stage preparation at class definition time. Mutable
    tables are evaluated on each call so changes take effect immediately.
    Stage arrays use the input state precision. Integer inputs use float64.

    Parameters
    ----------
    f : callable
        Function ``f(t, u)`` returning the derivative of the state vector.
    h : float, default=0.01
        Integration step size.
    **params
        Keyword arguments passed to the derivative function.

    Attributes
    ----------
    order : int
        Theoretical order of convergence, specified by the method.
    n_stages : int
        Number of right-hand side evaluations per step. This can differ
        from the order of convergence.

    Examples
    --------
    Take one step of exponential growth from a one-element state vector.

    >>> import numpy as np
    >>> from hundun.systems import RK2Midpoint
    >>> step = RK2Midpoint(lambda t, u: u, h=0.1)
    >>> step(0, np.array([1.]))
    array([1.105])

    To advance a model and record its state, pass the solver class to
    the model's ``solve`` method.

    >>> from hundun.models.odes import Lorenz
    >>> model = Lorenz(u=[1, 2, 3])
    >>> state = model.solve(*model.internal_state, solver=RK2Midpoint)
    >>> state.t
    0.01
    """

    A = NotImplemented
    B = NotImplemented
    order = NotImplemented
    n_stages = NotImplemented

    _prepared_A = None
    _prepared_B = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if isinstance(cls.A, _np.ndarray) and not cls.A.flags.writeable:
            cls._prepared_A = cls.A
            cls._stages = _prepare_stages(cls.A)
            cls._stages32 = _prepare_stages(cls.A.astype(_np.float32))
        if isinstance(cls.B, _np.ndarray) and not cls.B.flags.writeable:
            cls._prepared_B = cls.B
            cls._weights32 = cls.B.astype(_np.float32)

    def __init__(self, f, *, h=0.01, **params):
        self.f, self.h = f, h
        self.params = params

    def __call__(self, t, u, **params):
        params = params or self.params
        # Preserve fractional derivatives from the first Runge-Kutta stage.
        if u.dtype.kind in "iu":
            u = u.astype(_np.float64)
        if self.A is not self._prepared_A or self.A.flags.writeable:
            K = _np.zeros((self.n_stages, u.shape[0]), dtype=u.dtype)
            return rk_step(self.f, t, u, self.A, self.B, K, self.h, **params)
        # Each stage reads only rows already written by earlier stages.
        K = _np.empty((self.n_stages, u.shape[0]), dtype=u.dtype)
        stages, weights = self._stages, self.B
        if u.dtype.char in "fF":
            stages = self._stages32
            if weights is self._prepared_B and not weights.flags.writeable:
                weights = self._weights32
            else:
                weights = _np.asarray(weights, dtype=_np.float32)
        return _step(self.f, t, u, stages, weights, K, self.h, params)

    def __repr__(self):
        f_name = getattr(self.f, "__name__", type(self.f).__name__)
        return f"{type(self).__name__}(f={f_name}, *, h={self.h})"


class RK4Classical(Solver):
    """Classical fourth-order Runge-Kutta method."""

    order = 4
    n_stages = 4
    A = _np.array([
        [0, 0, 0, 0],
        [1/2, 0, 0, 0],
        [0, 1/2, 0, 0],
        [0, 0, 1, 0]
    ])
    A.setflags(write=False)
    B = _np.array([1/6, 2/6, 2/6, 1/6])
    B.setflags(write=False)


class RK2Midpoint(Solver):
    """Second-order explicit midpoint method."""

    order = 2
    n_stages = 2
    A = _np.array([
        [0, 0],
        [1/2, 0]
    ])
    A.setflags(write=False)
    B = _np.array([0, 1])
    B.setflags(write=False)


def rk_step(f, t, u, A, B, K, h, **params):
    """Evaluate one step with an explicitly supplied coefficient table."""
    if u.dtype.char in "fF":
        A = _np.asarray(A, dtype=_np.float32)
        B = _np.asarray(B, dtype=_np.float32)
    return _step(f, t, u, _prepare_stages(A), B, K, h, params)


def _step(f, t, u, stages, B, K, h, params):
    func = _partial(f, **params) if params else f
    # Time is accumulated separately from the state arithmetic.
    dh = _np.float32(h) if u.dtype.char in "fF" else h
    K[0] = func(t, u)
    for s, a, c in stages:
        K[s] = func(t + c * h, u + dh * _np.dot(a, K[:s]))
    return u + dh * _np.dot(K.T, B)


def solve_simple(f, t0, u0, n_loop, *, h=0.01, solver=RK4Classical):
    sol = solver(f, h=h)
    u = _np.array(u0)
    t_seq = [t0 + i*h for i in range(n_loop)]

    u_seq = _np.array([u0, *[u := sol(t, u) for t in t_seq]])  # noqa:
    t_seq = _np.array([*t_seq, t0 + n_loop*h])
    return t_seq, u_seq
