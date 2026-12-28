# 力学系(dynamical systems)

from abc import ABC as _ABC, abstractmethod as _abstractmethod

import numpy as _np

from ._tu import TU as _TU


class DynamicalSystems(_ABC):

    def __init__(self, t=None, u=None, **params):
        self.dim = 0
        self.parameter(**params)

        if self.dim == 0:
            class_name = self.__class__.__name__
            msg = (f"need to set {class_name}'s dimension "
                   f"({class_name}.dim=? in parameter())")
            raise NotImplementedError(msg)

        self.t = t or 0
        self.u = u if u is not None else _np.zeros(self.dim)

        self._t_seq, self._u_seq = [], []
        self._step_size = None

    @property
    def inf(self):
        return any(_np.isinf(self.u))

    @property
    def internal_state(self):
        return _TU(self.t, self.u)

    @property
    def t_seq(self):
        return _np.array(self._t_seq)

    @property
    def u_seq(self):
        return _np.array(self._u_seq)

    @classmethod
    def on_attractor(cls, t0=None, u0=None, h=None, *, T_0=5000, **params):
        """Use h for both transient and subsequent steps, if supplied."""
        c = cls(t0, u0, **params)
        c._step_size = h
        c.settle_on_attractor(t0, u0, T_0=T_0)
        return c

    @classmethod
    def get_u_seq(cls, n, *args, **kwargs):
        c = cls.on_attractor(*args, **kwargs)
        c.solve_n_times(n)
        return c.u_seq

    @_abstractmethod
    def equation(self, t, u):
        """equation"""

    def j(self, **params):
        return _np.array(self.jacobian(**params))

    def jacobian(self):
        """jacobian"""
        return None

    def make_inital(self):
        return _np.random.rand(self.dim)

    def parameter(self):
        """set parameter for equation"""

    def reset_u_seq(self):
        """Clear saved times and states without changing the current state."""
        self._t_seq.clear()
        self._u_seq.clear()

    def settle_on_attractor(self, t0=None, u0=None,
                            *, T_0=5000, notsave=True, **params):
        """Reset time only when discarding the transient and t0 is omitted."""
        self.u = self.make_inital() if u0 is None else u0
        self.t = t0 or 0

        if notsave:
            params['save'] = False

        for _ in range(T_0):
            self.solve(*self.internal_state, **params)

        if notsave:
            self.reset_u_seq()
            if t0 is None:
                self.t = 0

        return self.internal_state

    def solve(self, *args, save=True, **kwargs):
        if self._step_size is not None:
            kwargs.setdefault('h', self._step_size)
        tu = self._solve(*args, **kwargs)

        if save:
            self._u_seq.append(_np.copy(tu.u))
            self._t_seq.append(tu.t)

        return tu

    def solve_n_times(self, n):
        for _ in range(n):
            self.solve(*self.internal_state)
        return self.t_seq, self.u_seq

    def __call__(self, t, u):
        return _np.array(self.equation(t, u))

    def __repr__(self):
        v = vars(self)

        p = ', '.join(f'{key}={_np.round(v[key], 3)}'
                      for key in v.keys()
                      if ('_' not in key) and (key not in ['t', 'u']))

        name = self.__class__.__name__
        return f'{name}({p})'

    @_abstractmethod
    def _solve(self, t, u):
        self.t, self.u = t, u
        return _TU(self.t, self.u)
