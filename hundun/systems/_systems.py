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
        """Recorded times, one for each state in ``u_seq``."""
        return _np.array(self._t_seq)

    @property
    def u_seq(self):
        """Recorded trajectory in phase space, ordered by sampling step."""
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

    def clear_trajectory(self):
        """Clear both recorded sequences while keeping the current t and u."""
        self._t_seq.clear()
        self._u_seq.clear()

    def reset_u_seq(self):
        """Compatibility alias for :meth:`clear_trajectory`."""
        self.clear_trajectory()

    def settle_on_attractor(self, t0=None, u0=None, *, T_0=5000,
                            record_trajectory=None, **params):
        """Advance through the transient from a given or random state.

        Parameters
        ----------
        t0 : float, optional
            Initial time. If omitted, start at zero and reset time to zero
            after discarding the transient.
        u0 : array_like, optional
            Initial state. If omitted, generate a random state.
        T_0 : int, default=5000
            Number of transient steps.
        record_trajectory : bool, optional
            Append transient samples to the trajectory. By default, discard
            the transient and clear any previously recorded samples.
        **params
            Step options such as ``h``. The legacy ``notsave`` option has the
            opposite meaning of ``record_trajectory``.

        Returns
        -------
        TU
            Time and state after the transient.
        """
        if record_trajectory is None:
            record_trajectory = not params.pop('notsave', True)
        elif 'notsave' in params or 'save' in params:
            raise TypeError("Use record_trajectory without notsave or save")

        self.u = self.make_inital() if u0 is None else u0
        self.t = t0 or 0

        save = params.pop('save', True)
        params['record_trajectory'] = record_trajectory and save

        for _ in range(T_0):
            self.solve(*self.internal_state, **params)

        if not record_trajectory:
            self.clear_trajectory()
            if t0 is None:
                self.t = 0

        return self.internal_state

    def solve(self, *args, record_trajectory=None, **kwargs):
        """Advance one step and return the updated time and state.

        Parameters
        ----------
        *args
            Starting time and state, typically ``*model.internal_state``.
        record_trajectory : bool, optional
            Append the new time and state to the trajectory (default True).
            Pass False to advance without changing the recorded samples.
        **kwargs
            Step options such as ``h``. The legacy ``save`` keyword is also
            accepted when ``record_trajectory`` is omitted.

        Returns
        -------
        TU
            Time and state after the step.
        """
        if record_trajectory is None:
            record_trajectory = kwargs.pop('save', True)
        elif 'save' in kwargs:
            raise TypeError("Use record_trajectory without save")

        if self._step_size is not None:
            kwargs.setdefault('h', self._step_size)
        tu = self._solve(*args, **kwargs)

        if record_trajectory:
            self._u_seq.append(_np.copy(tu.u))
            self._t_seq.append(tu.t)

        return tu

    def solve_n_times(self, n, *, record_trajectory=True):
        """Advance from the current state and return the recorded trajectory.

        Parameters
        ----------
        n : int
            Number of steps.
        record_trajectory : bool, default=True
            Append each step to the trajectory. If False, the system still
            advances and the returned sequences contain only prior samples.

        Returns
        -------
        t_seq : numpy.ndarray
            All recorded times.
        u_seq : numpy.ndarray
            Corresponding states, including any previously recorded steps.
        """
        for _ in range(n):
            self.solve(*self.internal_state,
                       record_trajectory=record_trajectory)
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
