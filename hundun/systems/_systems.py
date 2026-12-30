# 力学系(dynamical systems)

from abc import ABC as _ABC, abstractmethod as _abstractmethod
from typing import ClassVar as _ClassVar

import numpy as _np

from ._tu import TimeState as _TimeState


class DynamicalSystems(_ABC):
    r"""Base class for discrete maps and continuous dynamical systems.

    After :math:`n` steps, :attr:`internal_state` holds the time
    :math:`t_n` and the state vector :math:`\mathbf{u}_n` of length
    :math:`D`. Starting from :math:`(t_0, \mathbf{u}_0)` and recording
    every step for :math:`N` steps gives

    .. math::

        \texttt{t\_seq} &= (t_1, \ldots, t_N), \\
        \texttt{u\_seq} &= \begin{pmatrix}
            \mathbf{u}_1^{\mathsf T} \\
            \vdots \\
            \mathbf{u}_N^{\mathsf T}
        \end{pmatrix}.

    The initial state is omitted. Row ``i`` of ``u_seq`` holds the state
    at ``t_seq[i]``. For a constant step size :math:`h`, the sample times
    satisfy :math:`t_n = t_0 + n h`.

    Parameters
    ----------
    t : int or float, optional
        Initial iteration index or time. Defaults to zero.
    u : array_like, optional
        Initial state of shape (D,). A scalar is accepted when D is 1.
        Defaults to the zero vector.
    h : float, optional
        Step size. Discrete maps require 1. Continuous systems default to 0.01.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of real states, recorded trajectories and Jacobians.
        Continuous time uses double precision independently of the state.
    **params
        Model parameters passed to :meth:`parameter`.

    Attributes
    ----------
    dim : int
        Number of state variables D.
    t : int or float
        Current iteration index or time.

    Notes
    -----
    Direct subclasses define ``_default_h`` and ``_fixed_step`` to specify
    the initial step size and whether it can change. Models derived from
    Difference or Differential inherit these settings.

    Examples
    --------
    Record two steps of the logistic map, then clear the trajectory
    while keeping the current time and state.

    >>> import numpy as np
    >>> from hundun.models.maps import Logistic
    >>> model = Logistic(u=np.array([0.2]))
    >>> times, states = model.solve_n_times(2)
    >>> times.tolist()
    [1, 2]
    >>> states.round(4).tolist()
    [[0.64], [0.9216]]
    >>> model.clear_trajectory()
    >>> model.t, len(model.u_seq)
    (2, 0)
    """

    _default_h: _ClassVar[float]
    _fixed_step: _ClassVar[bool]

    def __init__(self, t=None, u=None, *, h=None, dtype=_np.float64, **params):
        self._dtype = _np.dtype(dtype)
        if self._dtype not in (_np.dtype("float32"), _np.dtype("float64")):
            raise TypeError("dtype must be numpy.float32 or numpy.float64")
        self.h = self._default_h if h is None else h
        self.dim = 0
        self.parameter(**params)

        if self.dim == 0:
            class_name = self.__class__.__name__
            msg = (f"need to set {class_name}'s dimension "
                   f"({class_name}.dim=? in parameter())")
            raise NotImplementedError(msg)

        self.t = self._initial_time(t)
        self.u = u if u is not None else _np.zeros(self.dim, dtype=self.dtype)

        self._t_seq, self._u_seq = [], []

    @property
    def dtype(self):
        """Real precision selected at construction, shared across all steps."""
        return self._dtype

    def _numeric_array(self, value):
        array = _np.asarray(value)
        if array.dtype == self._dtype:
            return array
        if array.dtype.kind == "c":
            # Preserve both components at the selected real precision.
            dtype = _np.result_type(self._dtype, _np.complex64)
            return array.astype(dtype, copy=False)
        if array.dtype.kind not in "iuf":
            raise TypeError("State must contain real or complex numbers")
        return array.astype(self._dtype, copy=False)

    def _as_state(self, value):
        state = self._numeric_array(value)
        if state.ndim == 0 and self.dim == 1:
            state = state.reshape(1)
        if state.shape != (self.dim,):
            raise ValueError(
                f"Expected state shape ({self.dim},), got {state.shape}"
            )
        return state

    @property
    def u(self):
        """numpy.ndarray: Current state vector of shape (D,).

        Assign a vector of length D or a scalar for a one-dimensional
        system. Real values are converted to the selected precision.
        Complex values use complex64 or complex128 to match that precision.
        """
        return self._u

    @u.setter
    def u(self, value):
        self._u = self._as_state(value)

    def _initial_time(self, t):
        if t is None:
            t = 0
        return t if self._fixed_step else float(t)

    def _resolve_step(self, h):
        if h is None:
            return self.h
        if self._fixed_step:
            if h != self._default_h:
                raise ValueError(f"This system requires h={self._default_h}")
            return self._default_h
        return float(h)

    @property
    def h(self):
        """Current step size. Discrete maps always advance by one iteration."""
        return self._h

    @h.setter
    def h(self, value):
        self._h = self._resolve_step(value)

    @property
    def inf(self):
        """bool: Whether any component of the current state is infinite."""
        return any(_np.isinf(self.u))

    @property
    def internal_state(self):
        """TimeState: Current time and a reference to the state vector."""
        return _TimeState(self.t, self.u)

    @property
    def t_seq(self):
        """numpy.ndarray: Recorded times of shape (N,), aligned with u_seq."""
        if not self._t_seq and self._fixed_step:
            return _np.empty(0, dtype=int)
        return _np.array(self._t_seq)

    @property
    def u_seq(self):
        """numpy.ndarray: Recorded trajectory in phase space.

        For N recorded steps with D-component state vectors, the shape is
        (N, D). Row i holds the state after the step at ``t_seq[i]``.
        For a scalar system the shape is (N, 1), even when N is zero.
        """
        if not self._u_seq:
            return _np.empty((0, self.dim), dtype=self.u.dtype)
        return _np.array(self._u_seq)

    @classmethod
    def on_attractor(cls, t0=None, u0=None, h=None, *, T_0=5000,
                     dtype=_np.float64, **params):
        """Create a system and discard a fixed number of transient steps.

        Parameters
        ----------
        t0 : float, optional
            Initial time. If omitted, reset time to zero after the transient.
            An explicit zero keeps the elapsed time.
        u0 : array_like, optional
            Starting state. Defaults to a random draw from :meth:`make_initial`.
        h : float, optional
            Step size for the transient and subsequent steps.
        T_0 : int, default=5000
            Number of steps to discard. Convergence is not checked.
        dtype : {numpy.float64, numpy.float32}, default=numpy.float64
            State precision for both transient and recorded steps.
        **params
            Model parameters passed to the constructor.

        Returns
        -------
        DynamicalSystems
            Instance of the calling class with an empty trajectory.
        """
        c = cls(t0, u0, h=h, dtype=dtype, **params)
        c.settle_on_attractor(t0, u0, T_0=T_0)
        return c

    @classmethod
    def get_u_seq(cls, n, *args, **kwargs):
        """Generate a trajectory after discarding the transient.

        Parameters
        ----------
        n : int
            Number of steps to record.
        *args, **kwargs
            Arguments to :meth:`on_attractor`, including the initial state,
            step size, transient length, dtype and model parameters.

        Returns
        -------
        numpy.ndarray
            Recorded states as described in :attr:`u_seq`. For the matching
            times, call :meth:`solve_n_times` on an instance instead.

        Examples
        --------
        >>> import numpy as np
        >>> from hundun.models.odes import Lorenz
        >>> X = Lorenz.get_u_seq(100, u0=np.ones(3), T_0=200)
        >>> X.shape
        (100, 3)
        >>> Lorenz.get_u_seq(5, u0=[1, 2, 3], T_0=0, dtype=np.float32).dtype
        dtype('float32')
        """
        c = cls.on_attractor(*args, **kwargs)
        c.solve_n_times(n)
        return c.u_seq

    @_abstractmethod
    def equation(self, t, u):
        """Evaluate the model at a given time and state.

        Parameters
        ----------
        t : float
            Evaluation time.
        u : numpy.ndarray
            State vector at time t.

        Returns
        -------
        array_like
            Next state for a discrete map or time derivative for a
            continuous system.
        """

    def j(self, **params):
        """Convert the result of :meth:`jacobian` to a NumPy array.

        Parameters
        ----------
        **params
            Additional arguments accepted by the model's Jacobian method.

        Returns
        -------
        numpy.ndarray
            Jacobian at the current state. If the model supplies no
            Jacobian, the result is a zero-dimensional array containing None.
        """
        result = self.jacobian(**params)
        if result is None:
            return _np.array(None)
        return self._numeric_array(result)

    def jacobian(self):
        r"""Evaluate the Jacobian at the current state.

        Returns
        -------
        array_like or None
            Derivatives :math:`J_{ij} = \partial f_i / \partial u_j` of
            :meth:`equation` with respect to the state variables.
            The base implementation returns None.
        """
        return None

    def make_initial(self):
        """Draw a random initial state.

        Returns
        -------
        numpy.ndarray of shape (D,)
            Independent uniform samples from the interval [0, 1).
        """
        # Dispatch through the original hook for existing model subclasses.
        return self.make_inital()

    def make_inital(self):
        """Legacy spelling of :meth:`make_initial`."""
        return _np.random.rand(self.dim).astype(self.dtype, copy=False)

    def parameter(self):
        """Set the model parameters and state dimension.

        Subclasses must set ``self.dim`` before the constructor allocates
        the default state. Override this method to accept model parameters.
        """

    def clear_trajectory(self):
        """Clear both recorded sequences while keeping the current t and u."""
        self._t_seq.clear()
        self._u_seq.clear()

    def reset_u_seq(self):
        """Compatibility alias for :meth:`clear_trajectory`."""
        self.clear_trajectory()

    def settle_on_attractor(self, t0=None, u0=None, *, T_0=5000,
                            h=None, record_trajectory=None, **params):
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
        h : float, optional
            Override the step size for the transient only.
        record_trajectory : bool, optional
            Append transient samples to the trajectory. By default, discard
            the transient and clear any previously recorded samples.
        **params
            Step options. The legacy ``notsave`` option has the
            opposite meaning of ``record_trajectory``.

        Returns
        -------
        TimeState
            Time and state after the transient.
        """
        if record_trajectory is None:
            record_trajectory = not params.pop('notsave', True)
        elif 'notsave' in params or 'save' in params:
            raise TypeError("Use record_trajectory without notsave or save")

        h = self._resolve_step(h)
        self.u = self.make_initial() if u0 is None else u0
        self.t = self._initial_time(t0)

        save = params.pop('save', True)
        params['record_trajectory'] = record_trajectory and save

        for _ in range(T_0):
            self.solve(self.t, self.u, h=h, **params)

        if not record_trajectory:
            self.clear_trajectory()
            if t0 is None:
                self.t = self._initial_time(None)

        return self.internal_state

    def solve(self, t, u, *, h=None, record_trajectory=None, **kwargs):
        """Advance one step and return the updated time and state.

        Parameters
        ----------
        t : float
            Starting time or iteration index.
        u : array_like
            Starting state. Pass ``*model.internal_state`` to continue.
        h : float, optional
            Override the step size for this step only. Discrete maps
            require a unit step.
        record_trajectory : bool, optional
            Append the new time and state to the trajectory (default True).
            Pass False to advance without changing the recorded samples.
        **kwargs
            Step options. The legacy ``save`` keyword is also
            accepted when ``record_trajectory`` is omitted.

        Returns
        -------
        TimeState
            Time and state after the step.
        """
        if record_trajectory is None:
            record_trajectory = kwargs.pop('save', True)
        elif 'save' in kwargs:
            raise TypeError("Use record_trajectory without save")

        h = self._resolve_step(h)
        if u is not self.u:
            u = self._as_state(u)
        if not self._fixed_step:
            t = float(t)
        next_u = self._solve(t, u, h=h, **kwargs)
        self.u, self.t = next_u, t + h
        tu = self.internal_state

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
            self.solve(self.t, self.u, record_trajectory=record_trajectory)
        return self.t_seq, self.u_seq

    def __call__(self, t, u):
        """Return :meth:`equation` evaluated at (t, u) as a NumPy array."""
        return self._numeric_array(self.equation(t, u))

    def __repr__(self):
        v = vars(self)

        p = ', '.join(f'{key}={_np.round(v[key], 3)}'
                      for key in v.keys()
                      if ('_' not in key) and (key not in ['t', 'u']))

        name = self.__class__.__name__
        return f'{name}({p})'

    @_abstractmethod
    def _solve(self, t, u, *, h, **params):
        """Compute the next state vector without updating time or history."""
