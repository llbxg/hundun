import operator

import numpy as np

from ._differential import Differential


class DiffusiveCoupling:
    r"""Add diffusive feedback to one state component.

    Let :math:`x_i` be component :math:`q` of oscillator :math:`i`.
    The coupling adds the following term to its derivative:

    .. math::

        C_{i,q} = K \sum_{j=0}^{M-1} A_{ij}(x_j-x_i).

    All other components receive zero feedback. The sum uses the
    supplied weights directly, without dividing by the number of neighbors.

    Parameters
    ----------
    strength : float
        Finite coupling strength :math:`K` shared by all connections.
    component : int, default=0
        Zero-based component index :math:`q`.

    Examples
    --------
    Oscillator 0 drives oscillator 1. Their first coordinates differ
    by 3, so the receiver gets an extra derivative of 1.5.

    >>> import numpy as np
    >>> from hundun.systems import DiffusiveCoupling
    >>> coupling = DiffusiveCoupling(strength=0.5)
    >>> states = np.array([[4., 2.], [1., 7.]])
    >>> A = np.array([[0, 0], [1, 0]])
    >>> coupling(0, states, A).tolist()
    [[0.0, 0.0], [1.5, 0.0]]
    """

    def __init__(self, strength, component=0):
        self.strength = float(strength)
        self.component = operator.index(component)
        if not np.isfinite(self.strength):
            raise ValueError("strength must be finite")
        if self.component < 0:
            raise ValueError("component must be nonnegative")

    def __call__(self, t, states, adjacency):
        if self.component >= states.shape[1]:
            raise ValueError("component exceeds the state dimension")
        x = states[:, self.component]
        terms = np.zeros_like(states)
        terms[:, self.component] = self.strength * np.sum(
            adjacency * (x[None, :] - x[:, None]), axis=1
        )
        return terms


class _CoupledFlow(Differential):
    def parameter(self, models, coupling, adjacency):
        self.dim = len(models) * models[0].dim
        self.models = models
        self.coupling = coupling
        self.adjacency = adjacency

    def equation(self, t, u):
        states = u.reshape(len(self.models), -1)
        local = np.stack([model._as_state(model(t, state))
                          for model, state in zip(self.models, states)])
        terms = self._numeric_array(self.coupling(t, states, self.adjacency))
        if terms.shape != states.shape:
            raise ValueError(
                f"Expected coupling shape {states.shape}, got {terms.shape}")
        return (local + terms).ravel()


class CoupledSystem:
    r"""Integrate M continuous oscillators together at each RK4 stage.

    Let :math:`U` contain one state vector :math:`\mathbf{u}_i` per row.
    The local vector field :math:`f_i` and the coupling :math:`C` give

    .. math::

        \dot{\mathbf{u}}_i = f_i(t,\mathbf{u}_i) + C_i(t,U,A),
        \qquad i=0,\ldots,M-1.

    Row :math:`i` of the coupling result supplies :math:`C_i`. All
    oscillators use the same intermediate time and state array at each
    stage of :class:`~hundun.systems.RK4Classical`.

    Parameters
    ----------
    oscillators : sequence of Differential
        Models with equal dimension D, precision, time and step size.
        Initial states are copied. Equations use the supplied models'
        parameters and must evaluate the given stage time and state.
    coupling : callable
        Called as ``coupling(t, states, adjacency)``. Return additive
        derivatives of shape (M, D) without modifying the inputs.
    adjacency : array_like of shape (M, M)
        Real weights. Entry [i, j] sends oscillator j to oscillator i.
    """

    def __init__(self, oscillators, *, coupling, adjacency):
        models = tuple(oscillators)
        if not models or not all(isinstance(m, Differential) for m in models):
            raise TypeError("Expected one or more Differential models")
        first = models[0]
        for attr in ("dim", "dtype", "t", "h"):
            if any(getattr(m, attr) != getattr(first, attr) for m in models):
                raise ValueError(f"All oscillators must share {attr}")
        if not callable(coupling):
            raise TypeError("coupling must be callable")
        weights = np.asarray(adjacency)
        if weights.dtype.kind not in "biuf":
            raise TypeError("adjacency must be real")
        weights = weights.astype(first.dtype)
        if (weights.shape != (len(models), len(models))
                or not np.isfinite(weights).all()):
            raise ValueError("Expected a finite square adjacency matrix "
                             "matching the models")
        self._shape = (len(models), first.dim)
        self._flow = _CoupledFlow(
            t=first.t, u=np.concatenate([m.u for m in models]),
            h=first.h, dtype=first.dtype, models=models,
            coupling=coupling, adjacency=weights,
        )

    @property
    def t(self):
        """Current time shared by all oscillators."""
        return self._flow.t

    @property
    def u(self):
        """Current states of shape (M, D)."""
        return self._flow.u.reshape(self._shape)

    @property
    def t_seq(self):
        """Recorded times."""
        return self._flow.t_seq

    @property
    def u_seq(self):
        """Recorded states of shape (N, M, D)."""
        return self._flow.u_seq.reshape(-1, *self._shape)

    def clear_trajectory(self):
        """Discard recorded samples while keeping the current states."""
        self._flow.clear_trajectory()

    def solve_n_times(self, n, *, record_trajectory=True):
        """Advance n steps and return the entire recorded trajectory.

        Set ``record_trajectory=False`` to advance without appending
        samples, for example to discard an initial transient.

        Returns
        -------
        times : numpy.ndarray of shape (N,)
            All recorded times, including those from previous calls.
        states : numpy.ndarray of shape (N, M, D)
            Entry ``states[n, i, q]`` is component q of oscillator i
            at ``times[n]``.
        """
        times, states = self._flow.solve_n_times(
            n, record_trajectory=record_trajectory)
        return times, states.reshape(-1, *self._shape)
