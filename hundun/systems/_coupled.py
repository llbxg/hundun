import operator

import numpy as np

from ._differential import Differential


class DiffusiveCoupling:
    r"""Add diffusive feedback to one state component (default 0).

    For component values :math:`x_i` and strength :math:`K`, the
    contribution to oscillator i is :math:`K \sum_j A_{ij}(x_j-x_i)`.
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
            raise ValueError(f"Expected coupling shape {states.shape}, got {terms.shape}")
        return (local + terms).ravel()


class CoupledSystem:
    """Integrate M continuous oscillators together at each RK4 stage.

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
        if weights.shape != (len(models), len(models)) or not np.isfinite(weights).all():
            raise ValueError("Expected a finite square adjacency matrix matching the models")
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
        """Advance n steps and return all recorded times and states (N, M, D)."""
        times, states = self._flow.solve_n_times(n, record_trajectory=record_trajectory)
        return times, states.reshape(-1, *self._shape)
