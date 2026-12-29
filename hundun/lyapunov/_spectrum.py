"""Finite-time Lyapunov estimates from a model's current state."""

from copy import deepcopy
from typing import NamedTuple

import numpy as np

from .._validation import as_integer
from ..systems import Difference, Differential, RK4Classical


class LyapunovResult(NamedTuple):
    """Final rates, running rates and elapsed times for the same directions."""

    exponents: np.ndarray
    history: np.ndarray
    times: np.ndarray


def _prepare(model, N):
    if not isinstance(model, (Difference, Differential)):
        raise TypeError("Supply a Difference or Differential instance")
    N = as_integer(N, "N")
    if N < 1 or not np.isfinite(model.h) or model.h <= 0:
        raise ValueError("N and the step size must be positive")
    if np.iscomplexobj(model.u) or not np.isfinite(model.u).all():
        raise ValueError("Expected a finite real state")
    # Skip potentially long recorded trajectories while isolating parameters.
    memo = {id(model._u_seq): [], id(model._t_seq): []}
    return deepcopy(model, memo), N


def _jacobian(model):
    jac = model.j()
    if jac.dtype.kind == 'O' or jac.size != model.dim ** 2:
        raise ValueError("qr requires a Jacobian for every state")
    if jac.ndim < 2 and model.dim == 1:
        jac = jac.reshape(1, 1)
    if jac.shape != (model.dim, model.dim) or np.iscomplexobj(jac):
        raise ValueError("Expected a real square Jacobian")
    return jac


def _flow_step(model):
    """Integrate state and tangent basis at the same RK4 stages."""
    d = model.dim

    def derivative(t, state):
        model.t, model.u = t, state[:d]
        basis = state[d:].reshape(d, d)
        tangent = _jacobian(model) @ basis
        return np.concatenate((model(t, model.u), tangent.ravel()))

    solver = RK4Classical(derivative, h=model.h)

    def step(basis):
        t = model.t
        state = np.concatenate((model.u, basis.ravel()))
        updated = solver(t, state)
        model.t, model.u = t + model.h, updated[:d]
        return updated[d:].reshape(d, d)

    return step


def _spectrum(model, N, basis, step):
    times = np.arange(1, N + 1, dtype=float) * model.h
    history = np.empty((N, basis.shape[1]))
    growth = np.zeros(basis.shape[1])
    for i, elapsed in enumerate(times):
        vectors = step(basis)
        if not np.isfinite(vectors).all() or not np.isfinite(model.u).all():
            raise ValueError("Non-finite trajectory or tangent vectors")
        basis, r = np.linalg.qr(vectors)
        with np.errstate(divide="ignore"):
            growth += np.log(np.abs(r.diagonal()).astype(float))
        history[i] = growth / elapsed

    order = np.argsort(-history[-1], kind="stable")
    history = history[:, order]
    return LyapunovResult(history[-1].copy(), history, times)


def qr(model, N):
    """Estimate the spectrum using Jacobians and QR at each of N steps.

    Supply a real map or ODE instance with a Jacobian. Maps evaluate it
    before the update. ODEs integrate the state and tangent equations
    together with classical RK4. The input model remains unchanged.
    """
    model, N = _prepare(model, N)
    if isinstance(model, Difference):
        def step(basis):
            vectors = _jacobian(model) @ basis
            model.solve(model.t, model.u, record_trajectory=False)
            return vectors
    else:
        step = _flow_step(model)
    return _spectrum(model, N, np.eye(model.dim, dtype=model.dtype), step)


def _perturbed(model, N, epsilon, single, seed=None):
    model, N = _prepare(model, N)
    if epsilon is None:
        epsilon = np.sqrt(np.finfo(model.dtype).eps)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if single:
        direction = np.random.default_rng(seed).normal(size=(model.dim, 1))
        basis = (direction / np.linalg.norm(direction)).astype(model.dtype)
    else:
        basis = np.eye(model.dim, dtype=model.dtype)
    copies = [deepcopy(model) for _ in range(basis.shape[1])]

    def step(basis):
        t, u = model.internal_state
        model.solve(t, u, record_trajectory=False)
        vectors = np.empty_like(basis)
        for j, other in enumerate(copies):
            other.t, other.u = t, u + epsilon * basis[:, j]
            if np.array_equal(other.u, u):
                raise ValueError("epsilon is too small for this state")
            other.solve(t, other.u, record_trajectory=False)
            vectors[:, j] = (other.u - model.u) / epsilon
        return vectors

    return _spectrum(model, N, basis, step)


def perturbation(model, N, *, epsilon=None):
    """Estimate all rates from perturbed trajectories without a Jacobian.

    Reset orthogonal perturbations after each step. The absolute offset
    epsilon defaults to the square root of machine epsilon for the state.
    """
    return _perturbed(model, N, epsilon, False)


def maximum(model, N, *, epsilon=None, seed=None):
    """Estimate the largest rate with one rescaled random perturbation.

    Set seed for reproducibility. The result has one history column.
    The offset follows the same convention as perturbation.
    """
    return _perturbed(model, N, epsilon, True, seed)
