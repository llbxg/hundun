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
    times = np.arange(1, N + 1, dtype=float)
    times *= model.h
    history = np.empty((N, basis.shape[1]))
    growth = np.zeros(basis.shape[1])
    for i, elapsed in enumerate(times):
        vectors = step(basis)
        if not np.isfinite(vectors).all() or not np.isfinite(model.u).all():
            raise ValueError("Non-finite trajectory or tangent vectors")
        if model.dim == 1:
            # Scalar QR has Q = [1] and R equal to the signed input.
            basis[0, 0] = 1
            r = vectors
        else:
            basis, r = np.linalg.qr(vectors)
        with np.errstate(divide="ignore"):
            growth += np.log(np.abs(r.diagonal()).astype(float))
        history[i] = growth / elapsed

    final = history[-1]
    if np.any(final[:-1] < final[1:]):
        order = np.argsort(-final, kind="stable")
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


def scaled_epsilon(t, u):
    """Scale the central difference offset by the current state magnitude.

    The time argument matches the callback signature. Only the state
    and its floating-point precision determine this default offset.
    """
    scale = max(1.0, np.max(np.abs(u)))
    return np.cbrt(np.finfo(u.dtype).eps) * scale


def _offset(value, dtype):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in "iuf":
        raise TypeError("epsilon must provide a real scalar")
    with np.errstate(over="ignore", under="ignore"):
        offset = dtype.type(scalar)
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("epsilon must be finite and positive in model dtype")
    return offset


def _perturbed(model, N, epsilon, single, seed=None):
    model, N = _prepare(model, N)
    if epsilon is None:
        epsilon = scaled_epsilon
    if not callable(epsilon):
        epsilon = _offset(epsilon, model.dtype)
    if single:
        direction = np.random.default_rng(seed).normal(size=(model.dim, 1))
        basis = (direction / np.linalg.norm(direction)).astype(model.dtype)
    else:
        basis = np.eye(model.dim, dtype=model.dtype)
    plus, minus = deepcopy(model), deepcopy(model)

    def step(basis):
        t, u = model.internal_state
        eps = epsilon
        if callable(epsilon):
            state = u.view()
            state.flags.writeable = False
            eps = _offset(epsilon(t, state), model.dtype)

        vectors = np.empty_like(basis)
        for j, direction in enumerate(basis.T):
            delta = eps * direction
            plus.t, plus.u = t, u + delta
            minus.t, minus.u = t, u - delta
            if np.array_equal(plus.u, u) or np.array_equal(minus.u, u):
                raise ValueError("epsilon is too small for this state")
            plus.solve(t, plus.u, record_trajectory=False)
            minus.solve(t, minus.u, record_trajectory=False)
            vectors[:, j] = (plus.u - minus.u) / (2 * eps)
        model.solve(t, u, record_trajectory=False)
        return vectors

    return _spectrum(model, N, basis, step)


def perturbation(model, N, *, epsilon=scaled_epsilon):
    """Estimate all rates by central differences without a Jacobian.

    Pass a positive fixed offset or a function epsilon(t, u) returning one.
    The function receives the model time and a read-only state vector
    once per step, before advancing any direction. The default is
    scaled_epsilon. Passing None also selects this default.
    """
    return _perturbed(model, N, epsilon, False)


def maximum(model, N, *, epsilon=scaled_epsilon, seed=None):
    """Estimate the largest rate along one randomly initialized direction.

    Set seed for reproducibility. The result has one history column.
    Central differences use a fixed offset or epsilon(t, u) as in
    perturbation.
    """
    return _perturbed(model, N, epsilon, True, seed)
