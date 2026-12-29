"""Scan map parameters and compare two Lorenz estimators."""

import matplotlib.pyplot as plt
import numpy as np

from hundun import lyapunov
from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz


def estimate(model, start, **params):
    orbit = model.on_attractor(u0=start, T_0=200, **params)
    if not np.isfinite(orbit.u).all():
        return np.full(orbit.dim, np.nan)
    return lyapunov.qr(orbit, N=400).exponents


# A zero derivative gives log(0). Mask non-finite estimates for plotting.
with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
    grid = np.linspace(2.8, 4, 81)
    rates = [estimate(Logistic, 0.213, a=a)[0] for a in grid]
    fig, ax = plt.subplots()
    ax.plot(grid, np.ma.masked_invalid(rates))
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="a", ylabel="Logistic exponent")

    a_values = np.linspace(1, 1.4, 12)
    b_values = np.linspace(0.1, 0.3, 8)
    spectrum = np.empty((len(b_values), len(a_values), 2))
    for row, b in enumerate(b_values):
        for col, a in enumerate(a_values):
            spectrum[row, col] = estimate(Henon, [0, 0], a=a, b=b)

fig, axes = plt.subplots(1, 2, constrained_layout=True)
for i, ax in enumerate(axes):
    mesh = ax.pcolormesh(a_values, b_values, spectrum[:, :, i], shading="auto")
    ax.set(xlabel="a", ylabel="b", title=f"QR direction {i + 1}")
    fig.colorbar(mesh, ax=ax)

orbit = Lorenz.on_attractor(u0=[1, 1, 1], T_0=2000, h=0.01)
for method in (lyapunov.qr, lyapunov.perturbation):
    result = method(orbit, N=500)
    print(method.__name__, result.exponents)
plt.show()
