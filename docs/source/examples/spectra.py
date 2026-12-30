"""Scan map parameters and compare two Lorenz estimators."""

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from hundun import lyapunov
from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz
from hundun.utils import plot_style


def estimate(model, start, **params):
    # Some Hénon trajectories escape during the transient or the QR run.
    try:
        with np.errstate(over="raise", invalid="raise"):
            orbit = model.on_attractor(u0=start, T_0=200, **params)
            return lyapunov.qr(orbit, N=400).exponents
    except FloatingPointError:
        return np.full(len(np.atleast_1d(start)), np.nan)


with plot_style():
    # A zero derivative gives log(0). Mask non-finite estimates for plotting.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        grid = np.linspace(2.8, 4, 81)
        rates = [estimate(Logistic, 0.213, a=a)[0] for a in grid]
        fig, ax = plt.subplots()
        ax.plot(grid, np.ma.masked_invalid(rates))
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlabel="a", ylabel="Logistic exponent")

        a_values = np.linspace(0, 2, 121)
        b_values = np.linspace(0.01, 1, 100)
        spectrum = np.empty((len(b_values), len(a_values), 2))
        for row, b in enumerate(b_values):
            for col, a in enumerate(a_values):
                spectrum[row, col] = estimate(Henon, [0, 0], a=a, b=b)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    levels = (np.arange(-12, 5) / 5, np.arange(-18, 1) * 0.3)
    # Center the first color scale on the change of sign.
    colors = (dict(cmap="turbo", norm=TwoSlopeNorm(0)), dict(cmap="viridis"))
    for i, ax in enumerate(axes):
        mesh = ax.contourf(a_values, b_values, spectrum[:, :, i],
                           levels=levels[i], **colors[i])
        ax.set(xlabel="$a$", ylabel="$b$", title=rf"$\lambda_{i + 1}$",
               ylim=(0, 1), box_aspect=1)
        fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.12, shrink=0.79,
                     ticks=levels[i][::2])

    orbit = Lorenz.on_attractor(u0=[1, 1, 1], T_0=2000, h=0.01)
    for method in (lyapunov.qr, lyapunov.perturbation):
        result = method(orbit, N=500)
        print(method.__name__, result.exponents)
    plt.show()
