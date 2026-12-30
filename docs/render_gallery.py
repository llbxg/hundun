"""Render the 23 fixed gallery assets into docs/build/gallery for review."""

import random
import runpy
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hundun import Drawing, lyapunov
from hundun import exploration as ex
from hundun.models.maps import Henon, Logistic
from hundun.models.odes import Lorenz
from hundun.utils import plot_style

DOCS = Path(__file__).resolve().parent
OUTPUT = DOCS / "build" / "gallery"


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=180)
    plt.close(fig)


def example(name, *targets):
    """Collect the figures from an interactive example in creation order."""
    print(f"Rendering {name}", flush=True)
    data = runpy.run_path(str(DOCS / "source" / "examples" / f"{name}.py"))
    numbers = plt.get_fignums()
    if len(numbers) != len(targets):
        raise RuntimeError(f"Unexpected figure count in {name}")
    for number, target in zip(numbers, targets):
        if target is None:
            plt.close(number)
        else:
            fig = plt.figure(number)
            if any(ax.name == "3d" for ax in fig.axes):
                save(fig, target)
            else:
                with plot_style():
                    save(fig, target)
    return data


def trajectories():
    data = example("trajectories", "settle_on_attractor", "get_u_seq", None)
    with plot_style():
        for suffix, key in [("", "binary"), ("2", "graded")]:
            fig, ax = plt.subplots(figsize=(3.5, 3.5))
            ax.imshow(data[key], origin="lower")
            ax.set(xlabel="Sample $j$", ylabel="Sample $i$")
            save(fig, "show_recurrence_plot" + suffix)

    orbit = Lorenz.get_u_seq(1500, u0=[1, 1, 1], T_0=1500)
    drawing, animation = Drawing.trajectory_3d(
        orbit, figsize=(3.5, 3.5), interval=20, steps_per_frame=2)
    drawing[0, 0].set_box_aspect((1, 1, 1), zoom=0.74)
    animation.save(OUTPUT / "trajectory_3d.gif", writer="pillow", fps=50, dpi=160)
    drawing.close()


def maps_and_dimensions():
    points = Henon.get_u_seq(5000, u0=[0, 0], T_0=500)
    series = Logistic.get_u_seq(100, u0=0.2, T_0=500)
    fig, ax = plt.subplots()
    ax.scatter(*points.T, s=1, linewidths=0)
    ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
    save(fig, "henon")
    fig, ax = plt.subplots()
    ax.plot(range(1, 101), series[:, 0])
    ax.set(xlabel="Iteration after transient", ylabel="$x$")
    save(fig, "logistic")
    for scan in (ex.fractal.capacity, ex.fractal.information, ex.fractal.correlation):
        scan(points[:1000], base=4, depsilon=0.05, loop=50, batch_ave=8,
             min_correlation=0.99, plot=True,
             path_save_plot=OUTPUT / f"dimension_{scan.__name__}.png")


def reconstructions():
    data = example("delays", "embedding_T", None)
    with plot_style({"savefig.dpi": 180}):
        with plot_style({"figure.figsize": (7, 3.5)}):
            for scan in (ex.delay.acf, ex.delay.mi):
                scan(data["U"], tau_max=80, plot=True,
                     path_save_plot=OUTPUT / f"est_lag_w_{scan.__name__}.png")
        random.seed(42)
        for scan, delay in [(ex.dimension.fnn, 10), (ex.dimension.afn, 1),
                            (ex.dimension.wayland, 1)]:
            scan(data["x"], T=delay, plot=True,
                 path_save_plot=OUTPUT / f"est_dimension_w_{scan.__name__}.png")


def running_rates(ax, result):
    for k, values in enumerate(result.history.T, 1):
        ax.plot(result.times, values, label=rf"$\lambda_{k}$")


def spectra():
    data = example("spectra", "calc_les-Logistic", "calc_les-Henon")
    for model, steps in [(Logistic(u=0.2), 1000), (Henon(u=[0, 0]), 3000)]:
        fig, ax = plt.subplots(figsize=(5, 2.7))
        running_rates(ax, lyapunov.qr(model, N=steps))
        if model.dim == 1:
            ax.axhline(np.log(2), ls="--", color="C1", label=r"$\ln 2$")
            ax.set_ylim(0.60, 0.8)
        else:
            ax.set_xscale("log")
        ax.legend()
        ax.set(xlabel="Iteration", ylabel="Running exponent")
        save(fig, f"calc_les-{type(model).__name__}0")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 3))
    for ax, method, title in zip(axes, [lyapunov.qr, lyapunov.perturbation],
                                 ["Jacobian and QR", "Central differences"]):
        running_rates(ax, method(data["orbit"], N=500))
        ax.set(xlabel="Elapsed time", title=title)
    axes[0].set_ylabel("Running exponent")
    axes[1].legend()
    save(fig, "calc_les-Lorenz")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with patch.object(plt, "show"):
        trajectories()
        with plot_style({"savefig.dpi": 180}):
            maps_and_dimensions()
        reconstructions()
        with plot_style({"savefig.dpi": 180}):
            spectra()
            example("drive_response", "coupling_oneway-ab", "coupling_oneway-e")
