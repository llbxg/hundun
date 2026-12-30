"""Inspect a transient and transform distances in a recurrence plot."""

import matplotlib.pyplot as plt
import numpy as np

from hundun.exploration import recurrence
from hundun.models.odes import Lorenz
from hundun.utils import Drawing, plot_style


def log_distance(ds):
    # log1p keeps zero distances finite and preserves their ordering.
    maximum = ds.max()
    return 255 * np.log1p(ds) / np.log1p(maximum) if maximum else ds


with plot_style():
    model = Lorenz()
    model.settle_on_attractor(u0=[1, 1, 1], T_0=1500, record_trajectory=True)
    path = model.u_seq
    ax = Drawing(three=True, figsize=(3.5, 3.5))[0, 0]
    ax.set_axis_label("x", "y", "z")
    ax.plot(*path.T, lw=0.6)
    ax.scatter(*path[0], label="First recorded point")
    ax.scatter(*path[-1], label="Last recorded point")
    ax.legend(loc="upper left")

    model.clear_trajectory()
    times, states = model.solve_n_times(1000)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(5, 5))
    for i, ax in enumerate(axes):
        ax.plot(times, states[:, i])
        ax.set_ylabel("xyz"[i])
    axes[-1].set_xlabel("Time")

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    sample = states[::4]
    binary = recurrence.image(sample)
    graded = recurrence.image(sample, rule=log_distance)
    titles = ["Threshold", "Log distance"]
    for ax, pixels, title in zip(axes, [binary, graded], titles):
        ax.imshow(pixels, origin="lower", cmap="gray")
        ax.set(title=title, xlabel="Sample", ylabel="Sample")
    plt.show()
