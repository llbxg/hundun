"""Inspect a transient and transform distances in a recurrence plot."""

import matplotlib.pyplot as plt
import numpy as np

from hundun.exploration import calc_recurrence_plot
from hundun.models.odes import Lorenz


def log_distance(ds):
    # log1p keeps zero distances finite and preserves their ordering.
    maximum = ds.max()
    return 255 * np.log1p(ds) / np.log1p(maximum) if maximum else ds


model = Lorenz()
model.settle_on_attractor(u0=[1, 1, 1], T_0=1500, record_trajectory=True)
path = model.u_seq
fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot(*path.T, lw=0.6, color="gray")
ax.scatter(*path[0], label="First recorded point")
ax.scatter(*path[-1], label="Last recorded point")
ax.legend()

model.clear_trajectory()
times, states = model.solve_n_times(1000)
fig, axes = plt.subplots(3, 1, sharex=True, constrained_layout=True)
for i, ax in enumerate(axes):
    ax.plot(times, states[:, i])
    ax.set_ylabel("xyz"[i])
axes[-1].set_xlabel("Time")

fig, axes = plt.subplots(1, 2, constrained_layout=True)
sample = states[::4]
binary = calc_recurrence_plot(sample)
graded = calc_recurrence_plot(sample, rule=log_distance)
for ax, pixels, title in zip(axes, [binary, graded], ["Threshold", "Log distance"]):
    ax.imshow(pixels, origin="lower", cmap="gray")
    ax.set(title=title, xlabel="Sample", ylabel="Sample")
plt.show()
