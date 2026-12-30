"""Compare delays, lag estimators and three embedding dimension scans."""

import random

import matplotlib.pyplot as plt
import numpy as np

import hundun.exploration as ex
from hundun.models.odes import Lorenz
from hundun.utils import Drawing, plot_style

with plot_style():
    # Every fifth sample has a time spacing of 0.05.
    dense = Lorenz.get_u_seq(5000, u0=[1, 1, 1], T_0=2000)
    stride = 5
    U = dense[::stride]
    x = U[:, 0]
    drawing = Drawing(2, 4, three=True, figsize=(12, 6))
    for panel, delay in enumerate(range(1, 23, 3)):
        # Preserve the physical delay and draw the intermediate solver steps.
        E = ex.embedding(dense[:, 0], T=delay * stride, D=3)
        ax = drawing.ax.flat[panel]
        ax.set_axis_label("x_i", "x_{i+T}", "x_{i+2T}")
        ax.plot(*E.T, lw=0.6)
        ax.set_title(f"$T = {delay}$")

    lags = ex.delay.acf(U, tau_max=80)
    mi_lags = ex.delay.mi(U, tau_max=80)
    print("ACF indices", lags)
    print("MI delays", mi_lags)
    fig, axes = plt.subplots(2, 1, figsize=(5, 4))
    axes[0].plot(np.arange(80), ex.acf(U, 80))
    axes[0].set_ylabel("Autocorrelation")
    axes[1].plot(np.arange(1, 81), ex.mutual_info(U, 80))
    axes[1].set(xlabel="Lag in samples", ylabel="Information scan")
    axes[0].legend(["x", "y", "z"])

    random.seed(42)
    for scan, delay in [(ex.dimension.fnn, 10),
                        (ex.dimension.afn, 1),
                        (ex.dimension.wayland, 1)]:
        dimension, curves = scan(x, T=delay)
        print(scan.__name__, dimension)
    plt.show()
