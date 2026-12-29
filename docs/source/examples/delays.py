"""Compare delays, lag estimators and three embedding dimension scans."""

import random

import matplotlib.pyplot as plt
import numpy as np

import hundun.exploration as ex
from hundun.models.odes import Lorenz

# Every fifth sample has a time spacing of 0.05.
U = Lorenz.get_u_seq(5000, u0=[1, 1, 1], T_0=2000)[::5]
x = U[:, 0]
fig = plt.figure(figsize=(12, 6), constrained_layout=True)
for panel, delay in enumerate(range(1, 23, 3), start=1):
    E = ex.embedding(x, T=delay, D=3)
    ax = fig.add_subplot(2, 4, panel, projection="3d")
    ax.plot(*E.T, lw=0.6)
    ax.set_title(f"T = {delay}")

lags = ex.est_lag_w_acf(U, tau_max=80, plot=False)
indices = ex.est_lag_w_mi(U, tau_max=80, plot=False)
print("ACF indices", lags)
print("MI delays", [None if i is None else i + 1 for i in indices])
fig, axes = plt.subplots(2, 1, constrained_layout=True)
axes[0].plot(np.arange(80), ex.acf(U, 80))
axes[0].set_ylabel("Autocorrelation")
axes[1].plot(np.arange(1, 81), ex.mutual_info(U, 80))
axes[1].set(xlabel="Lag in samples", ylabel="Information scan")
axes[0].legend(["x", "y", "z"])

random.seed(42)
for scan, delay in [(ex.est_dimension_w_fnn, 10),
                    (ex.est_dimension_w_afn, 1),
                    (ex.est_dimension_w_wayland, 1)]:
    try:
        dimension, curves = scan(x, T=delay, plot=False)
    except IndexError:
        print(scan.__name__, "no threshold crossing")
    else:
        print(scan.__name__, dimension)
plt.show()
