Time series analysis
====================

.. currentmodule:: hundun.exploration

Start with evenly sampled observations. Each row is one sample, and each
column is one variable. For a coupled trajectory ``X`` of shape ``(N, M, D)``,
choose one oscillator with ``X[:, i, :]`` or one signal with ``X[:, i, q]``.
Lags count rows. Multiply by the sampling interval to obtain elapsed time.

.. plot::
   :include-source:
   :alt: Lorenz x signal and its two-coordinate delay reconstruction.

   import matplotlib.pyplot as plt
   import hundun.exploration as ex
   from hundun.models.odes import Lorenz

   model = Lorenz(u=[1, 1, 1], h=0.01)
   model.solve_n_times(2000, record_trajectory=False)
   t, U = model.solve_n_times(3000)
   x = U[:, 0]
   E = ex.embedding(x, T=12, D=2)

   fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
   axes[0].plot(t, x, lw=1, color="#146c76")
   axes[0].set(xlabel="Time", ylabel="x", title="Observed signal")
   axes[1].plot(E[:, 0], E[:, 1], lw=0.8, color="#914529")
   axes[1].set(xlabel="x(t)", ylabel="x(t + 0.12)", title="Delay coordinates")

The right panel uses the same signal twice, separated by 12 samples.
The last 12 observations can only appear in the second column.

.. toctree::
   :maxdepth: 1

   neighbors
   dimensions
   recurrence

Choosing an estimator
---------------------

Use ``ex.acf`` and ``ex.mutual_info`` to inspect curves, and
``ex.delay`` to select a delay in samples for each column.

>>> import hundun.exploration as ex
>>> x = [0, 1, 0, 1, 1, 0]
>>> ex.acf(x, tau=3).shape
(3, 1)
>>> ex.delay.acf(x, tau_max=3, plot=False)
[1]
>>> ex.delay.mi(x, tau_max=3, plot=False)
[2]

The short names below share the arguments and return values of the
linked functions. You can also import the modules directly with
``from hundun.exploration import delay, dimension, fractal``.

.. list-table::
   :header-rows: 1

   * - Grouped name
     - Function reference
     - Estimate
   * - ``ex.delay.acf``
     - :func:`est_lag_w_acf`
     - Bartlett crossing
   * - ``ex.delay.mi``
     - :func:`est_lag_w_mi`
     - First mutual information minimum
   * - ``ex.dimension.fnn``
     - :func:`est_dimension_w_fnn`
     - Embedding dimension from false neighbors
   * - ``ex.dimension.afn``
     - :func:`est_dimension_w_afn`
     - Two embedding dimensions from distance ratios
   * - ``ex.dimension.wayland``
     - :func:`est_dimension_w_wayland`
     - Embedding dimension minimizing translation error
   * - ``ex.fractal.capacity``
     - :func:`calc_dimension_capacity`
     - Capacity dimension
   * - ``ex.fractal.information``
     - :func:`calc_dimension_information`
     - Information dimension
   * - ``ex.fractal.correlation``
     - :func:`calc_dimension_correlation`
     - Correlation dimension

Input precision and shape
-------------------------

Embedding, lagged pairs, lag scans, embedding dimension estimators
and the three ``calc_dimension_*`` functions accept real arrays, lists and tuples.
They treat a vector as a single column. Scalars, empty inputs,
non-finite values and arrays with more than two axes raise
``ValueError``. Boolean, complex, string and object arrays raise
``TypeError``.

Input samples default to ``numpy.float64`` even for single-precision
arrays. Pass ``dtype=np.float32`` explicitly to use single-precision
samples. Aggregates and returned statistics can still use double
precision.

Delay coordinates
-----------------

.. autofunction:: embedding

Lagged pairs
------------

Use :func:`lagged_pair` to compute displacements or compare two aligned
signals. For a scalar series and positive delay, the two outputs match
the columns of ``embedding(x, T=lag, D=2)``. A single-column matrix
keeps its column axis in both outputs.

.. autofunction:: lagged_pair

Choosing a lag
--------------

Both scans work independently on each column. ACF starts at lag zero
and accepts ``1 <= tau_max <= N``. Mutual information starts at lag one,
so use ``1 <= tau_max < N``. Avoid constant signals.
With ``plot=True`` the estimators display the scan and optionally save
it to ``path_save_plot``. Use ``plot=False`` for batch analysis.

.. code-block:: python

   import numpy as np
   import hundun.exploration as ex

   x = np.sin(np.arange(512) * 0.2)
   rho = ex.acf(x, tau=40)
   mi = ex.mutual_info(x, tau=40)
   acf_lag = ex.est_lag_w_acf(x, tau_max=40, plot=False)[0]
   mi_lag = ex.est_lag_w_mi(x, tau_max=40, plot=False)[0]

Autocorrelation
^^^^^^^^^^^^^^^

.. autofunction:: acf

.. autofunction:: est_lag_w_acf

   Return one lag per column. The first positive lag where the signed
   autocorrelation falls strictly below the Bartlett threshold wins.
   A constant column or a scan without a crossing gives ``None``.
   Use ``tau_max=N`` to include the final lag, which has only one pair.

.. autofunction:: bartlett

Mutual information
^^^^^^^^^^^^^^^^^^

.. autofunction:: mutual_info

   For a lag ``k`` returned by :func:`est_lag_w_mi`, read row ``k - 1``.
   At the largest possible lag only one pair remains, so the estimate
   is always zero. Use a shorter scan to retain more observations.

.. autofunction:: est_lag_w_mi
