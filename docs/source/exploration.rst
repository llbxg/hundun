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

Input precision and shape
-------------------------

The lag scans and estimators, Wayland methods and three
``calc_dimension_*`` functions accept real arrays, lists and tuples.
They treat a vector as a single column. Scalars, empty inputs,
non-finite values and arrays with more than two axes raise
``ValueError``. Boolean, complex, string and object arrays raise
``TypeError``.

Input samples default to ``numpy.float64`` even for single-precision
arrays. Pass ``dtype=np.float32`` explicitly to use single-precision
samples. Aggregates and returned statistics can still use double
precision. The embedding function below retains its own dtype rules.

Delay coordinates
-----------------

.. autofunction:: embedding

   For delay ``T`` and embedding dimension ``D``, row :math:`i` contains

   .. math::

      E_i = (x_i,x_{i+T},\ldots,x_{i+(D-1)T}), \qquad
      M=N-(D-1)T.

   Use positive integer arguments and ensure :math:`M>0`. A NumPy array
   of shape ``(N,)`` or ``(N, 1)`` gives ``(M, D)``. For ``P > 1`` variables
   the output has shape ``(M, D, P)``. The input dtype is preserved.

   >>> import numpy as np
   >>> from hundun.exploration import embedding
   >>> embedding(np.arange(6), T=2, D=3).tolist()
   [[0, 2, 4], [1, 3, 5]]
   >>> embedding(np.arange(12).reshape(6, 2), T=2, D=3).shape
   (2, 3, 2)

Choosing a lag
--------------

Both scans work independently on each column. Use
``1 <= tau_max < N`` and avoid constant signals.
With ``plot=True`` the estimators display the scan and optionally save
it to ``path_save_plot``. Use ``plot=False`` for batch analysis.

.. code-block:: python

   import numpy as np
   import hundun.exploration as ex

   x = np.sin(np.arange(512) * 0.2)
   rho = ex.acf(x, tau=40)
   mi = ex.mutual_info(x, tau=40)
   acf_lag = ex.est_lag_w_acf(x, tau_max=40, plot=False)[0]
   index = ex.est_lag_w_mi(x, tau_max=40, plot=False)[0]
   mi_lag = None if index is None else index + 1

Autocorrelation
^^^^^^^^^^^^^^^

.. autofunction:: acf

   Return an array of shape ``(tau, P)`` for lags zero through ``tau - 1``.
   For each column, the current implementation uses the full-series mean
   and computes

   .. math::

      g_k = \frac{1}{N-k}\sum_{i=0}^{N-k-2}
          (x_i-\bar x)(x_{i+k}-\bar x),\qquad \rho_k=g_k/g_0.

   .. warning::

      The last valid pair at :math:`i=N-k-1` is omitted at every lag,
      including lag zero. This affects short records especially.

.. autofunction:: est_lag_w_acf

   Return a list of the first indices where the signed autocorrelation
   falls strictly below the Bartlett threshold. A result of zero also
   occurs when there is no crossing. The built-in plot passes
   ``use_line_collection`` to ``stem``. If Matplotlib rejects this keyword,
   set ``plot=False`` and plot the array from :func:`acf` directly.

.. autofunction:: bartlett

   For a two-dimensional correlation array ``seq`` with :math:`L` rows,
   return an array of thresholds of the same shape. The implementation
   uses the number of lags :math:`L` as the denominator. The parameter
   ``alpha`` selects a standard normal quantile.

   .. math::

      B_k = \Phi^{-1}(\alpha)
            \sqrt{\frac{1+2\sum_{j=1}^{k}\rho_j^2}{L}}.

.. autofunction:: get_minidx_below_seq

   Compare two arrays of shape ``(L, P)`` column by column using
   ``rho_seq < var_seq``. Return a list of first matching row indices.
   Check ``(rho_seq < var_seq).any(axis=0)`` to detect missing crossings.

Mutual information
^^^^^^^^^^^^^^^^^^

.. autofunction:: mutual_info

   Return a ``(tau, P)`` scan starting at **lag one**. For each lag
   :math:`k`, pair ``x[:-k]`` with ``x[k:]``. Each marginal uses 32 bins
   and the joint histogram uses a 32 by 32 grid. The target quantity in
   bits is

   .. math::

      I(X;Y)=H(X)+H(Y)-H(X,Y),\qquad
      H(X)=-\sum_{p_i>0}p_i\log_2 p_i.

   .. warning::

      The implementation divides counts by :math:`N`. The resulting
      weights sum to :math:`(N-k)/N`. It also adds :math:`10^{-15}`
      inside each logarithm. Treat the returned values as a scan with
      lag-dependent normalization.

.. autofunction:: est_lag_w_mi

   Return a list of zero-based row indices of the first strict local
   minimum per column, or ``None`` when absent. Add one to each valid
   index for the physical lag in samples. Use ``plot=False`` if a minimum
   may be missing.

.. autofunction:: get_bottom

   For each column of a two-dimensional sequence, return the first
   interior index strictly below its two neighbors with value at most
   ``threshold``. The result is a tuple with ``None`` for missing minima.
