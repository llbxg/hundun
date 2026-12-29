Installation and migration
==========================

Install from PyPI
-----------------

In an active virtual environment, install the
`published package <https://pypi.org/project/hundun/>`_.

.. code-block:: bash

   pip install hundun

Install from source
-------------------

From the repository root, activate a virtual environment and install
the project in editable mode. For example, with a POSIX shell:

.. code-block:: bash

   python3 -m venv venv
   . venv/bin/activate
   python -m pip install -e .

To build the reference locally, install the documentation dependencies
with ``python -m pip install -e '.[docs]'``. See ``docs/README.md`` for
build and test commands.

.. py:data:: hundun.__version__
   :type: str

   Installed package version. When installing from source, also record
   the Git commit to make numerical experiments reproducible.

Updating older examples
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Earlier code
     - Current API
   * - ``hundun.equations``
     - Use :mod:`hundun.models.maps` for Hénon and Logistic and
       :mod:`hundun.models.odes` for Lorenz and Rössler. The old package
       re-exports the classes. Direct imports from old model files
       such as ``hundun.equations.lorenz`` must change.
   * - ``TU``
     - :class:`~hundun.systems.TimeState` retains ``t``, ``u`` and tuple
       unpacking. ``TU`` remains an alias.
   * - ``RK4`` and ``Runge2``
     - Import :class:`~hundun.systems.RK4Classical` and
       :class:`~hundun.systems.RK2Midpoint` from ``hundun.systems``.
   * - ``solve(..., save=False)``
     - Use ``record_trajectory=False`` to skip recording a step.
   * - ``settle_on_attractor(..., notsave=True)``
     - Use ``record_trajectory=False`` to discard the transient.
       This also clears earlier recordings.
   * - ``reset_u_seq()``
     - :meth:`~hundun.systems.DynamicalSystems.clear_trajectory` clears
       times and states while keeping the current point.
   * - ``coupling_oneway``
     - The signal interface still samples once per step. For simultaneous
       stage updates see :doc:`synchronization`. Results can differ.
   * - ``embedding(x, T, D)``
     - The output defaults to float64. Use ``dtype=np.float32`` for
       single precision. Use ``delays=[0, 1, 4]`` in place of ``T, D``
       for unevenly spaced coordinates. See :doc:`exploration`.
   * - ``bartlett`` and ``est_lag_w_acf``
     - Pass ``n_samples=len(x)`` to ``bartlett`` for a truncated ACF.
       The estimator supplies it automatically. Each threshold uses
       only earlier positive lags. A missing crossing now gives
       ``None``. Replace tests for ``lag == 0`` with ``lag is None``.
   * - ``est_lag_w_mi``
     - The estimator now returns lags in samples. Remove any extra
       ``+ 1`` adjustment. Each histogram in ``mutual_info`` uses the
       number of available pairs, so estimates may change.
   * - FNN and AFN scans
     - The distances now refer to the same extendable neighbor in both
       dimensions. FNN excludes equality at ``threshold_A``. A missing
       crossing returns
       ``None`` for that dimension instead of raising ``IndexError``.
   * - Wayland scans
     - Only rows with future observations are eligible. Each local
       error now includes the reference displacement. Set the random
       seed again to repeat a run with the new sampling range.
   * - Removed ``fnn``
     - Use ``est_dimension_w_fnn(x, T=50)`` for the old default delay.
       Read ``.dimension`` and ``.percentages`` from the result.
   * - Removed ``afn``
     - Use ``est_dimension_w_afn(x, T=1).ratios`` for the two curves.
       The result also provides ``.dimensions``.
   * - Removed ``wayland``
     - Use ``est_dimension_w_wayland(x, T=1, plot=False).scores``.
       Rename ``reshapemode`` to ``reshape``. All three estimators still
       support tuple unpacking. See :doc:`neighbors`.
   * - Removed ``get_bottom`` and ``get_minidx_below_seq``
     - Use ``est_lag_w_mi`` or ``est_lag_w_acf`` for delays in samples.
       For arbitrary curves, use ``scipy.signal.argrelmin`` or
       ``np.flatnonzero(values < thresholds)`` on each column. Check for
       empty results before selecting the first index.
   * - Removed ``calc_correlation_dimention_w_gp``
     - :func:`~hundun.exploration.calc_dimension_correlation` returns a
       scalar and uses different scaling and window selection. See
       :ref:`gp-migration` for access to intermediate values.

.. _gp-migration:

Grassberger–Procaccia scans
---------------------------

To recover the earlier scan, use the same ``base``, ``h_r``, ``loop``
and ``batch_ave`` as in your script. For the former ``normalize=True``,
first scale each column independently with
``X = (X - X.min(axis=0)) / np.ptp(X, axis=0)`` on nonconstant columns.
This example uses unscaled observations.

>>> import numpy as np
>>> import hundun as hd
>>> X = np.array([0., 0., 1.])
>>> base, h_r, loop, batch_ave = -np.log(0.75), np.log(2), 3, 2
>>> radii = np.exp(np.arange(loop - 1, -1, -1) * h_r - base)
>>> integrals = 2 * hd.count_pairs(X, radii) / len(X)**2
>>> np.testing.assert_allclose(integrals, np.array([6, 6, 2]) / 9)
>>> positive = integrals > 0
>>> slope = None
>>> if positive.sum() >= batch_ave:
...     fit = hd.scaling_fit(np.log(radii[positive]),
...                          np.log(integrals[positive]), window=batch_ave)
...     if np.any(fit.correlations >= 0.999):
...         slope = fit.slopes[np.nanargmax(fit.correlations)]
>>> np.testing.assert_allclose(slope, np.log2(3))

All complete windows are considered, including the final one omitted
by older releases. If no window qualifies, ``slope`` stays ``None``.

Wayland prediction horizon
--------------------------

The earlier formula used :math:`x(t+\tau T)-x(t)`. Both the original
Python implementation and :func:`~hundun.exploration.est_dimension_w_wayland`
measure ``tau`` directly in rows of the input series. Keep the same
arguments to retain the prediction horizon of an existing script.

For example, with ``T=2`` and ``tau=3``, an existing script looks three
rows ahead. To reproduce the earlier formula, pass ``tau=3 * T`` for
a six-row horizon. The two conventions agree when ``T=1``.

State and trajectory shapes
----------------------------

Choose ``dtype=np.float32`` or ``np.float64`` at model construction.
Real states default to double precision. Continuous time retains
double precision. Precision and step size can change a chaotic orbit
substantially over a long run.

.. code-block:: python

   import numpy as np
   from hundun.models.maps import Logistic

   model = Logistic(u=0.2, dtype=np.float32)
   model.solve_n_times(100, record_trajectory=False)
   t, X = model.solve_n_times(50)
   assert X.shape == (50, 1) and X.dtype == np.float32
   signal = X[:, 0]
   snapshot = model.u.copy()
   model.clear_trajectory()

A single model records ``(samples, components)``. A coupled model
records ``(samples, oscillators, components)``. For both, each call
returns all retained samples. Preserve a copy of the current state
when you need a snapshot independent of later in-place edits.
