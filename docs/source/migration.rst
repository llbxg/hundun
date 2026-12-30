Installation and migration
==========================

Install from PyPI
-----------------

Use Python 3.12 or later. In an active virtual environment, install the
`published package <https://pypi.org/project/hundun/>`_.

.. code-block:: bash

   pip install hundun

Install from source
-------------------

For development, install `uv <https://docs.astral.sh/uv/>`_ and run
the following commands from the repository root. The project uses
Python 3.12 by default and installs into ``.venv``.

.. code-block:: bash

   uv sync --locked
   uv run --locked python -m unittest discover -s tests

The former ``dev`` and ``docs`` extras are now dependency groups.
The default sync includes ``dev``. Run ``uv sync --locked --group docs``
to add Sphinx. See ``docs/README.md`` for build and test commands.

To install the library alone from a checkout, run
``python -m pip install .`` in an active virtual environment.

.. py:data:: hundun.__version__
   :type: str

   Installed package version. When installing from source, also record
   the Git commit to make numerical experiments reproducible.

Reading the former wiki
-----------------------

The worked examples in :doc:`gallery` replace the figures from wiki
revision ``9313e88``. The following details matter when comparing runs.

* For the wiki's mutual information example, import ``mutual_info``
  from ``hundun.exploration``. For the Wayland example, call
  ``ex.dimension.wayland``. The old import lines pointed to Bartlett
  and AFN respectively.
* In the correlation integral, the wiki's sum over all indices would
  include self-pairs. For positive radii they contribute :math:`1/N`.
  The :doc:`implemented integral <dimensions>` excludes them and
  uses :math:`d<r`. The :doc:`recurrence matrix <recurrence>` includes
  the diagonal and uses :math:`d\le r`.
* In the Hénon parameter scan, store each estimate in
  ``spectrum[b_index, a_index, :]``. The earlier example iterated
  over parameter pairs and reshaped the flat sequence in a different
  order. Recompute the grid before identifying a point by its axes.
* The :doc:`gallery` uses the original once-per-step signal convention.
  For stage-by-stage coupling, use :doc:`synchronization`.

Updating older examples
-----------------------

For time series analysis, use ``import hundun.exploration as ex``.
The estimators in ``delay``, ``dimension`` and ``fractal`` now default to
``plot=False``. Set ``plot=True`` to display a scan or save it with
``path_save_plot``. The following replacements apply to imports from
both ``hundun`` and ``hundun.exploration``.

.. list-table::
   :header-rows: 1

   * - Previous name
     - Current call
   * - ``acf``, ``mutual_info``, ``bartlett``
     - ``ex.acf``, ``ex.mutual_info``, ``ex.bartlett``
   * - ``est_lag_w_acf``, ``est_lag_w_mi``
     - ``ex.delay.acf``, ``ex.delay.mi``
   * - ``est_dimension_w_fnn``, ``est_dimension_w_afn``, ``est_dimension_w_wayland``
     - ``ex.dimension.fnn``, ``ex.dimension.afn``, ``ex.dimension.wayland``
   * - ``calc_dimension_capacity``, ``calc_dimension_information``, ``calc_dimension_correlation``
     - ``ex.fractal.capacity``, ``ex.fractal.information``, ``ex.fractal.correlation``
   * - ``calc_recurrence_plot(X, rule)``
     - ``ex.recurrence.image(X, rule=rule)``
   * - ``show_recurrence_plot(X, cmap=True)``
     - ``ex.recurrence.show(X, colorbar=True, cmap="viridis")``
   * - ``simple_threshold``
     - ``ex.recurrence.simple_threshold``

Pass custom recurrence rule arguments by keyword. If a rule needs
a reserved keyword such as ``radius``, bind it with ``functools.partial``
before passing the rule to ``image`` or ``show``.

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
   * - ``make_inital()``
     - Use :meth:`~hundun.systems.DynamicalSystems.make_initial`. Models
       overriding the old spelling still supply the initial state when
       ``u0`` is omitted during transient removal.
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
   * - ``acf``
     - Lag zero is the first row. Each lag now includes the final
       available pair and divides by the number of pairs.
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
     - Use ``ex.dimension.fnn(x, T=50)`` for the old default delay.
       Read ``.dimension`` and ``.percentages`` from the result.
   * - Removed ``afn``
     - Use ``ex.dimension.afn(x, T=1).ratios`` for the two curves.
       The result also provides ``.dimensions``.
   * - Removed ``wayland``
     - Use ``ex.dimension.wayland(x, T=1, plot=False).scores``.
       Rename ``reshapemode`` to ``reshape``. All three estimators still
       support tuple unpacking. See :doc:`neighbors`.
   * - Removed ``get_bottom`` and ``get_minidx_below_seq``
     - Use ``ex.delay.mi`` or ``ex.delay.acf`` for delays in samples.
       For arbitrary curves, use ``scipy.signal.argrelmin`` or
       ``np.flatnonzero(values < thresholds)`` on each column. Check for
       empty results before selecting the first index.
   * - Removed ``calc_correlation_dimention_w_gp`` (listed as
       ``calc_correlation_dimension_w_gp`` in the wiki)
     - :func:`~hundun.exploration.fractal.correlation` returns a
       scalar and uses different scaling and window selection. See
       :ref:`gp-migration` for access to intermediate values.

Lyapunov estimates
------------------

Import ``lyapunov`` from ``hundun`` and pass a configured model instance.
The following names have been removed.

.. list-table::
   :header-rows: 1

   * - Previous name
     - Replacement
   * - ``calc_les``, ``calc_les_differential``
     - Choose ``lyapunov.qr`` with a Jacobian or ``lyapunov.perturbation``
       for a trajectory-based estimate.
   * - ``calc_les_difference``, ``calc_les_differential_w_qr``
     - ``lyapunov.qr(model, N)``
   * - ``calc_les_differential_w_orth``
     - ``lyapunov.perturbation(model, N)``
   * - ``calc_max_le_differential``
     - ``lyapunov.maximum(model, N).exponents[0]`` for the scalar rate
   * - ``calc_lyapunov_dimension``
     - ``lyapunov.kaplan_yorke(spectrum)`` for a complete spectrum

For example, replace ``calc_les(Logistic, N=500, u0=0.2, a=4)`` with

>>> from hundun import lyapunov
>>> from hundun.models.maps import Logistic
>>> model = Logistic(u=0.2, a=4)
>>> result = lyapunov.qr(model, N=500)
>>> history, spectrum = result.history, result.exponents

Pass ``u0`` as ``u`` and set the ODE step size ``h`` on the model.
Use ``Model.on_attractor(...)`` for explicit transient removal.
Each estimator takes exactly ``N`` steps and returns the last cumulative
estimate. For the former ``n_average`` option, average the desired rows
with ``result.history[-n_average:].mean(axis=0)``.

The maximum estimator now rescales every step. The old ``n_split`` option
has no direct equivalent. Its history has shape ``(N, 1)`` and starts after
the first step. The estimators no longer accept ``dynamic_para``,
``dynamic_func`` or ``error_func``. Implement time dependence in the model
equation and, for QR, its Jacobian. Map evaluation times and ODE tangent
integration have changed, so results can differ. See :doc:`lyapunov`.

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
Python implementation and :func:`~hundun.exploration.dimension.wayland`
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
