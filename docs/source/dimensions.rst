Generalized dimensions
======================

.. currentmodule:: hundun.exploration

Use these estimators on points in state space. A delay reconstruction
can supply the points when only a scalar signal is available. Compare
estimates over several scale ranges before interpreting a dimension.

.. code-block:: python

   import hundun.exploration as ex
   from hundun.models.maps import Henon

   X = Henon.get_u_seq(1000, u0=[0, 0], T_0=500)
   scan = dict(base=4, depsilon=0.05, loop=50, batch_ave=8,
               min_correlation=0.99, plot=False)
   d0 = ex.calc_dimension_capacity(X, **scan)
   d1 = ex.calc_dimension_information(X, **scan)
   d2 = ex.calc_dimension_correlation(X, **scan)

For this sample the estimates are approximately 1.36, 1.27 and 1.18.
They illustrate the effect of weighting occupied boxes and close pairs.
They are specific to this finite trajectory and choice of scales.

Scale selection
---------------

The three ``calc_dimension_*`` functions return a single float and
share these options.

* ``u_seq`` has one point per row. A scalar series may have shape ``(N,)``.
  All three estimators accept any positive number of coordinates.
* ``dtype`` sets the input precision. See :doc:`exploration` for the
  shared validation rules.
* ``scale_down=True`` divides every coordinate by the largest coordinate
  range. This preserves relative scales. At least one range must be positive.
* ``base``, ``depsilon`` and ``loop`` generate ``loop + 1`` scales in
  descending order. Use :math:`b>Ls` to keep all scales below one,
  where :math:`b` is ``base``, :math:`L` is ``loop`` and :math:`s` is
  ``depsilon``.

  .. math::

     \epsilon_k=\exp(ks-b),\qquad k=L,L-1,\ldots,0.

* ``batch_ave`` gives the number of consecutive scales per linear fit.
  Use at least two and at most ``loop + 1``. Every complete window is
  considered, including the one ending at the smallest scale.
  Windows with constant or non-finite values have no defined correlation.
  ``min_correlation`` filters the remaining windows by Pearson correlation.
* ``plot=True`` displays the scan, local slopes and correlations.
  Set ``path_save_plot`` to save that figure. Inspect the range between
  coarse boxes and saturation at the sample count.

Local linear fits
-----------------

.. autofunction:: scaling_fit

   For a power law :math:`C(r)=A r^D`, use :math:`x=\ln r` and
   :math:`y=\ln C(r)`. Each fit then estimates :math:`D` as its slope
   and :math:`\ln A` as its intercept.

   >>> import numpy as np
   >>> import hundun as hd
   >>> r = np.array([0.125, 0.25, 0.5, 1.0])
   >>> C = 0.5 * r**2
   >>> fit = hd.scaling_fit(np.log(r), np.log(C), window=3)
   >>> fit.intervals.tolist()
   [[0, 3], [1, 4]]
   >>> fit.slopes.round(6).tolist()
   [2.0, 2.0]
   >>> np.testing.assert_allclose(fit.intercepts, np.log(0.5))
   >>> np.testing.assert_allclose(fit.correlations, 1.0)
   >>> start, stop = fit.intervals[1]
   >>> r[start:stop].tolist()
   [0.25, 0.5, 1.0]

   Inspect slope stability over neighboring windows before selecting a
   range. Two distinct points always give an absolute correlation of one
   when both coordinates vary.

Box measures
------------

The grid starts at the minimum of each coordinate. Each axis uses
half-open intervals :math:`[a+k\epsilon,a+(k+1)\epsilon)` with minimum
:math:`a`. A point on a boundary belongs to the box starting there.
Only occupied boxes are stored. This replaces the separate handling
of the third coordinate, which used the opposite boundary convention.

.. autofunction:: box_counts

   >>> import hundun as hd
   >>> counts = hd.box_counts([2, 0, 0.25, 2, 2, 0.5], epsilon=0.5)
   >>> counts.tolist()
   [2, 1, 3]
   >>> len(counts), int(counts.sum())
   (3, 6)

   The three occupied boxes start at 0, 0.5 and 2. Divide the counts
   by their sum to obtain box probabilities. To match the default
   dimension estimators, first divide all coordinates by the largest
   coordinate range.

Let :math:`n_i` count points in box :math:`i` of side :math:`\epsilon`,
:math:`p_i=n_i/N` and :math:`B` count occupied boxes. Both box estimators
select the window with the highest qualifying correlation. They return
the **mean of the pointwise ratios** in that window. If no window
qualifies, the first window is used.

.. autofunction:: calc_dimension_capacity

   The capacity estimate uses the number of occupied boxes.

   .. math::

      B(\epsilon)=\sum_i \mathbf{1}_{n_i>0},\qquad
      d_0(\epsilon)=\frac{\ln B(\epsilon)}{\ln(1/\epsilon)}.

.. autofunction:: calc_dimension_information

   The information estimate weights boxes by their occupancy.

   .. math::

      H(\epsilon)=-\sum_{i:p_i>0}p_i\log_2 p_i,\qquad
      d_1(\epsilon)=\frac{H(\epsilon)}{\log_2(1/\epsilon)}.

Correlation integral
--------------------

.. autofunction:: count_pairs

   For radius :math:`r` and Theiler window :math:`W`, the raw count is

   .. math::

      M_W(r)=\sum_{i<j,\ j-i>W}
          \mathbf{1}_{\|\mathbf{x}_i-\mathbf{x}_j\|_2<r}.

   >>> import hundun as hd
   >>> hd.count_pairs([0, 0, 1, 3], radii=[1, 2, 4]).tolist()
   [1, 3, 6]
   >>> hd.count_pairs([0, 0, 1, 3], radii=[1, 2, 4], theiler=1).tolist()
   [0, 1, 3]

   Equal coordinates at different times count for positive radii if
   they pass the time window. A window excluding every pair gives zeros.
   For the fraction of eligible pairs, divide by
   :math:`(N-W)(N-W-1)/2` when :math:`0\le W<N-1`. The existing
   dimension estimator uses :math:`2M_0(r)/N^2`.

.. autofunction:: calc_dimension_correlation

   For Euclidean distances between distinct rows, the implementation uses

   .. math::

      C(r)=\frac{2}{N^2}\sum_{i<j}
           \mathbf{1}_{\|\mathbf{x}_i-\mathbf{x}_j\|_2<r}.

   The radius excludes exact boundary matches. Adjacent times are
   included. The maximum is :math:`(N-1)/N`. The estimate averages
   **all qualifying slopes** of :math:`-\ln C(r)` against
   :math:`\ln(1/r)`. An empty selection yields NaN. Windows containing zero counts
   are skipped. Pair distances are processed in blocks, so the scan
   takes quadratic time in the number of samples but does not retain
   the full distance matrix.

.. autofunction:: calc_correlation_dimention_w_gp

   This legacy spelling is retained for existing scripts. Use
   :func:`calc_dimension_correlation` for new analyses. The legacy
   function returns ``(slope, radii, integrals)`` and emits a warning.
   It scans ``loop`` radii with log spacing ``h_r`` and minimum radius
   :math:`e^{-\mathrm{base}}`. With ``normalize=True``, each coordinate
   is independently scaled to the unit interval. Constant columns
   raise ``ValueError`` when normalization is enabled.
   The slope comes from the most correlated ``batch_ave`` window with
   correlation at least 0.999, or is ``None`` when no window qualifies.

Further reading
---------------

See the Grassberger–Procaccia papers on
`attractor dimension <https://doi.org/10.1103/PhysRevLett.50.346>`_
and `attractor geometry <https://doi.org/10.1016/0167-2789(83)90298-1>`_.
