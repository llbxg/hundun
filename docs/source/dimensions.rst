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
  Capacity and information dimension raise ``ValueError`` above three
  coordinates. Correlation dimension accepts more than three.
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
  Use at least two and at most ``loop``. The last possible start is
  omitted. ``min_correlation`` filters windows by Pearson correlation.
* ``plot=True`` displays the scan, local slopes and correlations.
  Set ``path_save_plot`` to save that figure. Inspect the range between
  coarse boxes and saturation at the sample count.

Box measures
------------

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

.. autofunction:: calc_dimension_correlation

   For Euclidean distances between distinct rows, the implementation uses

   .. math::

      C(r)=\frac{2}{N^2}\sum_{i<j}
           \mathbf{1}_{\|\mathbf{x}_i-\mathbf{x}_j\|_2<r}.

   The radius excludes exact boundary matches. Adjacent times are
   included. The maximum is :math:`(N-1)/N`. The estimate averages
   **all qualifying slopes** of :math:`-\ln C(r)` against
   :math:`\ln(1/r)`. An empty selection yields NaN. Increase the smallest
   radius if some counts are zero. Storing all pair distances requires
   quadratic memory.

.. autofunction:: calc_correlation_dimention_w_gp

   This legacy spelling is retained for existing scripts. Use
   :func:`calc_dimension_correlation` for new analyses. The legacy
   function returns ``(slope, radii, integrals)`` and emits a warning.
   It scans ``loop`` radii with log spacing ``h_r`` and minimum radius
   :math:`e^{-\mathrm{base}}`. With ``normalize=True``, each coordinate
   is independently scaled to the unit interval. Avoid constant columns.
   The slope comes from the most correlated ``batch_ave`` window with
   correlation at least 0.999, or is ``None`` when no window qualifies.

Further reading
---------------

See the Grassberger–Procaccia papers on
`attractor dimension <https://doi.org/10.1103/PhysRevLett.50.346>`_
and `attractor geometry <https://doi.org/10.1016/0167-2789(83)90298-1>`_.
