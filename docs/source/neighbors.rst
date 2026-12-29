Embedding dimension
===================

.. currentmodule:: hundun.exploration

Compare estimates on the same scalar record. Use a nonconstant real
series ``u_seq`` of shape ``(N,)`` or ``(N, 1)`` and a positive delay ``T``.
Each scan tests dimensions 1 through ``D_max``. The first item returned
is the selected dimension or dimensions. The second contains the curves.
Inspect the curves before choosing a reconstruction. FNN and AFN
require a single variable. All three estimators use float64 samples
by default and accept ``dtype=np.float32`` for single precision.

.. code-block:: python

   import random
   import hundun.exploration as ex
   from hundun.models.maps import Henon

   model = Henon(u=[0, 0])
   model.solve_n_times(200, record_trajectory=False)
   _, trajectory = model.solve_n_times(600)
   x = trajectory[:, 0]
   options = dict(T=1, D_max=8, plot=False)
   d_fnn, percentages = ex.est_dimension_w_fnn(x, **options)
   d_afn, (e1, e2) = ex.est_dimension_w_afn(x, **options)
   random.seed(7)
   d_wayland, errors = ex.est_dimension_w_wayland(x, Q=3, M=20, **options)

In this example FNN selects 1, both AFN criteria select 2, and the
Wayland scan selects 3 in the tested environment. The estimators use
different criteria. A threshold crossing alone cannot establish a
unique embedding dimension.

Set ``plot=True`` to display each scan and ``path_save_plot`` to save it.
FNN and AFN construct dense pairwise distance matrices. Start with a short
record and allow at least two vectors at the largest internal dimension
(``D_max + 1`` for FNN and ``D_max + 2`` for AFN).

Nearest-neighbor comparisons
----------------------------

Let :math:`X_i^{(m)}` be row :math:`i` of the delay embedding. Ideally,
the neighbor :math:`j(i)` selected in dimension :math:`m` is held fixed
when computing both distances:

.. math::

   R_m(i) = \|X_i^{(m)}-X_{j(i)}^{(m)}\|,\qquad
   R_{m+1}(i) = \|X_i^{(m+1)}-X_{j(i)}^{(m+1)}\|.

.. warning::

   Both routines select indices among rows available in dimension
   :math:`m+1` but take the minimum distance in :math:`m` over all rows.
   The distances can refer to different neighbors. They add 10000 to
   self-distances and apply no temporal exclusion. Duplicate vectors
   can give zero denominators. Both estimators can raise ``IndexError``
   if a requested threshold is never crossed.

False nearest neighbors
^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: est_dimension_w_fnn

   Use Euclidean distances and the standard deviation :math:`\sigma_x`.
   A pair counts as false when **both** conditions hold:

   .. math::

      \frac{\sqrt{R_{m+1}^2-R_m^2}}{R_m}>R_{\rm tol},
      \qquad R_{m+1}/\sigma_x\ge A_{\rm tol}.

   ``threshold_R`` and ``threshold_A`` set these limits. Return the first
   dimension with a percentage strictly below ``threshold_percent``
   and a length-``D_max`` array on a 0 to 100 scale.
   See the `false nearest neighbors paper <https://doi.org/10.1103/PhysRevA.45.3403>`_.

Averaged false neighbors
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: est_dimension_w_afn

   Use Chebyshev distances. Average over extendable rows at each dimension:

   .. math::

      E(m) &= \langle R_{m+1}/R_m\rangle,\qquad
      E^*(m) = \langle |x_{i+mT}-x_{j(i)+mT}|/\sigma_x\rangle,\\
      E_1(m) &= E(m+1)/E(m),\qquad E_2(m)=E^*(m+1)/E^*(m).

   Return ``([d1, d2], [E1, E2])``. Each dimension is the first index
   counted from one where the corresponding ratio exceeds ``threshold_E1``
   or ``threshold_E2``. Each curve has length ``D_max``.
   See `Cao's method <https://doi.org/10.1016/S0167-2789(97)00118-8>`_.

Wayland translation error
--------------------------

.. autofunction:: est_dimension_w_wayland

   For each dimension, draw ``M`` distinct reference rows in each of
   ``Q`` trials using Python's ``random`` module. Set ``reshape=False``
   only for two-dimensional input. Both modes validate finite, real
   samples and use double precision unless ``dtype=np.float32`` is set.
   The displacement horizon ``tau``
   counts original rows independently of the embedding delay ``T``.

   For the selected ``K`` neighbors, the current calculation is

   .. math::

      v_j &= X_{j+\tau}-X_j,\qquad
      \bar v = \frac{1}{K+1}\sum_{j=1}^{K} v_j,\\
      e &= \frac{1}{K+1}\sum_{j=1}^{K}
          \frac{\|v_j-\bar v\|}{\|\bar v\|}.

   Here the sum enumerates the selected displacements. The score is the
   average of trial medians. Return the dimension minimizing it and
   the length-``D_max`` score array. At every dimension allow at least
   ``M`` rows and at least ``K + 1`` candidates with a future sample.

   .. warning::

      The reference can come from the final ``tau`` rows. The first
      sorted candidate is discarded even when it is a different point.
      The divisor is ``K + 1`` although only ``K`` displacements enter.
      Constant nonzero displacement can therefore give a positive score.
      Zero mean displacement makes the ratio undefined.

   See the `Wayland paper <https://doi.org/10.1103/PhysRevLett.70.580>`_.

For a broader discussion, see
`The analysis of observed chaotic data in physical systems <https://doi.org/10.1103/RevModPhys.65.1331>`_.

Earlier interfaces
------------------

.. autofunction:: fnn

   Warns and calls :func:`est_dimension_w_fnn` with plotting enabled.
   Returns ``None``.

.. autofunction:: afn

   Warns and returns only the two curves from :func:`est_dimension_w_afn`.

.. autofunction:: wayland

   Returns only the scores. This wrapper fixes ``T=1`` and ``M=51``
   even if a different sample count is supplied.
