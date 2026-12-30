Embedding dimension
===================

.. currentmodule:: hundun.exploration

Compare estimates on the same scalar record. Use a nonconstant real
series ``u_seq`` of shape ``(N,)`` or ``(N, 1)`` and a positive delay ``T``.
Each scan tests dimensions 1 through ``D_max``. The first item returned
is the selected dimension or dimensions. The second contains the curves.
Results are named tuples available as ``ex.dimension.FNNResult``,
``ex.dimension.AFNResult`` and ``ex.dimension.WaylandResult`` when you
import ``hundun.exploration as ex``. Inspect the curves before choosing a
reconstruction. FNN and AFN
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
   options = dict(T=1, D_max=8)
   d_fnn, percentages = ex.dimension.fnn(x, **options)
   d_afn, (e1, e2) = ex.dimension.afn(x, **options)
   random.seed(7)
   d_wayland, errors = ex.dimension.wayland(x, Q=3, M=20, **options)

In this example FNN selects 1, both AFN criteria select 2, and the
Wayland scan selects 4 in the tested environment. The estimators use
different criteria. A threshold crossing alone cannot establish a
unique embedding dimension.

Set ``plot=True`` to display each scan and ``path_save_plot`` to save it.
For FNN and AFN, set ``theiler=W`` to exclude neighbors up to W rows
away. At least ``2*W + 2`` vectors must remain at the largest internal
dimension (``D_max + 1`` for FNN and ``D_max + 2`` for AFN). The default
window of zero excludes only the query itself.

Nearest neighbors and temporal exclusion
----------------------------------------

.. autofunction:: knn

Use the row numbers of the reconstructed trajectory for both the query
and the Theiler window. For example, a window of 10 excludes the query
and up to ten rows on either side. At the endpoints more candidates
remain available. Selecting a subset of queries does not renumber the
time axis.

.. code-block:: python

   import numpy as np
   import hundun as hd

   x = np.sin(np.arange(250) * 0.1)
   E = hd.embedding(x, T=4, D=3)
   rows = np.array([0, 60, 120])
   distances, indices = hd.knn(E, k=3, theiler=10, query_indices=rows)
   assert distances.shape == indices.shape == (3, 3)
   assert np.all(np.abs(indices - rows[:, None]) > 10)

The search uses a SciPy k-d tree and processes queries in batches.
It expands the search for rows with too few eligible neighbors or
ties at the distance cutoff. Large exclusion windows and many identical
points can require inspecting all candidates. FNN, AFN and Wayland
use this search one dimension at a time.

Nearest-neighbor comparisons
----------------------------

Let :math:`X_i^{(m)}` be row :math:`i` of the delay embedding. The
neighbor :math:`j(i)` selected in dimension :math:`m` is held fixed
when computing both distances:

.. math::

   R_m(i) = \|X_i^{(m)}-X_{j(i)}^{(m)}\|,\qquad
   R_{m+1}(i) = \|X_i^{(m+1)}-X_{j(i)}^{(m+1)}\|.

For each :math:`m`, both methods first build the :math:`m+1` embedding.
They search only its first :math:`m` coordinates. Every row therefore has
an additional coordinate, including the neighbor. Let

.. math::

   \Delta_i = |x_{i+mT} - x_{j(i)+mT}|.

The Euclidean distance expands to :math:`\sqrt{R_m^2+\Delta_i^2}`
and the Chebyshev distance to :math:`\max(R_m,\Delta_i)`. If a threshold
is never crossed, the corresponding dimension is ``None`` and the curve
is still returned. Constant input raises ``ValueError``.

False nearest neighbors
^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: hundun.exploration.dimension.fnn

   Unpack the result or read ``result.dimension`` and ``result.percentages``.
   Use Euclidean distances and the standard deviation :math:`\sigma_x`.
   A pair counts as false when **both** conditions hold:

   .. math::

      \Delta_i > R_{\rm tol} R_m,
      \qquad R_{m+1}/\sigma_x > A_{\rm tol}.

   This form avoids division by zero for duplicate vectors.
   ``threshold_R`` and ``threshold_A`` set these limits. Return the first
   dimension with a percentage strictly below ``threshold_percent``
   and a length-``D_max`` array on a 0 to 100 scale.
   See the `false nearest neighbors paper <https://doi.org/10.1103/PhysRevA.45.3403>`_.

Averaged false neighbors
^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: hundun.exploration.dimension.afn

   Use Chebyshev distances. Average over extendable rows at each dimension:

   .. math::

      E(m) &= \langle R_{m+1}/R_m\rangle,\qquad
      E^*(m) = \langle |x_{i+mT}-x_{j(i)+mT}|/\sigma_x\rangle,\\
      E_1(m) &= E(m+1)/E(m),\qquad E_2(m)=E^*(m+1)/E^*(m).

   The growth average :math:`E(m)` excludes zero initial distances.
   The added-coordinate average :math:`E^*(m)` uses all rows.
   An empty growth average or a zero denominator gives NaN.

   Unpack the result as ``([d1, d2], [E1, E2])`` or read
   ``result.dimensions`` and ``result.ratios``. Each dimension is the first index
   counted from one where the corresponding ratio exceeds ``threshold_E1``
   or ``threshold_E2``. Each curve has length ``D_max``.
   See `Cao's method <https://doi.org/10.1016/S0167-2789(97)00118-8>`_.

Wayland translation error
--------------------------

.. autofunction:: hundun.exploration.dimension.wayland

   Unpack the result or read ``result.dimension`` and ``result.scores``.
   For a delay vector :math:`X_i`, the displacement horizon is
   :math:`\tau` original samples. At dimension :math:`m`, the number
   of rows with a future observation is

   .. math::

      L = N - (m-1)T - \tau.

   Both references and neighbors come from these first :math:`L` rows.
   Require :math:`L \ge M` and :math:`L \ge K + 2W + 1` at the largest
   dimension so every draw has enough neighbors outside window :math:`W`.
   For multivariate input, concatenate all components at each delay
   before measuring Euclidean distances.

   Let :math:`S_i` contain the reference row :math:`i` and its :math:`K`
   neighbors. Each of these :math:`K+1` rows contributes to both averages.

   .. math::

      v_j &= X_{j+\tau}-X_j,\qquad
      \bar v_i = \frac{1}{K+1}\sum_{j\in S_i} v_j,\\
      e_i &= \frac{1}{K+1}\sum_{j\in S_i}
          \frac{\|v_j-\bar v_i\|_2}{\|\bar v_i\|_2}.

   For a constant nonzero displacement all deviations vanish. For
   example, advancing three samples in this series adds three to every
   coordinate, even when the embedding delay is two.

   >>> import numpy as np
   >>> from hundun.exploration import dimension
   >>> dim, scores = dimension.wayland(
   ...     np.arange(15), T=2, D_max=3, tau=3, K=2, Q=1, M=8)
   >>> dim, scores.tolist()
   (1, [0.0, 0.0, 0.0])

   See the `Wayland paper <https://doi.org/10.1103/PhysRevLett.70.580>`_.

For a broader discussion, see
`The analysis of observed chaotic data in physical systems <https://doi.org/10.1103/RevModPhys.65.1331>`_.
