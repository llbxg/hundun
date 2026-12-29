Recurrence plots
================

.. currentmodule:: hundun.exploration

A recurrence plot compares every pair of observations. Both axes index
time. With hundun's default rule, a zero pixel marks nearby states.
The image diagonal is always zero because each state coincides with itself.

Boolean recurrence matrix
-------------------------

.. autofunction:: hundun.exploration.recurrence.matrix

   Supply a scalar series or one point per row. Use ``radius`` in the units
   of the observations or ``theta`` as a fraction of the maximum pair
   distance. For a constant series every pair recurs, even at zero.
   The result has shape ``(N, N)`` and includes the boundary.

   .. math::

      R_{ij}(r) = \mathbf{1}_{\|\mathbf{x}_i-\mathbf{x}_j\|_2 \le r}.

   >>> from hundun.exploration import recurrence
   >>> X = [0, 1, 3]
   >>> recurrence.matrix(X, radius=1).tolist()
   [[True, True, False], [True, True, False], [False, False, True]]

   The correlation integral in :doc:`dimensions` uses a strict inequality
   and excludes self-pairs. Counting all true entries here would include
   both boundary matches and self-pairs.

Recurrence images
-----------------

.. autofunction:: hundun.exploration.recurrence.image

   >>> import numpy as np
   >>> R = recurrence.matrix(X, theta=0.5)
   >>> pixels = recurrence.image(X, theta=0.5)
   >>> np.testing.assert_array_equal(pixels, (~R) * 255)

   For a graded image, pass a function of the distances for pairs
   with row indices i < j. Supply any extra arguments by keyword.
   Omit both thresholds when using a custom rule.

   >>> def graded(ds, factor):
   ...     return ds * factor
   >>> recurrence.image(X, rule=graded, factor=2).tolist()
   [[0.0, 2.0, 6.0], [2.0, 0.0, 4.0], [6.0, 4.0, 0.0]]

.. autofunction:: hundun.exploration.recurrence.show

   .. code-block:: python

      from hundun.exploration import recurrence

      recurrence.show([0, 1, 3], radius=1, cmap="gray", colorbar=True)

.. plot::
   :include-source:
   :alt: Recurring dark diagonal bands in a periodic signal compared with an irregular Hénon trajectory.

   import numpy as np
   import matplotlib.pyplot as plt
   from hundun.exploration import recurrence
   from hundun.models.maps import Henon

   angle = np.arange(160) * 2 * np.pi / 40
   circle = np.column_stack((np.cos(angle), np.sin(angle)))
   orbit = Henon.get_u_seq(160, u0=[0, 0], T_0=200)
   fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), layout="constrained")
   for ax, X, title in zip(axes, [circle, orbit], ["Periodic orbit", "Hénon map"]):
       pixels = recurrence.image(X, theta=0.1)
       ax.imshow(pixels, origin="lower", cmap="gray", interpolation="nearest")
       ax.set(title=title, xlabel="Sample i", ylabel="Sample j")

The periodic orbit repeats every 40 samples, so its dark bands occur
at that spacing. For the Hénon orbit the returns are irregular. Each
panel uses its own maximum distance.

Existing interfaces
-------------------

.. autofunction:: recurrence_matrix

   This function requires an absolute radius and is also available as
   ``hundun.recurrence_matrix``.

.. autofunction:: simple_threshold

   Given a nonempty distance vector ``ds`` and relative threshold
   ``theta``, let :math:`d_{\max}` be its maximum. For positive maximum
   distance the returned pixel values are

   .. math::

      P_{ij}=255\,\mathbf{1}_{d_{ij}>\theta d_{\max}},\qquad
      d_{ij}=\|\mathbf{x}_i-\mathbf{x}_j\|_2.

   Equality maps to zero. All-zero input is returned unchanged.

.. autofunction:: calc_recurrence_plot

   Supply a scalar series ``(N,)`` or a point sequence ``(N, D)``.
   A single sample produces a zero pixel without calling the rule.
   A custom ``rule`` receives the vector of
   distances for pairs :math:`i<j` plus any extra arguments. Return one
   value per pair. The output is a symmetric floating-point array of
   shape ``(N, N)``. Memory use grows quadratically.

   >>> import numpy as np
   >>> from hundun.exploration import calc_recurrence_plot
   >>> X = np.array([[0.], [1.], [3.]])
   >>> def within(ds, radius):
   ...     return (ds <= radius).astype(float)
   >>> calc_recurrence_plot(X, within, radius=1).tolist()
   [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

   Here one marks a close off-diagonal pair. The diagonal remains zero
   because the rule only receives distinct pairs.

.. autofunction:: show_recurrence_plot

   Compute and display the matrix with the origin at the lower left.
   Return the same matrix after closing the figure. ``cmap=True`` adds
   a color bar. To select a color map explicitly, use ``imshow`` as
   above. Supply ``path_save_plot`` to save the figure before display.

See `Recurrence Plots of Dynamical Systems <https://doi.org/10.1209/0295-5075/4/9/004>`_.
