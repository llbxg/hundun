Lyapunov exponents
==================

A Lyapunov exponent describes the growth rate of a small perturbation.
For a tangent vector :math:`v` propagated over time :math:`T`, the
finite-time rate is

.. math::

   \lambda(T)=\frac{1}{T}\ln\frac{\|v(T)\|}{\|v(0)\|}.

For a map the unit is one iteration. For an ODE it is one unit of model
time. Inspect the running estimates for convergence and repeat with
longer trajectories. For a flow also check sensitivity to the step size.

.. plot::
   :include-source:
   :alt: Two running Lyapunov exponent estimates for the Hénon map.

   import matplotlib.pyplot as plt
   import numpy as np
   import hundun as hd
   from hundun.models.maps import Henon

   history, spectrum = hd.calc_les(Henon, N=3000, u0=[0, 0])
   fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
   for values, color, label in zip(history.T, ["#146c76", "#914529"], ["1", "2"]):
       ax.plot(np.arange(1, len(values) + 1), values, color=color, label=label)
   ax.axhline(0, color="0.5", lw=0.8)
   ax.set(xscale="log", xlabel="QR updates", ylabel="Rate per iteration")
   ax.legend(title="Direction", ncols=2)

The positive rate indicates expansion along one direction. The negative
rate indicates contraction along the other. The logarithmic horizontal
axis makes the early changes visible.

Choosing a method
-----------------

.. autofunction:: hundun.calc_les

   Pass a **model class**, such as ``Henon`` or ``Lorenz``. The function
   constructs a fresh model. It returns ``(history, spectrum)`` with one
   column per state variable and one final estimate per column. The
   spectrum averages the last running estimates. It is not automatically
   sorted for the QR methods.

   Supply ``u0`` for a fixed initial state at time zero. Omitting it uses
   ``on_attractor`` with a random start and a discarded transient.
   Pass model parameters such as ``a`` or ``r`` as keywords.

.. currentmodule:: hundun.lyapunov

Maps
----

.. autofunction:: calc_les_difference

   Supply a ``Difference`` subclass with a Jacobian. For a scalar map
   the code averages :math:`\ln |f'(x_i)|` at the **updated** states.
   For higher dimensions it factors the initial Jacobian first, then
   updates the orthonormal basis at each step:

   .. math::

      Q_{i+1}R_i=J_i Q_i,\qquad
      \lambda_j(k)=\frac{1}{k}\sum_{i=0}^{k-1}\ln |(R_i)_{jj}|.

   For ``N`` iterations, a scalar map returns history shape ``(N, 1)``.
   A map with ``D > 1`` returns ``(N + 1, D)``. Both average up to the
   last 100 rows. A zero derivative can produce a negative infinite rate.

   >>> from hundun.models.maps import Logistic
   >>> from hundun import calc_les
   >>> history, spectrum = calc_les(Logistic, N=500, u0=0.2)
   >>> history.shape, spectrum.shape
   ((500, 1), (1,))

Continuous systems
------------------

.. autofunction:: calc_les_differential

   The dispatcher constructs a default instance to check ``jacobian()``.
   It selects QR when the model supplies a Jacobian and the perturbation
   method otherwise. The class must support construction without arguments.

.. code-block:: python

   from hundun import calc_les
   from hundun.models.odes import Lorenz

   history, spectrum = calc_les(Lorenz, u0=[1, 1, 1], h=0.001,
                                N=5000, n_average=100)
   assert history.shape == (5000, 3)

This short run illustrates the interface. It provides only five time
units of data. For all continuous estimators, ``h`` sets the step,
``N`` the step count and ``n_average`` the number of final running
estimates to average. A nonempty ``dynamic_para`` list supplies one
keyword dictionary per step and its length replaces ``N``. The legacy
flags ``dynamic_func`` and ``error_func`` require a custom ``dynamic_eq``
and, for QR, ``dynamic_jacobian``. Keep them false for built-in models.

.. autofunction:: calc_les_differential_w_qr

   For the vector-field Jacobian :math:`J_i` the basis evolves as

   .. math::

      Q_{i+1}R_i=(I+hJ_i)Q_i,\qquad
      \lambda_j(k)=\frac{1}{kh}\sum_{i=0}^{k-1}\ln |(R_i)_{jj}|.

   The state uses the model solver. The tangent update uses a first-order
   approximation, even when the state uses RK4. Compare several values
   of ``h`` at fixed total time. Returns history ``(N, D)`` and averages
   ``(D,)`` for a run of ``N`` steps.

.. autofunction:: calc_les_differential_w_orth

   Advance a reference orbit and one perturbed orbit per coordinate.
   QR reorthogonalizes the offsets after each step. The implementation
   starts with random unit offsets and accumulates log norm ratios.
   These are finite perturbations. The returned averages are sorted
   separately from the history columns. With explicit ``u0``, the
   reference uses the model's default step while perturbed orbits use
   ``h``. Keep these equal. Returns two arrays of the same shapes as QR.

.. autofunction:: calc_max_le_differential

   Follow one perturbed trajectory, rescaling its separation every
   ``n_split`` steps. Return a list starting at zero and a scalar tail
   average. For ``N`` steps the list has ``1 + N // n_split`` entries.
   The initial perturbation is random.

   .. warning::

      Let :math:`s` be the number of steps per block. After :math:`k`
      full blocks the code divides accumulated log growth by
      :math:`(k+1)/s`. Physical elapsed time is :math:`khs`.
      Verify the normalization before comparing with a per-time exponent.

Lyapunov dimension
------------------

.. autofunction:: calc_lyapunov_dimension

   Pass a descending one-dimensional spectrum ``les``. For the last
   strictly positive partial sum :math:`S_j=\sum_{i=1}^j\lambda_i`,
   the implemented Kaplan–Yorke expression is

   .. math::

      D_{\rm L}=j+\frac{S_j}{|\lambda_{j+1}|}.

   The formula requires a following nonzero exponent. If all partial
   sums are positive the function raises ``IndexError``. With no positive
   sum it uses :math:`j=0`. Check for zero denominators before calling.

   >>> from hundun import calc_lyapunov_dimension
   >>> float(calc_lyapunov_dimension([0.4, -1.6]))
   1.25
