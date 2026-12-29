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
   from hundun import lyapunov
   from hundun.models.maps import Henon

   result = lyapunov.qr(Henon(u=[0, 0]), N=3000)
   fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
   for values, color, label in zip(result.history.T, ["#146c76", "#914529"], ["1", "2"]):
       ax.plot(result.times, values, color=color, label=label)
   ax.axhline(0, color="0.5", lw=0.8)
   ax.set(xscale="log", xlabel="QR updates", ylabel="Rate per iteration")
   ax.legend(title="Direction", ncols=2)

The positive rate indicates expansion along one direction. The negative
rate indicates contraction along the other. The logarithmic horizontal
axis makes the early changes visible.

Choosing a method
-----------------

.. currentmodule:: hundun.lyapunov

Pass a model instance to the chosen estimator. It starts at the current
time and state, using the configured parameters, precision and step size.
The estimator works on a private copy and leaves existing recordings
untouched. A custom model must support deep copying. To remove a transient,
advance the model explicitly before the estimate.

>>> from hundun import lyapunov
>>> from hundun.models.maps import Logistic
>>> model = Logistic(a=4, u=0.2)
>>> result = lyapunov.qr(model, N=500)
>>> result.history.shape, result.exponents.shape, result.times.shape
((500, 1), (1,), (500,))
>>> model.t, float(model.u[0])
(0, 0.2)

.. autoclass:: LyapunovResult

   For :math:`N` steps and :math:`D` directions, ``history`` has shape
   ``(N, D)``. Rows contain cumulative rates. The final row gives
   ``exponents`` in descending order. The same column permutation applies
   to all rows. ``times`` measures elapsed time from the input state,
   starting at one iteration for maps or one step :math:`h` for flows.
   Running log sums and times use double precision.

Jacobian method
---------------

.. autofunction:: qr

   For maps, start with :math:`Q_0=I` and factor the tangent update
   at the state before each iteration. A zero derivative can give a
   negative infinite rate.

   .. math::

      Q_{i+1}R_i=J_i Q_i,\qquad
      \lambda_j(k)=\frac{1}{kh}\sum_{i=0}^{k-1}\ln |(R_i)_{jj}|.

   For maps :math:`h=1`. For ODEs, integrate the following equations
   together over each step with :math:`V(t_i)=Q_i`. Factor the resulting
   :math:`V(t_{i+1})` to obtain the next basis and triangular factor.

   .. math::

      \dot{x}=f(t,x),\qquad \dot V=J(t,x)V.

   The Jacobian must use the current model state and time at each RK4 stage.
   For background see Skokos, `The Lyapunov Characteristic Exponents and
   their computation <https://arxiv.org/abs/0811.0882>`_.

Perturbed trajectories
----------------------

.. autofunction:: perturbation

   Start with coordinate vectors. At each step, advance a reference and
   perturbed states from the same time. Apply QR to the columns

   .. math::

      v_j=\frac{\Phi_h(t,x+\varepsilon q_j)-\Phi_h(t,x-\varepsilon q_j)}{2\varepsilon}.

   Accumulate the diagonal log growth as above. Check sensitivity to
   the offset, especially with float32 or large state values. An offset
   that rounds away completely raises a ValueError.

.. autofunction:: maximum

   Each rescaling covers one iteration or one time step. Divide by the
   total elapsed time. Use the complete spectrum for dimension estimates.

>>> from hundun.models.odes import Lorenz
>>> orbit = Lorenz.on_attractor(u0=[1, 1, 1], h=0.01, T_0=200)
>>> analytic = lyapunov.qr(orbit, N=100)
>>> numerical = lyapunov.perturbation(orbit, N=100, epsilon=1e-6)
>>> largest = lyapunov.maximum(orbit, N=100, seed=42)
>>> analytic.history.shape, numerical.history.shape, largest.history.shape
((100, 3), (100, 3), (100, 1))

These short runs illustrate the interface. Check convergence before
interpreting the rates.

Choosing a perturbation size
----------------------------

.. autofunction:: scaled_epsilon

   .. math::

      \varepsilon(t,u) =
      \sqrt[3]{\epsilon_{\mathrm{mach}}}\max(1,\|u\|_\infty).

Both methods evaluate the offset once at the start of each step and
share it across directions. The callback receives the current model
time, including any elapsed transient, and the unperturbed state.
The result must be positive and finite at the model's precision.
With :math:`D` directions each step advances the reference once and
evaluates two perturbed states per direction. The model equations
should depend only on the supplied time, state and fixed parameters.

>>> import numpy as np
>>> def my_epsilon(t, u):
...     return 1e-6 * max(1.0, np.linalg.norm(u))
>>> custom = lyapunov.perturbation(orbit, N=100, epsilon=my_epsilon)
>>> fixed = lyapunov.maximum(orbit, N=100, epsilon=1e-6, seed=42)
>>> custom.history.shape, fixed.history.shape
((100, 3), (100, 1))

Checking numerical accuracy
---------------------------

The standard Lorenz vector field has constant divergence
:math:`-\sigma-1-\beta=-41/3`. The sum of the exact rates over any
positive time interval equals this value. This gives a check on volume
change even before the individual exponents converge.

>>> import numpy as np
>>> def volume_error(steps):
...     model = Lorenz(u=[1, 1, 1], h=1 / steps)
...     rates = lyapunov.qr(model, N=steps).exponents
...     return abs(rates.sum() + 41 / 3)
>>> [float(f"{volume_error(n):.2g}") for n in (50, 100, 200)]
[0.0028, 0.00016, 1e-05]

Each run covers one unit of model time. Halving the step reduces this
error by roughly a factor of 16, consistent with fourth-order integration.

For trajectory perturbations, a smaller time step can amplify roundoff
when subtracting nearby states. Compare several absolute offsets at the
same initial state and elapsed time. For example, measure the largest
absolute difference across the three rates in single precision.

>>> model = Lorenz(u=[1, 1, 1], h=0.01, dtype=np.float32)
>>> reference = lyapunov.qr(model, N=100).exponents
>>> offsets = [lyapunov.scaled_epsilon, 0.005, 0.05]
>>> estimates = [lyapunov.perturbation(model, N=100, epsilon=e).exponents
...              for e in offsets]
>>> differences = np.max(np.abs(estimates - reference), axis=1)
>>> differences.shape
(3,)

The first run uses the default offset. Repeat the comparison when
changing the state scale, sampling interval or precision. A large offset
can introduce nonlinear effects even if it reduces roundoff.

Lyapunov dimension
------------------

.. autofunction:: kaplan_yorke

   The rates are sorted in descending order. Let :math:`j` be the last
   index with nonnegative partial sum :math:`S_j`, including :math:`S_0=0`.

   .. math::

      D_{KY}=j+\frac{S_j}{|\lambda_{j+1}|}.

   When all partial sums are nonnegative, the result is the total number
   of exponents. The earlier name ``calc_lyapunov_dimension`` remains available.

   >>> lyapunov.kaplan_yorke([0.4, -1.6])
   1.25

Earlier class-based functions
-----------------------------

The following entry points retain their earlier numerical conventions.
For new analyses use the instance methods above.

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

Continuous systems
------------------

.. autofunction:: calc_les_differential

   The dispatcher constructs a default instance to check ``jacobian()``.
   It selects QR when the model supplies a Jacobian and the perturbation
   method otherwise. The class must support construction without arguments.

For the earlier continuous estimators, ``h`` sets the step,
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
