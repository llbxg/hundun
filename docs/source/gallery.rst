Worked examples and gallery
===========================

Download any script below and run it with Python in the environment
used for :doc:`installation <migration>`. Each script generates its own
input and opens Matplotlib figures. To reproduce all 23 files, run
``python docs/render_gallery.py`` from the repository root. The renderer
writes to ``docs/build/gallery/`` and uses the :doc:`publication style <drawing>`.

These runs update the examples from wiki revision ``9313e88``. Sample
counts, parameter ranges and numerical conventions have changed.
See :doc:`migration` before comparing estimates with historical values.

Trajectories and recurrence
---------------------------

:download:`Download trajectories.py <examples/trajectories.py>`

Record the approach to the Lorenz attractor, clear the recording and
inspect the next 1000 states. Compare a binary recurrence plot with
a continuous distance scale. The script uses :math:`\log(1+d)` so a
zero distance stays finite. The original custom rule used a logarithm
followed by an unsigned integer conversion.

.. figure:: gallery/settle_on_attractor.png
   :alt: Three-dimensional Lorenz orbit with its endpoints marked.

   First and last recorded states during a transient.

.. figure:: gallery/get_u_seq.png
   :alt: Three time traces for x, y and z.

   Components of the recorded Lorenz trajectory.

* :download:`Animated Lorenz trajectory (GIF) <gallery/trajectory_3d.gif>`
* :download:`Binary recurrence plot (PNG) <gallery/show_recurrence_plot.png>`
* :download:`Logarithmic distance scale (PNG) <gallery/show_recurrence_plot2.png>`

See :doc:`systems` for transient handling, :doc:`drawing` for animation
and :doc:`recurrence` for the threshold convention.

Discrete maps
-------------

These examples use :doc:`models` with fixed initial conditions. The
Hénon orbit is plotted in state space. The logistic series uses the
iteration index on the horizontal axis.

.. code-block:: python

   import matplotlib.pyplot as plt
   from hundun.models.maps import Henon, Logistic

   H = Henon.get_u_seq(5000, u0=[0, 0], T_0=500)
   L = Logistic.get_u_seq(100, u0=0.2, T_0=500)
   fig, axes = plt.subplots(1, 2, constrained_layout=True)
   axes[0].scatter(H[:, 0], H[:, 1], s=1)
   axes[0].set(xlabel="x", ylabel="y", aspect="equal")
   axes[1].plot(range(1, 101), L[:, 0])
   axes[1].set(xlabel="Iteration after transient", ylabel="x")
   plt.show()

.. figure:: gallery/henon.png
   :alt: Folded bands in a Hénon return map.

   Hénon attractor.

.. figure:: gallery/logistic.png
   :alt: Logistic map values over successive iterations.

   A scalar trajectory of the logistic map.

Delay and embedding scans
--------------------------

:download:`Download delays.py <examples/delays.py>`

Compare eight three-dimensional reconstructions while varying the delay
from 1 to 22 in steps of 3. The script takes every fifth Lorenz sample.
A delay of 10 in this sequence spans 50 integration steps. It also
computes three independent lag scans, one per coordinate.

.. figure:: gallery/embedding_T.png
   :alt: Eight reconstructions of a Lorenz signal at increasing delays.

   The same observable can produce markedly different projections.

* :download:`Autocorrelation thresholds <gallery/est_lag_w_acf.png>`
* :download:`Mutual information minima <gallery/est_lag_w_mi.png>`
* :download:`False neighbor percentages <gallery/est_dimension_w_fnn.png>`
* :download:`Averaged false neighbor ratios <gallery/est_dimension_w_afn.png>`
* :download:`Wayland translation errors <gallery/est_dimension_w_wayland.png>`

The scans use 1,000 samples. The reconstruction figure retains the
intermediate integration steps along each curve and scales the delay by
five to keep the same time separation. See :doc:`exploration` and
:doc:`neighbors` for the lag conventions and neighbor search.

Scaling windows
---------------

Follow the example in :doc:`dimensions` to compare three estimates
on the same 1,000 Hénon points. The correlation integral processes
distances in blocks. Its running time still grows quadratically.

.. figure:: gallery/dimension_capacity.png
   :alt: Box counts, local slopes and correlations at different scales.

   Inspect both the full range and the selected scaling window.

* :download:`Information dimension <gallery/dimension_information.png>`
* :download:`Correlation dimension <gallery/dimension_correlation.png>`

Parameter scans and tangent dynamics
------------------------------------

:download:`Download spectra.py <examples/spectra.py>`

Vary the logistic parameter and then both Hénon parameters. The script
stores the Hénon grid with rows indexed by :math:`b` and columns by
:math:`a`. The original grid was reshaped in a different order, so use
the script to identify parameter pairs. Compare the two Lorenz estimators
with the same initial state, step size and number of steps.
See :doc:`lyapunov` for the tangent approximation and perturbation sizes.

.. figure:: gallery/calc_les-Logistic.png
   :alt: Estimated logistic exponent as a function of the growth parameter.

   Logistic exponent after 200 transient steps and 400 QR steps.

* :download:`Logistic convergence at a = 4 <gallery/calc_les-Logistic0.png>`
* :download:`Hénon spectrum at fixed parameters <gallery/calc_les-Henon0.png>`
* :download:`Lorenz comparison with and without a Jacobian <gallery/calc_les-Lorenz.png>`

.. figure:: gallery/calc_les-Henon.png
   :alt: Two Lyapunov exponents over the Hénon parameter plane.

   The grid samples 121 values of :math:`a` from 0 to 2 and 100 values
   of :math:`b` from 0.01 to 1. The left color scale is centered on
   :math:`\lambda_1=0`. White areas within the scan mark missing
   estimates where the orbit or tangent calculation overflowed.

One-way signal coupling
-----------------------

:download:`Download drive_response.py <examples/drive_response.py>`

The drive transmits its first coordinate at the start of each step.
Both models use that sample in their y and z equations for the entire
step. For a held sample :math:`s`, the equations are

.. math::

   \dot x &= \sigma(y-x),\\
   \dot y &= s(\rho-z)-y,\\
   \dot z &= sy-\beta z.

Compare the trajectories and inspect the absolute difference in each
component on a logarithmic axis. See :doc:`synchronization` for a
coupling law evaluated at every intermediate stage.

.. figure:: gallery/coupling_oneway-ab.png
   :alt: Drive and response trajectories in two projections.

   Projection of the drive and response orbits.

.. figure:: gallery/coupling_oneway-e.png
   :alt: Absolute component errors on a logarithmic axis over time.

   Positive errors are shown on a logarithmic axis. Zeros are masked.
