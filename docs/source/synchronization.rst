Coupling and synchronization
============================

Two Rössler oscillators
-----------------------

Compare slightly different angular frequencies with and without mutual
diffusive coupling through x. Each simulation starts from the same two
initial states. The first 100 time units are discarded.

.. code-block:: python

   import numpy as np
   import hundun as hd
   from hundun.models.odes import Rossler

   models = [Rossler(omega=0.985, u=[1, 0, 0]),
             Rossler(omega=1.015, u=[0, 1, 0])]

   for strength in (0, 0.1):
       pair = hd.CoupledSystem(
           models,
           coupling=hd.DiffusiveCoupling(strength, component=0),
           adjacency=[[0, 1], [1, 0]],
       )
       pair.solve_n_times(10000, record_trajectory=False)
       t, X = pair.solve_n_times(30000)
       a = hd.phase(X[:, 0, 0], X[:, 0, 1])
       b = hd.phase(X[:, 1, 0], X[:, 1, 1])
       plv = hd.phase_locking_value(a, b)
       error = hd.synchronization_error(X[:, 0], X[:, 1])
       print(strength, plv, np.ptp(a - b), error.mean())

The axes of X are time, oscillator and state component. For these orbits
the angle in the (x, y) plane gives a geometric phase. If only one
oscillatory signal is available, try the Hilbert phase with
``hd.phase(X[:, 0, 0])``.

Example results for the recording above, rounded to three decimals.
Long chaotic trajectories can vary with numerical precision.

.. list-table::
   :header-rows: 1

   * - Strength
     - PLV
     - Phase difference range (rad)
     - Mean state distance
   * - 0
     - 0.098
     - 11.398
     - 13.926
   * - 0.1
     - 0.998
     - 0.615
     - 4.001

With coupling, the phase difference spans less than one radian while
the mean state distance remains about four. The oscillators keep a
nearly constant phase offset even as their states differ.

A high phase locking value (PLV) indicates concentrated phase differences
modulo :math:`2\pi`. Inspect the unwrapped difference ``a - b`` over time
for drift and phase slips. Its range in radians is reported by
``np.ptp(a - b)``. A finite recording cannot establish long-term locking.
Complete synchronization additionally requires the full state distance
to approach zero.

See Rosenblum, Pikovsky and Kurths,
`Phase Synchronization of Chaotic Oscillators <https://doi.org/10.1103/PhysRevLett.76.1804>`_.

Direction and coupling laws
---------------------------

Entry :math:`A_{ij}` is the weight from oscillator :math:`j` to
oscillator :math:`i`. For diffusive coupling through the first coordinate
:math:`x`, let :math:`d=K(x_0-x_1)`. The two entries of the vector below
are the contributions to :math:`\dot{x}_0` and :math:`\dot{x}_1`.

**One-way coupling** from oscillator 0 to oscillator 1 leaves the
driver unaffected. Pass ``adjacency=[[0, 0], [1, 0]]``.

.. math::

   A = \begin{pmatrix}0&0\\1&0\end{pmatrix},
   \qquad C_x = \begin{pmatrix}0\\d\end{pmatrix}.

**Mutual coupling** with equal weights gives opposite contributions.
Pass ``adjacency=[[0, 1], [1, 0]]`` as in the example above.

.. math::

   A = \begin{pmatrix}0&1\\1&0\end{pmatrix},
   \qquad C_x = \begin{pmatrix}-d\\d\end{pmatrix}.

Each RK4 stage evaluates all oscillators at the same intermediate time
and recomputes the coupling. The original models keep their own times,
states and histories. The older :func:`hundun.systems.coupling_oneway`
API remains available for models using the signal interface.

A custom coupling can act on several components. For example, the
following function couples every component with strength 0.1.

.. code-block:: python

   import numpy as np

   def diffuse_all(t, states, adjacency):
       differences = states[None, :, :] - states[:, None, :]
       return 0.1 * np.einsum("ij,ijd->id", adjacency, differences)

.. autoclass:: hundun.systems.CoupledSystem
   :members:

.. autoclass:: hundun.systems.DiffusiveCoupling

Synchronization measures
------------------------

.. autofunction:: hundun.synchronization.phase

.. autofunction:: hundun.synchronization.phase_locking_value

.. autofunction:: hundun.synchronization.synchronization_error
