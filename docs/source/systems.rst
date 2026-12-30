Systems
========

.. automodule:: hundun.systems

Dynamical Systems
-----------------

.. autoclass:: DynamicalSystems

   .. rubric:: Initialization

   .. automethod:: parameter
   .. automethod:: make_initial
   .. automethod:: make_inital
   .. automethod:: on_attractor
   .. automethod:: settle_on_attractor

   .. rubric:: Current state

   .. autoproperty:: dtype
   .. autoproperty:: u
   .. autoproperty:: h
   .. autoproperty:: internal_state
   .. autoproperty:: inf

   .. rubric:: Equations and time evolution

   .. automethod:: equation
   .. automethod:: jacobian
   .. automethod:: j
   .. automethod:: solve
   .. automethod:: solve_n_times

   .. rubric:: Trajectory recording

   .. automethod:: get_u_seq
   .. autoproperty:: t_seq
   .. autoproperty:: u_seq
   .. automethod:: clear_trajectory
   .. automethod:: reset_u_seq

.. autoclass:: Difference
   :show-inheritance:
   :members:
   :undoc-members:

.. autoclass:: Differential
   :show-inheritance:
   :members:
   :undoc-members:

Numerical Integration
---------------------

Use :class:`RK4Classical` for the default four-stage step or pass
:class:`RK2Midpoint` to :meth:`DynamicalSystems.solve` for a two-stage step.

.. autoclass:: Solver

.. autoclass:: RK2Midpoint
   :show-inheritance:

.. autoclass:: RK4Classical
   :show-inheritance:

State
-----

.. py:data:: TU

   Compatibility alias for :class:`TimeState`. Existing code can still
   unpack the pair as ``t, u``.

.. autoclass:: TimeState
   :members:
   :undoc-members:

Chaos Synchronization
---------------------

.. autoclass:: Synchronization

   .. automethod:: set_model
   .. automethod:: leading
   .. automethod:: supporting
   .. autoproperty:: sync
   .. automethod:: signal
   .. automethod:: get_signal
   .. autoproperty:: signal_seq

.. autofunction:: coupling_oneway

Signal-based coupling example
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a new simulation with feedback at each RK4 stage see
:doc:`synchronization`. The signal interface above samples once per
step and holds that value throughout the step. It does not check the
two clocks. Use equal step sizes and start times. To preserve one-way
coupling, define ``leading`` with only ``t, u`` after ``self``. An extra
positional parameter receives the response signal.

.. code-block:: python

   from hundun.models.odes import Lorenz
   from hundun.systems import Synchronization, coupling_oneway

   class DrivenLorenz(Lorenz, Synchronization):
       def signal(self):
           return self.u[0]

       def leading(self, t, u):
           return self.equation(t, u)

       def supporting(self, t, u, received):
           dx, dy, dz = self.equation(t, u)
           return dx + 0.2 * (received - u[0]), dy, dz

   drive = DrivenLorenz(u=[1, 1, 1])
   response = DrivenLorenz(u=[2, 1, 1])
   coupling_oneway(drive, response, N=100)
   assert drive.signal_seq.shape == (100,)
   assert response.u_seq.shape == (100, 3)

Signal row zero holds a value from the initial state. State row zero
holds the result of the first step. Account for this offset when plotting.
For background see
`Synchronization in Chaotic Systems <https://doi.org/10.1103/PhysRevLett.64.821>`_.
