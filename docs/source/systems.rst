Systems
========

.. automodule:: hundun.systems

Dynamical Systems
-----------------

.. autoclass:: DynamicalSystems

   .. rubric:: Initialization

   .. automethod:: parameter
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

The original name ``TU`` remains available as an alias for :class:`TimeState`.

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
