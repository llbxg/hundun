Hundun
======

Hundun simulates discrete maps and continuous dynamical systems and
provides tools for nonlinear time series analysis.

Record a trajectory
-------------------

Start the Lorenz system at a known point and integrate 1,000 steps.
Each row of ``u_seq`` contains the state at the corresponding time in
``t_seq``. The first recorded sample follows the first integration step.

.. code-block:: python

   import numpy as np
   from hundun.models.odes import Lorenz

   model = Lorenz(u=np.array([1., 2., 3.]))
   t_seq, u_seq = model.solve_n_times(1000)
   x = u_seq[:, 0]

See :class:`~hundun.models.odes.Lorenz` for the equations and
:meth:`~hundun.systems.DynamicalSystems.solve_n_times` for the simulation API.

.. toctree::
   :caption: API reference
   :maxdepth: 1

   systems
   models
   synchronization
   exploration
   lyapunov
   drawing
