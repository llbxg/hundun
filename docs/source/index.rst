hundun
======

hundun is a Python library for the exploration of chaos.

Simulate discrete maps and continuous dynamical systems, analyze
nonlinear time series, and study synchronization.

Installation
------------

Install hundun from `PyPI <https://pypi.org/project/hundun/>`_.

.. code-block:: bash

   pip install hundun

See :doc:`migration` for installing from source and updating older examples.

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

Choose an analysis
------------------

* :doc:`systems` explains state, trajectory recording and numerical
  integration. Choose a map or a flow in :doc:`models`.
* :doc:`synchronization` compares phase locking with state agreement.
* :doc:`exploration` reconstructs a trajectory from a scalar signal.
  Continue to :doc:`neighbors`, :doc:`dimensions` or :doc:`recurrence`.
* :doc:`lyapunov` estimates growth rates using a configured model instance.
* :doc:`drawing` shows how to compare orbits and save figures.

.. toctree::
   :caption: API reference
   :maxdepth: 1

   systems
   models
   synchronization
   exploration
   lyapunov
   drawing
   gallery
   migration
