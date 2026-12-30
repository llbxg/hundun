Models
======

Maps
----

Discrete-time models apply a map once per iteration.

.. code-block:: python

   from hundun.models.maps import Henon, Logistic

.. automodule:: hundun.models.maps
   :members:
   :imported-members:

Ordinary differential equations
-------------------------------

Continuous-time models integrate an ODE with step size ``h``.

.. code-block:: python

   from hundun.models.odes import Lorenz, Rossler

.. automodule:: hundun.models.odes
   :members:
   :imported-members:
