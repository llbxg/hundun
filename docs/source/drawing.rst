Visualization
=============

Use :class:`~hundun.utils.Drawing` for a grid of Matplotlib axes.
Index panels with zero-based ``[row, column]``. Each panel supports
Matplotlib methods and an additional ``set_axis_label`` helper.

.. plot::
   :include-source:
   :alt: A Lorenz trajectory shown as a time series and a projection in the x-z plane.

   import matplotlib.pyplot as plt
   from hundun import Drawing
   from hundun.models.odes import Lorenz

   t, X = Lorenz(u=[1, 1, 1]).solve_n_times(3500)
   with plt.rc_context():
       d = Drawing(1, 2, figsize=(8, 3), config={"font.size": 10})
       d[0, 0].plot(t, X[:, 0], lw=0.9, color="#146c76")
       d[0, 0].set_axis_label("Time", "x", tex=False)
       d[0, 1].plot(X[:, 0], X[:, 2], lw=0.65, color="#914529")
       d[0, 1].set_axis_label("x", "z")
       d.fig.tight_layout()

The left panel retains time. The right panel traces the same rows in
state space. Call ``d.show()`` in an interactive script. For batch jobs
save first, then call ``d.close()``. On a headless machine set
``MPLBACKEND=Agg`` before starting Python.

Figure and axes
---------------

.. autoclass:: hundun.utils.Drawing
   :members:

   ``rows`` and ``cols`` determine the shape of ``d.ax``. ``d.fig`` holds
   the figure. Set ``figsize`` in inches and ``dpi`` in pixels per inch.
   ``space=(wspace, hspace)`` adjusts subplot spacing.

   * ``three=True`` creates all panels in 3D. An integer or sequence
     selects **one-based** panel numbers in row-major order. For
     example, ``Drawing(1, 2, three=2)`` makes ``d[0, 1]`` three-dimensional.
   * ``number=True`` labels panels alphabetically. ``number_place=(x, y)``
     gives the position in axes coordinates and ``number_size`` the font size.
   * ``ax.set_axis_label("x", "y", "z")`` uses math text by default.
     Pass ``tex=False`` for plain strings. Use only two labels on 2D axes.
   * ``config`` updates Matplotlib's global settings. A nonempty dictionary
     replaces the default style for that update. Use ``plt.rc_context()``
     to restore settings after drawing.

.. py:data:: hundun.utils.config_drawing
   :type: dict

   Shared style settings for new drawings. Copy this dictionary before
   editing it. The animation helper changes its label size and padding.

Compare or animate trajectories
-------------------------------

.. code-block:: python

   from hundun import Drawing
   from hundun.models.odes import Lorenz

   _, a = Lorenz(u=[1, 1, 1]).solve_n_times(500)
   _, b = Lorenz(u=[1.01, 1, 1]).solve_n_times(500)
   comparison = Drawing.plot_a_and_b(a, b, name=["A", "B"])
   comparison.fig.savefig("comparison.png", dpi=150)
   comparison.close()

   drawing, animation = Drawing.trajectory_3d(a, interval=30)
   # Keep the animation alive until the window closes.
   drawing.show()

The comparison uses the x-y and z-y projections. The circle marks the
first recorded point and the square the last. The animation uses the
first three coordinates. For a coupled trajectory, pass one oscillator
at a time, for example ``X[:, 0, :]``.

To save a finite animation, use a short trajectory and call
``animation.save("orbit.gif", writer="pillow")`` before ``drawing.show()``.
Set ``shadow=False`` to omit the coordinate projections. The blue trace
shows the orbit and the red points mark the moving end.
