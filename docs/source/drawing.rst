Visualization
=============

Use :class:`~hundun.utils.Drawing` for a grid of Matplotlib axes.
Index panels with zero-based ``[row, column]``. Each panel supports
Matplotlib methods and an additional ``set_axis_label`` helper.

.. plot::
   :include-source:
   :alt: A Lorenz trajectory shown as a time series and a projection in the x-z plane.

   from hundun import Drawing
   from hundun.models.odes import Lorenz
   from hundun.utils import plot_style

   t, X = Lorenz(u=[1, 1, 1]).solve_n_times(3500)

   with plot_style():
       d = Drawing(1, 2)
       d[0, 0].plot(t, X[:, 0])
       d[0, 0].set_axis_label("Time", "x", tex=False)
       d[0, 1].plot(X[:, 0], X[:, 2], lw=0.65)
       d[0, 1].set_axis_label("x", "z")

The left panel retains time. The right panel traces the same rows in
state space. Call ``d.show()`` in an interactive script. For batch jobs
save first, then call ``d.close()``. On a headless machine set
``MPLBACKEND=Agg`` before starting Python.

Publication style
-----------------

The bundled :download:`paper.mplstyle <../../hundun/utils/paper.mplstyle>`
sets the default for drawings and exploration plots. Each panel uses
3.5 by 2.6 inches. The default typeface is STIX with matching math text.
Ticks point inward on all sides. PNG output uses 300 dpi. To preserve
vector lines and embedded TrueType fonts, save a PDF.

.. code-block:: python

   from hundun import Drawing

   with Drawing() as d:
       d[0, 0].plot([0, 1, 2], [0, 1, 4])
       d[0, 0].set(xlabel="Time", ylabel="Signal")
       d.save("signal.pdf")

.. autofunction:: hundun.utils.plot_style

   Save the following as ``journal.mplstyle`` to override only selected keys.

   .. code-block:: text

      figure.figsize: 3.35, 2.4
      axes.labelsize: 9
      lines.linewidth: 0.85
      savefig.dpi: 600

   .. code-block:: python

      import numpy as np
      from hundun.exploration import delay
      from hundun.utils import plot_style

      x = np.sin(np.arange(500) * 0.2)
      with plot_style("journal.mplstyle"):
          delay.acf(x, tau_max=40, plot=True, path_save_plot="acf.pdf")

   Use ``with plot_style():`` around ordinary Matplotlib code to get
   the same defaults. The previous settings return when the block ends.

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
   * ``config`` overrides the active style for one drawing. Explicit
     ``figsize`` sets the size of the whole figure. Use ``with Drawing()``
     to apply line, marker and legend settings while adding artists.
     On exit, the context closes only its own figure.

.. py:data:: hundun.utils.config_drawing
   :type: dict

   Shared defaults loaded from the bundled style. For temporary changes
   use :func:`hundun.utils.plot_style` or the drawing's ``config`` argument.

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

   drawing, animation = Drawing.trajectory_3d(a, interval=20, steps_per_frame=2)
   drawing[0, 0].set_box_aspect((1, 1, 1), zoom=0.74)
   # Keep the animation alive until the window closes.
   drawing.show()

The comparison uses the x-y and z-y projections. The circle marks the
first recorded point and the square the last. The animation uses the
first three coordinates. For a coupled trajectory, pass one oscillator
at a time, for example ``X[:, 0, :]``.

Pass the full trajectory to keep the curve smooth. Each frame advances
by ``steps_per_frame`` samples (default 1), drawing every intermediate point.
The final frame always includes the last sample. For a 20 ms interval,
call ``animation.save("orbit.gif", writer="pillow", fps=50)`` before
``drawing.show()``.
Set ``shadow=False`` to omit the coordinate projections. The trace shows
the orbit and the contrasting point marks the moving end.
