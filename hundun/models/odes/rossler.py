from ...systems import Differential as _Differential


class Rossler(_Differential):
    r"""Rössler oscillator with angular frequency parameter :math:`\omega`.

    .. math::

        \dot{x} &= -\omega y - z \\
        \dot{y} &= \omega x + a y \\
        \dot{z} &= b + z(x-c)

    The Jacobian of the vector field with respect to :math:`(x,y,z)` is

    .. math::

        J(x,y,z) = \begin{pmatrix}
            0 & -\omega & -1 \\
            \omega & a & 0 \\
            z & 0 & x-c
        \end{pmatrix}.

    Parameters
    ----------
    t : float, default=0
        Initial time.
    u : array_like of shape (3,), optional
        Initial coordinates in x, y, z order. Defaults to the origin.
    h : float, default=0.01
        Integration step size.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    omega : float, default=1
        Coefficient :math:`\omega` of the rotation terms in the x-y plane.
    a : float, default=0.15
        Linear growth coefficient in the y equation.
    b : float, default=0.2
        Constant input in the z equation.
    c : float, default=10
        Offset in the factor :math:`x-c` multiplying z.

    Notes
    -----
    Rössler's original equation corresponds to :math:`\omega=1` and
    :math:`(a,b,c)=(0.2,0.2,5.7)`. The defaults for a, b and c follow
    the phase synchronization example of Rosenblum, Pikovsky and Kurths.
    Varying :math:`\omega` lets two oscillators have slightly different
    rotation rates. See :doc:`/synchronization` for a coupled pair.

    References
    ----------
    O. E. Rössler (1976). An equation for continuous chaos.
    https://doi.org/10.1016/0375-9601(76)90101-8

    M. G. Rosenblum, A. S. Pikovsky and J. Kurths (1996).
    Phase Synchronization of Chaotic Oscillators.
    https://doi.org/10.1103/PhysRevLett.76.1804

    Examples
    --------
    Record a trajectory with the parameters from the 1976 paper.

    >>> from hundun.models.odes import Rossler
    >>> original = Rossler(u=[1, 0, 0], omega=1, a=0.2, b=0.2, c=5.7)
    >>> times, states = original.solve_n_times(1000)
    >>> states.shape
    (1000, 3)

    Change the frequency parameter while using hundun's defaults for
    a, b and c.

    >>> model = Rossler(u=[1, 0, 0], omega=1.015)
    >>> times, states = model.solve_n_times(1)
    >>> states[0].round(6).tolist()
    [0.999939, 0.010157, 0.001913]
    """

    def parameter(self, omega=1, a=0.15, b=0.2, c=10):
        self.dim = 3
        self.omega, self.a, self.b, self.c = map(
            self.dtype.type, (omega, a, b, c))

    def equation(self, t, u):
        x, y, z = u
        return (-self.omega*y - z, self.omega*x + self.a*y,
                self.b + z*(x - self.c))

    def jacobian(self):
        x, _, z = self.u
        return [[0, -self.omega, -1],
                [self.omega, self.a, 0],
                [z, 0, x - self.c]]
