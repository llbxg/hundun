from ...systems import Differential as _Differential


class Lorenz(_Differential):
    r"""Simulate the Lorenz system with state vector :math:`(x, y, z)`.

    .. math::

        \dot{x} &= \sigma (y - x) \\
        \dot{y} &= x (\rho - z) - y \\
        \dot{z} &= xy - \beta z

    The Jacobian of the vector field with respect to :math:`(x,y,z)` is

    .. math::

        J(x,y,z) = \begin{pmatrix}
            -\sigma & \sigma & 0 \\
            \rho-z & -1 & -x \\
            y & x & -\beta
        \end{pmatrix}.

    Parameters
    ----------
    t : float, optional
        Initial time. Defaults to zero.
    u : array_like of shape (3,), optional
        Initial state. The default is the origin, a stationary point.
    h : float, optional
        Integration step size. Defaults to 0.01.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    s : float, optional
        Parameter :math:`\sigma`. Defaults to 10.
    r : float, optional
        Parameter :math:`\rho`. Defaults to 28.
    b : float, optional
        Parameter :math:`\beta`. Defaults to 8/3.

    References
    ----------
    E. N. Lorenz (1963). Deterministic Nonperiodic Flow.
    https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2

    Examples
    --------
    Start away from the equilibrium at the origin. The first recorded
    state follows one classical RK4 step of length 0.01.

    >>> from hundun.models.odes import Lorenz
    >>> model = Lorenz(u=[1, 1, 1])
    >>> times, states = model.solve_n_times(1)
    >>> times.tolist()
    [0.01]
    >>> states[0].round(6).tolist()
    [1.012567, 1.259918, 0.984891]
    """

    def parameter(self, s=10, r=28, b=8/3):
        self.s, self.r, self.b = map(self.dtype.type, (s, r, b))
        self.dim = 3

    def equation(self, t, u):
        s, r, b = self.s, self.r, self.b

        x, y, z = u

        x_dot = s*(y - x)
        y_dot = r*x - y - x*z
        z_dot = x*y - b*z

        return x_dot, y_dot, z_dot

    def jacobian(self):
        s, r, b = self.s, self.r, self.b
        x, y, z = self.u

        j = [[-s, s, 0],
             [r-z, -1, -x],
             [y, x, -b]]

        return j
