from ...systems import Difference as _Difference


class Henon(_Difference):
    r"""Iterate the Hénon map with state :math:`(x_n, y_n)`.

    .. math::

        x_{n+1} &= 1 - a x_n^2 + y_n \\
        y_{n+1} &= b x_n

    Both components use the state at iteration :math:`n`.
    The Jacobian with respect to that state is

    .. math::

        J(x_n,y_n) = \begin{pmatrix}
            -2 a x_n & 1 \\
            b & 0
        \end{pmatrix}.

    Parameters
    ----------
    t : int, default=0
        Initial iteration index.
    u : array_like of shape (2,), optional
        Initial coordinates in x, y order. Defaults to the origin.
        Some initial conditions yield unbounded orbits.
    h : int, default=1
        Fixed at one iteration per step.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    a : float, default=1.4
        Coefficient of the negative quadratic term in the x update.
    b : float, default=0.3
        Multiplier of the current x coordinate in the y update.

    References
    ----------
    M. Hénon (1976). A two-dimensional mapping with a strange attractor.
    https://doi.org/10.1007/BF01608556

    Examples
    --------
    Starting at the origin gives (1, 0) after the first iteration.

    >>> from hundun.models.maps import Henon
    >>> model = Henon(u=[0, 0])
    >>> times, states = model.solve_n_times(2)
    >>> times.tolist()
    [1, 2]
    >>> states.round(4).tolist()
    [[1.0, 0.0], [-0.4, 0.3]]
    """

    def parameter(self, a=1.4, b=0.3):
        self.a, self.b = self.dtype.type(a), self.dtype.type(b)
        self.dim = 2

    def equation(self, t, u):
        x, y = u

        x_next = 1-self.a*x**2 + y
        y_next = self.b*x

        return x_next, y_next

    def jacobian(self):
        x, _ = self.u

        j = [[-self.a*2*x, 1],
             [self.b,      0]]

        return j
