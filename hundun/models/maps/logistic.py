from ...systems import Difference as _Difference


class Logistic(_Difference):
    r"""Iterate the logistic map with scalar state :math:`x_n`.

    .. math::

        x_{n+1} = a x_n (1 - x_n)

    The Jacobian in one dimension is the derivative of the map.

    .. math::

        J(x_n) = \frac{d x_{n+1}}{d x_n} = a(1 - 2 x_n).

    Parameters
    ----------
    t : int, default=0
        Initial iteration index.
    u : float or array_like of shape (1,), optional
        Initial value. The default zero is a fixed point.
    h : int, default=1
        Fixed at one iteration per step.
    dtype : {numpy.float64, numpy.float32}, default=numpy.float64
        Precision of the state and trajectory.
    a : float, default=4.0
        Growth parameter of the map.

    References
    ----------
    R. M. May (1976). Simple mathematical models with very complicated
    dynamics. https://doi.org/10.1038/261459a0

    Examples
    --------
    Start away from zero and extract the single column of the trajectory.

    >>> from hundun.models.maps import Logistic
    >>> model = Logistic(u=0.2)
    >>> times, states = model.solve_n_times(2)
    >>> states.shape
    (2, 1)
    >>> states[:, 0].round(4).tolist()
    [0.64, 0.9216]
    """

    def parameter(self, a=4.0):
        self.a = self.dtype.type(a)
        self.dim = 1

    def equation(self, t, u):
        return self.a * u * (1 - u)

    def jacobian(self):
        j = self.a*(1-2*self.u)
        return j
