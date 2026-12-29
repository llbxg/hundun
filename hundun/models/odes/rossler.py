from ...systems import Differential as _Differential


class Rossler(_Differential):
    r"""Rössler oscillator with angular frequency parameter omega.

    .. math::

        \dot{x} &= -\omega y - z \\
        \dot{y} &= \omega x + a y \\
        \dot{z} &= b + z(x-c)

    The defaults are omega=1, a=0.15, b=0.2 and c=10. Set these as
    keyword arguments alongside the usual t, u, h and dtype options.
    """

    def parameter(self, omega=1, a=0.15, b=0.2, c=10):
        self.dim = 3
        self.omega, self.a, self.b, self.c = map(self.dtype.type, (omega, a, b, c))

    def equation(self, t, u):
        x, y, z = u
        return -self.omega*y - z, self.omega*x + self.a*y, self.b + z*(x - self.c)

    def jacobian(self):
        x, _, z = self.u
        return [[0, -self.omega, -1],
                [self.omega, self.a, 0],
                [z, 0, x - self.c]]
