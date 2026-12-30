"""Hold the transmitted Lorenz x coordinate fixed within each step."""

import matplotlib.pyplot as plt
import numpy as np

from hundun import Drawing
from hundun.models.odes import Lorenz
from hundun.systems import Synchronization, coupling_oneway
from hundun.utils import plot_style


class SampledLorenz(Lorenz, Synchronization):
    def signal(self):
        self.sent = self.u[0]
        return self.sent

    def leading(self, t, u):
        return self.supporting(t, u, self.sent)

    def supporting(self, t, u, received):
        x, y, z = u
        return (self.s * (y - x), received * (self.r - z) - y,
                received * y - self.b * z)


with plot_style():
    drive = SampledLorenz(u=[1, 1, 1])
    response = SampledLorenz(u=[2, 3, 4])
    coupling_oneway(drive, response, N=1000)
    comparison = Drawing.plot_a_and_b(drive.u_seq, response.u_seq,
                                      name=["Drive", "Response"])
    error = np.abs(drive.u_seq - response.u_seq)
    fig, ax = plt.subplots()
    ax.semilogy(drive.t_seq, np.ma.masked_equal(error, 0))
    ax.set(xlabel="Time", ylabel="Absolute error")
    ax.legend(["x", "y", "z"])
    plt.show()
