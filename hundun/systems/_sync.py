from abc import ABC as _ABC, abstractmethod as _abstractmethod
from collections import deque as _deque
from inspect import getfullargspec as _getfullargspec
from itertools import cycle as _cycle

import numpy as _np


class Synchronization(_ABC):
    """Signal interface for continuous drive and response models."""
    _signal_seq = None

    @_abstractmethod
    def signal(self):
        """Return the transmitted value for the current state."""

    @_abstractmethod
    def leading(self):
        """Implement the drive derivative as leading(self, t, u)."""

    @_abstractmethod
    def supporting(self):
        """Implement supporting(self, t, u, received) for the response."""

    def set_model(self, shift=0):
        """Return a cycle of drive and response methods, rotated by shift."""
        dq = _deque([self.leading, self.supporting])
        dq.rotate(shift)
        self._cyc = _cycle(dq)
        return self._cyc

    def _sync(self):
        return next(self._cyc)

    def get_signal(self):
        """Record and return the current signal without stepping."""
        if self._signal_seq is None:
            self._signal_seq = []

        signal = self.signal()
        self._signal_seq.append(signal)
        return signal

    @property
    def signal_seq(self):
        """Transmitted values as an array after the first get_signal() call."""
        return _np.array(self._signal_seq)

    @property
    def sync(self):
        """Next method in the cycle initialized by set_model()."""
        try:
            return next(self._cyc)
        except AttributeError:
            raise AttributeError(f'need {self.__class__.__name__}.set_model()')


def _make_parameter(func, params):
    signals = _getfullargspec(func).args
    params = {s: p for s, p in zip(signals[3:], params)}
    params['f'] = func
    return params


def _check_oscillator(oscillators):
    for o in oscillators:
        if not isinstance(o, Synchronization):
            raise TypeError(
                f'{o.__class__.__name__} need to have Synchronization')


def coupling_oneway(o1, o2, N, **params):
    """Advance two signal-enabled continuous models for N steps.

    Pass a drive o1 and response o2 with matching times and step sizes.
    Both signals are sampled before either model advances. Extra keywords
    are passed to each solve call. Return the two updated instances.
    """
    _check_oscillator([o1, o2])

    for _ in range(N):
        signal1 = o1.get_signal()
        signal2 = o2.get_signal()

        params1 = _make_parameter(o1.leading, [signal2])
        params2 = _make_parameter(o2.supporting, [signal1])

        o1.solve(*o1.internal_state, **dict(params1, **params))
        o2.solve(*o2.internal_state, **dict(params2, **params))

    return o1, o2
