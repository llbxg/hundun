from typing import NamedTuple as _NamedTuple, Union as _Union

import numpy as _np


class TimeState(_NamedTuple):
    """Time and state vector at a single step.

    A model returns this pair from ``internal_state``, ``solve()`` and
    ``settle_on_attractor()``. Access the fields by name or unpack them
    as ``t, u``.

    The fields cannot be reassigned, but the array is mutable. At the time
    the pair is returned, ``u`` refers to the model's current state vector.
    Use ``state.u.copy()`` for an independent snapshot. Recorded trajectory
    samples are already copied.

    Examples
    --------
    >>> from hundun.models.maps import Logistic
    >>> from hundun.systems import TimeState
    >>> model = Logistic(u=0.25)
    >>> state = model.solve(*model.internal_state)
    >>> isinstance(state, TimeState)
    True
    >>> t, u = state
    >>> t, u.tolist()
    (1, [0.75])
    >>> state.u is model.u
    True
    """

    t: _Union[int, float]
    """Iteration index for a map or time for a continuous system."""

    u: _np.ndarray
    """State vector of shape (D,) when returned by a model."""


# Keep existing imports and serialized TU instances readable.
TU = TimeState
