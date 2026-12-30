"""Local Matplotlib settings for hundun figures."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import matplotlib as mpl


def _load(path):
    return dict(mpl.rc_params_from_file(
        str(Path(path).resolve()), use_default_template=False,
        fail_on_error=True))


config_drawing = _load(Path(__file__).with_name("paper.mplstyle"))
_active = ContextVar("hundun_plot_style", default=None)


def _settings(config=None):
    current = _active.get()
    settings = dict(config_drawing if current is None else current)
    if config is not None:
        if isinstance(config, (str, Path)):
            config = _load(config)
        settings.update(config)
    return settings


@contextmanager
def plot_style(config=None):
    """Apply the paper style to hundun and Matplotlib within a with block.

    Pass a local .mplstyle path or a dictionary of overrides. Nested
    blocks inherit the outer settings and restore them on exit.
    """
    settings = _settings(config)
    with mpl.rc_context(rc=settings):
        token = _active.set(settings)
        try:
            yield
        finally:
            _active.reset(token)
