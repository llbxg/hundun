# hundun

[![CI](https://github.com/llbxg/hundun/actions/workflows/ci.yaml/badge.svg)](https://github.com/llbxg/hundun/actions/workflows/ci.yaml)
[![Line coverage](https://img.shields.io/badge/coverage-88.3%25-00816D)](#coverage)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB)](pyproject.toml)
[![PyPI version](https://img.shields.io/pypi/v/hundun)](https://pypi.org/project/hundun/)
[![License MIT](https://img.shields.io/badge/license-MIT-00816D)](LICENSE.txt)
[![Sphinx documentation](https://img.shields.io/badge/docs-Sphinx-176990)](docs/README.md)

hundun is a Python library for the exploration of chaos.

Simulate discrete maps and continuous dynamical systems, analyze
nonlinear time series, and study synchronization.

## Installation

hundun requires Python 3.12 or later. Install it from [PyPI](https://pypi.org/project/hundun/).

```sh
pip install hundun
```

## Quick start

Simulate the Lorenz system and reconstruct delay coordinates from its
first component.

```python
from hundun.models.odes import Lorenz
from hundun.exploration import embedding

model = Lorenz(u=[1, 1, 1])
model.solve_n_times(2000, record_trajectory=False)
times, states = model.solve_n_times(3000)
E = embedding(states[:, 0], T=12, D=3)
assert E.shape == (2976, 3)
```

[Build the Sphinx documentation](docs/README.md) to explore the equations,
numerical methods and worked examples. The [migration guide](docs/source/migration.rst)
covers imports and trajectory handling in older examples. See the
[changelog](CHANGELOG.md) for changes since 0.1.39.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
run these commands from the repository root. The project pins Python
3.12 for local development. The lockfile records the resolved dependencies.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked flake8 hundun
uv build
```

For documentation builds, add the `docs` group as described in the
[documentation guide](docs/README.md).
See the [release guide](docs/releasing.md) for CI checks and PyPI publishing.

### Coverage

Run `uv run --locked python scripts/coverage_report.py` to measure line
coverage of `hundun` with the unit tests and open `build/coverage/index.html`
to inspect missed lines. The badge records the Python 3.12 result on
Linux. Add `--update-badge` to refresh it before committing. CI reports
the current value in the job summary and warns if the badge differs.

## Gallery

See the [worked examples](docs/source/examples) for executable scripts.
The [gallery renderer](docs/render_gallery.py) generates these figures with
fixed initial conditions and the bundled publication style.

### [Lorenz trajectory](docs/source/drawing.rst)

![Animated Lorenz trajectory and coordinate projections](docs/source/gallery/trajectory_3d.gif)

### [Autocorrelation](docs/source/exploration.rst)

![Estimated delays for the three components of a Lorenz trajectory](docs/source/gallery/est_lag_w_acf.png)

### [Capacity dimension](docs/source/dimensions.rst)

![Box counts and local scaling estimates for a Hénon orbit](docs/source/gallery/dimension_capacity.png)

### [Recurrence plot](docs/source/recurrence.rst)

![Recurrence plot using a custom distance transformation](docs/source/gallery/show_recurrence_plot2.png)

### [Lyapunov exponents](docs/source/lyapunov.rst)

![Running estimates of the two Hénon exponents](docs/source/gallery/calc_les-Henon0.png)

### [Lorenz with and without a Jacobian](docs/source/lyapunov.rst)

![Comparison of QR and trajectory-based estimates](docs/source/gallery/calc_les-Lorenz.png)
