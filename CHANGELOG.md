# Changelog

## 0.2.0 — 2026-12-30

This release changes public APIs and numerical results compared with 0.1.39.
See the [migration guide](docs/source/migration.rst) for replacement calls,
return values and conventions used in the former wiki.

### Breaking changes

- Python 3.12 or later is required. Users can still install with pip.
- Import maps from `hundun.models.maps` and flows from `hundun.models.odes`.
  The `hundun.equations` package re-exports the model classes for compatibility.
  Imports from individual files in the old package must change.
- Discrete maps advance one step per iteration. Single-model trajectories
  always have shape `(samples, components)`, including scalar maps.
  The Runge–Kutta solvers are now `RK4Classical` and `RK2Midpoint`.
- Use `hundun.exploration.delay`, `dimension`, `fractal` and `recurrence`
  for estimators and recurrence plots. Estimators default to `plot=False`.
  Missing threshold crossings return `None`.
- Replace `calc_les` and its variants with `hundun.lyapunov.qr`,
  `perturbation` or `maximum`. Pass a configured model instance and read
  the final exponents, running estimates and elapsed times from the result.
- Development and documentation tools moved from pip extras to uv dependency
  groups. See [development instructions](README.md#development).

### Numerical corrections

- Autocorrelation includes every valid pair. Bartlett thresholds use the
  original record length and preceding positive lags. Mutual information
  uses the available pair count and reports delays in samples.
- FNN and AFN compare the same extendable neighbor in both dimensions.
  Wayland includes the reference displacement and excludes samples without
  future observations. Its prediction horizon counts input rows.
- Recorded states retain their values across later updates. Discarding a
  transient preserves the model step size. Integer initial values no longer
  truncate Runge–Kutta stages.

### Additions

- Select float32 or the default float64. Use `record_trajectory` and
  `clear_trajectory()` to control recording. `TimeState` replaces `TU`,
  which remains available as an alias.
- Simulate Rössler oscillators and coupled flows, measure phase locking
  and compare synchronized trajectories.
- Reconstruct nonuniform delay coordinates, exclude temporal neighbors
  with a Theiler window, count occupied boxes and pairs, and inspect
  local scaling fits. Correlation integrals process distances in blocks.
- Use the bundled Matplotlib style, animated 3D trajectories and the
  [Sphinx examples and gallery](docs/source/gallery.rst).

### Performance

On the [benchmark inputs](benchmarks/README.md), embedding and neighbor
searches ran faster and used less memory. At 3,000 points, FNN peak
process memory fell from 404 to 131 MiB. Some workloads took longer,
including recorded discrete maps, capacity and information dimensions,
and Lyapunov estimation. Numerical conventions changed for several scans.
