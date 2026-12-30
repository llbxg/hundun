# Build and verify the documentation

Run from the repository root with [uv](https://docs.astral.sh/uv/)
and a POSIX shell. The first command creates or updates `.venv` with
the default development tools and the documentation dependencies.

```sh
uv sync --locked --group docs
export MPLBACKEND=Agg
uv run --locked --group docs python -m sphinx -n -W -E -b html docs/source docs/build/html
uv run --locked --group docs python -m sphinx -n -W -E -b doctest docs/source docs/build/doctest
uv run --locked --group docs python -m http.server 8000 --bind 127.0.0.1 --directory docs/build/html
```

Open [the local site](http://localhost:8000/). The server runs until
interrupted. MathJax loads from a CDN. Internet access is needed for
typeset equations in the browser.

Keep generated files under the ignored ``docs/build/`` directory. Write
English NumPy-style docstrings and use raw strings for LaTeX. Put longer
walkthroughs in ``docs/source/``. The HTML builder runs Matplotlib
``plot`` directives to produce figures. The doctest builder checks
interactive examples with ``>>>`` prompts. Plain ``code-block`` examples
need a separate run. Use fixed initial states for reproducible examples.

## Refresh the fixed gallery

Run `uv run --locked --group docs python docs/render_gallery.py` in the same environment. The renderer
runs the worked examples headlessly, including the 12,100-point Hénon
scan and the 50 fps Lorenz animation. Allow several minutes for the run.
Review the 22 PNGs and one GIF under `docs/build/gallery/`. To publish
the reviewed files locally, copy them to `docs/source/gallery/` and
rebuild the HTML. The README reuses six of those files. The four
separate Matplotlib directives are rebuilt by Sphinx.
