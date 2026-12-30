# Build and verify the documentation

Run from the repository root. The commands below use Python 3.12 and
a POSIX shell. Reuse an existing virtual environment if available.

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install -e '.[docs]'
export MPLBACKEND=Agg
python -m sphinx -n -W -E -b html docs/source docs/build/html
python -m sphinx -n -W -E -b doctest docs/source docs/build/doctest
python -m http.server 8000 --bind 127.0.0.1 --directory docs/build/html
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

Run `python docs/render_gallery.py` in the same environment. The renderer
runs the worked examples headlessly, including the 12,100-point Hénon
scan and the 50 fps Lorenz animation. Allow several minutes for the run.
Review the 22 PNGs and one GIF under `docs/build/gallery/`. To publish
the reviewed files locally, copy them to `docs/source/gallery/` and
rebuild the HTML. The README reuses six of those files. The four
separate Matplotlib directives are rebuilt by Sphinx.
