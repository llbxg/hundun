# Build the documentation

Run these commands from the repository root using Python 3.12.

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install -e '.[docs]'
python -m sphinx -W -b html docs/source docs/build/html
```

Open [the local documentation](build/html/index.html) in a browser.
MathJax loads from a CDN, so rendering equations requires internet access.

Edit English docstrings in NumPy style and rerun the last command to
refresh the API reference. Use raw docstrings for LaTeX equations.
Keep generated files in the ignored `docs/build/` directory.
