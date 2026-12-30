"""Sphinx configuration for the hundun API reference."""

from importlib.metadata import version as _version

from hundun.utils import config_drawing

project = "hundun"
release = _version("hundun")
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "matplotlib.sphinxext.plot_directive",
]
napoleon_google_docstring = False
html_theme = "pydata_sphinx_theme"
html_title = project
html_theme_options = {"github_url": "https://github.com/llbxg/hundun"}

plot_rcparams = config_drawing.copy()
plot_formats = [("png", 120)]
plot_html_show_formats = False
plot_html_show_source_link = False

# Keep NumPy shape and default descriptions together as prose.
napoleon_use_param = False
napoleon_use_rtype = False
# External type annotations have no local API page.
nitpick_ignore = [("py:class", "numpy.ndarray")]
