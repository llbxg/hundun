"""Sphinx configuration for the Hundun API reference."""

from importlib.metadata import version as _version

project = "Hundun"
release = _version("hundun")
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_google_docstring = False
html_theme = "pydata_sphinx_theme"
html_title = f"{project} {release}"
html_theme_options = {"github_url": "https://github.com/llbxg/hundun"}
