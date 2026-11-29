"""Sphinx configuration for meshmanager."""

import meshmanager

project = "meshmanager"
author = "Gianmarco Manzini"
copyright = "2026, Gianmarco Manzini"
version = meshmanager.__version__
release = meshmanager.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_numpy_docstring = True
napoleon_google_docstring = False

exclude_patterns = ["_build"]
html_theme = "alabaster"
