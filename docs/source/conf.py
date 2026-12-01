"""Sphinx configuration of the agronomy documentation."""

from datetime import datetime

import agronomy


project = "Agronomy"
author = "Théo Rudkiewicz"
copyright = f"2026-{datetime.now().year}, {author}"
version = agronomy.__version__
release = agronomy.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["build"]

# -- MyST (Markdown) ---------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# -- autodoc / numpydoc ------------------------------------------------------
autosummary_generate = True
autodoc_default_options = {"inherited-members": False}
numpydoc_show_class_members = False

# :gh:`123` -> link to pull request / issue #123 (used in whats_new.rst).
extlinks = {"gh": ("https://github.com/growingnet/agronomy/pull/%s", "#%s")}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

# -- HTML --------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/growingnet/agronomy",
    "navigation_with_keys": False,
    "show_toc_level": 1,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "footer_start": ["copyright"],
}
html_static_path: list[str] = []
