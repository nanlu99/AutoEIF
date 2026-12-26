"""Sphinx configuration for the AutoEIF documentation site."""
from __future__ import annotations

import os
import sys

# Make ``autoeif`` importable for autodoc when building from a checkout
# without ``pip install -e .``.
sys.path.insert(0, os.path.abspath(os.path.join("..", "src")))

# -- Project information -----------------------------------------------------
project = "AutoEIF"
author = "The AutoEIF Authors"
copyright = "2026, The AutoEIF Authors"

try:
    from autoeif._version import __version__ as _v
except Exception:  # pragma: no cover - autoeif not importable
    _v = "0.5.1"

version = _v
release = _v

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_parser",
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]

# Generate `#slug` anchors for headings up to level 3, so in-page links of the
# form `[text](#heading-slug)` resolve (an unresolved one is a build failure
# under -W).
myst_heading_anchors = 3

myst_enable_extensions = [
    "amsmath",
    "deflist",
    "fieldlist",
    "linkify",
    "dollarmath",
    "colon_fence",
]

# A ```math block is a displayed formula here, as it is on GitHub. (Inside $$ ... $$ GitHub reads
# \, \{ and \| as Markdown and drops the backslash.)
myst_fence_as_directive = ["math"]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- HTML output --------------------------------------------------------------
html_theme = "sphinx_book_theme"
html_title = f"AutoEIF {release}"
html_theme_options = {
    # ``use_repository_button``/``use_issues_button`` build their URLs from
    # these three keys; sphinx-book-theme fails the build without them.
    "repository_url": "https://github.com/nanlu99/AutoEIF",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
    "show_toc_level": 2,
    "logo": {"text": "AutoEIF"},
}

# -- Notebook execution -------------------------------------------------------
# Use the stored outputs of the notebooks; do not re-execute them, so the docs
# build needs no kernel.
nbsphinx_execute = "never"
nbsphinx_allow_errors = True

# -- Autodoc ------------------------------------------------------------------
autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    "show-inheritance": True,
    "undoc-members": True,
    "exclude-members": "__weakref__,__init__,__post_init__",
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"

napoleon_google_docstring = True
napoleon_numpy_docstring = True

# -- Intersphinx --------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "sympy": ("https://docs.sympy.org/latest", None),
    "scikit-learn": ("https://scikit-learn.org/stable", None),
}

# -- Misc ---------------------------------------------------------------------
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
