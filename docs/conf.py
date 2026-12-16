"""
Configuration file for the Sphinx documentation builder.
"""

#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from sphinx_astropy.conf.v2 import *

project = "wfss-tools"
copyright = "2024-2026, Peter J. Watson"
author = "Peter J. Watson"

import sys
from contextlib import ExitStack
from importlib.metadata import version as get_version

from sphinx.ext.autodoc.mock import mock as mock_imports

release: str = get_version("wfss-tools")
# for example take major/minor
version: str = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# extensions = [
#     "sphinx.ext.autosummary",
#     "sphinx.ext.autodoc",
#     "sphinx.ext.autosectionlabel",
#     "sphinx.ext.intersphinx",
#     "numpydoc",
#     "sphinx_copybutton",
#     "sphinx_automodapi.automodapi",
# ]

automodapi_inheritance_diagram = False
automodapi_toctreedirnm = "api"

# autoapi_dirs = ["../src"]

# Avoid ambiguous section headings, prefix with document name
autosectionlabel_prefix_document = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'furo'
# html_theme = 'sphinx_rtd'
html_theme = "pydata_sphinx_theme"
html_static_path = []
html_theme_options = {
    "github_url": "https://github.com/PJ-Watson/wfss-tools",
    "show_nav_level": 2,
}

# Don't show typehints in description or signature
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_mock_imports = [
    "adelie",
    "bagpipes",
    "bagpipes_extended",
    "drizzlepac",
    "grizli",
    "powerbin",
    "sklearn",
    "stpsf",
]

# Create xrefs for parameter types in docstrings
numpydoc_xref_param_type = True
# Don't make a table of contents for all class methods and attributes
numpydoc_class_members_toctree = False
# Don't show all class members in the methods and attributes list
numpydoc_show_class_members = False
# Don't show inherited class members either
numpydoc_show_inherited_class_members = False

version_link = f"{sys.version_info.major}.{sys.version_info.minor}"
# intersphinx_mapping += {
#     "python": (
#         f"https://docs.python.org/{version_link}",
#         None,
#     ),  # link to used Python version
#     "numpy": ("https://numpy.org/doc/stable", None),
#     "scipy": ("https://docs.scipy.org/doc/scipy", None),
#     "matplotlib": ("https://matplotlib.org/stable", None),
#     "astropy": ("https://docs.astropy.org/en/stable", None),
intersphinx_mapping |= {
    "grizli": ("https://grizli.readthedocs.io/en/latest", None),
    "bagpipes": ("https://bagpipes.readthedocs.io/en/latest", None),
    "pypher": ("https://pypher.readthedocs.io/en/latest/", None),
    "stwcs": ("https://stwcs.readthedocs.io/en/latest/", None),
    "photutils": ("https://photutils.readthedocs.io/en/stable/", None),
    "reproject": ("https://reproject.readthedocs.io/en/stable/", None),
}

# Any `...` defaults to a link
default_role = "autolink"


def setup(app):
    """
    Enable ``autodoc_mock_imports`` before ``sphinx_automodapi`` runs.

    Connects event handlers to the Sphinx application lifecycle so that
    modules listed in ``autodoc_mock_imports`` are mocked prior to
    ``sphinx_automodapi`` collecting and generating stub files, and
    restored once the build finishes.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application object to connect event handlers to.
    """
    mock_stack = ExitStack()

    def _enter_mocks(app):
        if app.config.autodoc_mock_imports:
            mock_stack.enter_context(mock_imports(app.config.autodoc_mock_imports))

    def _exit_mocks(app, exception):
        mock_stack.close()

    # Run before sphinx_automodapi's builder-inited handler (default priority 500)
    app.connect("builder-inited", _enter_mocks, priority=100)
    app.connect("build-finished", _exit_mocks)
