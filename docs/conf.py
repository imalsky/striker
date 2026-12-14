"""Sphinx configuration for the striker documentation."""
import os
import pathlib
import shutil
import sys

# striker sets global JAX options on import: keep the docs build on the CPU
# (no float64 on Metal) and do not write a compilation cache.
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('STRIKER_COMPILATION_CACHE', '0')

DOCS = pathlib.Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))

import striker  # noqa: E402

# -- Project information -----------------------------------------------------

project = 'striker'
author = 'striker developers'
copyright = '2026, striker developers'
version = striker.__version__
release = striker.__version__

# -- General configuration ---------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'myst_parser',
    'nbsphinx',
]

source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '**.ipynb_checkpoints']

# Google-style docstrings.
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
# An Attributes section becomes a field list: autodoc already lists the
# attributes, and a second entry for each is a duplicate.
napoleon_use_ivar = True

autodoc_default_options = {
    'members': True,
    'show-inheritance': True,
    'member-order': 'bysource',
}
autodoc_typehints = 'description'

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'jax': ('https://docs.jax.dev/en/latest/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

# -- Tutorials ---------------------------------------------------------------
# The notebooks live in ../tutorials and are rendered with their stored
# outputs: they need a ~56 MB data bundle that is not available on Read the
# Docs, so they are never executed here. Sphinx only reads sources under
# docs/, so they are copied into docs/tutorials/ (git-ignored) at build time;
# a plain copy works everywhere, unlike symlinks or an extra extension.
nbsphinx_execute = 'never'
nbsphinx_allow_errors = True

_tutorials_src = ROOT / 'tutorials'
_tutorials_dst = DOCS / 'tutorials'
_tutorials_dst.mkdir(exist_ok=True)
for _nb in sorted(_tutorials_src.glob('*.ipynb')):
    _target = _tutorials_dst / _nb.name
    if (not _target.exists() or _target.stat().st_mtime < _nb.stat().st_mtime):
        shutil.copy2(_nb, _target)

# -- HTML output -------------------------------------------------------------

html_theme = 'sphinx_book_theme'
html_title = 'striker'
html_static_path = ['_static']
html_theme_options = {
    'repository_url': 'https://github.com/elizakempton/striker',
    'repository_branch': 'main',
    'path_to_docs': 'docs',
    'use_repository_button': True,
    'use_issues_button': True,
    'use_edit_page_button': True,
    'use_download_button': True,
    'show_toc_level': 2,
    # Transparent logos, one per colour theme (the arrow and wordmark are
    # lightened for the dark theme).
    'logo': {
        'image_light': '_static/striker_light.png',
        'image_dark': '_static/striker_dark.png',
    },
}

# Each tutorial page links back to its notebook on GitHub.
nbsphinx_prolog = r"""
.. note::

   This page is a Jupyter notebook:
   `download it from GitHub <https://github.com/elizakempton/striker/blob/main/tutorials/{{ env.docname.split('/')[-1] }}.ipynb>`__
   to run it yourself.
"""
