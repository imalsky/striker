Installation
============

striker needs Python 3.12 or later. From a clone of the repository:

.. code-block:: bash

   git clone https://github.com/elizakempton/striker.git
   cd striker
   pip install -e .            # add [test] for pytest, [tables] for pandas

The dependencies are ``jax`` >= 0.12.1 and < 0.13 (``jax[cuda12]`` for NVIDIA
GPUs), ``numpy``, ``matplotlib``, ``h5py``, ``tqdm`` and ``filelock`` (JAX's
compilation cache needs it). Building opacity tables from raw files also needs
``pandas`` (``pip install -e .[tables]``).

On Apple silicon, run with ``JAX_PLATFORMS=cpu``: JAX's Metal backend has no
float64, which the opacity tables need.

Importing striker sets global JAX options
-----------------------------------------

Importing striker turns on 64-bit floats and JAX's compilation cache for the
whole process. :doc:`settings` says what changes and how to turn the cache
off or move it.

GPU kernels
-----------

On an NVIDIA GPU some steps run as CUDA kernels. They need the NVIDIA driver,
NVRTC and, inside ``jax.jit``, ``g++``. :doc:`gpu` says which kernel runs
when, and what it needs.

Tutorial data
-------------

The tutorials and tests read ``tutorials/tutorial_data/`` (~56 MB): RM GCM runs
of HAT-P-12b (clear, and with KCl + ZnS condensate clouds, with their Mie
tables) and two opacity tables. It is not in the repository.

The bundle is not published yet. It is meant to be archived on Zenodo (DOI to
be added). The script that downloads it, checks its SHA-256 checksum and
unpacks it is:

.. code-block:: bash

   python tutorials/download_tutorial_data.py

.. TODO(release): add the Zenodo DOI and link here and in README.md.

The script holds placeholders for the DOI, the URL and the checksum. Today it
prints that there is nothing to download and exits. Ask the striker
developers for a copy of ``tutorial_data/`` and put it in ``tutorials/``.

With the raw RM GCM output and cross-section tables,
``python tutorials/make_tutorial_data.py ...`` builds the same bundle in
``tutorials/tutorial_data/``, wherever it is run from. Its docstring lists the
arguments, and ``--out`` puts the bundle elsewhere. Tests that need the data
skip without it.

Tests
-----

.. code-block:: bash

   pip install -e .[test]
   pytest
