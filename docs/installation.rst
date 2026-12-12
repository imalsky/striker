Installation
============

striker needs Python 3.10 or later. From a clone of the repository:

.. code-block:: bash

   git clone https://github.com/elizakempton/striker.git
   cd striker
   pip install -e .            # add [test] for pytest, [tables] for pandas

The dependencies are ``jax`` 0.12 (>= 0.12.1) (``jax[cuda12]`` for NVIDIA GPUs),
``numpy``, ``matplotlib``, ``h5py``, ``tqdm`` and ``filelock`` (JAX's
compilation cache needs it). Building opacity tables from
raw files also needs ``pandas`` (``pip install -e .[tables]``).

On Apple silicon, run with ``JAX_PLATFORMS=cpu``: JAX's Metal backend has no
float64, which the opacity tables need.

Importing striker sets global JAX options
-----------------------------------------

Importing striker turns on 64-bit floats (``jax_enable_x64``) for the whole
process, because the opacity tables span ~30 decades, and turns on JAX's
on-disk compilation cache (in ``~/.cache/striker_jax``, capped at 2 GB, and
only for programs that take over 0.1 s to compile), which also applies to
other JAX code in the same process. A cache directory you have already set
for JAX is left alone, as is a cache size or minimum compile time you have
set (striker can only tell from the value: a minimum compile time set to
exactly JAX's default, 1.0 s, is still changed to 0.1 s; set it after
importing striker to keep it). ``STRIKER_COMPILATION_CACHE=0`` (or
``false``, ``off``, ``no``, ``none``, ``disable``, or empty) turns the cache
off and ``STRIKER_COMPILATION_CACHE_DIR`` moves it. Float64 mode is turned on
even if ``JAX_ENABLE_X64=0`` is set.

GPU kernels inside ``jax.jit``
------------------------------

The CUDA kernels that run inside ``jax.jit`` and ``jax.vmap`` (as XLA
custom calls) need a C++ compiler, ``g++``, on ``PATH``. At first use striker
compiles a small launcher (``striker/rt/kernels/ffi_launch.cc``) against the
FFI headers of the installed ``jaxlib``. This takes a few seconds and happens
once for each combination of striker source, JAX version and compiler. The
result is cached in ``~/.cache/striker_ffi``; ``STRIKER_FFI_CACHE_DIR`` moves
it. To clear it, delete that directory. Without a compiler, or on a machine
without a CUDA GPU, striker raises ``striker.rt._ffi.FFIError`` that says what
is missing. The launcher itself needs no CUDA toolkit, only the NVIDIA driver.

Tutorial data
-------------

The tutorials and tests read ``tutorials/tutorial_data/`` (~56 MB): RM GCM runs
of HAT-P-12b (clear, and with KCl + ZnS condensate clouds, with their Mie
tables) and two opacity tables. It is not in the repository.

The bundle will be archived on Zenodo (DOI to be added); once the record is
published, download it with:

.. code-block:: bash

   python tutorials/download_tutorial_data.py

.. TODO(release): add the Zenodo DOI and link here and in README.md.

Until then the script says so and exits: ask the striker developers for a
copy of ``tutorial_data/``. With the raw RM GCM output and cross-section
tables, ``python tutorials/make_tutorial_data.py ...`` builds the same bundle
in ``tutorials/tutorial_data/``, wherever it is run from (its docstring lists
the arguments; ``--out`` puts it elsewhere). Tests that need the data skip without it.

Tests
-----

.. code-block:: bash

   pip install -e .[test]
   pytest
