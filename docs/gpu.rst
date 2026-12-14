GPU kernels
===========

striker runs on CPUs and GPUs through JAX. On an NVIDIA GPU, some steps
also run as CUDA or Pallas kernels. This page says which kernel runs when,
what the kernels need, and their limits.

Forward emission
----------------

``emission()`` solves each visible column with the two-stream method and sums
the columns over the disc. ``choose_kernel`` picks one of two paths for the
solve, and ``phase_curve`` adds a third:

``'block'``
   When: no clouds, no Doppler, no ``full_solve``, and every wavelength of the
   table. How: each cell's opacity is interpolated in (T, P) once per block of
   64 wavelengths, and the solve is ``thermal_pure_absorption``. On a GPU in
   float32, CUDA kernels run over every wavelength instead
   (``striker.rt.column_cuda``). Without NVRTC, or when they raise
   ``column_cuda.Unsupported`` (for example, the table rows do not fit in
   shared memory), the Pallas kernel ``striker.rt.column_kernel`` runs. The
   CUDA kernels' spectra differ from the other paths at float32 rounding, up
   to about 4e-7 relative; the Pallas kernel follows the XLA path's order of
   operations (below).
``'point'``
   When: anything else: clouds, Doppler, ``full_solve``, or a subset of the
   wavelengths. How: the opacity is looked up per wavelength, and shifted per
   cell with Doppler. The solve is ``thermal_pure_absorption`` without
   clouds, and the full ``two_stream`` with clouds or ``full_solve``.
``'phases'``
   When: ``phase_curve`` with ``slant_sampling=False`` and no clouds,
   Doppler, ``full_solve`` or ``return_columns`` (``slant_sampling`` is on by
   default). How: the ``'block'`` lookup and the Planck functions, shared by
   every phase.

The Pallas kernel walks one column up its layers for a block of wavelengths,
in registers. Its table lookup is the ``'block'`` path's, and its layer terms
and upward recursion are ``thermal_pure_absorption``'s, in the same order of
operations. On an RTX 6000 Ada its column intensities equal the XLA path's
bit for bit, on a test grid with layer optical depths up to 1e13. On the
production GCM grid (31,783 wavelengths), at four temperature fields and two
phases, the disc-summed spectra agreed to 1e-15 relative; the float64 sums run
in another order. The XLA path writes every layer's optical depth, Planck
function and source term to memory, and loops over blocks of 64 wavelengths.
The kernel keeps them in registers, and is about 5 times faster there. It
holds every column's intensity at once: about 1.5 GB with the float64 disc
sum on the production grid. The CPU keeps the XLA path.

The limb of forward emission is summed by ``Transit3D.limb_emission``. On a
GPU in float32, with any ``kappa_blend`` but ``'linear'``, no clouds, deck or
Doppler, no returned rays and NVRTC available, it runs as CUDA kernels
(``striker.rt.limb_cuda``).

Retrieval models
----------------

``Emission3D`` runs its disc and limb as CUDA kernels when its model is
float32 and its ``TableOpacity`` is on a GPU. The section "CUDA kernels" of
:doc:`retrievals` says which models and calls take the JAX path instead, and
how the kernels' shared memory is sized: ``temperature_range`` and
``max_table_rows`` set the budget of table rows.

Requirements
------------

- An NVIDIA GPU and its driver. The kernels need no CUDA toolkit.
- NVRTC, which compiles the kernel files in ``striker/rt/kernels`` at first
  use. Without it, forward emission's ``'block'`` path uses the Pallas kernel.
- ``g++`` on ``PATH``, for the kernels that run inside ``jax.jit`` and
  ``jax.vmap`` (as XLA custom calls).

At first use, striker compiles a small launcher
(``striker/rt/kernels/ffi_launch.cc``) against the FFI headers of the
installed ``jaxlib``. This takes a few seconds. It happens once for each
combination of striker source, JAX version and compiler. The result is cached
in ``~/.cache/striker_ffi``; ``STRIKER_FFI_CACHE_DIR`` moves it. To clear it,
delete that directory. Without a compiler, or on a machine without a CUDA
GPU, striker raises ``striker.rt._ffi.FFIError``, which says what is missing.
The launcher needs no CUDA toolkit, only the NVIDIA driver.

When a kernel cannot run
------------------------

A model that cannot use its kernels runs the plain JAX path. ``Emission3D``
logs once why. Results agree with the JAX path to float32 rounding.

Limits
------

- The kernels are tested on one GPU.
- The Pallas column kernel uses JAX's Triton backend, which JAX has
  deprecated. It must be ported before JAX removes that backend.
- ``Emission3D``'s kernel path sizes its shared memory for every pressure
  node of the temperature range it is built for. A call that needs more rows
  gives NaN.
