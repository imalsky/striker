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
   64 wavelengths, and the solve is ``thermal_pure_absorption``. The disc sum
   runs on one of three kernels, tried in this order:

   - CUDA kernels (``striker.rt.column_cuda``). They run when the temperatures
     and the table are float32 and on a GPU (the default ``dtype`` is
     float32), NVRTC is available, and the call needs only the total flux. A
     call with ``return_columns=True``, or ``emission_contribution`` with
     ``by='lat'`` or ``by='lon'``, skips them.
   - The Pallas kernel ``striker.rt.column_kernel``. It runs when the CUDA
     kernels are not used, the temperatures and the table are float32 on a
     GPU, the table has fewer than 2**31 values, and the call needs only the
     total flux. The CUDA kernels are not used when NVRTC is missing, or when
     they raise ``column_cuda.Unsupported`` (for example, the table rows do
     not fit in shared memory).
   - The XLA path, in every other case, on a CPU too.

   The CUDA kernels' spectra differ from the other paths at float32
   rounding, up to about 4e-7 relative. The Pallas kernel follows the XLA
   path's order of operations (below).
``'point'``
   When: anything else: clouds, Doppler, ``full_solve``, or a subset of the
   wavelengths. How: the opacity is looked up per wavelength, and shifted per
   cell with Doppler. The solve is ``thermal_pure_absorption`` without
   clouds, and the full ``two_stream`` with clouds or ``full_solve``.

   Three of these cases run on CUDA column kernels instead. Two take
   ``column_cuda.flux_ffi``, the kernels ``Emission3D`` uses: Doppler
   shifts, and clouds that are gray and do not scatter (an opaque deck with
   albedo 0, the default of ``gray_deck``, or a thin gray absorber). Such
   clouds add a gray kappa to each cell, and the solve is
   ``thermal_pure_absorption``: without scattering it equals ``two_stream``
   to rounding (1e-15 in float64), and there is no reflected light. The
   third takes ``scatter_cuda.flux_ffi``: clouds that scatter or whose
   extinction changes with wavelength, with or without Doppler shifts and
   reflected light. It solves ``two_stream``'s equations in float32 by
   another arithmetic ("The float32 solve with scattering" in
   :doc:`method_emission`). The conditions are those of the ``'block'``
   path's CUDA kernels (float32 on a GPU, NVRTC, the total flux, every
   wavelength, no ``full_solve``), and three more:

   - ``g++``, for the launcher of the XLA custom calls (below);
   - the table rows that the cells use fit in a block's shared memory (see
     "When a kernel cannot run");
   - with Doppler, a wavelength grid that is ln-uniform to 1e-5 pixel
     (``emission.KERNEL_LN_UNIFORM``). The kernels shift by the grid's mean
     step, and the ``'point'`` kernel by the wavelengths themselves: on a
     test grid 0.008 pixel off, the two differ by 7e-5. A grid from
     ``OpacityTable.to_ln_uniform`` is exact. A grid with a file's rounding
     (about 1e-3 pixel) keeps the ``'point'`` kernel, with a warning.

   With Doppler the kernels read a copy of the table with more pixels on
   each side: the fastest line-of-sight speed in pixels plus 2, rounded up to
   a multiple of 4 (4 pixels for 8 km/s at R = 10,000, 32 for 8 km/s at
   R = 10⁶). A cloud whose optical depth through a cell float32 cannot hold
   keeps the ``'point'`` kernel.

   These spectra differ from the ``'point'`` kernel's at float32 rounding:
   up to 5e-7 of the largest flux against the float64 model on a test grid,
   and 3e-7 on a GCM grid at 31,783 wavelengths. With Doppler the float32
   ``'point'`` kernel itself is 1.3e-5 from the float64 model on the test
   grid and 5e-5 on the GCM grid, because it shifts float32 wavelengths; the
   CUDA kernels compute each cell's shift in float64. So a float32 spectrum
   with Doppler on a GPU moved by up to that much when these kernels came
   in, toward the float64 model. ``emission_contribution`` by level with
   such clouds and ``wavelength_stride=1`` also runs these float32 kernels,
   as it does for a clear atmosphere: a level's change below about 1e-6 of
   the flux is rounding. (With a larger stride it solves a subset of the
   wavelengths, on the ``'point'`` kernel.) With clouds that scatter, the
   disc's thermal flux is within 5e-7 of the float64 model on the test
   grid and 7e-7 on the GCM grid with Mg2SiO4 clouds, and the reflected flux
   within 4e-7 of its largest value on the test grid and 7e-8 on the GCM
   grid. With Doppler shifts as well, the GCM
   grid's spectrum is 7e-5 to 4e-4 from the float64 model, as the clear
   Doppler kernels' is (8e-5 to 3e-4): that is the shifted lookup on that
   table, not the clouds.

   An ``EmissionModel`` starts these columns before its setup from the
   second call on, as it does the clear columns, so they run beside the
   limb's kernels. The setup does not wait for the limb either: the limb's
   result and the check of the top's optical depth are collected at the end
   of the call, so the host's part of the columns runs while the limb's
   kernel does. On the production GCM grid (48 × 96 × 60 cells, 31,783
   wavelengths, an RTX 6000 Ada, idle cores) a call takes 0.08 s with
   Doppler shifts, with or without an opaque deck, and 0.06 s with the deck
   alone, against 0.065 s clear. The ``'point'`` kernel and the XLA limb took
   2.5 s with Doppler shifts and 7.3 s with the deck. The columns with
   clouds that scatter start the same
   way, unless the clouds follow the temperature (a cloud given as a
   function of T): such columns start after the setup. With Mg2SiO4 clouds
   a call takes 0.08 s on the day side and 0.10 s on the night side, where
   more columns are cloudy, against about 9 s on the float64 ``'point'``
   kernel (calls in a row, as a retrieval makes them: the card slows after
   about 0.1 s of work without a pause). Such a call is bound by the GPU:
   the scattering kernel and the limb's run one after the other, and 2 ms
   of host work follow them. The time grows with the cloudy cells: 0.12 to
   0.19 s with a haze in every layer, and 0.10 to 0.12 s with those clouds
   and Doppler shifts. Those clouds with an opaque deck, without
   starlight, take 0.10 s. With reflected light a call takes 0.10 s
   (0.13 s with Doppler shifts): the ``'tau=2/3'`` radius the reflected
   light needs comes from the limb kernels' own walk (below).
``'phases'``
   When: ``phase_curve`` with ``slant_sampling=False`` and no clouds,
   Doppler, ``full_solve`` or ``return_columns`` (``slant_sampling`` is on by
   default). How: the ``'block'`` lookup and the Planck functions, shared by
   every phase. This path runs in XLA only: it uses neither the CUDA nor the
   Pallas kernel.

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

The limb of forward emission (``emitting_radius='limb'``) is summed by
``Transit3D.limb_emission``. It runs as CUDA kernels
(``striker.rt.limb_cuda``) when all of these hold:

- the opacity is a table (``TableOpacity``) on a GPU, and the model is
  float32;
- ``kappa_blend`` is not ``'linear'``;
- no returned rays (``return_columns``);
- NVRTC is available.

Doppler shifts, an opaque deck and clouds run in the same kernels, through
``limb_cuda.sums_ffi``. The deck is the hard surface of the XLA path: it adds
its optical depth to each crossing below its top, and a near-side crossing
there emits at the temperature of the surface that the ray meets
(``fast_transit.limb_surface``). On a test grid the limb sums are within
1e-7 of the float64 XLA path's. A cloud that is not an opaque deck is
extinction on the limb: each crossing adds its clouds' optical depth, from
the clouds' table at the crossing's wavelengths (the clouds are not Doppler
shifted, as on the XLA path). The kernels have no gradient for a call with
clouds: ``sums_ffi`` raises ``TypeError`` under ``jax.grad``, also for a
gradient in the cloud fields alone.

A block of the sums' kernels holds 128 rays, and 256 with Doppler shifts.
The partial sums are kept per 128 rays whatever the block's size, so the
size changes no bit of the result. It was chosen by measurement on the
production grid: with shifts, blocks of 256 rays take 5 to 13 ms less a
call than blocks of 128 (clear 84 to 80 ms, Mg2SiO4 clouds 113 to 100 ms),
384 gain nothing and 512 about half; without shifts 128 is as fast, and the
adjoint kernel is 15 % slower with 256 and keeps 128. The cause was not
found.

The same walk gives the ``'tau=2/3'`` radii
(``Transit3D.limb_emission(radius=True)``): the radius where a limb ray's
chord optical depth reaches 2/3, for the reflected light and for
``emitting_radius='tau=2/3'``. A ray goes on adding optical depth after its
emission is complete, and a second kernel reduces the rays' depths to the
radius, as ``rt.emission.tau_radius`` does. On the HAT-P-32b case the radii
are within 6e-9 of the transmission model's and Fp/Fs within 1e-8.
``emitting_radius='tau=2/3'`` then takes 0.08 s clear and 0.10 s with
Mg2SiO4 clouds (0.38 s and 1.3 s as an XLA pass). The walk keeps one
phase's ray depths on the device, 4 bytes per ray and wavelength (0.73 GB
here), whatever the count of phases. An opaque deck is a hard surface: its
depth is in the limb's sums but not in the kept depths, and its top bounds
the radius from below, as in ``tau_radius``. With a deck at 0.1 bar,
``'tau=2/3'`` takes 0.09 s, and Mg2SiO4 clouds with reflected light 0.14 s
(0.36 s and 0.48 s as an XLA pass). The transmission model still
gives the radii in three cases: with ``RADII_STATE_BLEND`` (the walk blends
ln kappa), where those depths do not fit ``max_memory_gb`` beside the layout
and the table (with a warning), and wherever the kernels do not run.

Otherwise the XLA path runs. The kernels can also raise
``limb_cuda.Unsupported``: for example, the limb crossings exceed the kernels'
int32 indices, an input or the Planck function is not finite, or the table
rows do not fit in shared memory. The XLA path then runs for that call.

Retrieval models
----------------

``Emission3D`` runs its disc and limb as CUDA kernels when all of these hold:

- the provider is a float32 ``TableOpacity`` and its table is on a GPU;
- NVRTC is importable, the launcher builds, and the table-row budget fits in
  a block's shared memory (see "When a kernel cannot run").

``Emission3D`` decides this when it is built (``uses_kernels``). A call to
``model`` with ``abundances`` takes the JAX path. A gray deck
(``cloud_top_pa``), Doppler shifts and clouds run in the kernels. Reverse
mode (``jax.grad``) through them runs adjoint kernels, ``column_adjoint``
and ``limb_adjoint`` in the same kernel files: see "Gradients" in
:doc:`retrievals`. With clouds the kernels have no reverse mode, and a
gradient runs the JAX path.

The section "CUDA kernels" of :doc:`retrievals` says which models and calls
take the JAX path instead, and how the kernels' shared memory is sized: each
launch for the table rows the call uses, up to the budget that
``temperature_range`` and ``max_table_rows`` set.

Requirements
------------

- An NVIDIA GPU and its driver. The kernels need no CUDA toolkit.
- NVRTC, which compiles the kernel files in ``striker/rt/kernels`` at first
  use. It comes from the ``nvidia-cuda-nvrtc`` wheel (CUDA 12; the module
  ``nvidia.cuda_nvrtc``), which a ``jax[cuda12]`` install brings. Without it,
  forward emission's ``'block'`` path uses the Pallas kernel, and
  ``Emission3D`` uses the JAX path.
- ``g++`` on ``PATH``, only for the kernels that run inside ``jax.jit`` and
  ``jax.vmap`` as XLA custom calls. ``Emission3D`` uses them, and forward
  ``emission()`` with Doppler shifts, clouds, or the ``'tau=2/3'`` radii
  (also those of the reflected light). A clear forward call without these
  does not.

At first use of those kernels, striker compiles a small launcher
(``striker/rt/kernels/ffi_launch.cc``) against the FFI headers of the
installed ``jaxlib``. This takes a few seconds. It happens once for each
combination of the launcher source, the JAX and ``jaxlib`` versions, and the
compiler's version and flags. The result is cached in
``~/.cache/striker_ffi``; ``STRIKER_FFI_CACHE_DIR`` moves it. To clear it,
delete that directory. Without a compiler, without the ``jaxlib`` FFI
headers, or on a machine without a CUDA GPU, striker raises
``striker.rt._ffi.FFIError``, which says what is missing. The launcher needs
no CUDA toolkit, only the NVIDIA driver.

When a kernel cannot run
------------------------

A call that cannot use its kernels runs the next path. Results agree with
the other paths to float32 rounding.

Forward emission:

- A missing NVRTC, a dtype other than float32, or arrays on a CPU choose the
  next path without a message.
- When the CUDA column kernels raise ``Unsupported``, the call falls to the
  Pallas kernel (or the XLA path) with a warning. The same holds for the limb
  kernels, which fall to the XLA path. The warning shows when the count of
  such calls reaches 1, 10, 100, and so on. The count of the column kernels
  is for the process. The limb's count is for each model, but each of its
  messages shows once in a process: a second model's first such call is
  silent.
- With Doppler shifts or clouds, the kernels stage the table rows a call
  uses in a block's shared memory. On an RTX 6000 Ada the column kernels
  hold at most 1488 rows without Doppler (the limb kernels 1487), 1011 with
  a padding of 4 pixels and 766 with 8. The padding grows with the
  resolution, so the limit falls: about 310 rows at R = 10⁶ with winds of
  8 km/s (a padding of 32). A call that uses more, or a launcher that
  cannot be built, falls
  to the ``'point'`` kernel and the XLA limb with the same kind of warning,
  which names the padding. A table with many temperature nodes inside the
  atmosphere's range can reach that limit.

``Emission3D``:

- A model that has a float32 ``TableOpacity`` on a GPU, but cannot use
  the kernels, logs why once and runs the JAX path.
  The causes include a missing NVRTC, a table-row budget that does not fit
  in shared memory, a limb with more crossings than the kernels can index,
  and a launcher that cannot be built or loaded (no ``g++``, no ``jaxlib``
  FFI headers, or a cache folder that cannot be written).
- Any other model runs the JAX path without a message.
- ``uses_kernels`` is then ``False``. Setting it to ``True`` raises
  ``ValueError``.

Limits
------

- The kernels are tested on one GPU.
- The Pallas column kernel uses JAX's Triton backend, which JAX has
  deprecated. It must be ported before JAX removes that backend.
- ``Emission3D``'s kernel path allows a call at most ``max_table_rows``
  table rows, which must fit in a block's shared memory. With
  ``temperature_range``, that is every pressure node at the temperature nodes
  that bracket the range. Without it, it is every row of the table. A call
  that uses more rows gives NaN for every flux.
  ``temperature_outside_range`` counts the cells that leave the range.
- Reverse mode through ``Emission3D``'s kernels needs two work arrays: 0.84
  GB for the limb and 0.19 GB for the disc on a 48 x 96 x 60 grid with 31783
  wavelengths (1.55 GB and 0.22 GB with Doppler shifts), for each sample of a
  ``jax.vmap`` ("Gradients" in :doc:`retrievals`). The kernels give no
  gradient with respect to the opacity table.
- The launcher reads the count of rows a call uses back from the device, to
  size the launch. It waits for the kernels before it, so it cannot be part
  of a CUDA graph.
