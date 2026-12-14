The emission method
===================

How emission spectra and phase curves are computed.

``striker.rt.emission``
-----------------------

Each visible column is solved with the two-stream method (two_stream), and
the columns are summed over the planet's disc by their projected areas
(flux.projected_area_weights). Each column's cells are sampled where its
line of sight crosses each level, as the C code
rt_emission_2stream_multiphase.c does. Only the visible
longitude columns are solved: the others have disc weight 0. The visible set
is padded to a fixed size (visible_size), and the last chunk of wavelengths
to the chunk size, so the kernels compile once whatever the phase; the
padding's results are dropped. The disc sum is done chunk by chunk, so only
the spectra are kept, not every column's intensity.

Which kernel runs (choose_kernel):

  'block'
      When: no clouds, no Doppler, every wavelength of the table.
      How: each cell's opacity interpolated in (T, P) once per block of 64
      wavelengths (rows of the table read together);
      thermal_pure_absorption. On a GPU in float32, CUDA kernels over every
      wavelength instead (column_cuda; column_kernel without NVRTC), which
      differ from the XLA path at float32 rounding (~3e-7 relative).
  'point'
      When: anything else: clouds, Doppler, full_solve, or a subset of the
      wavelengths.
      How: the opacity looked up per wavelength (shifted per cell with
      Doppler); thermal_pure_absorption without clouds, the full
      two_stream with them (or with full_solve).
  'phases'
      When: phase_curve without clouds or Doppler.
      How: the 'block' lookup and the Planck functions, shared by every
      phase.

Without scattering (no clouds) the thermal intensity needs no tridiagonal
solve (two_stream.thermal_pure_absorption); full_solve=True runs it anyway, as
the C code does, for like-for-like benchmarks. The opacity lookup follows
dtype (float32 by default), and so does the solve without clouds. The
thin-layer terms of the solve are written without cancellation
(two_stream._thin_layer_terms), which float32 needs: written out directly
they lost up to 1% of a column's intensity there; float32 then matched
float64 to ~1e-6 relative on a GCM grid. With clouds the solve is always
float64: the scattering solve in float32 lost several % on some columns.

``striker.rt.two_stream``
-------------------------

  two_stream                the full solve: thermal emission and reflected
                            starlight, with scattering (w0, g0)
  delta_eddington_scale     the forward-peak rescaling of (dtau, w0, g0)
                            that two_stream applies by default
  thermal_pure_absorption   the thermal intensity when nothing scatters
                            (w0 = 0): the same result, no tridiagonal solve
  planck_nu                 the Planck function

Only the layer-to-layer recursions (the tridiagonal Thomas solve over
2 ntau rows, and the upward intensity recursion) are sequential, as
jax.lax.scan; everything else is array arithmetic, so the solver jits, vmaps
and differentiates.

Attributes:
    MU_1_LONGWAVE: The longwave two-stream quadrature cosine (hemispheric
        mean).
    DTAU_MIN: Smallest per-layer optical depth passed to the solve.
    DTAU_MAX: Largest per-layer optical depth in the solve's exponentials
        for a layer that does not scatter (w0 == 0).
    DTAU_MAX_SCATTERING: The same for a scattering layer (w0 > 0).
    DTAU_SLOPE_MAX: Largest per-layer optical depth in the source slope
        Delta B / dtau, which otherwise takes the layer's own depth.
