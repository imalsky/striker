The emission method
===================

How emission spectra and phase curves are computed.

Entry points
------------

``emission(atm, opacity, r_star, t_star, ...)``
   An ``EmissionSpectrum`` at one orbital phase.
``phase_curve(atm, opacity, r_star, t_star, phases=...)``
   A ``PhaseCurve``.
``emission_contribution(...)``
   A leave-one-out ``Contribution``.

The disc
--------

``striker.rt.emission`` solves each visible column with the two-stream method
(``two_stream``), and sums the columns over the planet's disc by their
projected areas (``flux.projected_area_weights``). With ``slant_sampling=True``
(the default), each column's cells are sampled where its line of sight crosses
each level, as the C code ``rt_emission_2stream_multiphase.c`` does. Only the
visible longitude columns are solved: the others have disc weight 0. With the
default ``emitting_radius='limb'``, the limb rays above the grid add their
emission (``Transit3D.limb_emission``). With another ``emitting_radius``, the
disc flux is scaled to that radius.

The visible set is padded to a fixed size (``visible_size``). The point kernel
pads its last chunk of wavelengths to the chunk size. The block kernel moves
its last block back so that it ends at the table's end. So the kernels compile
once, whatever the phase. The padding's results are dropped. The disc sum is
done chunk by chunk, so only the spectra are kept, not every column's
intensity (unless ``return_columns`` asks for them).

Which kernel runs, and on which device, is on :doc:`gpu`.

Without scattering (no clouds), the thermal intensity needs no tridiagonal
solve (``two_stream.thermal_pure_absorption``). ``full_solve=True`` runs it
anyway, as the C code does, for like-for-like benchmarks.

Precision
---------

The opacity lookup follows ``dtype`` (float32 by default), and so does the
solve without clouds. The thin-layer terms of the solve are written without
cancellation (``two_stream._thin_layer_terms``), which float32 needs. Written
out directly, they lose up to 1% of a column's intensity in float32. With the
series, float32 agrees with float64 to ~1e-6 relative on a GCM grid. With
clouds the solve is float64: the scattering solve in float32 loses several %
on some columns. One case differs on a GPU: clouds that are gray and do not
scatter leave no scattering solve, and run on the float32 column kernels
(:doc:`gpu`).

The two-stream solver
---------------------

``striker.rt.two_stream`` follows Toon et al. (1989), as a port of the C
code's ``two_stream.h``. It works per column, vectorized over any leading
batch shape (latitude, longitude, wavelength):

``two_stream``
   The full solve: thermal emission and reflected starlight, with scattering
   (w0, g0).
``delta_eddington_scale``
   The forward-peak rescaling of (dtau, w0, g0) that ``two_stream`` applies by
   default.
``thermal_pure_absorption``
   The thermal intensity when nothing scatters (w0 = 0): the same result, with
   no tridiagonal solve.
``planck_nu``
   The Planck function.

Only the layer-to-layer recursions are sequential, as ``jax.lax.scan``: the
tridiagonal Thomas solve over 2 ntau rows, and the upward intensity
recursion. Everything else is array arithmetic, so the solver works under
``jit``, ``vmap`` and ``grad``.

Its constants:

``MU_1_LONGWAVE``
   The longwave two-stream quadrature cosine (hemispheric mean).
``DTAU_MIN``
   The smallest per-layer optical depth passed to the solve.
``DTAU_MAX``
   The largest per-layer optical depth in the solve's exponentials, for a
   layer that does not scatter (w0 == 0).
``DTAU_MAX_SCATTERING``
   The same for a scattering layer (w0 > 0).
``DTAU_SLOPE_MAX``
   The largest per-layer optical depth in the source slope Delta B / dtau,
   which otherwise takes the layer's own depth.
