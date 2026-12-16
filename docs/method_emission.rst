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
disc flux is scaled to that radius. The ``'tau=2/3'`` radius, which the
reflected light uses with ``'limb'`` and ``'tau=2/3'``, is where the limb
rays' chord optical depth reaches 2/3. Its gas opacity is blended between
cells in ln kappa, as on the limb rays
(``striker.rt.emission.RADII_STATE_BLEND`` keeps the transmission backend's
``'state'`` blend).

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
clouds ``two_stream`` runs in float64: its tridiagonal solve in float32 loses
several % on some columns. On a GPU the columns with clouds run in float32
all the same, on CUDA kernels (:doc:`gpu`): clouds that are gray and do not
scatter leave no scattering solve, and the others take another arithmetic
for the same equations ("The float32 solve with scattering", below).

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

The float32 solve with scattering
---------------------------------

``two_stream`` writes each layer's fluxes as a growing and a decaying
exponential and solves a tridiagonal system for their 2 ntau coefficients.
The coefficients of an opaque layer differ by many orders of magnitude, and
the fluxes are differences of large terms: float64 holds them (not always:
see the end of this section), float32 does not. The CUDA kernels of
``striker.rt.scatter_cuda`` (``kernels/column_scatter.cu``) solve the same
equations, with the same clips, bottom boundary and source-function
intensity at mu = 1, by one sweep up the column that adds positive terms.
Forward emission uses them on a GPU for clouds that scatter or are not gray
(:doc:`gpu`).

A layer as an operator
   For diffuse light from either side a layer has a reflection R, a
   transmission T and an absorption A = 1 - R - T. With the layer's
   eigenvalue lambda, its Gamma, and t = exp(-lambda dtau)::

      R = Gamma (1 - t²) / (1 - Gamma² t²)
      T = t (1 - Gamma²) / (1 - Gamma² t²)
      A = (1 - Gamma) (1 - t) / (1 + Gamma t)

   Each is formed from 1 - t, 1 - Gamma and the co-albedo 1 - w0, never as a
   difference of numbers near 1. The kernel therefore takes the co-albedo
   beside w0, each with its own digits: it sums each cloud's absorption
   (from a table of 1 - albedo) and scattering apart. A layer's thermal
   sources, the fluxes that leave its top and its bottom, are sums of
   positive terms in the Planck function at its two interfaces.

The sweep
   Above the interface it has reached, the kernel knows the upward flux as
   F⁺ = rho F⁻ + sigma: rho is the reflection of everything below, sigma its
   emission. Adding a layer with sources S⁺ (top) and S⁻ (bottom) gives::

      rho'   = R + T² rho / (1 - R rho)
      sigma' = S⁺ + T (sigma + rho S⁻) / (1 - R rho)

   1 - rho is carried beside rho, so 1 - R rho = (A + T) + R (1 - rho) is a
   sum. The intensity seen from the top, the integral of the source
   function with exp(-tau), is carried the same way, as I = U F⁻ + V: each
   layer adds its own integral, whose weights are positive and have no
   singularity at lambda = 1. At the top F⁻ = 0, so the result is V. The
   thermal light takes five numbers per wavelength, and the starlight three:
   the same rho relation for the star's quadrature, with the layer's sources
   of the direct beam written as integrals of the beam with the layer's
   Green's functions, which are positive and not singular at
   lambda mu_0 = 1.

Layers that do not scatter
   They take the terms of the clear column kernel. Below a column's deepest
   cloud layer rho and U are 0, and above its highest only U and V change:
   the kernel walks those layers with the shorter steps. The Planck function
   is taken over exp(-h nu / k T) of the column's hottest interface, which
   float32 holds at any temperature; the float64 sum over the disc puts the
   factor back.

Accuracy
   Against ``two_stream``'s own system solved in 400-digit arithmetic, on
   random columns of 60 layers (dtau from 1e-8 to 1e6, co-albedo from 1e-7
   to 1, any g, temperatures in any order, lambda mu = 1): the thermal
   intensity is within 7e-6, and the starlight within 1.5e-6 of the
   incident flux. On the production GCM grid with Mg2SiO4 clouds the disc's
   thermal flux is within 7e-7 of float64 ``two_stream``, and its reflected
   flux within 7e-8 of its largest value. The error grows with the count of
   layers (8e-7 for 60 equal thin layers, 2e-5 for 960).

Float64 ``two_stream`` itself is not exact on every column. It caps the
growing exponential at exp(35), and its Thomas sweep loses digits where the
temperature is jagged or a layer is clipped: on such random columns it is
off by more than the float32 sweep. On the smooth columns of a GCM the two
agree as above.

The kernels have no reverse mode: a gradient through clouds that scatter
runs ``two_stream`` in float64.
