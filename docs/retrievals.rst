Retrievals: per-call 3D transmission
====================================

:mod:`striker.rt.live_transit` computes 3D transmission inside a retrieval,
where every sample brings a new atmosphere. It differs from
:class:`striker.rt.fast_transit.Transit3D` in three ways.

- **The geometry is an input of each call.** ``Transit3DLive.channels`` takes
  the level altitudes and the planet radius, so the levels can follow each
  sample's hydrostatics (:func:`striker.rt.live_transit.columns_on_levels`).
  The (column, level) pairs are fixed when the model is built: every pair a
  ray reaches for any atmosphere up to ``z_top / r_planet = zmax_ratio``.
- **The optical depth is a dense product.** ``tau[lat, limb, phase, ray] =
  sum_pairs W[...] kappa[lat, pair]``, one batched matrix product per
  wavelength batch. ``W`` is rebuilt in every call (``weights``).
- **The output is per limb sector.** ``channels`` returns the absorbing area
  of each sector (east = evening, west = morning, per latitude band) at each
  phase node, in units of the stellar disc, and the wavelength-mean absorbing
  area per tangent level. A retrieval combines them into per-exposure spectra
  through ingress and egress. The transit depth is the opaque core plus the
  sum over sectors.

``channels`` is pure JAX. It can be jitted and vmapped over samples, with the
opacity arrays passed as ``arrs=``.

Vertical scheme
---------------

The scheme is ``shell='linear'``. kappa is evaluated at the levels and is
linear in radius between them. Chord segments are integrated exactly, and the
disc integral uses the trapezoid rule in r^2. In the convergence study made
with tran3d.py (a toy ultra-hot Jupiter), 30 levels gave 0.7% of the line
signal, where the C code's scheme needed more than 120 levels for the same
accuracy.

Doppler shifts across phases
----------------------------

- ``'exact'`` shifts each phase node by its own line-of-sight velocities.
- ``'first'`` and ``'second'`` shift each node exactly at the nearest
  reference phase. They then expand the phase-dependent part of the shift to
  first or second order, which avoids a gather per phase.

Choose reference phases that are nodes themselves, about 15 deg apart. In the
tran3d.py study, with references at +-7.5 deg, second order was within 0.31%
of the line signal at every node. The test suite checks second order against
exact shifts on a synthetic table (0.18% of the Doppler signal).

Opacity providers
-----------------

:mod:`striker.opacity.providers` evaluates PCA-compressed cross sections
(cortecs-style: per species and component, a vector in log T times a
coefficient spectrum on the layer pressures), weighted by per-call ln mixing
ratios (``rows``).

- ``PCAOpacity`` evaluates the full expansion at every cell.
- ``GridOpacity`` evaluates it on a (T, P) node grid in each call and
  interpolates bilinearly in (log T, log P) per cell. This is much cheaper,
  and it lets the rows vary per node, for example equilibrium abundances. On
  the PCA's own temperature nodes, the only approximation is interpolating
  the species' sum in log.

:class:`striker.rt.fast_transit.TableOpacity` also works with
``Transit3DLive``.

Units
-----

T is in K and P in bar (the unit of the PCA tables' layer pressures). Lengths
are in m, wavelengths in um, and phases in deg. The wavelength grid must be
ln-uniform.

Moving from tran3d.py
---------------------

This module is a port of ``tran3d.py`` (``Transit3DLive``,
``columns_on_levels``, ``PCAOpacity``, ``GridOpacity`` and their geometry). On
the same inputs it gives bitwise the same results, except for one constant
(below). To use it, replace the import::

    import tran3d as T3                        # before
    from striker.rt import live_transit as T3  # after

``fine_lon``, ``PCAOpacity``, ``GridOpacity``, ``Transit3DLive`` and
``columns_on_levels`` keep their names, signatures and outputs. ``opac.arrs``,
``opac.Tg``, ``opac.Pg``, ``tr.cols`` and ``tr.npair`` are unchanged. The
results stay the same under ``jax.jit`` and ``lax.map`` over ``jax.vmap``,
in float32 and float64.

The differences are:

- ``columns_on_levels`` uses striker's gravitational constant, 6.67430e-11
  (CODATA 2018), not 6.674e-11. Altitudes change by about 5e-5 relative, and
  so does the absorbing area.
- ``pad`` returns the padded arrays as well as keeping them in ``.arrs``. A
  ``PCAOpacity`` frees its host tables when padded, so pad it only once; a
  second ``pad`` raises an error instead of failing later.
- An unknown ``doppler`` mode raises ``ValueError``, not ``AssertionError``.
- ``TableOpacity`` and ``Transit3D`` are striker's
  (:mod:`striker.rt.fast_transit`), re-exported here. ``TableOpacity`` clamps
  outside the table, and below the lowest pressure kappa falls in proportion
  to P. The tran3d version extrapolated linearly. ``Transit3D`` matches
  ``Transit3DLive`` without Doppler when built with ``shell='linear'``,
  ``kappa_blend='linear'`` and ``latitude_drift=False``; the test suite checks
  this to 1e-10.
