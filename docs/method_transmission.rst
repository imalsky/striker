The transmission method
=======================

How the transmission backends compute a transit depth.

Entry points
------------

``transmission(atm, opacity, r_star, ...)``
   A ``Spectrum``. The geometry is built and compiled in each call.
``TransmissionModel(atm, opacity, r_star, ...)``
   The same for the fast backend, built once and called many times (sweeps,
   retrievals).
``transmission_contribution(...)``
   A leave-one-out ``Contribution``.

Two backends trace the same rays:

``'fast'`` (``fast_transit.Transit3D``)
   Each ray crossing blends the cells around it (``kappa_blend``). By default
   (``'state'``) it blends the cells' T and ln P, and looks kappa up once per
   crossing. It can blend kappa itself instead, in ln kappa (``'log'``) or
   linearly (``'linear'``). Then it looks kappa up once per (column, level)
   pair. Any number of phases go in one call, within the memory budget. It has
   clouds and Doppler shifts.
``'raystrike'`` (``raystrike.py``)
   T and P are interpolated, and the opacity looked up, at every ray crossing.
   It is faithful to the C code. It takes one phase per call. It reads each
   ray's tangent latitude row along the whole path; the fast backend follows
   the ray's true latitude by default (``latitude_drift``). Its Doppler
   velocities use the tangent latitude and the phase-0 projection u sin(lon),
   so they are biased away from phase 0.

With ``doppler``, both backends drop the outer pixels of the opacity window,
where shifts up to their speed bound would read beyond the table
(``meta['doppler_edge_pixels_trimmed']``).

Not modelled: limb darkening, and the planet's orbital and systemic velocity
in the Doppler shifts. The depths are for the planet fully on the stellar
disc. For ingress and egress, ``TransmissionModel.limb_map`` gives every ray's
transmittance and position on the sky, to integrate over the part of the
planet in front of the star.

Both backends take three shell schemes:

``shell='linear'`` (default)
   Second order in the level spacing.
``shell='c'``
   The C code's first-order shells: each shell gets the state of the layer
   below it.
``shell='mid'``
   The C shells, given the state of the layer they contain.

The fast backend
----------------

The fast backend (``striker.rt.fast_transit``) uses the ray-strike geometry
of the Kempton / Rauscher C code (``RAYSTRIKE==1``, as ``raystrike.py``). It
keeps T and P once per (column, level) pair, not once per ray sample.

``raystrike.py`` looks the opacity up at every sub-ray sample. A ray tangent
at level j crosses shell k <= j at four longitudes: the east or west limb
centre, +- phi[l, j, k]. Each sample interpolates T and P in longitude and
then looks kappa up. That is nlat x ntau^2 / 2 x 4 lookups per wavelength.

The fast backend keeps T and P once per (column, level) pair that some ray
crosses (the "used pairs"). With ``kappa_blend='log'`` and ``'linear'`` it also
evaluates kappa once per used pair. Each ray crossing (phase, limb, latitude,
ray j, side of the limb, level k) blends the pairs around it: the two
longitude columns that bracket the crossing longitude and, with
``latitude_drift``, the two latitude rows that bracket the crossing latitude.
The crossing's optical depth is its path weight times that blend::

    dtau = w[j, k] kappa(T_blend, P_blend)        (gas, kappa_blend='state')
         + sum_c w[j, k] what_c kappa_cloud_c    (clouds, always linear)

Here w[j, k] is the path weight, and what_c is the cell's bilinear weight (the
weights sum to 1). T_blend and ln P_blend are the same weighted means of the
cells' T and ln P.

``kappa_blend``
^^^^^^^^^^^^^^^

``'state'`` (default)
   The gas's opacity is looked up once per crossing, at the blended state, as
   ``raystrike.py`` and the C code do along each sub-ray.
``'log'``
   kappa is looked up once per (column, level) pair, and ln kappa is blended:
   dtau = w exp(sum_c what_c ln kappa_c). This is a geometric mean. Between
   neighbouring columns the pressure at a fixed altitude varies
   exponentially, so a linear mean overweights the denser column.
``'linear'``
   kappa itself is blended.

Clouds stay linear: a cell can be cloud-free (kappa = 0).

On a 700 K day-night analytic planet (16 latitudes, 60 levels), the log and
state blends are within 0.2 ppm of each other. The reference is a brute-force
trace through the same gridded T and ln P. The log blend gives +6.1 / +4.9 /
+4.5 / +4.3 ppm at 32 / 64 / 128 / 256 longitudes. Most of that is the level
spacing: +5.15 ppm for an isothermal planet on these 60 levels (dz ~ 0.45 H),
and 1.4 ppm at 120 levels. The linear blend gives +22.7 / +11.3 / +9.1 / +8.5
ppm.

Where kappa(T) is steep or vanishes between neighbouring cells, the
geometric mean collapses toward the low cell. At a condensation front (kappa
/ 100, / 1e4 or 0 below 1000 K) the errors are, at 16 latitudes (and at 48):
log -43 to -183 ppm (-2.5 to -34), state -6 to -11 (-0.6 to +1.8), linear +2
to +87 (+5 to +9). On the tutorial GCM and R = 1000 table, the state and log
depths differ by 0.03 ppm (median) and 2.6 ppm at most.

The crossing layout
^^^^^^^^^^^^^^^^^^^

The crossings' layout holds each crossing's cells and weights (``idx`` and
``wts``). It depends only on the levels, the planet radius, the shell scheme,
the lat/lon grid and the orbital phases. So it is built once per model. The
limb emission (``Transit3D.limb_emission``) uses the same layout. Rays r and
ntau - 1 - r share a row of the layout, because a ray tangent at level j
crosses only levels k <= j. So the layout holds no empty crossings, except the
middle ray's second copy for odd ntau (weight 0).

Differences from ``raystrike.py``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``shell='linear'`` (default) puts kappa at the levels, linear in radius
  between them. It integrates the chord segments exactly, and the disc
  integral by the trapezoid rule in r^2. It is second order in the level
  spacing. Both backends take it. The C code's scheme (``shell='c'``) gives
  shell k the state of the layer below it, and is first order. On a toy
  WASP-76b, its error is 6% of the line signal at 40 levels, against 0.47% for
  ``'linear'``. With ``shell='c'`` the fast backend reproduces the
  ray-strike backend's ``'c'`` scheme.
- ``kappa_blend='state'`` (default) interpolates T and ln P between columns,
  and looks kappa up once per crossing, as ``raystrike.py`` does at each
  sample. ``'log'`` and ``'linear'`` interpolate kappa itself: in ln kappa,
  which is what interpolating (T, ln P) gives for kappa ~ P / T at fixed
  altitude, or linearly.
- Doppler: each cell's wind (and the rotation) is projected on the line of
  sight at the crossing's own longitude, not at the cell's column. With one
  longitude column, or coarse columns, the column's own projection would give
  no shift, or the same shift on both limbs. With ``kappa_blend='state'`` the
  crossing's lookup is shifted by the blend of its cells' velocities. With
  ``'log'`` or ``'linear'``, each cell's ln kappa is read at the crossing,
  shifted by that cell's velocity there (linear in ln kappa between pixels on
  the ln-uniform grid). ``raystrike.py`` interpolates u and v to each sub-ray
  sample and projects there, which is equivalent.
- ``Transit3D.limb_emission`` blends the gas in ln kappa under
  ``kappa_blend='state'`` too. Its kernel shares one lookup per pair across
  the phases' rays.
- ``convention='obs'`` (default) projects velocities on the observer
  direction at the given phase, u sin(lon + phase). ``raystrike.py`` and the C
  code use u sin(lon), which equals it only at phase 0. ``convention='c'``
  reproduces ``raystrike.py``.
- ``latitude_drift=True`` (default): each crossing takes its opacity from the
  latitude where the ray actually is, asin(r_t sin(lat) / r), shared between
  the two rows around it. ``raystrike.py`` and the C code use the ray's tangent
  row throughout; ``latitude_drift=False`` reproduces that.

Everything else follows ``raystrike.py`` and ``flux.py``: dl and phi, the
longitude wrap onto the grid's own branch, the limb centres (90 - phase,
270 - phase) and the depth formula.

Validation
^^^^^^^^^^

With ``latitude_drift=False`` and ``convention='c'``, the fast backend and
``raystrike.py`` trace the same rays. With the default ``kappa_blend='state'``
the two agree to rounding error on the analytic atmosphere of
``tests/analytic_3d.py`` (float64, ``shell='c'``). With
``kappa_blend='linear'`` the fast backend is identical (2e-13) to
``raystrike.py`` for a longitude-uniform atmosphere. For other atmospheres it
converges to ``raystrike.py`` as the columns are refined. Against a
brute-force ray tracer through the analytic 3D atmosphere
(``tests/analytic_3d.py``) it converges as the grid is refined, phase slope
included.

Opacity providers
^^^^^^^^^^^^^^^^^

An opacity provider is a callable
``(temperature, pressure_pa, start, n, abundances=, arrs=)`` that returns
ln kappa [1/m], of shape ``temperature.shape + (n,)``. ``start`` is the first
wavelength index of the batch, and ``n`` is the batch size. The provider has a
method ``pad(lo, total)`` that returns the arrays (``arrs``) for a wavelength
padding, without changing the provider. ``kappa_blend='state'`` needs a
provider that takes only T and P, with no extra keywords.

``fast_transit.TableOpacity`` is the provider that ``TransmissionModel`` uses:
a log10 kappa table on linear-T / log10-P nodes, with ``raystrike.py``'s
bilinear blend. Any table this package builds (``opacity.OpacityTable``, from
.dat files, PCA files or pRT files) goes through it. ``PCAOpacity`` and
``GridOpacity`` (``striker.opacity.providers``) follow the same protocol for
retrievals.

Units: P must be in the units of the table's pressure nodes (Pa for an
``OpacityTable``). T is in K, lengths in m, wavelengths in um. A Doppler run
needs an ln-uniform wavelength grid (``OpacityTable.to_ln_uniform``).

The ray-strike backend
----------------------

The ray-strike backend (``striker.rt.raystrike``) is ``RAYSTRIKE==1`` in
``rt_transmission_doppler.c``. A limb ray tangent at level j crosses each
shell k <= j twice, at a near and a far point of that curved,
non-axisymmetric shell. It samples both, for both the east and the west limb:
4 sub-rays per (j, k) pair. This replaces the simpler scheme that picks one
longitude for the whole limb (``RAYSTRIKE==0``).

For ``shell='c'`` and ``'mid'`` it uses ``geometry.transmission_ray_strike_phi``
for each (lat, j, k) day/night crossing angle phi. For ``shell='linear'`` it
uses ``geometry.transmission_level_weights``, which gives phi at the level
radius. The four sub-ray longitudes are the east centre +- phi and the west
centre +- phi. The centres are 90 - phase and 270 - phase, so 90 and 270 at
phase 0.

Doppler follows the C code, so it is biased away from phase 0. The
line-of-sight velocity of each sub-ray uses the ray's tangent latitude, not
the latitude where it crosses each shell. It uses the C code's projection
u sin(lon), which is the observer's only at phase 0. Rigid rotation at phase
0 comes out ~3% slow; by phase 45 deg the two line horns merge. The fast
backend (``convention='obs'``, ``latitude_drift=True``) is the accurate one.

Equilibrium chemistry only: the opacity table holds one fixed composition.
Disequilibrium (quenched) abundances have no C reference for how to
interpolate them in longitude across a sub-ray. There are no clouds, hazes or
gray deck: ``transmission.transmission`` rejects clouds for
``backend='raystrike'``.

Memory
^^^^^^

kappa is only ever (nlat, nlambda) per sub-ray per shell slot:
``jax.lax.map`` runs over folded tangent-level steps, and ``jax.lax.scan``
over each step's shell slots (``_scan_slots``). It is never a (nlambda,
nlat, ntau, ntau) array, which would be tens of GB at realistic grid sizes.
This is still ~ntau/2 x more opacity lookups than a single-longitude
approximation. That is the cost of sampling the day/night asymmetry. The
wavelengths go in batches sized to a memory budget
(``raystrike_tau_batches``). So the per-batch tables (the
wavelength-interpolated table, or with Doppler its candidate windows) and the
per-step outputs never span the whole wavelength grid at once.

Speed
^^^^^

At full resolution on a GCM grid (64 lat x 128 lon x 53 levels x 11215
wavelengths, float64, CPU), the backend takes 5.8 s without Doppler and
10.6 s with Doppler. The main design choices, by payoff:

- ``exp(x*ln10)`` instead of ``10.0**x`` for the final log-to-linear step
  (``_blend``). XLA's float64 pow is ~3x slower than exp on the CPU.
- Shells k > j (dl = 0) are never computed. Tangent level j is paired with
  level ntau-1-j into one fixed-size step of ntau+1 shell slots
  (``_folded_slots``). This halves the lookups, with static shapes.
- Without Doppler, every point queries the same wavelengths. So the
  wavelength half of the trilinear lookup is done once up front
  (``_step_nodop``), leaving a bilinear T/P lookup of contiguous rows.
- With Doppler, v/c ~ 1e-5 is much smaller than the grid's
  d(lambda)/lambda ~ 4e-4. So a shifted wavelength's bracket is at most a bin
  or so from the unshifted one. A provable window
  (``_doppler_bracket_window``) replaces the full-grid ``searchsorted``, and
  gives the same bracket index.
- Shells are accumulated slot by slot (``_scan_slots``). XLA on the CPU runs
  a reduction over all shells (or an equivalent einsum) on one thread, which
  cost more than the lookups.

What is left is mostly the ~4e9 exp() calls that cannot be avoided. XLA on
the CPU gets ~3.6 cores' worth of parallelism from elementwise fusions. All
steps are module-level ``jax.jit`` functions with every array passed as an
argument. So each compiles once, and is reused across steps and across
``build_raystrike_tau()`` calls on a grid of the same shape.

Path lengths
------------

``striker.rt.geometry`` gives the path lengths. Both modes peel the
atmosphere into concentric spherical shells, from the top of the atmosphere
down to the planet radius. They turn cumulative chord or radial lengths into
per-shell path lengths by differencing adjacent shells.
``transmission_path_length`` ports the a/b/dl loop inlined in
``rt_transmission_doppler.c`` (lines ~183-218). ``emission_path_length`` ports
the b/dl loop in ``rt_emission_2stream_multiphase.c`` (lines ~1092-1110).
Neither depends on which longitude's opacity is sampled.

The path-length and crossing-angle functions work under ``jit``, ``vmap`` and
``grad``. The input checks (``check_lat_lon``) run on the host. The square
roots and arccos that vanish at a ray's tangent point use the double-where
pattern (``sqrt_pos``, ``arccos_le1``, ``arcsin_le1``), so gradients are
finite there: 0 at exactly the tangent point, where the true derivative is
infinite. The precision follows JAX's global setting; importing striker turns
on float64.

Disc integrals
--------------

``striker.rt.flux`` computes disc integrals and transit depths. It uses
``two_stream.planck_nu`` for the stellar term. The C code's ``Planck()`` in
``planck.c`` computes 2*h*c/lambda^3 / (exp(hc/(lambda*k*T))-1). That is
exactly the frequency-space Planck function B_nu at nu=c/lambda, which
``planck_nu`` implements.

Doppler shifts
--------------

``striker.rt.doppler`` turns velocities into line-of-sight velocities and
shifted wavelengths. It has two flags, ``wind`` and ``rotation``, in the
spirit of the C code's WINDS and ROTATION switches. The callers add a master
switch:

``doppler``
   The callers' ``doppler=`` argument. False skips all of this: no v_los, no
   wind or rotation lookups, no shifted opacity. This is the fast path.
``wind``
   Include the wind's part of v_los (read only with ``doppler=True``).
``rotation``
   Include the planet's rotation in v_los (read only with ``doppler=True``).

Sign convention: v_los > 0 is motion toward the observer (blueshift). The
opacity is then read at a longer rest wavelength, lambda (1 + v/c).
``plotting.limb_velocity`` (a plot) and ``plotting.limb_velocities`` (arrays)
use the opposite sign, the radial velocity (> 0 away from the observer,
redshift), as is usual for spectra. The shifts are in the planet's rest
frame: winds and rotation only, with no orbital (K_p) or systemic velocity.

The module takes phi (the viewing or limb angle) and lat from the calling
geometry, and u and v already sampled at the right grid point. It only turns
them into a velocity and a shifted wavelength. The flags are Python bools
chosen once per call, so under ``jit`` a caller marks them static. The
precision follows JAX's global setting.
