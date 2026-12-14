The transmission method
=======================

How the transmission backends compute a transit depth.

``striker.rt.transmission``
---------------------------

  transmission(atm, opacity, r_star, ...): a Spectrum (one call: geometry
    built and compiled each time).
  TransmissionModel(atm, opacity, r_star, ...): the same, built once and
    called many times (sweeps, retrievals).
  transmission_contribution(...): a leave-one-out Contribution.

Two backends trace the same rays:

  'fast': fast_transit.Transit3D. Opacities once per (column, level); each
    ray crossing blends the cells around it (kappa_blend: by default the
    cells' T and ln P, with kappa looked up once per crossing; or kappa
    itself, in ln kappa or linearly); any number of phases in one call;
    clouds and Doppler shifts.
  'raystrike': raystrike.py. T and P interpolated, and the opacity looked
    up, at every ray crossing; faithful to the C code, including its
    reading of each ray's tangent latitude row along the whole path (the
    fast backend follows the ray's true latitude by default:
    latitude_drift) and its Doppler velocities (tangent latitude, and the
    phase-0 projection u sin(lon): biased away from phase 0; see
    raystrike.py).

With doppler, both backends drop the outer pixels of the opacity window,
where shifts up to their speed bound would read beyond the table
(meta['doppler_edge_pixels_trimmed']).

Not modelled: limb darkening and the planet's orbital (and the systemic)
velocity in the Doppler shifts. The depths are for the planet fully on the
stellar disc; for ingress and egress, TransmissionModel.limb_map gives
every ray's transmittance and position on the sky to integrate over the
part of the planet in front of the star.

Both take shell='linear' (default; second order in the level spacing), 'c'
(the C code's first-order shells: each shell gets the state of the layer
below it) or 'mid' (the C shells given the state of the layer they
contain).

``striker.rt.fast_transit``
---------------------------

raystrike.py looks the opacity up at every sub-ray sample: a ray tangent at
level j crosses shell k <= j at the four longitudes (east or west limb
centre) +- phi[l, j, k], and each sample interpolates T and P in longitude
and then looks kappa up, i.e. nlat x ntau^2 / 2 x 4 lookups per wavelength.
Here kappa is evaluated once per (column, level) pair that some ray
crosses ("used pairs"), and each ray crossing (phase, limb, latitude, ray j,
side of the limb, level k) blends the pairs around it: the two longitude
columns bracketing the crossing longitude and (latitude_drift) the two
latitude rows bracketing the crossing latitude. The crossing's optical
depth is its path weight times that blend:

    dtau = w[j, k] kappa(T_blend, P_blend)        (gas, kappa_blend='state')
         + sum_c w[j, k] what_c kappa_cloud_c    (clouds, always linear)

with what_c the cell's bilinear weight (summing to 1) and T_blend, ln
P_blend the same weighted means of the cells' T and ln P. By default
(kappa_blend='state') the gas's opacity is looked up once per crossing at
that blended state, as raystrike.py and the C code do along each sub-ray.
kappa_blend='log' looks kappa up once per (column, level) pair and blends
ln kappa instead, dtau = w exp(sum_c what_c ln kappa_c) (a geometric mean:
between neighbouring columns the pressure at a fixed altitude varies
exponentially, so a linear mean overweights the denser column);
kappa_blend='linear' blends kappa itself, as the backend's former path
matrix did. Clouds stay linear: a cell can be cloud-free (kappa = 0).

On a 700 K day-night analytic planet (16 latitudes, 60 levels; red-team
round 9), against a brute force through the same gridded T and ln P, the
log and state blends are within 0.2 ppm of each other: +6.1 / +4.9 / +4.5
/ +4.3 ppm (log) at 32 / 64 / 128 / 256 longitudes, mostly the level
spacing (+5.15 ppm for an isothermal planet on these 60 levels, dz ~ 0.45
H; 1.4 ppm at 120 levels). The linear blend gives +22.7 / +11.3 / +9.1 /
+8.5 ppm. Where kappa(T) is steep or vanishes between neighbouring cells
(a condensation front: kappa / 100, / 1e4 or 0 below 1000 K) the geometric
mean collapses toward the low cell: log -43 to -183 ppm at 16 latitudes
(-2.5 to -34 at 48), state -6 to -11 (-0.6 to +1.8), linear +2 to +87
(+5 to +9). On the tutorial GCM and R=1000 table
the state and log depths differ by 0.03 ppm (median), 2.6 ppm at most.

The crossings' layout (each crossing's cells and weights, "idx" and "wts")
depends only on the levels, the lat/lon grid and the orbital phases, so it
is built once per model; the limb emission (limb_emission) uses the same
layout. Rays r and ntau - 1 - r share a row of the layout (a ray tangent at
level j crosses only levels k <= j), so it holds no empty crossings.

Differences from raystrike.py:

  - shell='linear' (default): kappa at the LEVELS, linear in radius between
    them, chord segments integrated exactly, disc integral by the
    trapezoid rule in r^2 (second order in the level spacing).
    raystrike.py's scheme (shell='c') gives shell k the state of the layer
    below it and is first order: on a toy WASP-76b, 6% of the line signal
    at 40 levels vs 0.47% for 'linear'. shell='c' reproduces raystrike.py.
  - kappa_blend='state' (default) interpolates T and ln P between columns
    and looks kappa up once per crossing; raystrike.py looks up each
    sample. kappa_blend='log' / 'linear' interpolate kappa itself (in ln
    kappa, which is what interpolating (T, ln P) gives for kappa ~ P / T
    at fixed altitude, or linearly).
  - Doppler: each cell's wind (and the rotation) is projected on the line
    of sight at the CROSSING's own longitude, not at the cell's column
    (red-team PH-1: with one longitude column, or coarse columns, the
    column's own projection gives no shift, or the same shift on both
    limbs). kappa_blend='state': the crossing's lookup is shifted by the
    blend of its cells' velocities; 'log' / 'linear': each cell's ln
    kappa, read at the crossing, by that cell's velocity there (linear in
    ln kappa between pixels on the ln-uniform grid). raystrike.py
    interpolates u and v to each sub-ray sample and projects there, which
    is equivalent.
  - limb_emission blends the gas in ln kappa under kappa_blend='state' too
    (its kernel shares one lookup per pair across the phases' rays).
  - convention='obs' (default) projects velocities on the observer
    direction at the given phase, u sin(lon + phase); raystrike.py / the C
    code use u sin(lon), which equals it only at phase 0. convention='c'
    reproduces raystrike.py.
  - latitude_drift=True (default): each crossing takes its opacity from
    the latitude where the ray actually is, asin(r_t sin(lat) / r), shared
    between the two rows around it; raystrike.py / the C code use the
    ray's tangent row throughout (latitude_drift=False reproduces that).

Everything else follows raystrike.py / flux.py: dl and phi, the longitude
wrap onto the grid's own branch, limb centres (90 - phase, 270 - phase),
the depth formula. Validated against raystrike.py (latitude_drift=False,
kappa_blend='linear'): identical (2e-13) for a longitude-uniform
atmosphere; with shell='c' it converges to raystrike.py as the columns are
refined. Against a brute-force ray tracer through an analytic 3D atmosphere
(tests/analytic_3d.py) it converges as the grid is refined, phase slope
included.

Opacity provider: a callable (tav, pav, start, n, arrs=) -> ln kappa
[1/m], of shape tav.shape + (n,), with a method pad(lo, total) that returns
the arrays (arrs) for a wavelength padding without changing the provider.
TableOpacity is the one provided here: a log10
kappa table on linear-T / log10-P nodes with raystrike.py's bilinear
blend. Any table this package builds (opacity.OpacityTable, from .dat
files or PCA) goes through it.

Units: TableOpacity is unit-agnostic in P (pass P in the table's units). T
in K, lengths in m, wavelengths in um. A Doppler run needs an ln-uniform
wavelength grid.

``striker.rt.raystrike``
------------------------

Reuses geometry.transmission_ray_strike_phi for the per-(lat, j, k)
day/night crossing angle phi: 90+phi/90-phi (east) and 270+phi/270-phi
(west) are the four sub-ray target longitudes.

Doppler (C-faithful, so biased away from phase 0): the line-of-sight
velocity of each sub-ray uses the ray's TANGENT latitude (not the latitude
where it actually crosses each shell) and the C code's projection u sin(lon),
which is the observer's only at phase 0. Rigid rotation at phase 0 comes out
~3% slow; by phase 45 deg the two line horns merge. The fast backend
(fast_transit, convention='obs', latitude_drift=True) is the accurate one.

Equilibrium chemistry only: disequilibrium (quenched) abundances have no C
reference for how they should be longitude-interpolated across a
ray-struck sub-ray (RAYSTRIKE==1 does not define it). Likewise there are no
clouds/hazes/gray cloud deck here (transmission.transmission rejects clouds
for backend='raystrike').

Memory note: kappa is only ever (nlat, nlambda) PER SUB-RAY PER SHELL
SLOT (jax.lax.map over folded tangent-level steps, jax.lax.scan over each
step's shell slots; see _scan_slots), never a (nlambda, nlat, ntau, ntau)
array (tens of GB at realistic grid sizes). This IS still ~ntau/2 x more
opacity lookups than a single-longitude approximation; that is the real
cost of not undersampling the day/night asymmetry, not something to
optimize away. The wavelengths are processed in batches sized to a memory
budget (raystrike_tau_batches), so the per-batch tables (the
wavelength-interpolated table, or with Doppler its candidate windows) and
the per-step outputs never span the whole wavelength grid at once.

Speed, measured at full resolution on a GCM grid
(64 lat x 128 lon x 53 levels x 11215 wavelengths, float64, CPU) against
the pre-speedup version of this module: 19.3s -> 5.8s without Doppler and
144.5s -> 10.6s with Doppler, spectra identical at output precision
(~1e-14 relative on tau). In order of payoff:

  - exp(x*ln10) instead of 10.0**x for the final log->linear step (see
    _blend): XLA's float64 pow is ~3x slower than exp on CPU and was the
    single biggest cost.
  - k>j shells (dl=0) are never computed: tangent level j is paired with
    level ntau-1-j into one fixed-size step of ntau+1 shell slots (see
    _folded_slots), so ~half the lookups, with shapes still static.
  - No Doppler: every point queries the same wavelengths, so the
    wavelength half of the trilinear lookup is done ONCE up front (see
    _step_nodop), leaving a bilinear T/P lookup of contiguous rows.
  - Doppler: v/c ~ 1e-5 << the grid's d(lambda)/lambda ~ 4e-4, so a
    shifted wavelength's bracket can only be a bin or so from the
    unshifted one. A provable window (see _doppler_bracket_window)
    replaces the full-grid searchsorted, giving the SAME bracket index.
  - Shells are accumulated slot by slot (_scan_slots), not by
    materializing kappa over all shells and reducing: XLA-CPU runs that
    reduction (or an equivalent einsum) single-threaded, and it cost more
    than the lookups themselves.

What is left is dominated by the ~4e9 unavoidable exp() calls, with
XLA-CPU only getting ~3.6 cores' worth of parallelism out of elementwise
fusions. All steps are MODULE-LEVEL jax.jit functions with every array
passed as an explicit argument, so each compiles once and is reused across
steps and across build_raystrike_tau() calls sharing a grid shape.

``striker.rt.geometry``
-----------------------

Both RT modes peel the atmosphere into concentric spherical shells from the
top of atmosphere down to the planet radius, and turn cumulative
chord/radial lengths into per-shell path-length increments by differencing
adjacent shells. transmission_path_length ports the a/b/dl loop inlined in
rt_transmission_doppler.c (lines ~183-218); emission_path_length ports the
b/dl loop in rt_emission_2stream_multiphase.c (lines ~1092-1110). Neither
depends on which longitude bin's opacity gets sampled (day/night, east/west,
RAYSTRIKE): that is an RT-level concern layered on top of these lengths,
not a geometry one.

JAX-backed. Written as vectorized array ops, with no per-shell Python loop
and no in-place mutation. Because jnp arrays are immutable, the
diagonal-override and last-column tricks that an item-assignment version
would use are expressed here with jnp.where/concatenate instead, so the
module is jit/vmap/grad-able as-is. The square roots and arccos that
vanish at a ray's tangent point use the double-where pattern (sqrt_pos,
arccos_le1, arcsin_le1), so gradients are finite there: 0 at exactly the tangent
point, where the true derivative is infinite. Precision (float32/float64)
follows the process-global JAX setting (importing striker enables float64; see
opacity/lookup.py's docstring); this module does not touch dtype itself.

``striker.rt.flux``
-------------------

Reuses two_stream.planck_nu for the stellar / blackbody terms rather than
reimplementing planck.c's Planck(): that C function's formula
(2*h*c/lambda^3 / (exp(hc/(lambda*k*T))-1)) is exactly the frequency-space
Planck function B_nu evaluated at nu=c/lambda, i.e. the same formula
two_stream.planck_nu already implements.

JAX-backed. Arrays of the form "interior + two edge values" are built with
jnp.concatenate of the edge scalars and the vectorized interior slice, since
jnp arrays are immutable.

``striker.rt.doppler``
----------------------

There are three independent toggles, in the spirit of the C code's
WINDS/ROTATION switches (whose definitions aren't part of the C sources
this was ported from, so this is a fresh design, not a bit-for-bit
mirror):

  - doppler: master switch (the callers' doppler= argument). False skips
    all of this: no v_los, no wind/rotation lookups, no shifted opacity
    re-query. This is the fast path.
  - wind: include the wind-velocity contribution to v_los (only consulted
    when doppler=True).
  - rotation: include the planetary-rotation contribution to v_los (only
    consulted when doppler=True).

Sign convention: v_los > 0 is motion TOWARD the observer (blueshift; the
opacity is then read at a longer rest wavelength, lambda (1 + v/c)).
plotting.limb_velocity / limb_velocities plot the opposite, the radial
velocity (> 0 away from the observer, redshift), as is usual for spectra.
The shifts are in the planet's rest frame: winds and rotation only, with no
orbital (K_p) or systemic velocity.

This module takes phi (viewing/limb angle) and lat already computed by
whichever RT geometry is calling it (limb angles for transmission,
disk-viewing angles for emission), and u_vel/v_vel already sampled at the
relevant grid point. It only turns those into a velocity and a shifted
wavelength; it does not decide which longitude to sample or compute viewing
geometry itself (that is the job of geometry.py and the RT assembly). This
matches the separation of concerns in opacity/lookup.py and geometry.py.

JAX-backed. Plain vectorized array ops are used throughout, with no
per-element branching on array values. The doppler/wind/rotation flags are
ordinary Python bools chosen once per call, not per array element, so they
are fine under jit as long as a caller marks them static_argnames when
jitting. The module therefore carries over to jax.jit/vmap/grad unchanged.
Precision follows the process-global JAX setting (importing striker enables
float64; see opacity/lookup.py's docstring).
