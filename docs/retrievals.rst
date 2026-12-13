Retrievals: per-call 3D transmission and emission
==================================================

:mod:`striker.retrieval` computes 3D transmission
(:class:`~striker.retrieval.transmission.Transmission3D`) and 3D thermal
emission with reflected starlight
(:class:`~striker.retrieval.emission.Emission3D`) inside a retrieval, where
every sample brings a new atmosphere. Both are pure JAX. You can jit them and
vmap them over samples. (On a GPU, ``Emission3D`` can run CUDA kernels, with
JAX gradients: see the CUDA kernels section.) They differ from the forward
code (:class:`striker.rt.fast_transit.Transit3D` and
:func:`striker.spectra.emission`) in the first way below, and
``Transmission3D`` in the other two.

- **The geometry is an input of each call.** ``model`` takes an
  :class:`~striker.retrieval.state.AtmosphereState`. It holds the level
  altitudes and the planet radius, so the levels can follow each sample's
  hydrostatics (:func:`~striker.retrieval.state.on_altitude_levels`). The
  rest is fixed when the model is built. In ``Transmission3D`` it is the
  (column, level) pairs: every pair a ray reaches for any atmosphere up to
  ``z_top / r_planet = zmax_ratio``.
- **The optical depth is a dense product** (``Transmission3D``).
  ``tau[lat, limb, phase, ray] = sum_pairs W[...] kappa[lat, pair]``, one
  batched matrix product per wavelength batch. ``W`` is rebuilt in every call.
- **The output is per limb sector** (``Transmission3D``). The model returns
  the absorbing area of each sector (east = evening, west = morning, per
  latitude band) at each phase node, in units of the stellar disc. It also
  returns the wavelength-mean absorbing area per tangent level. A retrieval
  combines them into per-exposure spectra through ingress and egress. The
  transit depth is the opaque core plus the sum over sectors
  (:func:`~striker.retrieval.results.depth_ppm`). ``Emission3D`` returns the
  planet-to-star flux ratio at each phase (see its section).

Quick start
-----------

Every unit is SI: K, Pa, m, m/s, kg. Wavelengths are in um, phases in deg and
the rotation period in days.

The block takes these inputs as given: ``op``, the PCA tables (a dict with
``coefT``, ``vec`` and ``logT``); ``layer_pressure_pa``, their layer pressures;
``abundances``, the ln mixing ratios of their species; ``temperature_nodes``
[K] for ``GridOpacity``; ``lat`` [deg], ``phases_deg`` and ``wavelength_um``
(ln-uniform, for Doppler shifts); ``pressure_pa``, the native pressure levels,
deepest first; and the numbers ``r_star``, ``r_planet``, ``mass`` and
``mu_amu``. Replace ``...`` with batched arrays of the sample's arguments.

.. code-block:: python

    import jax
    import jax.numpy as jnp
    import numpy as np
    from striker.opacity.providers import GridOpacity, PCAOpacity
    from striker.retrieval import (AtmosphereState, DopplerSettings, Grid,
                                   Transmission3D, depth_ppm, level_altitudes,
                                   native_altitudes, on_altitude_levels)
    from striker.rt.fast_transit import fine_lon

    pca = PCAOpacity(op, layer_pressure_pa, abundances, dtype=np.float64)
    opacity = GridOpacity(pca, temperature_nodes)
    doppler = DopplerSettings('second', rotation_period_days=2.0,
                              ref_phases_deg=(-7.5, 7.5))
    grid = Grid(lat, fine_lon(10.0), 30, phases_deg, wavelength_um,
                zmax_ratio=0.6)
    model = Transmission3D(grid, r_star, opacity, doppler=doppler)

    def sample(temperature, wind_ew, wind_ns, ln_abundances):
        # temperature: (nlat, nlon, nP) on the native pressure levels,
        # deepest first. wind_*: (nlat, nlon, 30) on the model's levels (put
        # real winds on them the way you put the temperature).
        z = native_altitudes(temperature[:, model.cols], pressure_pa,
                             r_planet, mass, mu_amu)
        altitude = level_altitudes(z, r_planet, 0.6, 30)
        t, p = on_altitude_levels(temperature, pressure_pa, altitude,
                                  r_planet, mass, mu_amu)
        state = AtmosphereState(t, p, wind_ew, wind_ns, altitude, r_planet)
        return model.model(state, arrs=opacity.arrs,
                           abundances=ln_abundances, cloud_top_pa=1e4)

    result = jax.jit(jax.vmap(sample))(...)
    depth = depth_ppm(result)  # (sample, nphase, nw) [ppm]

``model.cols`` are the longitude columns some ray reaches. The highest column
top only has to be found on them.

Both models are built the same way. A
:class:`~striker.retrieval.grid.Grid` holds what they fix when they are built:
``lat`` and ``lon`` [deg], ``n_levels``, ``phases_deg``, ``wavelength_um``,
``zmax_ratio`` and the optional ``lat_weights``. It checks them once, when it
is built. The model takes the grid, the stellar radius (and for
``Emission3D`` the stellar temperature) and the opacity provider. The other
arguments are keyword-only. The model computes in the provider's ``dtype``.
Both models need JAX's float64 mode, whatever the provider's ``dtype``, because
their geometry is float64. Importing striker turns it on. A model refuses to be
built if it was turned off afterwards, with a ``RuntimeError`` that names the
fix (``jax.config.update('jax_enable_x64', True)``). Without the check a
float64 provider would run in float32, silently. ``chunk`` is the number of
wavelengths per batch. ``Transmission3D`` needs a positive integer (default
2048) and raises ``ValueError`` for anything else, ``None`` and a ``bool``
included. ``Emission3D`` also accepts ``None``, which picks the most that fits
its memory budget (see below). ``Transmission3D`` also takes ``precision``
(``'highest'``, the default, ``'high'`` or ``'default'``), the precision of
its matrix products. On a GPU, float32 products at ``'high'`` and
``'default'`` use reduced-precision units.

Both models are called as ``model.model(state, arrs=None, abundances=None,
cloud_top_pa=None, cloud_state=None, cloud_arrs=None)``. ``arrs`` is the
provider's padded arrays and ``abundances`` its ln mixing ratios (not for a
``TableOpacity``, which has none). Inside ``jit`` pass them as arguments, so
they are not compiled in as constants. ``cloud_top_pa`` [Pa] adds a gray cloud
deck. ``cloud_state`` and ``cloud_arrs`` belong to the RM clouds (see below).

The state
---------

An :class:`~striker.retrieval.state.AtmosphereState` holds ``temperature``,
``pressure_pa``, ``vel_ew`` and ``vel_ns`` (each ``(nlat, nlon, n_levels)``),
``altitude`` ``(n_levels,)`` and the scalar ``r_planet``, the radius of
altitude 0. It is a JAX pytree: a batch of samples is a state whose fields
have a leading axis. ``from_atmosphere(atm, r_planet)`` builds one from a
``gcm.Atmosphere`` (float64), and ``state.astype(dtype)`` casts the
temperature, pressure and winds, and leaves ``altitude`` and ``r_planet``.

Each call checks the state's shapes, and that ``r_planet`` is a scalar. The
winds count only with Doppler shifts, and then a state without them is
refused. It also checks the altitude's values when the altitude is a concrete
array: finite and strictly descending, top level first. It cannot read a
traced altitude (under ``jit`` or ``vmap`` over samples), so it skips it; a
list of traced scalars counts as traced. Levels from ``level_altitudes`` always
pass. ``Emission3D`` also needs the last level at 0 (to 1 m), because it scales
the disc by ``r_planet ** 2`` while its geometry uses ``r_planet + altitude``.
``Transmission3D`` takes the last level as the bottom of the opaque core,
wherever it is: its result depends on ``r_planet + altitude`` only.

``native_altitudes`` finds the altitudes of the native levels, and so the
highest column top. The native pressures go deepest first: ``native_altitudes``
and ``on_altitude_levels`` refuse (when concrete) pressures that are not
finite, positive and strictly descending, or have fewer than 2 levels. They
also refuse (when concrete) a temperature, ``r_planet``, ``mass`` or
``mu_amu`` that is not finite and positive. A descending order is what the
top-first order would give. ``r_planet`` is taken in float64 whatever its
dtype, so ``floor_columns`` counts the capped columns that
``native_altitudes`` made. ``level_altitudes`` chooses the levels from it, and
``on_altitude_levels`` puts the columns on them; it refuses (when concrete) a
level below altitude 0, where the native data end. Both use the same
hydrostatic routine as the forward code
(:func:`striker.atmosphere.gcm.hydrostatic_columns` and
:func:`striker.atmosphere.gcm.columns_on_levels`). Check
``result.diagnostics`` after a run (see below).

Vertical scheme
---------------

The scheme is ``shell='linear'``. kappa is evaluated at the levels and is
linear in radius between them. Chord segments are integrated exactly, and the
disc integral uses the trapezoid rule in r^2. In the convergence study made
with tran3d.py (a toy ultra-hot Jupiter), 30 levels gave 0.7% of the line
signal, where the C code's scheme needed more than 120 levels for the same
accuracy.

The level geometry is :func:`striker.rt.fast_transit.level_geometry`. The
disc weights are :func:`striker.rt.fast_transit.limb_weights_levels`, which
runs on traced JAX input as well as on host arrays. A test checks that the two
give bitwise equal numbers. The longitude weights of the rays are the ones of
:func:`striker.rt.fast_transit.lon_bracket`.

Doppler shifts across phases
----------------------------

The Doppler options are one frozen
:class:`striker.retrieval.settings.DopplerSettings`, shared by
``Transmission3D`` and ``Emission3D``: ``mode``, ``rotation_period_days``,
``vmax``, ``ref_phases_deg``, ``wind`` and ``rotation``. It checks its values
when it is built. The default is mode ``'off'``. The rotation period goes
through :func:`striker.rt.doppler.check_rotation_period`, and ``vmax`` must be
finite, positive and below ``doppler.MAX_SPEED_FRACTION`` of c.

- ``'off'`` applies no shift.
- ``'exact'`` shifts each phase node by its own line-of-sight velocities.
- ``'first'`` and ``'second'`` shift each node exactly at the nearest
  reference phase. They then expand the phase-dependent part of the shift to
  first or second order, which avoids a gather per phase.

Phases are periodic: a node at 350 deg is 2.5 deg from a reference at -7.5.
Choose reference phases that are nodes themselves, about 15 deg apart. In the
tran3d.py study, with references at +-7.5 deg, second order was within 0.31%
of the line signal at every node. The test suite checks second order against
exact shifts on a synthetic table (0.18% of the Doppler signal).

``Emission3D`` takes ``'off'`` and ``'exact'``. ``'first'`` and ``'second'``
raise ``ValueError`` there. With ``'exact'`` the winds are the state's
``vel_ew`` and ``vel_ns``, and the model reads the gas opacity of each cell at
its own shift, as the forward emission does. Both models read the winds only
with Doppler shifts, so they check the winds' shapes only then.

- On the disc, the cells of a visible column are projected at the column's own
  viewing angles at its base, as ``spectra.emission(slant_sampling=False)``
  does (:func:`striker.rt.doppler.line_of_sight_velocity`). The forward disc
  interpolates between table pixels linearly in wavelength, and the model does
  the same. Interpolating linearly in pixels, as the limb does, moves the disc
  by 5e-8 to 1e-7 on the test table (a step of 3e-5 in ln wavelength).
- On the limb, each crossing cell is projected at the longitude of the
  crossing (:func:`striker.rt.fast_transit.los_velocity`), and the limb
  kernel interpolates linearly in pixels, as ``Transit3D.limb_emission`` does.
  With clouds and ``starlight`` the chords that give the emitting
  radius are shifted the same way.
- The Planck function and the clouds stay at the observed wavelength. The
  clouds' extinction is not shifted.
- The wavelength grid must be ln-uniform, with at least 2 wavelengths (a
  shift is a fraction of the pixel step). The opacity table is padded by
  :func:`striker.rt.fast_transit.doppler_pad` pixels on each side, with the
  table's edge values, so the outermost wavelengths of each end are not
  reliable. The forward emission drops them.
- Speeds above ``vmax`` are counted in ``diagnostics.doppler_over_vmax``: the
  real disc cells and the limb's crossing cells that carry weight, at every
  phase.
- A model with Doppler shifts runs the plain-JAX path, never the CUDA kernels.
  Reverse-mode gradients with respect to the winds are exact derivatives of
  the pixel interpolation. A finite difference of the limb is noisy below a
  step of a few percent in the winds, because the limb kernel keeps the
  fractions of its shifts in float32.

Opacity providers
-----------------

:mod:`striker.opacity.providers` evaluates PCA-compressed cross sections
(cortecs-style: per species and component, a vector in log T times a
coefficient spectrum on the layer pressures). They are weighted by per-call
ln mixing ratios (``abundances``).

All providers are called the same way: ``provider(temperature, pressure_pa,
start, n, abundances=None, arrs=None)`` returns ln kappa [1/m] of ``n``
wavelengths from ``start``, with ``temperature`` in K and ``pressure_pa`` in
Pa. Each has ``dtype``, ``nw`` and ``pad(lo, total)``, and the model refuses
a provider without them, or one whose ``nw`` is not the length of
``wavelength_um``.

- ``PCAOpacity`` evaluates the full expansion at every cell. It checks its
  tables when built: ``logT`` finite and strictly ascending with one value
  per row of ``vec``, ``vec`` and ``coefT`` with the same species and
  components, ``tonly`` on the same ``logT`` and wavelengths, and the layer
  pressures finite, positive and ascending. The sum of the
  species' cross sections is floored at the smallest normal number of the
  dtype before its log (1.2e-38 in float32, where such sums flush to 0 and
  ln kappa would be -inf, with NaN gradients). Kappa is negligible there.
  Sums above the floor are not changed.
- ``GridOpacity`` evaluates it on a (T, P) node grid in each call and
  interpolates bilinearly in (log T, log P) per cell, with the forward code's
  own bracket and blend (:mod:`striker.opacity.lookup`). This is much cheaper,
  and it lets the abundances vary per node, for example equilibrium
  abundances (``temperature_grid`` and ``pressure_grid_pa`` give the nodes).
  On the PCA's own temperature nodes, the only approximation is interpolating
  the species' sum in log.

:class:`striker.rt.fast_transit.TableOpacity` works with both models. It has
no abundances, so the model does not pass them, and it refuses
``abundances=``. It checks its axes when built: a 3-D table, and ``T`` and
``logP`` finite and strictly ascending, at least 2 values and one per row of
the table's first and second axes. The provider's ``dtype`` is the model's
precision. It must be float32 or float64; the model refuses any other.

``pad(lo, total)`` pads the tables along wavelength and moves them to the
device. ``PCAOpacity.pad`` frees the host tables, which can take GBs, so it
cannot be repeated: it raises ``RuntimeError`` the second time, and so does
``GridOpacity.pad``, which pads its base. Build one provider per model.
``TableOpacity.pad`` keeps nothing, so it can be repeated, and models with
different padding can share one table. A call before ``pad`` raises
``RuntimeError`` for all three. ``abundances`` needs one row per species (the
PCA species, then the T-only ones), and a wrong count raises ``ValueError``,
also inside ``jit``, where shapes are static.

Results and diagnostics
-----------------------

``Transmission3D.model`` returns a
:class:`~striker.retrieval.results.TransmissionResult`, a named tuple of
arrays: ``sector_area`` ``(nphase, 2, nlat, nw)``, ``level_area`` ``(2, nlat,
nlev)``, ``core_area`` (the opaque core, ``(r_bottom / r_star)^2``) and
``diagnostics``. ``Emission3D.model`` returns an
:class:`~striker.retrieval.results.EmissionResult`: ``fp_fs_ppm``,
``disc_ppm``, ``limb_ppm``, ``reflected_ppm`` and ``diagnostics``. Both pass
through ``jit``, ``vmap`` and ``lax.map``. Their ``diagnostics`` count the
clamps that cannot raise an error inside jitted code.

- ``doppler_over_vmax``: line-of-sight speeds above ``vmax``. Their shifts
  read past the padded wavelength edge. Raise ``DopplerSettings.vmax``.
- ``top_above_zmax``: 1 if the state's top radius is above ``1 +
  zmax_ratio`` times its bottom radius (``r_planet + altitude``; for a bottom
  at 0, a top above ``zmax_ratio * r_planet``). The pair superset may miss
  pairs. Raise ``zmax_ratio``.
- ``temperature_outside_range``: the cells whose temperature is outside
  ``Emission3D``'s ``temperature_range``, or NaN. It sizes the CUDA kernels'
  table-row budget, and a call over the budget gives NaN. It is 0 without a
  range, and always 0 in ``Transmission3D``.

:func:`~striker.retrieval.state.floor_columns` counts the columns whose
hydrostatic radius reached the cap of 20 ``r_planet`` (unbound gas). Call it
on the native altitudes that ``native_altitudes`` returns.

Units
-----

Everything is SI: T in K, P in Pa, lengths in m, winds in m/s, mass in kg.
A name carries its unit only when the unit is not SI or is commonly confused:
pressure ``_pa``, wavelength ``_um``, angles ``_deg``, rotation period
``_days``, mean molecular weight ``_amu``. So ``mass``, ``r_star``,
``r_planet`` and ``vmax`` carry none. The grid's ``lat`` and ``lon`` are in
deg, as in the forward code. The latitudes must be strictly ascending (south
to north), and so must the wavelengths, as in the forward code (an
``OpacityTable`` refuses others; a descending grid would also give a negative
Doppler pad). The providers carry no wavelengths, so the ``Grid`` is where the
order is checked. ``lat_weights``,
if given, are the limb arc of each latitude [rad]: positive, and summing to pi
(raw Gauss-Legendre weights sum to 2: multiply them by pi / 2). The ``Grid``
checks them when it is built.
``Transmission3D`` also needs a uniform periodic longitude grid
(``fine_lon``) and at least 2 wavelengths. With Doppler shifts the
wavelength grid must be ln-uniform, to the forward code's tolerance
(:data:`striker.rt.fast_transit.LN_UNIFORM_TOLERANCE`, 0.01 pixel). Without
them any ascending grid works.

Both models cast the state's temperature and pressure to their ``dtype`` (the
provider's) for the opacity lookup, so a float64 state on a float32 model does
not run the lookup in float64 (slow on GPUs). The pressure is floored at
``fast_transit.P_FLOOR`` first: a column cooled far below the table reaches
1e-43 Pa, which is 0 in float32, and log(0) has no gradient. Both models
compute the geometry (``altitude`` and ``r_planet``) in float64 whatever the
state's precision: a chord is a difference of nearly equal radii.

The PCA tables' layers are often in bar. Multiply them by
``striker.constants.PA_PER_BAR`` when you build the provider. The provider
interpolates in log10 of the pressure in Pa.

Clouds that follow each sample
------------------------------

``RMClouds`` (:mod:`striker.retrieval.clouds`) computes the Roman & Rauscher
condensate clouds inside the jitted model, so the clouds follow each
sample's temperature. It calls the same functions as ``gcm.read_rm``
(``rm_clouds.rm_cloud_tau``, ``remap_species``, ``mie_rows``,
``clouds.cell_optics``); the forward results are unchanged.

- Build it with the model's ``dtype`` (the default, float32, is the
  providers'; ``dtype=np.float64`` for a float64 provider). Both models look
  the clouds up in the provider's precision, so they refuse clouds in another
  dtype, with an error that names both. The disc of ``Emission3D`` still solves
  in float64 with clouds, whatever ``dtype``.
- Build it once with the Mie table directory, the native pressures [Pa],
  ``molef`` (finite and non-negative, not all 0), the metallicity settings and
  the model's wavelengths. ``pad(lo, total)`` moves the tables to the device,
  as for the opacity providers. The model pads it. A call of your own before
  ``pad`` raises ``RuntimeError``.
- Per sample, ``state(temperature_native, altitude_native, altitude,
  pressure_pa, gravity)`` gives a ``CloudState``. The native
  temperature sets where each species condenses. The remap onto the
  sample's altitude levels keeps each column's optical depth.
- Per wavelength batch, ``clouds(cloud_state, start, n, arrs)`` (the
  ``RMClouds`` itself) gives the clouds' extinction [1/m], single-scattering
  albedo and asymmetry per cell, each (nlat, nlon, nlev, n). The models call
  ``clouds.cell_sums`` with the same arguments, which gives the summed
  extinction, scattering and scattering-weighted asymmetry.
- ``Transmission3D(..., clouds=clouds)`` takes them like ``Emission3D``: build
  the ``RMClouds`` on the model's wavelengths (one per model, because
  ``pad`` frees its tables), and pass the sample's ``CloudState`` to
  ``model(state, cloud_state=...)``. ``cloud_arrs=`` replaces the padded
  tables. The clouds' extinction adds to the gas's on the pairs, and the
  optical depth is the product of the path weights with the sum, as the
  forward transmission treats a cloud (extinction only, no scattering,
  blended linearly). It is not Doppler shifted, as in the forward code. A
  ``cloud_top_pa`` deck adds to it. The depth equals ``Transit3D``'s given
  the same clouds (``shell='linear'``, ``kappa_blend='linear'``, no latitude
  drift) to the last bit on the test table, and gradients through
  ``RMClouds.state`` match central differences.

Emission3D
----------

:class:`~striker.retrieval.emission.Emission3D` is the emission model, with
the same call as ``Transmission3D``. It takes an ``AtmosphereState`` and
returns an :class:`~striker.retrieval.results.EmissionResult`:
``fp_fs_ppm = disc_ppm + limb_ppm + reflected_ppm``, each ``(nphase, nw)`` in
ppm. ``disc_ppm`` is the thermal emission of the disc. ``reflected_ppm`` is
the reflected starlight, and it is exactly 0 for a model without reflected
light. The phases are in deg, 0 at mid-transit and 180 at secondary eclipse.

.. code-block:: python

    from striker.retrieval import Emission3D, Grid

    grid = Grid(lat, lon, 30, phases_deg, wavelength_um, zmax_ratio=0.6)
    model = Emission3D(grid, r_star, t_star, opacity)  # a float32 provider
    result = jax.jit(model.model)(state)       # one sample
    batch = jax.vmap(model.model)(states)      # many samples

It adds no new physics. Both parts run the forward code's own functions on
geometry computed in the call:

- **Disc.** Each visible column is solved as in
  ``spectra.emission(slant_sampling=False)``. The cells are centred on the
  levels (``rt.emission.cell_widths``). The line-of-sight path lengths come
  from ``rt.geometry.emission_path_length``, so limb darkening is right. The
  intensity is ``rt.emission.thermal_intensity``
  (``two_stream.thermal_pure_absorption``). The columns are summed with the
  projected-area weights (``rt.flux``) and spread over ``pi r_planet^2``.
  The visible columns and their weights are fixed when the model is built.
- **Limb.** The rays with ``r_planet < b < r_top`` are integrated along each
  chord, near side first, by the forward kernel
  (``fast_transit.limb_sweep``). The crossing layout is
  ``fast_transit.crossing_rows`` with this call's level geometry. The gas is
  blended in ln kappa between a crossing's cells, with latitude drift, as
  ``Transit3D.limb_emission`` does by default. The kernel runs in the
  provider's precision. With float32 it is the forward code's own.

The disc is ``striker.retrieval.emission_disc`` and the limb
``striker.retrieval.emission_limb``. ``Emission3D`` builds both and runs them
in each call.

Every (column, level) cell is a pair, so one opacity lookup on all cells
serves the disc and the limb. ``chunk`` is the number of wavelengths per
batch. By default it is the most that fits a quarter of
``WORKING_MEMORY_GB``, by an estimate that was measured to be an upper bound
(with Doppler shifts, less the 2 pad padding pixels of a batch). A given
value is also replaced by an equal-sized split: with 49 wavelengths,
``chunk=47`` gives two batches of 25, not one of 47 and one of 2. The results
do not change.
The grid's ``lat_weights`` set the limb rays' areas. The disc keeps the
latitude cells of the forward code.

Clouds and reflected starlight
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``clouds=`` (an ``RMClouds`` on the model's wavelengths) when you build
the model, and a ``CloudState`` to every call as ``cloud_state=``
(``RMClouds.state`` of that sample). ``cloud_arrs=`` replaces the padded
cloud tables, as ``arrs=`` does for the provider. The model refuses a
``cloud_state`` it does not expect, and a missing one, with an error. The
clouds act in two ways.

- **Disc.** Their extinction adds to the gas's, and the mixture's
  single-scattering albedo and asymmetry go to the forward code's two-stream
  solve (``rt.emission.scattering_solve``), one wavelength at a time. With
  clouds the solve is in float64, whatever ``dtype``, as in the forward code.
  The asymmetry is weighted by scattering or by extinction, as the
  ``asymmetry_weighting`` of the ``RMClouds`` says.
- **Limb.** Only their extinction counts, added to the gas's linearly, as in
  ``Transit3D.limb_emission``. The clouds absorb there and do not scatter.

``starlight=`` adds the reflected starlight. It takes a frozen
:class:`striker.retrieval.settings.Starlight`, which checks its values when it
is built:

.. code-block:: python

    from striker.retrieval import Starlight

    starlight = Starlight(orbital_distance, incident_frac=1.0,
                          stellar_angle='local')
    model = Emission3D(grid, r_star, t_star, opacity, clouds=clouds,
                       starlight=starlight)

``orbital_distance`` [m] acts as the forward ``orbital_distance`` does, and
the model refuses one that is not above ``r_star``. Only clouds scatter, so a
model without clouds reflects nothing: it warns once, and ``reflected_ppm`` is
0. The starlight on each visible column comes from ``incident_frac`` (a
number, or an array on the grid, in [0, 1]) and ``stellar_angle``:
``'local'`` uses each column's own zenith angle, ``'phase'`` the C code's
single one. ``delta_eddington``, a keyword of ``Emission3D`` (default True),
scales the cloudy solve as the forward code does, with or without starlight.
The reflected flux is spread over the radius where the limb rays' chord
optical depth is 2/3 (``emitting_radius='limb'`` in the forward code),
averaged around the limb with ``lat_weights``. It goes to ``reflected_ppm``,
never to ``disc_ppm``.

CUDA kernels
^^^^^^^^^^^^

A float32 model whose ``TableOpacity`` is on a GPU runs the disc and the limb
as CUDA kernels (``striker.retrieval.emission_kernels``) in place of plain
JAX, if NVRTC is available. A model with clouds, and a call with a gray deck
(``cloud_top_pa``) or with abundances, take the JAX path. The model logs once
why it cannot use the kernels, and runs the JAX path. The gradient of the
kernel path is the JAX path's, recomputed in the backward pass, so only
reverse mode works on it (``jax.jvp`` raises ``TypeError``), and it has the
JAX path's memory use (about one wavelength chunk's, see Gradients).
``model.uses_kernels`` says which path runs; set it to
False to force the JAX path. Results agree with the JAX path to float32
rounding (5e-7 relative at most on the test grid).

A compiled program cannot size the kernels' shared memory from the table
rows a call uses, so it is sized for a budget.
``temperature_range=(t_min, t_max)`` [K] sets it to the rows of the
temperature nodes that bracket the range, times every pressure node (the
pressure is part of the state and has no range); without it the budget is
every row. A call that uses more rows gives NaN, and
``diagnostics.temperature_outside_range`` counts the cells outside the range,
or NaN (it can be nonzero without a NaN).

On the HAT-P-32b clear case (48 x 96 x 60 cells, 31783 wavelengths, one
phase, float32, RTX 6000 Ada, median of 10 calls) a call takes 81.7 ms on
the kernel path with the budget of 700-2800 K and 1127 ms on the JAX path.
With every row the kernel path is about 2 times slower (146 ms, from an
earlier measurement of the same case that was not repeated). A vmap over
samples is no faster per sample: the kernels run one after another.

Agreement with the forward code
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The test suite compares with ``spectra.emission(slant_sampling=False)`` on
the same atmosphere and table. The numbers are the largest relative
differences over three phases and four wavelengths.

- float64: the disc agrees to 2e-16. The limb agrees to 7e-9 of the peak
  of the spectrum. The forward limb kernel is float32, and its crossing
  weights come from a different XLA program here, which moves a few of them
  by one float32 rounding.
- float32: the disc agrees to 2e-7 (the lookup is ``exp(ln kappa)`` here and
  ``10**log10 kappa`` there).
- With RM clouds and reflected light (float64, against
  ``spectra.emission(slant_sampling=False)`` with the forward radii's gas
  blend set to ``'log'``, the limb kernel's): the thermal disc agrees to
  2e-15, the reflected light to 5.5e-9, the limb to 4e-8 of the peak and
  ``fp_fs_ppm`` to 1.9e-7. The forward default blend is ``'state'``. With
  it, the reflected light differs by 1.7e-6 on the test table, because the
  radius where the chord optical depth is 2/3 moves with the blend. How much
  depends on the table.
- An isothermal atmosphere gives ``fp_fs_ppm * B(t_star) / B(T)`` equal to
  the transit depth of ``Transit3D`` on the same crossings, to 1e-5.
- A thin gray atmosphere with B linear in tau gives a disc flux of
  ``pi (B0 + 2 B1 / 3)``. The error falls from 2e-4 at 8 levels to 8e-6 at
  64.

Gradients
^^^^^^^^^

``model`` is differentiable with ``jax.grad`` and ``jax.jacrev`` with respect
to ``temperature``, ``pressure_pa`` and ``altitude`` of the state, and to
``abundances``. On the plain-JAX path (CPU, float64, with clouds, a gray deck
or abundances) the only custom derivative is that of the number density
P / (k T) in ``PCAOpacity`` and ``GridOpacity``: d ln n = dP / P - dT / T,
written so that XLA cannot turn it into a division by P k T, which is 0 in
float32 below about 1e-18 Pa. The CUDA kernel path has its own:
its gradient is the JAX path's (``jax.vjp`` of it, recomputed in the backward
pass), so only reverse mode works there. Gradients are finite wherever the
value is. The ray geometry has square
roots, arccos and arcsin that are singular at a ray's tangent point and at
the clipped edges of the crossing layout. They use the double-where forms in
``striker.rt.geometry`` (``sqrt_pos``, ``arccos_le1``, ``arcsin_le1``). Their
values are bitwise those of the clipped forms. Their gradient is 0 where the
true one is infinite.

Reverse mode recomputes each wavelength chunk in the backward pass
(``jax.checkpoint`` on the bodies of the chunk loops of the disc, the limb and
``Transmission3D``) instead of keeping every chunk's intermediates, so a
gradient's memory is about one chunk's, flat in the number of wavelengths.
On the HAT-P-32b production case (48 x 96 x 60 cells, 31783 wavelengths,
float32, one phase, RTX 6000 Ada) the gradient of a chi-square with respect to
the temperature field takes 8.7 s and 0.76 GB in ``Emission3D`` and 0.36 s and
5.05 GB in ``Transmission3D``; keeping every chunk needed over 100 GB. The
forward programs are unchanged. The ``Emission3D`` gradient differs from the
one with every chunk kept at rounding level (1.9e-14 of the largest value in
float64 on a small test model); the ``Transmission3D`` gradient with a
``TableOpacity`` is bitwise the same.

The test suite compares reverse-mode gradients of the disc and of the limb
with central differences in float64 (``jax.test_util.check_grads``, order 1)
on a small model, with respect to temperature, pressure and altitude, and
with respect to the ln mixing ratios of a ``PCAOpacity``. They agree to
1e-5 or better, except the limb's gradient with respect to altitude, which
agrees to 5e-5. Its crossing lengths are differences of squares of radii of
about 1e7 m, so the value carries about 1e-8 of rounding noise that a small
step turns into error in the slope. Pressure is perturbed as a ratio,
because it spans many decades.

With RM clouds the same test passes the gradients through ``RMClouds.state``:
the condensation, the remap onto the levels and the Mie rows. It covers the
disc, the limb and ``reflected_ppm``, with respect to temperature, ln
pressure, an altitude scale and a scale of the native temperatures.
``Transmission3D`` has the same test (``sector_area`` and ``level_area``).

The forward code clips a layer's optical depth at ``two_stream.DTAU_MAX``
(30; 1e6 in a scattering layer) in its exponentials only. The layer's
source slope (Delta B / dtau) takes its own optical depth, so the gradient
is continuous where a layer reaches the clip, up to a kink of order
exp(-30) from the exponentials, whose gradient is 0 past the clip.

The gradient with respect to ``cloud_top_pa`` is exactly 0 in both models. The
gray deck is a step on whole cells (every cell at or below the top is opaque,
:func:`striker.retrieval.clouds.gray_deck_kappa`), so a small change of the
top changes nothing until a cell crosses it. Do not fit ``cloud_top_pa`` with
a gradient method. The gradients with respect to the other inputs are not
affected. A smooth deck, as the forward code's ``deck_top_altitude`` and
``deck_weights``, is not yet supported.

Not in Emission3D yet
^^^^^^^^^^^^^^^^^^^^^

The forward emission has these. Emission3D does not.

- The Doppler modes ``'first'`` and ``'second'``. ``doppler`` accepts a
  ``DopplerSettings`` with mode ``'off'`` or ``'exact'``.
- Slant sampling of the disc columns (it is always off).
- Opaque decks. ``cloud_top_pa`` is a gray absorber: kappa = 1 / m in the
  cells at or below the top
  (:func:`striker.retrieval.clouds.gray_deck_kappa`, the same function as in
  ``Transmission3D``). It is not a continuous deck, and it does not scatter.
- The emitting-radius options. The reflected light uses the radius of the
  limb rays (``'limb'``) only.
- The disc's latitude weights follow the grid's cells, not ``lat_weights``.

Moving from tran3d.py
---------------------

This module is a port of ``tran3d.py`` (``Transit3DLive``,
``columns_on_levels``, ``PCAOpacity``, ``GridOpacity`` and their geometry),
with SI units and new names. It replaces ``striker.rt.live_transit``, which
no longer exists. striker needs JAX 0.12 (>= 0.12.1); tran3d.py was written
for JAX 0.4.31.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - tran3d.py / live_transit
     - striker.retrieval
   * - ``Transit3DLive(lat, lon, nlev, r_star, phases, wl, opacity,
       zmax_ratio, ...)``
     - ``Transmission3D(Grid(lat, lon, n_levels, phases_deg, wavelength_um,
       zmax_ratio), r_star, opacity, *, ...)``. Everything after ``opacity``
       is keyword-only, and the precision is the provider's ``dtype``.
   * - ``p_rot``, ``ref_phases``, ``vmax``, ``wind``, ``rotation``
     - The fields ``rotation_period_days``, ``ref_phases_deg``, ``vmax``,
       ``wind`` and ``rotation`` of ``DopplerSettings``, passed as
       ``doppler=``
   * - ``tr.channels(T, P, u, v, alt, r_planet, p_cloud=, rows=, arrs=)``
     - ``tr.model(state, arrs=, abundances=, cloud_top_pa=)``, with
       ``state = AtmosphereState(T, P, u, v, alt, r_planet)``
   * - ``(S, rho)``
     - ``TransmissionResult(sector_area, level_area, core_area,
       diagnostics)``. ``S`` is ``sector_area``, ``rho`` is ``level_area``.
   * - ``columns_on_levels(T_nat, P_nat, z_levels, r_planet, mass, mu)``
     - ``on_altitude_levels(temperature, pressure_pa, altitude, r_planet,
       mass, mu_amu)``, and ``native_altitudes(temperature, pressure_pa,
       r_planet, mass, mu_amu)`` for the native levels' altitudes
   * - ``z_top = min(max(z[..., -1]), zmax * r_planet); alt = z_top *
       linspace(1, 0, nlev)``
     - ``level_altitudes(z, r_planet, zmax_ratio, n_levels)``
   * - ``PCAOpacity(op, p_lay, rows, dtype, tonly)``; ``.rows``; ``.lay``
     - ``PCAOpacity(op, layer_pressure_pa, abundances, dtype, tonly)``;
       ``.abundances``; ``.log10_layer_pa``
   * - ``GridOpacity(base, T_nodes, P_nodes)``; ``.Tg``, ``.Pg``
     - ``GridOpacity(base, temperature_nodes, pressure_nodes_pa)``;
       ``.temperature_grid``, ``.pressure_grid_pa``
   * - ``tr.nh``, ``tr.pm``, ``tr.pk``, ``tr.pair_valid``
     - ``tr.pairs.nh``, ``.column``, ``.level``, ``.valid``
   * - ``fine_lon``, ``TableOpacity``, ``Transit3D``
     - Import them from :mod:`striker.rt.fast_transit`.
   * - ``level_weights_levels``, ``limb_weights_levels_j``
     - ``fast_transit.level_geometry``;
       :func:`striker.rt.fast_transit.limb_weights_levels`

Pressures change from bar to Pa. Multiply the native pressures and the cloud
top by ``1e5``.

Other differences:

- ``on_altitude_levels`` uses striker's gravitational constant, 6.67430e-11
  (CODATA 2018), not 6.674e-11. Altitudes change by about 5e-5 relative, and
  so does the absorbing area.
- ``on_altitude_levels`` interpolates ln P linear in 1 / r, as the forward
  code does, where the earlier code interpolated it linear in altitude. The
  1 / r form is exact for an isothermal layer. The pressures on the levels
  change by up to 3e-5 relative (60 native levels, a non-isothermal column;
  1.7e-6 for an isothermal one, which is now exact to rounding), and the
  altitudes of the native levels by 3e-15.
- ``on_altitude_levels`` returns temperature and pressure in the precision of
  its input, where the earlier code returned float64 for float32 input. The
  altitudes stay float64, because the path weights need them. It returns only
  (T, P): the native altitudes come from ``native_altitudes``.
- The pair superset holds every pair any atmosphere up to ``zmax_ratio``
  can reach, with any level spacing. The earlier superset took the pairs of
  one atmosphere, evenly spaced up to ``zmax_ratio``. A lower or unevenly
  spaced atmosphere then lost pairs, and its depths were off by up to
  3e-3 relative, with no warning. The new superset has 4-6 % more pairs.
- ``level_area`` is the mean over the real wavelengths only. The earlier code
  also averaged the padded wavelengths of the last batch whenever the number
  of wavelengths was not a multiple of ``chunk``. ``sector_area`` was not
  affected.
- ``pad`` returns the padded arrays as well as keeping them in ``.arrs``. A
  ``PCAOpacity`` frees its host tables when padded, so pad it only once. A
  second ``pad`` raises an error.
- The Doppler options are one ``DopplerSettings``, and the default is now no
  Doppler shift. The older default was mode ``'first'``, which raised an
  error unless a rotation period or ``rotation=False`` was given.
- Bad arguments raise an error when the model is built: an unknown Doppler
  mode, a missing, zero or negative ``rotation_period_days`` (zero gave a
  ``ZeroDivisionError``, a negative one was accepted), a ``vmax`` that is
  infinite (an ``OverflowError``), zero or above 0.01 c, a provider whose
  dtype is not float32 or float64, without ``dtype`` or ``nw``, or whose
  ``nw`` differs from the length of ``wavelength_um`` (accepted before). The
  older code raised ``AssertionError``, or failed inside the first call.
  Abundances without one row per species also raise an error: an extra row
  was ignored, and a short one failed inside the scan.
- Latitudes that are not ascending are refused (descending ones gave negative
  band areas and a wrong depth, silently), and so are ``lat_weights`` that
  are not positive and do not sum to pi. A non-integer ``chunk`` is refused
  (1.5 was made 1), and so is ``chunk=None`` in ``Transmission3D`` (it was
  a ``TypeError``). Wavelengths that are not strictly ascending are refused
  by the ``Grid`` (no provider checks the order of its wavelength axis). The
  wavelength grid is checked for ln-uniformity only
  with Doppler shifts, with the forward code's tolerance (the earlier test
  was stricter and ran always).
- The opacity lookup runs in the model's precision whatever the state's.
- The matrix-product precision is still the ``precision`` argument. On a
  GPU, float32 sector areas at ``'highest'`` differ from those at
  ``'default'``.
- ``TableOpacity`` clamps outside the table, and below the lowest pressure
  kappa falls in proportion to P. The tran3d version extrapolated linearly.
- The model gives the same results under ``jax.jit`` and ``lax.map`` over
  ``jax.vmap``, in float32 and float64. Against the last ``live_transit``
  (same inputs, pressures converted) the sector areas agree to 3e-15 of the
  peak in float64. In float32 they agree to 2e-6 of the peak. The
  difference is rounding of the pressure unit.
- ``Transit3D`` matches ``Transmission3D`` without Doppler when built with
  ``shell='linear'``, ``kappa_blend='linear'`` and ``latitude_drift=False``.
  The test suite checks this to 1e-10.
