Retrievals: per-call 3D transmission and emission
==================================================

:mod:`striker.retrieval` computes 3D transmission
(:class:`~striker.retrieval.transmission.Transmission3D`) and 3D thermal
emission with reflected starlight
(:class:`~striker.retrieval.emission.Emission3D`) for retrievals. Every sample
has its own atmosphere. Both models are pure JAX. You can jit them and vmap
them over samples. On a GPU, ``Emission3D`` can run CUDA kernels and still
give JAX gradients (see the CUDA kernels section). The models differ from the
forward code (:class:`striker.rt.fast_transit.Transit3D` and
:func:`striker.spectra.emission`) in the first way below.
``Transmission3D`` also differs in the other two.

- **The geometry is an input of each call.** ``model.model`` takes an
  :class:`~striker.retrieval.state.AtmosphereState`. It holds the level
  altitudes and the planet radius, so the levels can follow each sample's
  hydrostatics (:func:`~striker.retrieval.state.on_altitude_levels`). The
  model fixes the rest when it is built. In ``Transmission3D`` the fixed part
  is the set of (column, level) pairs. The set holds every pair that a ray
  reaches, for any atmosphere up to ``z_top / r_planet = zmax_ratio`` and any
  level spacing.
- **The optical depth is a dense product** (``Transmission3D``).
  ``tau[lat, limb, phase, ray] = sum_pairs W[...] kappa[lat, pair]``, one
  batched matrix product per wavelength batch. ``W`` is rebuilt in every call.
- **The output is per limb sector** (``Transmission3D``). The model returns
  the absorbing area of each sector (east = evening, west = morning, per
  latitude band) at each phase node, in units of the stellar disc. It also
  returns the wavelength-mean absorbing area per tangent level. You combine
  them into per-exposure spectra through ingress and egress. The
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

    def sample(temperature, wind_ew, wind_ns, ln_abundances, arrs):
        # temperature: (nlat, nlon, nP) on the native pressure levels,
        # deepest first. wind_*: (nlat, nlon, 30), already on the model's
        # levels (on_altitude_levels returns only T and P).
        z = native_altitudes(temperature[:, model.cols], pressure_pa,
                             r_planet, mass, mu_amu)
        altitude = level_altitudes(z, r_planet, 0.6, 30)
        t, p = on_altitude_levels(temperature, pressure_pa, altitude,
                                  r_planet, mass, mu_amu)
        state = AtmosphereState(t, p, wind_ew, wind_ns, altitude, r_planet)
        return model.model(state, arrs=arrs, abundances=ln_abundances,
                           cloud_top_pa=1e4)

    batched = jax.jit(jax.vmap(sample, in_axes=(0, 0, 0, 0, None)))
    result = batched(..., opacity.arrs)
    depth = depth_ppm(result)  # (sample, nphase, nw) [ppm]

``model.cols`` are the longitude columns that some ray reaches. The levels only
need to cover the tops of these columns, so ``native_altitudes`` runs on them.

Both models are built the same way. A
:class:`~striker.retrieval.grid.Grid` holds what they fix when they are built:
``lat`` and ``lon`` [deg], ``n_levels``, ``phases_deg``, ``wavelength_um``,
``zmax_ratio`` and the optional ``lat_weights``. It checks them once, when it
is built. The model takes the grid, the stellar radius (``Emission3D`` also
the stellar temperature) and the opacity provider. All other arguments are
keyword-only. The model computes in the provider's ``dtype``.

Both models need JAX's float64 mode, whatever the provider's ``dtype``, because
their geometry is float64. Importing striker turns it on. A model refuses to be
built if the mode was turned off afterwards. It raises a ``RuntimeError`` that
names the fix (``jax.config.update('jax_enable_x64', True)``). Without this
check, a float64 provider would run silently in float32.

``chunk`` is the number of wavelengths per batch. ``Transmission3D`` needs a
positive whole number (default 2048). An integral float such as ``8.0`` and a
0-d array count as their number. Anything else raises ``ValueError``, ``None``
and a ``bool`` included. ``Emission3D`` also accepts ``None``. It then picks
the most wavelengths that fit its memory budget (see below). ``Transmission3D``
also takes ``precision`` (``'highest'``, the default, ``'high'`` or
``'default'``), the precision of its matrix products. On a GPU, float32
products at ``'high'`` and ``'default'`` use reduced-precision units.

Both models are called as ``model.model(state, arrs=None, abundances=None,
cloud_top_pa=None, cloud_state=None, cloud_arrs=None)``. ``arrs`` is the
provider's padded arrays. ``abundances`` is its ln mixing ratios (not for a
``TableOpacity``, which has none). Inside ``jit``, pass both as arguments, so
that they are not compiled in as constants. ``cloud_top_pa`` [Pa] adds a gray
cloud deck. ``cloud_state`` and ``cloud_arrs`` belong to the RM clouds (see
below).

The state
---------

An :class:`~striker.retrieval.state.AtmosphereState` holds ``temperature``,
``pressure_pa``, ``vel_ew`` and ``vel_ns`` (each ``(nlat, nlon, n_levels)``),
``altitude`` ``(n_levels,)`` and the scalar ``r_planet``, the radius of
altitude 0. It is a JAX pytree: a batch of samples is a state whose fields
have a leading axis. ``from_atmosphere(atm, r_planet)`` builds one from a
``gcm.Atmosphere`` (float64). ``state.astype(dtype)`` casts the temperature,
pressure and winds. It leaves ``altitude`` and ``r_planet`` as they are.

Each call checks the shapes of the state and that ``r_planet`` is a scalar.
The winds are read only with Doppler shifts. With Doppler shifts, a state
without winds is refused. A call also checks the altitude values when the
altitude is a concrete array: finite and strictly descending, top level
first. A traced altitude (under ``jit`` or ``vmap`` over samples) cannot be
read, so the check skips it. A list of traced scalars counts as traced. Levels
from ``level_altitudes`` always pass. ``Emission3D`` also needs the last level
at 0 (to 1 m), because it scales the disc by ``r_planet ** 2`` while its
geometry uses ``r_planet + altitude``. ``Transmission3D`` takes the last level
as the bottom of the opaque core, wherever it is. Its geometry depends on
``r_planet + altitude`` only.

``native_altitudes`` finds the altitudes of the native levels, and so the
highest column top. The native pressures go deepest first.
``native_altitudes`` and ``on_altitude_levels`` refuse (when concrete)
pressures that are not finite, positive and strictly descending, or that have
fewer than 2 levels. So they refuse pressures in top-first order. They also
refuse (when concrete) a temperature, ``r_planet``, ``mass`` or ``mu_amu``
that is not finite and positive.

``native_altitudes`` takes ``r_planet`` in float64 whatever its dtype. This
keeps ``floor_columns`` in step with the cap that ``native_altitudes``
applies. ``level_altitudes`` chooses the levels from the native altitudes.
``on_altitude_levels`` puts the columns on them. It refuses (when concrete) a
level below altitude 0, where the native data end. Both use the same
hydrostatic routine as the forward code
(:func:`striker.atmosphere.gcm.hydrostatic_columns` and
:func:`striker.atmosphere.gcm.columns_on_levels`). Check
``result.diagnostics`` after a run (see below).

``on_altitude_levels`` interpolates ln P linearly in 1 / r, as the forward
code does. This is exact for an isothermal layer. It returns only (T, P), in
the precision of its input. The native altitudes come from
``native_altitudes``. The altitudes stay float64, because the path weights
need them.

Vertical scheme
---------------

The scheme is ``shell='linear'``. kappa is evaluated at the levels and is
linear in radius between them. Chord segments are integrated exactly. The
disc integral uses the trapezoid rule in r^2. In a convergence study on a toy
ultra-hot Jupiter, 30 levels reached an accuracy of 0.7% of the line signal.
The C code's scheme needed more than 120 levels for the same accuracy.

The level geometry is :func:`striker.rt.geometry.level_geometry`. The
disc weights are :func:`striker.rt.geometry.limb_weights_levels`, which
runs on traced JAX input as well as on host arrays. A test checks that the two
agree: bitwise when run eagerly, and to 1e-12 under ``jit``. The longitude
weights of the rays are the ones of :func:`striker.rt.geometry.lon_bracket`.

Doppler shifts across phases
----------------------------

The Doppler options are one frozen
:class:`striker.retrieval.settings.DopplerSettings`, shared by
``Transmission3D`` and ``Emission3D``: ``mode``, ``rotation_period_days``,
``vmax``, ``ref_phases_deg``, ``wind`` and ``rotation``. It checks its values
when it is built. The default is mode ``'off'``. The rotation period goes
through :func:`striker.rt.doppler.check_rotation_period`, and ``vmax`` must be
finite, positive and below ``striker.rt.doppler.MAX_SPEED_FRACTION`` of c.

- ``'off'`` applies no shift.
- ``'exact'`` shifts each phase node by its own line-of-sight velocities.
- ``'first'`` and ``'second'`` shift each node exactly at the nearest
  reference phase. They then expand the phase-dependent part of the shift to
  first or second order, which avoids a gather per phase.

Phases are periodic: a node at 350 deg is 2.5 deg from a reference at -7.5.
Choose reference phases that are nodes themselves, about 15 deg apart. In
the same study, with references at +-7.5 deg, second order was within 0.31%
of the line signal at every node. A test checks second order against exact
shifts on a synthetic table (0.18% of the Doppler signal).

``Emission3D`` takes ``'off'`` and ``'exact'``. ``'first'`` and ``'second'``
raise ``ValueError`` there. With ``'exact'``, the winds are the state's
``vel_ew`` and ``vel_ns``. The model reads the gas opacity of each cell at its
own shift, as the forward emission does. Both models read the winds only with
Doppler shifts, so they check the shapes of the winds only then.

- On the disc, with slant sampling the winds are taken where a column's line
  of sight crosses each level, and they are projected at the ray's angles
  there. Without it, the cells of a visible column are projected at the
  column's own viewing angles at its base. Both are as ``spectra.emission``
  does (:func:`striker.rt.doppler.line_of_sight_velocity`). The forward disc
  interpolates between table pixels linearly in wavelength, and the model does
  the same. Interpolating linearly in pixels, as the limb does, moves the disc
  by 5e-8 to 1e-7 on the test table (a step of 3e-5 in ln wavelength).
- On the limb, each crossing cell is projected at the longitude of the
  crossing (:func:`striker.rt.fast_transit.los_velocity`), and the limb
  kernel interpolates linearly in pixels, as ``Transit3D.limb_emission`` does.
  With clouds and ``starlight``, the chords that give the emitting radius
  are shifted the same way.
- The Planck function and the clouds stay at the observed wavelength. The
  clouds' extinction is not shifted.
- The wavelength grid must be ln-uniform, with at least 2 wavelengths (a
  shift is a fraction of the pixel step). The opacity table is padded on each
  side by :func:`striker.rt.fast_transit.doppler_pad` pixels, with the
  table's edge values. So the outermost wavelengths of each end are not
  reliable. The forward emission drops them.
- Speeds above ``vmax`` are counted in ``diagnostics.doppler_over_vmax``: the
  real disc cells and the limb's crossing cells that carry weight, at every
  phase.
- A float32 model with Doppler shifts runs the CUDA kernels like one without
  (see "CUDA kernels"). Reverse-mode gradients with respect to the winds are
  exact derivatives of the pixel interpolation. A finite difference of the
  limb is noisy below a step of a few percent in the winds. The reason is
  that the limb kernel keeps the fractions of its shifts in float32.

Opacity providers
-----------------

:mod:`striker.opacity.providers` evaluates PCA-compressed cross sections
(cortecs-style: per species and component, a vector in log T times a
coefficient spectrum on the layer pressures). Each call weights them by ln
mixing ratios (``abundances``).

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
  pressures finite, positive and ascending. Before its log, the sum of the
  species' cross sections is floored at the smallest normal number of the
  dtype (1.2e-38 in float32). Without the floor, such sums flush to 0 in
  float32, ln kappa is -inf and the gradients are NaN. Kappa is negligible
  there. Sums above the floor are not changed.
- ``GridOpacity`` evaluates the base ``PCAOpacity`` on a (T, P) node grid in
  each call. It interpolates bilinearly in (log T, log P) per cell, with the
  forward code's own bracket and blend (:mod:`striker.opacity.lookup`). This is
  much cheaper. It also lets the abundances vary per node, for example
  equilibrium abundances (``temperature_grid`` and ``pressure_grid_pa`` give
  the nodes). On the PCA's own temperature nodes, the only approximation is
  interpolating the species' sum in log.

:class:`striker.rt.fast_transit.TableOpacity` works with both models. It has
no abundances, so the model does not pass them, and it refuses
``abundances=``. It checks its axes when built: a 3-D table, and ``T`` and
``logP`` finite and strictly ascending, at least 2 values and one per row of
the table's first and second axes. The provider's ``dtype`` is the model's
precision. It must be float32 or float64; the model refuses any other.
``TableOpacity`` clamps outside the table. Below the lowest pressure, kappa
falls in proportion to P.

``pad(lo, total)`` pads the tables along wavelength and moves them to the
device. ``PCAOpacity.pad`` frees the host tables, which can take GBs, so it
cannot be repeated. It raises ``RuntimeError`` the second time, and so does
``GridOpacity.pad``, which pads its base. Build one provider per model.
``TableOpacity.pad`` keeps nothing, so it can be repeated, and models with
different padding can share one table. ``PCAOpacity`` and ``GridOpacity`` raise
``RuntimeError`` when called before ``pad`` without ``arrs``. ``TableOpacity``
raises it whenever ``arrs`` is missing, because it keeps no padded table.
``abundances`` needs one row per species (the PCA species, then the T-only
ones). A wrong count raises ``ValueError``, also inside ``jit``, where shapes
are static.

Results and diagnostics
-----------------------

``Transmission3D.model`` returns a
:class:`~striker.retrieval.results.TransmissionResult`, a named tuple of
arrays: ``sector_area`` ``(nphase, 2, nlat, nw)``, ``level_area`` ``(2, nlat,
nlev)`` (at the phase node nearest 0), ``core_area`` (the opaque core,
``(r_bottom / r_star)^2``) and ``diagnostics``. ``Emission3D.model`` returns an
:class:`~striker.retrieval.results.EmissionResult`: ``fp_fs_ppm``,
``disc_ppm``, ``limb_ppm``, ``reflected_ppm`` and ``diagnostics``. Both pass
through ``jit``, ``vmap`` and ``lax.map``. They give the same results under
``jax.jit`` and under ``lax.map`` over ``jax.vmap``, in float32 and float64.
``level_area`` is the mean over the real wavelengths only, not the padding of
the last batch. The ``diagnostics`` of both count the clamps that cannot raise
an error inside jitted code.

- ``doppler_over_vmax``: line-of-sight speeds above ``vmax``. Their shifts
  can reach past the padded wavelength edge, where the read is clipped to
  the edge. Raise ``DopplerSettings.vmax``.
- ``top_above_zmax``: 1 if the state's top radius is above ``1 +
  zmax_ratio`` times its bottom radius (``r_planet + altitude``; for a bottom
  at 0, a top above ``zmax_ratio * r_planet``). The pair superset may then miss
  pairs. Raise ``zmax_ratio``.
- ``temperature_outside_range``: the cells whose temperature is outside
  ``Emission3D``'s ``temperature_range``, or NaN. It sets the CUDA kernels'
  table-row budget, and a call over the budget gives NaN. It is 0 without a
  range, and always 0 in ``Transmission3D``.

:func:`~striker.retrieval.state.floor_columns` counts the columns whose
hydrostatic radius reached the cap of 20 ``r_planet`` (unbound gas). Call it
on the native altitudes that ``native_altitudes`` returns.

Agreement with Transit3D
^^^^^^^^^^^^^^^^^^^^^^^^

``fast_transit.Transit3D`` built with ``shell='linear'``,
``kappa_blend='linear'`` and ``latitude_drift=False`` matches
``Transmission3D`` without Doppler. The test suite checks this to 1e-10.

Left out of Transmission3D
^^^^^^^^^^^^^^^^^^^^^^^^^^

The forward transmission has these. Transmission3D does not.

- The ``'state'`` and ``'log'`` blends of ``kappa_blend``. Transmission3D
  blends kappa linearly.
- Latitude drift (``latitude_drift``). Each ray reads its tangent row.
- Smooth decks. ``cloud_top_pa`` is a gray deck on whole cells.

Units
-----

Everything is SI: T in K, P in Pa, lengths in m, winds in m/s, mass in kg.
The gravitational constant is 6.67430e-11 (CODATA 2018). A name carries its
unit only when the unit is not SI or is easy to confuse: pressure ``_pa``,
wavelength ``_um``, angles ``_deg``, rotation period ``_days``, mean molecular
weight ``_amu``. So ``mass``, ``r_star``, ``r_planet`` and ``vmax`` carry none.
The grid's ``lat`` and ``lon`` are in deg, as in the forward code.

The latitudes must be strictly ascending (south to north). So must the
wavelengths, as in the forward code. An ``OpacityTable`` refuses other orders,
and a descending grid would also give a negative Doppler pad. The providers
carry no wavelengths, so the ``Grid`` is where the order is checked.
``lat_weights``, if given, are the limb arc of each latitude [rad]: positive,
and summing to pi (raw Gauss-Legendre weights sum to 2: multiply them by
pi / 2). The ``Grid`` checks them when it is built.

``Transmission3D`` also needs a uniform periodic longitude grid
(``fine_lon``) and at least 2 wavelengths. With Doppler shifts, the wavelength
grid of either model must be ln-uniform, to the forward code's tolerance
(:data:`striker.rt.fast_transit.LN_UNIFORM_TOLERANCE`, 0.01 pixel). Without
Doppler shifts, any ascending grid works.

Both models cast the state's temperature and pressure to their ``dtype`` (the
provider's) for the opacity lookup. So a float64 state on a float32 model does
not run the lookup in float64, which is slow on GPUs. The pressure is floored
at ``fast_transit.P_FLOOR`` first. A column cooled far below the table reaches
1e-43 Pa, which XLA flushes to 0 in float32, and log(0) has no gradient. Both
models compute the geometry (``altitude`` and ``r_planet``) in float64
whatever the state's precision, because a chord is a difference of nearly equal
radii.

The PCA tables' layers are often in bar. Multiply them by
``striker.constants.PA_PER_BAR`` when you build the provider. The provider
interpolates in log10 of the pressure in Pa.

Clouds that follow each sample
------------------------------

``RMClouds`` (:mod:`striker.retrieval.clouds`) computes the Roman & Rauscher
condensate clouds inside the jitted model, so the clouds follow each
sample's temperature. It calls the cloud functions of the forward code:
``rm_clouds.rm_cloud_tau``, ``remap_species`` and ``mie_rows`` (the parts of
``gcm.read_rm``) and ``clouds.cell_optics`` (used by ``spectra.emission``).

- Build it in the dtype of the provider. The default is float32; pass
  ``dtype=np.float64`` for a float64 provider. Both models look the clouds up
  in the provider's precision, so they refuse clouds in another dtype, with an
  error that names both. The disc of ``Emission3D`` solves in float64 with
  clouds, whatever ``dtype``, on the JAX path (the kernels solve in float32).
- Build it once with the Mie table directory, the native pressures [Pa],
  ``molef`` (finite and non-negative, not all 0), the settings ``mtlx``,
  ``aerosol_layers``, ``met_x_solar`` and ``gas_constant``, and the model's
  wavelengths. ``pad(lo, total)`` moves the tables to the device, as for the
  opacity providers. The model pads it. A call of your own before ``pad``
  raises ``RuntimeError``.
- Per sample, ``state(temperature_native, altitude_native, altitude,
  pressure_pa, gravity)`` gives a ``CloudState``. The native temperature sets
  where each species condenses. The remap onto the sample's altitude levels
  keeps each column's optical depth.
- Per wavelength batch, ``clouds(cloud_state, start, n, arrs)`` (the
  ``RMClouds`` itself) gives the clouds' extinction [1/m], single-scattering
  albedo and asymmetry per cell, each (nlat, nlon, nlev, n). The models call
  ``clouds.cell_sums`` with the same arguments, which gives the summed
  extinction, the summed scattering and the sum of the asymmetry weighted by
  scattering (or by extinction, as ``asymmetry_weighting`` says).
- ``Transmission3D(..., clouds=clouds)`` takes them like ``Emission3D``.
  Build the ``RMClouds`` on the model's wavelengths (one per model, because
  ``pad`` frees its tables). Pass the sample's ``CloudState`` to
  ``model.model(state, cloud_state=...)``. ``cloud_arrs=`` replaces the padded
  tables. The clouds' extinction adds to the gas's on the pairs. The optical
  depth is the product of the path weights with the sum. The forward
  transmission treats a cloud the same way: extinction only, no scattering,
  blended linearly. The clouds are not Doppler shifted, as in the forward
  code. A ``cloud_top_pa`` deck adds to them. The depth equals ``Transit3D``'s
  given the same clouds (``shell='linear'``, ``kappa_blend='linear'``, no
  latitude drift) to 1e-10 on the test table. Gradients through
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

The block takes ``lat``, ``lon`` [deg], ``phases_deg``, ``wavelength_um``,
``r_star``, ``t_star`` [K] and ``opacity`` as given, and ``state`` and
``states``: an ``AtmosphereState`` and a batch of them.

.. code-block:: python

    from striker.retrieval import Emission3D, Grid

    grid = Grid(lat, lon, 30, phases_deg, wavelength_um, zmax_ratio=0.6)
    model = Emission3D(grid, r_star, t_star, opacity)  # a float32 provider
    result = jax.jit(model.model)(state)       # one sample
    batch = jax.vmap(model.model)(states)      # many samples

Both parts use the forward code's own functions, on geometry computed in the
call:

- **Disc.** Each visible column is solved as in ``spectra.emission``. Its
  cells are sampled along its line of sight (see "Slant sampling" below).
  They are centred on the levels (``rt.emission.cell_widths``). The
  line-of-sight path lengths come from ``rt.geometry.emission_path_length``,
  so limb darkening is right.
  Without clouds the intensity is ``rt.emission.thermal_intensity``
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
batch. By default it is the most wavelengths that fit a quarter of
``WORKING_MEMORY_GB``, by an estimate. The estimate is an upper bound of the
memory of the compiled program. With Doppler shifts, the 2 ``pad`` padding
pixels of a batch count against the budget. With clouds on a GPU, the arrays
of the disc's float64 solve count too, so the batch is smaller (for a float32
model on a 48 × 96 × 60 grid, 8 wavelengths in place of 18, and 5 with
starlight). A value that you give is also replaced by an equal-sized
split: with 49 wavelengths, ``chunk=47`` gives two
batches of 25, not one of 47 and one of 2. The results do not change.

The grid's ``lat_weights`` set the limb rays' areas. The disc keeps the
latitude cells of the forward code.

Slant sampling
^^^^^^^^^^^^^^

A visible column is seen at an angle, so its line of sight does not stay in
one column of the grid: as it goes deeper, it moves to other latitudes and
longitudes. With ``slant_sampling=True`` (the default, as in
``spectra.emission``) the cells of a disc column are taken where its line of
sight crosses each level of the call. ``slant_sampling=False`` takes the
column's own cells, which treats the atmosphere as thin against the planet's
radius.

The rays are the forward sampler's (``rt.emission``), on levels that change
with every call (``emission_disc.Disc.samples``):

- Temperature and winds are blended bilinearly between the four nearest
  columns, and pressure in ln P. The opacity is looked up on the blended
  temperature and pressure.
- A gray deck (``cloud_top_pa``) is placed by the blended pressure. The
  extinction of a ``CloudState`` is blended bilinearly, and its Mie rows are
  those of the nearest cell.
- Abundances given with cell axes (any shape that broadcasts to the cells)
  are blended in the ln mixing ratio. The forward code has no per-cell
  abundances, so this is the model's own choice.
- The path lengths, the weights of the columns, the starlight on them and
  the limb do not depend on the sampling.

The rays move with ``altitude`` and ``r_planet``, so the gradients with
respect to them include the sampling. Slant sampling needs every latitude
row within 89.9 deg of the equator: a ray from a pole has no finite
gradient, and the model raises ``ValueError`` for such a grid.

Clouds and reflected starlight
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``clouds=`` (an ``RMClouds`` on the model's wavelengths) when you build
the model. Pass a ``CloudState`` to every call as ``cloud_state=``
(``RMClouds.state`` of that sample). ``cloud_arrs=`` replaces the padded
cloud tables, as ``arrs=`` does for the provider. The model raises
``ValueError`` for a ``cloud_state`` that it does not expect and for a missing
one. The clouds act in two ways.

- **Disc.** Their extinction adds to the gas's, and the mixture's
  single-scattering albedo and asymmetry go to the forward code's two-stream
  solve (``rt.emission.scattering_solve``): one wavelength at a time on a
  CPU, and on a GPU as many together as fit the batch's memory budget (a
  default batch's wavelengths; fewer than a larger ``chunk`` that you
  give). With clouds the solve is in float64, whatever ``dtype``, as in the
  forward code. That solve sets the time of a call with clouds on the JAX
  path: about 11 s on an RTX 6000 Ada at 31,783 wavelengths (21 s with
  starlight), against 0.06 s clear. Those cards run float64 at about 1/64 of
  their float32 speed. On the kernel path (see "CUDA kernels") the disc
  runs the float32 scattering kernels in place of that solve, and a call
  takes 0.08 s.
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

``orbital_distance`` [m] acts as the forward ``orbital_distance`` does. The
model refuses one that is not above ``r_star``. Only clouds scatter, so a
model without clouds reflects nothing. It warns once, and ``reflected_ppm`` is
0. The starlight on each visible column comes from ``incident_frac`` (a
number, or an array on the grid, in [0, 1]) and ``stellar_angle``. ``'local'``
uses each column's own zenith angle. ``'phase'`` uses the C code's single one.
``delta_eddington``, a keyword of ``Emission3D`` (default True), scales the
cloudy solve as the forward code does, with or without starlight. The
reflected flux is spread over the radius where the limb rays' chord optical
depth is 2/3 (``emitting_radius='limb'`` in the forward code), averaged around
the limb with ``lat_weights``. It goes to ``reflected_ppm``, never to
``disc_ppm``.

CUDA kernels
^^^^^^^^^^^^

A float32 model whose ``TableOpacity`` is on a GPU runs the disc and the limb
as CUDA kernels (``striker.retrieval.emission_kernels``) in place of plain
JAX, if NVRTC is available. A gray deck (``cloud_top_pa``), Doppler shifts
and clouds run in the kernels. A call with abundances takes the JAX path.
If such a model cannot use the kernels (no NVRTC, no C++ compiler for the
launcher, or a table-row budget that does not fit a block's shared memory), it
logs why once and runs the JAX path. Reverse mode on the kernel path runs
adjoint kernels (see Gradients). Forward mode does not work on it: ``jax.jvp``
raises ``TypeError``, with a gray deck or Doppler shifts too. (A model with
clouds takes every derivative on the JAX path, so forward mode works there.)
``model.uses_kernels`` says which path runs. Set it to False to force the JAX
path. Results agree with the JAX path to float32 rounding (5e-7 relative at
most on the test grid).

With clouds, the disc's columns run the float32 scattering kernels
(``rt.scatter_cuda``; "The float32 solve with scattering" in
:doc:`method_emission`) in place of the float64 ``scattering_solve``, with
a gray deck as one more cloud that only absorbs, and the limb's kernel adds
the clouds' extinction to each crossing. On the test grid the disc, the
limb, the reflected light and Fp/Fs are within 7e-7 of the JAX path's.

With ``starlight`` the radius of the reflected light (the chords' optical
depth of 2/3) comes from the limb kernel's own walk. Each ray is then
followed to its end, past the point where its emission is complete, and its
optical depth is kept: 4 bytes per ray and wavelength of a phase (0.73 GB on
a 48 x 96 x 60 grid with 31783 wavelengths), freed after each phase. That is
per state: a ``vmap`` over several states holds as many at once, and no
memory budget of the model counts them. A second kernel reduces them to the
radius as ``rt.emission.tau_radius`` does. The limb's sums keep their bits.
On the production grid the reflected light is within 4e-9 of its peak of
that with the JAX path's radius, with and without Doppler shifts; the radius
this implies is within 5e-9 where the reflected light is over 1e-6 of its
peak. The two paths can differ by more only where the ray above the 2/3
level has an optical depth that underflows float32 (``tau_radius`` takes a
depth of exactly 0 on its linear branch) or a crossing's depth overflows it.

Every derivative stays on the JAX path. The kernels have none with clouds,
so a gradient is the JAX path's, recomputed then: it costs what it does
without the kernels, and the model warns once. Forward mode (``jax.jvp``,
``jax.jacfwd``) works the same way.

Each kernel stages the table rows a call uses in a block's shared memory,
and the size of that memory sets the speed. So the launcher reads the count
of rows back from the device and sizes each launch for it. The count is known
only after the kernels that prepare the rows have run, so each launch waits
for them. The budget ``max_table_rows`` is the most rows a call may use: a
call that uses more gives NaN. The budget must fit in a block's shared memory
(1487 rows on an RTX 6000 Ada, where the limb's adjoint kernel has the least
room). It does not set the speed. With Doppler
shifts each staged row also holds the ``pad`` padding pixels of each side
(17 + 2 ``pad`` values in place of 17), so fewer rows fit: 1011 rows for a
``pad`` of 4. A model whose budget does not fit then runs the JAX path, so a
table of more rows needs a ``temperature_range``.
``temperature_range=(t_min, t_max)`` [K] sets the budget to the rows of the
temperature nodes that bracket the range, times every pressure node (the
pressure is part of the state and has no range). Without it, the budget is
every row. So a range is needed only for a table with more rows than fit.
``diagnostics.temperature_outside_range`` counts the cells outside the range,
or NaN. It can be nonzero without a NaN.

On the HAT-P-32b clear case (48 x 96 x 60 cells, 31783 wavelengths, one
phase, float32, RTX 6000 Ada, median of 10 calls) a call takes 60 ms on
the kernel path, with the budget of 700-2800 K (644 rows) or with every row
of the table (1372). Timed in turn in one process, the forward
``EmissionModel`` takes 68 to 74 ms and ``Emission3D`` 65 to 67 ms.
Four phases take 240 to 250 ms: the phases run
one after another. A vmap or a ``lax.map`` over four states takes the same
240 to 250 ms: the kernels run one after another. The JAX path took 1127 ms
on the columns' own cells. With a gray deck at 0.1 bar a call takes 61 ms,
and with Doppler shifts (winds and rotation, a ``pad`` of 4) 75 ms; the JAX
path took 1402 ms and 2040 ms (medians of 5 calls). With Mg2SiO4 clouds a
call takes 83 ms (97 ms with Doppler shifts as well), and 97 ms with
``starlight`` (1.6 s with the radius on the JAX path); the JAX path took 11 s
and 22 s.

Agreement with the forward code
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The test suite compares with ``spectra.emission`` on the same atmosphere and
table, with the same ``slant_sampling`` in both codes. The numbers are the
largest relative differences over three phases and four wavelengths, on the
columns' own cells (``slant_sampling=False``) unless stated.

- float64: the disc agrees to 2e-16. The limb agrees to 7e-9 of the peak of
  the spectrum. The forward limb kernel is float32. Its crossing weights come
  from a different XLA program here, which moves a few of them by one float32
  rounding.
- float32: the disc agrees to 2e-7 (the lookup is ``exp(ln kappa)`` here and
  ``10**log10 kappa`` there).
- With slant sampling, on an atmosphere whose temperature is not symmetric
  in longitude: the float64 disc agrees to 4e-16, clear and with a gray deck
  (against the forward ``gray_deck``). The disc with
  Doppler shifts and the disc and reflected light with RM clouds pass the
  same 1e-12 tolerance as on the columns' own cells. On that atmosphere the
  sampling changes the disc by up to 0.8% to 5.6%, depending on the phase.
- On the HAT-P-32b clear case (float32, CUDA kernels, phase 180) the model
  agrees with the default ``spectra.EmissionModel`` to 1.1e-6. There the
  sampling changes the spectrum by up to 12%.
- With RM clouds and reflected light (float64, against
  ``spectra.emission(slant_sampling=False)``): the thermal disc agrees to
  2e-15, the reflected light to 5.5e-9, the limb to 4e-8 of the peak and
  ``fp_fs_ppm`` to 1.9e-7. Both models blend the gas of the radius where
  the chord optical depth is 2/3 in ln kappa. With the transmission
  backend's ``'state'`` blend (the forward code's ``RADII_STATE_BLEND``) the
  reflected light differs by 1.7e-6 on the test table, because that radius
  moves with the blend. How much depends on the table.
- An isothermal atmosphere gives ``fp_fs_ppm * B(t_star) / B(T)`` equal to
  the transit depth of ``Transit3D`` on the same crossings
  (``kappa_blend='log'``), to 1e-5.
- A thin gray atmosphere with B linear in tau gives a disc flux of
  ``pi (B0 + 2 B1 / 3)``. The error falls from 2e-4 at 8 levels to 8e-6 at
  64.

Gradients
^^^^^^^^^

``model`` is differentiable with ``jax.grad`` and ``jax.jacrev`` with respect
to ``temperature``, ``pressure_pa`` and ``altitude`` of the state, and to
``abundances``. On the plain-JAX path (CPU, float64, with abundances, or
with ``uses_kernels = False``) the only custom derivative is that of the
number density
P / (k T) in ``PCAOpacity`` and ``GridOpacity``: d ln n = dP / P - dT / T. It
is written so that XLA cannot turn it into a division by P k T, which is 0 in
float32 below about 1e-18 Pa.

On the CUDA kernel path the disc's and the limb's kernels have reverse-mode
rules of their own (``jax.custom_vjp`` in ``striker.rt.column_cuda`` and
``striker.rt.limb_cuda``), so only reverse mode works there, to first order.
Each rule runs an adjoint kernel. A lane walks its column or ray twice for
each tile of 16 wavelengths, with the forward kernel's arithmetic. The first
walk gives the emergent intensity I. The second takes each layer's term off I
again. What is left is the light from behind the layer, and with it the
derivative of I in the layer's optical depth. Nothing is stored per
wavelength: the kernels sum each layer's or crossing's cotangents over the
wavelengths as they go. The gradient covers the state's fields, the winds
included. The kernels do not differentiate the opacity table. A gradient with
respect to the provider's arrays (``arrs``) is taken on the JAX path in the
backward pass. The model logs that once; it costs what the JAX path's
gradient costs.

The kernels' gradient is float32. On the production case below it was
compared with the float64 JAX path's, for the disc and the limb apart, clear
and with Doppler shifts. The gradient in each field is within 2.1e-5 of that
field's largest entry. The float32 JAX path is within 1.9e-4; its worst is
the limb's gradient in temperature. Both numbers cover two cotangents: that
of a chi-square against a hotter model, and the same with a random sign at
each wavelength, as the residuals of a fit have. On the small test model the
winds' gradients are less accurate, within 7.4e-5 on the kernel path and
4.4e-5 on the float32 JAX path. A gradient can read more table rows than its
call: a cell that lies on a table node, or a Doppler shift of whole pixels,
gives one of its nodes a weight of 0, and the gradient in that weight needs
the node's row. Over the budget the gradient is NaN.

Gradients are finite wherever the value is. The ray geometry has square roots,
arccos and arcsin that are singular at a ray's tangent point and at the clipped
edges of the crossing layout. They use the double-where forms in
``striker.rt.geometry`` (``sqrt_pos``, ``arccos_le1``, ``arcsin_le1``). Their
values are bitwise those of the clipped forms. Their gradient is 0 where the
true one is infinite.

With slant sampling the disc's cells move with ``altitude`` and ``r_planet``.
A sampled field is piecewise bilinear in a ray's latitude and longitude, so
the gradient with respect to them has a kink where a ray crosses a grid
latitude or longitude. The Mie row of a cloudy cell is the nearest cell's, a
step whose gradient is 0. The viewing angle of a column on the edge of the
visible disc has an arccos at its edge on the bottom level
(``rt.flux.disk_viewing_angles``). The angle there does not depend on
``r_planet``. Its slope in the bottom level's own altitude is infinite and is
set to 0, which is harmless because the state fixes that altitude at 0.

On the plain-JAX path reverse mode recomputes each wavelength chunk in the
backward pass (``jax.checkpoint`` on the bodies of the chunk loops of the
disc, the limb and ``Transmission3D``) instead of keeping the intermediates of
every chunk. So a gradient's memory is about one chunk's, flat in the number
of wavelengths. On the HAT-P-32b production case (48 x 96 x 60 cells, 31783
wavelengths, float32, one phase, RTX 6000 Ada) the gradient of a chi-square
with respect to the temperature field takes 8.7 s and 0.76 GB on
``Emission3D``'s JAX path and 0.36 s and 5.05 GB in ``Transmission3D``.
Keeping every chunk needed over 100 GB. The ``Emission3D`` gradient differs
from the one with every chunk kept at rounding level (1.9e-14 of the largest
value in float64 on a small test model). The ``Transmission3D`` gradient with
a ``TableOpacity`` is bitwise the same.

On ``Emission3D``'s kernel path the same gradient takes 0.34 s, against 61 ms
for the call: 0.10 s for the disc and 0.24 s for the limb (medians of 5
calls). With a gray deck it takes 0.32 s, and with Doppler shifts 0.49 s
against a call of 75 ms. The gradient in every field of the state takes 0.01
to 0.02 s more. The limb's adjoint kernel sums its cotangents in a work array
of 4 bytes for each of the limb's crossings, each of a crossing's 19 sums (35
with Doppler shifts) and each of the 16 groups of wavelength tiles: 0.84 GB
on this case, 1.55 GB with Doppler shifts. The disc's has 5 sums per layer and
column (6 with a deck or with Doppler shifts) for each of 63 groups: 0.19 GB,
or 0.22 GB. Both are allocated for one phase at a time, and once per sample
under ``jax.vmap``. The process peaked at 1.4 GB (2.2 GB with Doppler
shifts).

The test suite compares reverse-mode gradients of the disc and of the limb
with central differences in float64 (``jax.test_util.check_grads``, order 1)
on a small model. The inputs are temperature, pressure and altitude, and the
ln mixing ratios of a ``PCAOpacity``. With slant sampling the disc is also
checked with respect to the planet's radius. The gradients agree to 1e-5 or
better, except the limb's gradient with respect to altitude, which agrees to
5e-5. The crossing lengths of the limb are differences of squares of radii of
about 1e7 m. So the value carries about 1e-8 of rounding noise, which a small
step turns into error in the slope. Pressure is perturbed as a ratio, because
it spans many decades.

With RM clouds, the same test passes the gradients through ``RMClouds.state``:
the condensation, the remap onto the levels and the Mie rows. It covers the
disc, the limb and ``reflected_ppm``, with respect to temperature, ln
pressure, an altitude scale and a scale of the native temperatures.
``Transmission3D`` has the same test (``sector_area`` and ``level_area``).

The forward code clips the optical depth of a layer at ``two_stream.DTAU_MAX``
(30; 1e6 in a scattering layer) in its exponentials only. The layer's source
slope (Delta B / dtau) takes the layer's own optical depth, bounded by
``two_stream.DTAU_MIN`` and ``DTAU_SLOPE_MAX``. So the gradient is continuous
where a layer reaches the clip, up to a kink of order exp(-30) from the
exponentials, whose gradient is 0 past the clip.

The gradient with respect to ``cloud_top_pa`` is exactly 0 in both models. The
gray deck is a step on whole cells (every cell at or below the top is opaque,
:func:`striker.retrieval.clouds.gray_deck_kappa`), so a small change of the
top changes nothing until a cell crosses it. Do not fit ``cloud_top_pa`` with
a gradient method. The gradients with respect to the other inputs are not
affected. A smooth deck, as the forward code's ``deck_top_altitude`` and
``deck_weights``, is not supported.

Left out of Emission3D
^^^^^^^^^^^^^^^^^^^^^^

The forward emission has these. Emission3D does not.

- The Doppler modes ``'first'`` and ``'second'``. ``doppler`` accepts a
  ``DopplerSettings`` with mode ``'off'`` or ``'exact'``.
- Decks as hard surfaces. ``cloud_top_pa`` is a gray absorber: the forward
  ``gray_deck``'s kappa (``clouds.OPAQUE_KAPPA``) in the cells at or below the
  top (:func:`striker.retrieval.clouds.gray_deck_kappa`, the same function as
  in ``Transmission3D``). The disc then equals the forward code's. On the limb
  the forward code makes an opaque deck a surface at its top, interpolated
  between columns; here the deck's extinction is blended between a crossing's
  cells. On a HAT-P-32b run (48 x 96 x 60 cells) Fp/Fs differs by up to 2% to
  4% of single wavelengths at phase 0 and under 0.1% at phase 180. The deck
  does not scatter.
- The emitting-radius options. The reflected light uses the radius of the
  limb rays (``'limb'``) only.
- The disc's latitude weights follow the grid's cells, not ``lat_weights``.
