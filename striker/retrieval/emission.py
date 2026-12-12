"""3D thermal emission with the geometry rebuilt in every call, for retrievals.

Emission3D takes an AtmosphereState (its levels included) and returns the
planet-to-star flux ratio at each phase node. A call is pure JAX (jit, vmap
over samples, lax.map over vmap); host work happens when the model is built.
A float32 table on a GPU runs the disc and the limb as CUDA kernels
(emission_kernels), with the gradient from the plain-JAX path. With Doppler
shifts (emission_doppler) the call takes the plain-JAX path.

It adds no physics: the disc is spectra.emission(slant_sampling=False) and
the limb is Transit3D.limb_emission, each running the forward functions on
geometry computed in the call (rt.emission.cell_widths, thermal_intensity,
scattering_solve and visible_flux; fast_transit.crossing_rows and
limb_sweep). With RMClouds the disc is the full two-stream with their
scattering, and with orbital_distance it adds the reflected starlight. With
doppler mode 'exact' the winds and the rotation shift the opacity of the disc
and the limb, as in the forward code. Not in it yet: the Doppler modes 'first'
and 'second', slant sampling, opaque decks and the emitting-radius options.

Units: SI (K, Pa, m); wavelengths in um; phases in deg (0 = mid-transit, 180
= secondary eclipse). See docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np

from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import (emission_disc, emission_doppler,
                               emission_kernels, emission_limb)
from striker.retrieval.grid import check_grid
from striker.retrieval.results import PPM, Diagnostics, EmissionResult
from striker.retrieval.settings import (DopplerSettings, Starlight,
                                        check_doppler, check_opacity)
from striker.rt import _cuda, _ffi, column_cuda, fast_transit, limb_cuda
from striker.rt import emission as forward
from striker.utils import log

__all__ = ['Emission3D']

_logger = log.get_logger(__name__)

# Working-memory budget [GB] of a call (Transit3D's default), and the
# fraction of it one wavelength chunk may use (as Transit3D.limb_emission).
WORKING_MEMORY_GB = 2.0
CHUNK_MEMORY_FRACTION = 0.25
# Arrays of nlat x nlon x nlev values alive per wavelength of a chunk in the
# disc part (the opacity lookup and the visible columns' solve), in the
# model's precision: the slope of the compiled program's temporary memory
# with the chunk, 1.87 on 16 x 48 x 40 and 8 x 96 x 20 grids, in float32 and
# float64.
_DISC_CELL_ARRAYS = 2
_DOPPLER_MODES = ('off', 'exact')  # the modes Emission3D implements


def _warn_no_kernels(reason):
    """Logs once why a float32 table on a GPU runs the plain-JAX path."""
    log.warn_once(
        _logger, 'Emission3D runs the plain-JAX path for its float32 table '
        'on a GPU, because the CUDA kernels are unavailable: %s', reason)


class Emission3D:
    """3D emission with the geometry computed in every call.

    Fixed at construction: the grid, the disc's visible columns and weights,
    and the starlight on each of them. Each call takes an AtmosphereState,
    and with clouds the sample's CloudState.

    The CUDA kernel path (emission_kernels) runs the disc and the limb in
    place of plain JAX when the provider is a float32 TableOpacity whose
    table is on a GPU, NVRTC is available, there are no clouds and doppler
    is off (a model with Doppler shifts takes the JAX path). A call with a
    gray deck (cloud_top_pa) or abundances takes the JAX path. If a float32
    TableOpacity on a GPU cannot use the kernels (no NVRTC, no C++ compiler
    for the launcher, or a table-row budget that does not fit a block's
    shared memory), the model logs why once and runs the JAX path. The
    gradient of the kernel path is the JAX path's (jax.vjp of it,
    recomputed in the backward pass), so only reverse mode (jax.grad,
    jax.vjp, jax.jacrev) works on it.

    A compiled kernel cannot read how many table rows a call uses before it
    sizes its shared memory, so it is sized for max_table_rows and every
    result is NaN if a call uses more. The budget is the rows of the
    temperature nodes that bracket temperature_range, times all the pressure
    nodes (the pressure is part of the state, so it is not bounded here);
    None means all rows, about 2 times slower (production table, RTX 6000
    Ada: 146 against 82 ms per call).

    Attributes:
      grid: The Grid.
      lat, lon: Latitudes and longitude columns [deg] (the grid's).
      phases_deg: (nphase,) phase nodes [deg] (the grid's).
      wavelength_um: (nw,) wavelengths [um] (the grid's).
      dtype: Precision of the opacities, the disc's solve and the limb
        kernel: the provider's (float32 or float64).
      ncol: Visible columns kept per phase (padded to the same count).
      chunk, nchunk: Wavelengths per batch, and the number of batches.
      arrs: The provider's padded arrays (opacity.pad's result).
      doppler: The DopplerSettings.
      pad: Pixels the opacity is padded by on each side for Doppler shifts
        (0 when off).
      clouds: The RMClouds, or None.
      cloud_arrs: The clouds' padded arrays (RMClouds.pad's result), or None.
      starlight: The Starlight, or None.
      solve_dtype: Precision of the disc's solve: float64 with clouds, as
        the forward code, else dtype.
      temperature_range: (t_min, t_max) [K] the kernel path's row budget was
        computed for, or None.
      max_table_rows: The kernel path's budget of table rows, or None (all).
      uses_kernels: Whether model() runs the CUDA kernels. It is decided at
        construction. Set it to False to run the plain-JAX path (to compare
        the two paths, or to time one); a function already jitted keeps the
        path it was traced with.
    """

    def __init__(self,
                 grid,
                 r_star,
                 t_star,
                 opacity,
                 *,
                 doppler=DopplerSettings(),
                 clouds=None,
                 chunk=None,
                 starlight=None,
                 delta_eddington=True,
                 temperature_range=None):
        """Builds the disc and the limb, and pads the opacity provider.

        Args:
          grid: A Grid. Its lat_weights set the limb rays' areas, and the
            average of the reflected light's emitting radius around the
            limb; the disc's weights are the latitudes' cells, as in the
            forward code. Emission3D has no pair superset, so only
            diagnostics.top_above_zmax reports zmax_ratio.
          r_star: Stellar radius [m].
          t_star: Stellar effective temperature [K] (a blackbody star).
          opacity: A provider: (temperature, pressure_pa, start, n, **kw) ->
            ln kappa [1/m] with pad(lo, total), dtype and nw (PCAOpacity,
            GridOpacity, or fast_transit.TableOpacity), on the grid's
            wavelengths. Its dtype (float32 or float64) is the model's
            precision; Transit3D.limb_emission is float32, so float32 is
            the forward code's own.
          doppler: A DopplerSettings. Mode 'exact' shifts the gas opacity
            of each disc cell and limb crossing cell by its own line-of-sight
            speed at every phase, as the forward code does (the state's
            winds; the clouds are not shifted). It needs an ln-uniform
            wavelength grid. 'first' and 'second' are not implemented.
          clouds: Optional RMClouds on the grid's wavelengths, padded here
            (build one per model). Each call then takes the sample's
            CloudState. Their extinction adds to the gas's, and the
            mixture's single-scattering albedo and asymmetry go to the full
            two-stream solve of the disc, in float64 (the forward code's
            rule with clouds). On the limb only their extinction counts, as
            in the forward code.
          chunk: Wavelengths per batch. None picks the most whose
            estimated working memory (_memory_per_wavelength) fits
            CHUNK_MEMORY_FRACTION of WORKING_MEMORY_GB.
          starlight: A Starlight, which adds the reflected starlight as
            spectra.emission's orbital_distance does, or None (none). Only
            clouds scatter, so without clouds it has no effect. The
            reflected light is spread over the radius where the limb rays'
            chord optical depth is 2/3 (emission's emitting_radius='limb').
          delta_eddington: Delta-Eddington scaling in the cloudy solve of
            the disc, thermal and reflected, as emission's.
          temperature_range: Optional (t_min, t_max) [K]: the temperatures of
            the states the model will see. It sizes the CUDA kernels'
            table-row budget (see the class), and temperature_outside_range
            counts the cells that leave it. Ignored without the kernel path.

        Raises:
          TypeError: If grid is not a Grid, doppler not a DopplerSettings,
            starlight not a Starlight, or the provider lacks dtype, nw or
            pad.
          ValueError: If an argument is out of range: a non-positive r_star
            or t_star, a doppler mode other than 'off' and 'exact', an
            'exact' doppler on a wavelength grid that is not ln-uniform, a
            provider whose dtype is not float32 or float64 or whose number
            of wavelengths does not match, clouds with another number of
            wavelengths, an orbital_distance not above r_star, an
            incident_frac array that is not on the grid, no visible column
            at a phase, or a temperature_range that is not (t_min, t_max)
            with 0 < t_min <= t_max, finite.
          RuntimeError: If JAX's float64 support is off.
        """
        if not jax.config.jax_enable_x64:
            raise RuntimeError('Emission3D needs float64 for its geometry: '
                               'jax_enable_x64 was turned off after '
                               'importing striker')
        check_grid(grid)
        # A mode Emission3D lacks is reported before the wavelength grid.
        if (isinstance(doppler, DopplerSettings) and
                doppler.mode not in _DOPPLER_MODES):
            raise ValueError(
                f'doppler mode {doppler.mode!r} is not implemented in '
                "Emission3D yet: use 'exact' (each phase shifted at its own "
                "velocities) or 'off'")
        check_doppler(doppler, grid.wavelength_um)
        for name, value in (('r_star [m]', r_star), ('t_star [K]', t_star)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f'{name} must be finite and positive, not '
                                 f'{value!r}')
        if chunk is not None and not (int(chunk) == chunk and chunk > 0):
            raise ValueError(f'chunk must be None or a positive integer, '
                             f'not {chunk!r}')
        check_opacity(opacity, grid.wavelength_um)
        if clouds is not None and clouds.nw != grid.wavelength_um.size:
            raise ValueError(f'wavelength_um has {grid.wavelength_um.size} '
                             f'values; the clouds have {clouds.nw}: build '
                             'the RMClouds on the same wavelengths')
        if starlight is not None and not isinstance(starlight, Starlight):
            raise TypeError('starlight must be a Starlight or None, not '
                            f'{type(starlight).__name__}')
        emission_kernels.check_temperature_range(temperature_range)
        self.grid = grid
        self.lat, self.lon = grid.lat, grid.lon
        self.phases_deg = grid.phases_deg
        self.wavelength_um = grid.wavelength_um
        self.nlat, self.nlon = self.lat.size, self.lon.size
        self.nlev, self.nw = grid.n_levels, self.wavelength_um.size
        self.r_star, self.zmax_ratio = float(r_star), grid.zmax_ratio
        self.dtype = np.dtype(opacity.dtype)
        self.opacity = opacity
        self.clouds = clouds
        self.solve_dtype = np.dtype(
            np.float64 if clouds is not None else self.dtype)
        self.t_star = float(t_star)
        self.doppler = doppler
        self._f_star = jnp.asarray(
            forward.star_flux(self.wavelength_um * emission_disc.M_PER_UM,
                              float(t_star)))
        columns = emission_disc.visible_columns(self.lat, self.lon,
                                                self.phases_deg)
        self.ncol = columns.index.shape[1]
        self._shifts = None
        if doppler.mode == 'exact':
            self._shifts = emission_doppler.DopplerShifts(
                doppler, self.wavelength_um, self.lat, self.lon,
                self.phases_deg, columns.index, columns.real)
        self.pad = 0 if self._shifts is None else self._shifts.pad
        self.starlight = starlight
        scattering = self._scattering(columns, starlight, delta_eddington)
        self._rows_shape = fast_transit.crossing_layout_shape(
            self.nlat, self.nlev)
        self.chunk = self._pick_chunk(chunk)
        self.nchunk = -(-self.nw // self.chunk)
        self.arrs = opacity.pad(self.pad,
                                self.nchunk * self.chunk + 2 * self.pad)
        # The clouds are not shifted: their batches start at the wavelength
        # itself, with no Doppler padding.
        self.cloud_arrs = (None if clouds is None else clouds.pad(
            0, self.nchunk * self.chunk))
        self._disc = emission_disc.Disc(grid, columns, self.dtype,
                                        self.chunk, self.pad, scattering,
                                        self._shifts)
        self._limb = emission_limb.Limb(grid, self.r_star, self.dtype,
                                        self.chunk, self.pad,
                                        self._shifts is not None)
        self.temperature_range = (None if temperature_range is None else tuple(
            float(t) for t in temperature_range))
        self._choose_kernels()

    def _scattering(self, columns, starlight, delta_eddington):
        """Checks the starlight against the model, and returns the static
        inputs of the disc's cloudy solve, or None without clouds.

        Every visible column's cosine of the stellar zenith angle and
        incident fraction are the forward code's (emission.stellar_mu,
        incident_frac_grid), on the padded visible columns of each phase.
        Only the reflected light reads them, so they are None without it.
        Starlight without clouds is logged once: it reflects nothing.

        Raises:
          ValueError: If the starlight's orbital_distance is not above
            r_star, or its incident_frac array is not on the grid.
        """
        reflected = starlight is not None and self.clouds is not None
        distance = forward.NO_STAR_ORBITAL_DISTANCE
        if starlight is not None:
            distance = starlight.orbital_distance
            incident = forward.incident_frac_grid(starlight.incident_frac,
                                                  self.nlat, self.nlon)
            forward.check_irradiation(self.r_star, distance, incident)
            if self.clouds is None:
                log.warn_once(
                    _logger, 'starlight is set but there are no clouds: the '
                    'reflected light is exactly 0 (the gas does not scatter; '
                    'Rayleigh scattering is counted as absorption)')
        if self.clouds is None:
            return None
        mu_0 = on_columns = None
        if reflected:
            mu_0 = jnp.asarray(
                np.stack([
                    forward.stellar_mu(self.lat, self.lon[index], phase,
                                       starlight.stellar_angle)
                    for index, phase in zip(columns.index, self.phases_deg)
                ]))
            on_columns = jnp.asarray(
                np.stack([incident[:, index] for index in columns.index]))
        options = forward.Options(batch_size=emission_disc.DISC_BATCH,
                                  reflected=reflected,
                                  g0_weighting=self.clouds.asymmetry_weighting,
                                  delta_eddington=bool(delta_eddington))
        return emission_disc.Scattering(options,
                                        (self.t_star, self.r_star, distance),
                                        mu_0, on_columns)

    def _memory_per_wavelength(self):
        """Working memory of one wavelength of a chunk [bytes].

        The disc part (_DISC_CELL_ARRAYS arrays of every cell) plus the limb
        kernel's (fast_transit.limb_bytes_per_wavelength, its own calibrated
        estimate for 4-byte values, with the linear term when there are
        clouds; measured at 0.35 to 0.45 of it here, in float32 and float64,
        with and without clouds and reflected light). The two parts run one
        after the other, so the sum is an upper bound. The clouds' solve of
        the disc takes one wavelength at a time, so it adds no slope.
        """
        cells = self.nlat * self.nlon * self.nlev
        limb = fast_transit.limb_bytes_per_wavelength(
            *self._rows_shape, self.clouds is not None, self.pad > 0)
        return self.dtype.itemsize * (_DISC_CELL_ARRAYS * cells + limb // 4)

    def _pick_chunk(self, chunk):
        """Returns chunk, or the most wavelengths that fit the budget.

        The batches are of near-equal size: the last one is padded to a full
        batch, so 49 wavelengths in batches of 47 would cost two full ones.
        With Doppler shifts a batch also looks up 2 pad padding pixels per
        cell, which count as wavelengths of the budget.
        """
        if chunk is None:
            chunk = (WORKING_MEMORY_GB * 1e9 * CHUNK_MEMORY_FRACTION //
                     self._memory_per_wavelength() - 2 * self.pad)
        chunk = int(min(max(chunk, 1), self.nw))
        return -(-self.nw // -(-self.nw // chunk))

    def _choose_kernels(self):
        """Sets uses_kernels, max_table_rows and the kernel path's
        custom-gradient function, and logs once if a float32 table on a GPU
        cannot use the kernels."""
        self._uses_kernels, self.max_table_rows = False, None
        self._kernels_unavailable = (
            'they need a float32 TableOpacity on a GPU, without clouds and '
            'without Doppler shifts')
        if not (self.dtype == np.float32 and self.clouds is None and
                self.doppler.mode == 'off' and
                isinstance(self.opacity, fast_transit.TableOpacity) and
                _cuda.on_gpu(self.arrs['tab'])):
            return
        if not _cuda.nvrtc_available():
            self._kernels_unavailable = ('the NVRTC wheel (nvidia-cuda-nvrtc) '
                                         'is not importable')
            _warn_no_kernels(self._kernels_unavailable)
            return
        if self.temperature_range is not None:
            self.max_table_rows = emission_kernels.row_budget(
                self.opacity.T, self.opacity.logP.size, self.temperature_range)
        self._planck = fast_transit.limb_planck_factors(
            self.wavelength_um, self.dtype)
        # The column kernel reads the padded table's whole wavelength axis.
        n_padded = self.nchunk * self.chunk
        self._wavelength_pad = self._disc.wavelength_m[jnp.clip(
            jnp.arange(n_padded), 0, self.nw - 1)]
        self._kernel_flux_vjp = jax.custom_vjp(self._kernel_flux)
        self._kernel_flux_vjp.defvjp(self._kernel_flux_fwd,
                                     self._kernel_flux_bwd)
        shape = (self.nlat, self.nlon, self.nlev)
        cells = jax.ShapeDtypeStruct(shape, self.dtype)
        abstract = (
            cells, cells, jax.ShapeDtypeStruct((self.nlev,), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.float64),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype),
                         self.arrs))
        # Tracing builds the kernels and the launcher, and checks that the
        # budget fits a block's shared memory.
        try:
            jax.eval_shape(self._kernel_flux, *abstract)
        except (limb_cuda.Unsupported, column_cuda.Unsupported,
                _ffi.FFIError) as err:
            self._kernels_unavailable = str(err)
            _warn_no_kernels(err)
            return
        self._kernels_unavailable = None
        self._uses_kernels = True

    @property
    def uses_kernels(self):
        """Whether model() runs the CUDA kernels."""
        return self._uses_kernels

    @uses_kernels.setter
    def uses_kernels(self, value):
        if value and self._kernels_unavailable is not None:
            raise ValueError(
                'uses_kernels cannot be set to True: the CUDA kernels are '
                f'unavailable for this model ({self._kernels_unavailable}); '
                'only False (the plain-JAX path) is possible')
        self._uses_kernels = bool(value)

    def temperature_outside_range(self, state):
        """Counts the cells of a state whose temperature is outside
        temperature_range.

        The kernel path's table-row budget holds for states inside the range
        only; a nonzero count means a call may have used more rows than the
        budget, which makes its kernel results NaN. The count can be nonzero
        without a NaN (the budget counts every pressure node).

        Args:
          state: An AtmosphereState on this model's grid and n_levels.

        Returns:
          int32 count of cells with T below t_min or above t_max; 0 if the
          model has no temperature_range.
        """
        return emission_kernels.temperature_outside_range(
            jnp.asarray(state.temperature, self.dtype), self.temperature_range)

    def _check_state(self, state, cloud_state, cloud_arrs):
        """Raises ValueError if the state's or the clouds' shapes do not fit
        the model, or the clouds are given when the model has none (or the
        reverse). The winds count only with Doppler shifts."""
        shape = (self.nlat, self.nlon, self.nlev)
        for name in ('temperature', 'pressure_pa') + (
                () if self._shifts is None else ('vel_ew', 'vel_ns')):
            got = jnp.shape(getattr(state, name))
            if got != shape:
                raise ValueError(f'state.{name} has shape {got}; this model '
                                 f'needs (nlat, nlon, n_levels) = {shape}')
        if jnp.shape(state.altitude) != (self.nlev,):
            raise ValueError(
                f'state.altitude has shape {jnp.shape(state.altitude)}; '
                f'this model needs ({self.nlev},)')
        retrieval_clouds.check_cloud_state(self.clouds, cloud_state,
                                           cloud_arrs, shape)

    def model(self,
              state,
              arrs=None,
              abundances=None,
              cloud_top_pa=None,
              cloud_state=None,
              cloud_arrs=None):
        """Computes the planet-to-star flux ratio at each phase node.

        Pure JAX: it can be jitted and vmapped over samples, with the
        provider's arrays passed as arrs and the clouds' as cloud_arrs.

        Args:
          state: An AtmosphereState on this model's grid and n_levels.
          arrs: The provider's padded arrays (default self.arrs).
          abundances: The provider's ln mixing ratios (default the
            provider's own). Not passed to TableOpacity, which has none.
          cloud_top_pa: Gray cloud top [Pa] (opaque at P >= cloud_top_pa),
            or None.
          cloud_state: The sample's CloudState (RMClouds.state on the
            sample's native temperatures and these levels). Needed exactly
            when the model has clouds.
          cloud_arrs: The clouds' padded arrays (default self.cloud_arrs).

        Returns:
          An EmissionResult: fp_fs_ppm = disc_ppm + limb_ppm +
          reflected_ppm, each (nphase, nw) [ppm]. reflected_ppm is the
          disc's reflected starlight, exactly 0 without starlight or
          clouds, and on the kernel path. The diagnostics count the states
          whose top level is above zmax_ratio * r_planet (top_above_zmax),
          and with Doppler the line-of-sight speeds above vmax
          (doppler_over_vmax: the disc's real cells and the limb's crossing
          cells at every phase; 0 without Doppler).

        Raises:
          ValueError: If the state's shapes do not fit the model, or
            cloud_state is missing or given without clouds.
        """
        self._check_state(state, cloud_state, cloud_arrs)
        arrs = self.arrs if arrs is None else arrs
        fields = tuple(
            jnp.asarray(x) for x in (state.temperature, state.pressure_pa,
                                     state.altitude, state.r_planet))
        over_vmax = jnp.zeros((), jnp.int32)
        if self.uses_kernels and abundances is None and cloud_top_pa is None:
            thermal, limb = self._kernel_flux_vjp(*fields, arrs)
            reflected = radius = None
        else:
            cloud_arrs = self.cloud_arrs if cloud_arrs is None else cloud_arrs
            winds = (None if self._shifts is None else
                     (state.vel_ew, state.vel_ns))
            thermal, reflected, limb, radius, over_vmax = self._jax_flux(
                *fields, arrs, abundances, cloud_top_pa, cloud_state,
                cloud_arrs, winds)
        r_planet = jnp.asarray(state.r_planet, jnp.float64)
        disc_ppm = PPM * thermal * (r_planet / self.r_star)**2 / self._f_star
        reflected_ppm = jnp.zeros_like(disc_ppm)
        if reflected is not None:
            reflected_ppm = (PPM * reflected * (radius / self.r_star)**2 /
                             self._f_star)
        limb_ppm = PPM * limb / self._f_star
        top_above = (jnp.asarray(state.altitude, jnp.float64)[0] >
                     self.zmax_ratio * r_planet).astype(jnp.int32)
        return EmissionResult(
            fp_fs_ppm=disc_ppm + limb_ppm + reflected_ppm,
            disc_ppm=disc_ppm,
            limb_ppm=limb_ppm,
            reflected_ppm=reflected_ppm,
            diagnostics=Diagnostics(
                doppler_over_vmax=over_vmax,
                top_above_zmax=top_above,
                temperature_outside_range=self.temperature_outside_range(
                    state)))

    def _cast(self, temperature, pressure_pa, altitude, r_planet):
        """Returns a call's inputs in the model's precisions: (T for the
        lookup, T for the solve, P, altitude, r_planet).

        The solve's own copy of T never passes through the lookup's
        float32, as the forward code's T_solve does not. A column cooled far
        below the opacity table reaches 1e-43 Pa, which underflows float32;
        kappa is negligible there anyway. The geometry stays float64: a
        chord is a difference of nearly equal radii.
        """
        temperature_solve = jnp.asarray(temperature, self.solve_dtype)
        pressure = jnp.maximum(jnp.asarray(pressure_pa, self.dtype),
                               fast_transit.P_FLOOR)
        return (jnp.asarray(temperature, self.dtype), temperature_solve,
                pressure, jnp.asarray(altitude, jnp.float64),
                jnp.asarray(r_planet, jnp.float64))

    def _kernel_flux(self, temperature, pressure_pa, altitude, r_planet, arrs):
        """Computes the disc and limb fluxes with the CUDA kernels.

        Args:
          temperature, pressure_pa, altitude, r_planet: The state's fields.
          arrs: The provider's padded arrays.

        Returns:
          (thermal, limb), each (nphase, nw) float64: _jax_flux's, to
          float32 rounding. NaN if the call uses more table rows than
          max_table_rows.
        """
        temperature, _, pressure, altitude, r_planet = self._cast(
            temperature, pressure_pa, altitude, r_planet)
        prep = self.opacity.prepare(temperature, pressure)
        tab = (self.opacity.T, self.opacity.logP, self._wavelength_pad,
               arrs['tab'])
        columns = self._disc.columns
        per_phase = (jnp.asarray(columns.index),
                     self._disc.path(altitude, r_planet), columns.weight,
                     columns.real, columns.solid)
        thermal = emission_kernels.disc_flux(prep, temperature, tab, per_phase,
                                             self.nw, self.max_table_rows)
        layouts = self._limb.layout(altitude, r_planet)
        crossings = (jnp.stack([c.idx for c in layouts]),
                     jnp.stack([c.wts for c in layouts]), layouts[0].area2)
        limb = emission_kernels.limb_sums(prep, temperature, arrs['tab'],
                                          self._planck, crossings,
                                          self._limb.first, self.nw,
                                          self.max_table_rows)
        return thermal, limb

    def _kernel_flux_fwd(self, *args):
        return self._kernel_flux(*args), args

    def _kernel_flux_bwd(self, args, cotangent):
        """The gradient of the kernel path: jax.vjp of the plain-JAX path,
        recomputed here. The table gets no gradient (None)."""
        *fields, arrs = args

        def plain(*state):
            thermal, _, limb, _, _ = self._jax_flux(*state, arrs, None, None,
                                                    None, None)
            return thermal, limb

        _, pullback = jax.vjp(plain, *fields)
        return (*pullback(cotangent), None)

    def _jax_flux(self, temperature, pressure_pa, altitude, r_planet, arrs,
                  abundances, cloud_top_pa, cloud_state, cloud_arrs,
                  winds=None):
        """Computes the disc and limb fluxes in plain JAX.

        Args:
          temperature, pressure_pa, altitude, r_planet: The state's fields.
          arrs, abundances, cloud_top_pa, cloud_state, cloud_arrs: As
            model()'s; the arrays are already defaulted.
          winds: With Doppler shifts, (vel_ew, vel_ns), each (nlat, nlon,
            nlev) [m/s]; else None.

        Returns:
          (thermal, reflected, limb, radius, over_vmax): thermal and limb are
          (nphase, nw) float64 (Disc.flux's and Limb.sums'); reflected and
          radius are Disc.flux's and Limb.emitting_radius's, or None
          without reflected light; over_vmax is DopplerShifts.shifts's
          count (0 without).
        """
        kw = dict(arrs=arrs)
        if abundances is not None:
            kw['abundances'] = abundances
        temperature, temperature_solve, pressure, altitude, r_planet = (
            self._cast(temperature, pressure_pa, altitude, r_planet))
        deck = None
        if cloud_top_pa is not None:
            deck = retrieval_clouds.gray_deck_kappa(pressure, cloud_top_pa,
                                                    self.dtype)

        def ln_kappa(start, n):
            return self.opacity(temperature, pressure, start, n, **kw)

        def cloud_sums(sub_state, start, n):
            return self.clouds.cell_sums(sub_state, start, n, cloud_arrs)

        layouts = self._limb.layout(altitude, r_planet)
        disc_shift = limb_shift = None
        over_vmax = jnp.zeros((), jnp.int32)
        if self._shifts is not None:
            disc_shift, limb_shift, over_vmax = self._shifts.shifts(
                winds, altitude, r_planet, layouts, self.dtype)
        thermal, reflected = self._disc.flux(ln_kappa, cloud_sums,
                                             cloud_state, temperature,
                                             temperature_solve, deck,
                                             altitude, r_planet, disc_shift)
        linear = self._linear_kappa(cloud_sums, cloud_state, deck)
        # The limb kernel's budget is in 4-byte values.
        limb = self._limb.sums(ln_kappa, linear, temperature, layouts,
                               limb_shift,
                               WORKING_MEMORY_GB * 4 / self.dtype.itemsize)
        radius = None
        if reflected is not None:
            radius = self._limb.emitting_radius(ln_kappa, linear, layouts,
                                                altitude, r_planet, limb_shift)
        return thermal, reflected, limb, radius, over_vmax

    def _linear_kappa(self, cloud_sums, cloud_state, deck):
        """Returns start -> (nlat * nlon * nlev, chunk) the extinction that
        blends linearly on the limb (the gray deck's plus the clouds'), in
        dtype, or None if the model has neither."""
        if deck is None and cloud_state is None:
            return None
        n, dtype = self.chunk, self.dtype
        n_cells = self.nlat * self.nlon * self.nlev

        def linear(start):
            out = 0.0
            if deck is not None:
                out = jnp.broadcast_to(deck.reshape(n_cells, 1), (n_cells, n))
            if cloud_state is not None:
                k_ext = cloud_sums(cloud_state, start, n)[0]
                out = out + k_ext.reshape(n_cells, n).astype(dtype)
            return out

        return linear
