"""3D thermal emission with the geometry rebuilt in every call, for retrievals.

Emission3D takes an AtmosphereState (its levels included) and returns the
planet-to-star flux ratio at each phase node. A call is pure JAX (jit, vmap
over samples, lax.map over vmap); host work happens when the model is built.
A float32 table on a GPU runs the disc and the limb as CUDA kernels
(emission_kernels), with the gradient from the plain-JAX path.

It adds no physics: the disc is spectra.emission(slant_sampling=False) and
the limb is Transit3D.limb_emission, each running the forward functions on
geometry computed in the call (rt.emission.cell_widths, thermal_intensity,
scattering_solve and visible_flux; fast_transit.crossing_rows and
limb_sweep). With RMClouds the disc is the full two-stream with their
scattering, and with orbital_distance it adds the reflected starlight. Not in
it yet: Doppler shifts, slant sampling, opaque decks and the emitting-radius
options.

Units: SI (K, Pa, m); wavelengths in um; phases in deg (0 = mid-transit, 180
= secondary eclipse). See docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import emission_kernels
from striker.retrieval import geometry as retrieval_geometry
from striker.retrieval.results import PPM, Diagnostics, EmissionResult
from striker.retrieval.settings import DopplerSettings, check_opacity
from striker.rt import emission as forward
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import geometry as rt_geometry
from striker.utils import log

__all__ = ['Emission3D']

_logger = log.get_logger(__name__)

M_PER_UM = 1e-6
# Wavelengths the disc's thermal solve takes together (lax.map's batch_size).
# 1 is what the forward code uses on a CPU: the solve is memory-bound there.
DISC_BATCH = 1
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
_STELLAR_ANGLES = ('local', 'phase')


class Emission3D(emission_kernels.KernelPath):
    """3D emission with the geometry computed in every call.

    Fixed at construction: the latitudes, the longitude columns, the number
    of levels, the phase nodes, the wavelengths, the disc's visible columns
    and weights, and the starlight on each of them. Each call takes an
    AtmosphereState, and with clouds the sample's CloudState.

    Attributes:
      lat, lon: Latitudes and longitude columns [deg].
      phases_deg: (nphase,) phase nodes [deg].
      wavelength_um: (nw,) wavelengths [um].
      ncol: Visible columns kept per phase (padded to the same count).
      chunk, nchunk: Wavelengths per batch, and the number of batches.
      arrs: The provider's padded arrays (opacity.pad's result).
      clouds: The RMClouds, or None.
      cloud_arrs: The clouds' padded arrays (RMClouds.pad's result), or None.
      solve_dtype: Precision of the disc's solve: float64 with clouds, as
        the forward code, else dtype.
      temperature_range: (t_min, t_max) [K] the kernel path's row budget was
        computed for, or None.
      max_table_rows: The kernel path's budget of table rows, or None (all).
      uses_kernels: Whether model() runs the CUDA kernels (see __init__). It
        is decided at construction. Set it to False to run the plain-JAX path
        (to compare the two paths, or to time one); a function already
        jitted keeps the path it was traced with.
    """

    def __init__(self,
                 lat,
                 lon,
                 n_levels,
                 r_star,
                 t_star,
                 phases_deg,
                 wavelength_um,
                 opacity,
                 zmax_ratio,
                 *,
                 doppler=DopplerSettings(),
                 chunk=None,
                 dtype=np.float32,
                 lat_weights=None,
                 clouds=None,
                 orbital_distance=None,
                 incident_frac=1.0,
                 stellar_angle='local',
                 delta_eddington=True,
                 temperature_range=None):
        """Builds the disc's weights and pads the opacity provider.

        Args:
          lat: (nlat,) latitudes [deg], ascending.
          lon: (nlon,) longitude columns [deg], ascending, periodic.
          n_levels: Number of altitude levels of each call.
          r_star: Stellar radius [m].
          t_star: Stellar effective temperature [K] (a blackbody star).
          phases_deg: Phase nodes [deg] (180 = secondary eclipse).
          wavelength_um: (nw,) wavelengths [um], the provider's grid.
          opacity: A provider: (temperature, pressure_pa, start, n, **kw) ->
            ln kappa [1/m] with pad(lo, total) and dtype (PCAOpacity,
            GridOpacity, or fast_transit.TableOpacity), in the model's
            dtype.
          zmax_ratio: Largest z_top / r_planet a call should use, as in
            Transmission3D. Emission3D has no pair superset, so only
            diagnostics.top_above_zmax reports it.
          doppler: A DopplerSettings. Only mode 'off' is implemented in
            Emission3D yet.
          chunk: Wavelengths per batch. None picks the most whose
            estimated working memory (_memory_per_wavelength) fits
            CHUNK_MEMORY_FRACTION of WORKING_MEMORY_GB.
          dtype: Precision of the opacities, the disc's solve and the limb
            kernel (float32 or float64). Transit3D.limb_emission is float32,
            so float32 is the forward code's own precision.
          lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
            Gauss-Legendre). They set the limb rays' areas, and the average
            of the reflected light's emitting radius around the limb; the
            disc's weights are the latitudes' cells, as in the forward code.
          clouds: Optional RMClouds on the model's wavelengths, padded here
            (build one per model). Each call then takes the sample's
            CloudState. Their extinction adds to the gas's, and the
            mixture's single-scattering albedo and asymmetry go to the full
            two-stream solve of the disc, in float64 (the forward code's
            rule with clouds). On the limb only their extinction counts, as
            in the forward code.
          orbital_distance: Star-planet separation [m]. Setting it adds the
            reflected starlight, as spectra.emission's orbital_distance
            does: only clouds scatter, so a clear atmosphere reflects
            nothing and this has no effect without clouds. The reflected
            light is spread over the radius where the limb rays' chord
            optical depth is 2/3 (emission's emitting_radius='limb').
          incident_frac: Factor the starlight is scaled by, in [0, 1]: a
            number or an (nlat, nlon) array.
          stellar_angle: The star's zenith angle in the reflected-light
            boundary condition: 'local' (each column's own) or 'phase' (the
            C code's single one), as emission's.
          delta_eddington: Delta-Eddington scaling in the cloudy solve, as
            emission's.
          temperature_range: Optional (t_min, t_max) [K]: the temperatures of
            the states the model will see. It sizes the CUDA kernels'
            table-row budget (see below), and temperature_outside_range counts
            the cells that leave it. Ignored without the kernel path.

        The CUDA kernel path (emission_kernels) runs the disc and the limb in
        place of plain JAX when dtype is float32, opacity is a TableOpacity,
        its table is on a GPU, NVRTC is available, and there are no clouds.
        A call with a gray deck (cloud_top_pa) or abundances takes the JAX
        path. If a float32 TableOpacity on a GPU cannot use the kernels
        (no NVRTC, no C++ compiler for the launcher, or a table-row budget
        that does not fit a block's shared memory), the model logs why once
        and runs the JAX path. The gradient of the kernel path is the JAX
        path's (jax.vjp of it, recomputed in the backward pass), so only
        reverse mode (jax.grad, jax.vjp, jax.jacrev) works on it.

        A compiled kernel cannot read how many table rows a call uses before
        it sizes its shared memory, so it is sized for max_table_rows and
        every result is NaN if a call uses more. The budget is the rows of
        the temperature nodes that bracket temperature_range, times all the
        pressure nodes (the pressure is part of the state, so it is not
        bounded here); None means all rows, about 2 times slower (production
        table, RTX 6000 Ada: 146 against 82 ms per call).

        Raises:
          ValueError: If an argument is out of range: lat or lon not
            ascending, a non-positive r_star, t_star, zmax_ratio or
            wavelength, an unknown or unimplemented doppler, a provider
            whose dtype or number of wavelengths does not match, clouds
            with another number of wavelengths, an
            orbital_distance not above r_star, an incident_frac outside
            [0, 1], an unknown stellar_angle, no visible column at a
            phase, or a temperature_range that is not (t_min, t_max) with
            0 < t_min <= t_max, finite.
          RuntimeError: If JAX's float64 support is off.
        """
        if not jax.config.jax_enable_x64:
            raise RuntimeError('Emission3D needs float64 for its geometry: '
                               'jax_enable_x64 was turned off after '
                               'importing striker')
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.wavelength_um = np.asarray(wavelength_um, float)
        self.phases_deg = np.atleast_1d(np.asarray(phases_deg, float))
        self._check(n_levels, r_star, t_star, zmax_ratio, doppler, dtype,
                    opacity, lat_weights, chunk, clouds, stellar_angle,
                    temperature_range)
        self.nlat, self.nlon = self.lat.size, self.lon.size
        self.nlev, self.nw = int(n_levels), self.wavelength_um.size
        self.r_star, self.zmax_ratio = float(r_star), float(zmax_ratio)
        self.dtype = np.dtype(dtype)
        self.opacity = opacity
        self.clouds = clouds
        self.solve_dtype = np.dtype(
            np.float64 if clouds is not None else dtype)
        self.t_star = float(t_star)
        self.band_width = retrieval_geometry.band_widths(self.lat, lat_weights)
        wavelength_m = self.wavelength_um * M_PER_UM
        self._wavelength_m = jnp.asarray(wavelength_m)
        self._f_star = jnp.asarray(
            forward.star_flux(wavelength_m, float(t_star)))
        self._build_disc()
        self._set_starlight(orbital_distance, incident_frac, stellar_angle,
                            delta_eddington)
        self._first = fast_transit.limb_fold(self.nlev)[1]
        self._centers = jnp.asarray(
            [fast_transit.limb_centers(p) for p in self.phases_deg])
        self._rows_shape = fast_transit.crossing_layout_shape(
            self.nlat, self.nlev)
        self.chunk = self._pick_chunk(chunk)
        self.nchunk = -(-self.nw // self.chunk)
        self.arrs = opacity.pad(0, self.nchunk * self.chunk)
        self.cloud_arrs = (None if clouds is None else clouds.pad(
            0, self.nchunk * self.chunk))
        self.temperature_range = (None if temperature_range is None else tuple(
            float(t) for t in temperature_range))
        self._choose_kernels()

    def _check(self, n_levels, r_star, t_star, zmax_ratio, doppler, dtype,
               opacity, lat_weights, chunk, clouds, stellar_angle,
               temperature_range):
        """Raises ValueError for an argument outside its range."""
        if not isinstance(doppler, DopplerSettings):
            raise TypeError(f'doppler must be a DopplerSettings, not '
                            f'{type(doppler).__name__}')
        if doppler.mode != 'off':
            raise ValueError(
                f'doppler mode {doppler.mode!r} is not implemented in '
                'Emission3D yet; use the default DopplerSettings() (off)')
        rt_geometry.check_lat_lon(self.lat, self.lon)
        wl = self.wavelength_um
        if wl.ndim != 1 or not wl.size or not np.all(np.isfinite(wl) & (wl > 0)):
            raise ValueError('wavelength_um must be 1-D, finite and positive '
                             f'[um], not shape {wl.shape}')
        if int(n_levels) != n_levels or n_levels < 2:
            raise ValueError(f'n_levels must be an integer >= 2, not '
                             f'{n_levels!r}')
        for name, value in (('r_star [m]', r_star), ('t_star [K]', t_star),
                            ('zmax_ratio', zmax_ratio)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f'{name} must be finite and positive, not '
                                 f'{value!r}')
        if not np.all(np.isfinite(self.phases_deg)):
            raise ValueError(f'phases_deg must be finite, not '
                             f'{self.phases_deg}')
        if chunk is not None and not (int(chunk) == chunk and chunk > 0):
            raise ValueError(f'chunk must be None or a positive integer, '
                             f'not {chunk!r}')
        if lat_weights is not None and np.shape(lat_weights) != self.lat.shape:
            raise ValueError(f'lat_weights {np.shape(lat_weights)} must '
                             f'match lat {self.lat.shape}')
        if np.dtype(dtype) not in (np.float32, np.float64):
            raise ValueError(f'dtype must be float32 or float64, not {dtype}')
        check_opacity(opacity, dtype, wl)
        if clouds is not None and clouds.nw != wl.size:
            raise ValueError(f'wavelength_um has {wl.size} values; the '
                             f'clouds have {clouds.nw}: build the RMClouds '
                             'on the same wavelengths')
        if stellar_angle not in _STELLAR_ANGLES:
            raise ValueError(f'stellar_angle must be one of '
                             f'{_STELLAR_ANGLES}, not {stellar_angle!r}')
        if temperature_range is not None:
            low_high = np.asarray(temperature_range, float)
            if not (low_high.shape == (2,) and np.all(np.isfinite(low_high))
                    and 0 < low_high[0] <= low_high[1]):
                raise ValueError(
                    'temperature_range must be (t_min, t_max) [K], finite, '
                    f'with 0 < t_min <= t_max, not {temperature_range!r}')

    def _set_starlight(self, orbital_distance, incident_frac, stellar_angle,
                       delta_eddington):
        """Sets the starlight on each phase's visible columns, and the
        cloudy solve's static options.

        Every column's cosine of the stellar zenith angle and incident
        fraction are the forward code's (emission.stellar_mu,
        incident_frac_grid), on the padded visible columns of each phase.
        """
        grid = forward.incident_frac_grid(incident_frac, self.nlat, self.nlon)
        if orbital_distance is not None:
            orbital_distance = float(orbital_distance)
        forward.check_irradiation(self.r_star, orbital_distance, grid)
        if orbital_distance is not None and self.clouds is None:
            log.warn_once(
                _logger, 'orbital_distance is set but there are no clouds: '
                'the reflected light is exactly 0 (the gas does not '
                'scatter; Rayleigh scattering is counted as absorption)')
        self.orbital_distance = (forward.NO_STAR_ORBITAL_DISTANCE
                                 if orbital_distance is None else
                                 orbital_distance)
        self._mu_0 = jnp.asarray(
            np.stack([
                forward.stellar_mu(self.lat, self.lon[columns], phase,
                                   stellar_angle)
                for columns, phase in zip(self._visible, self.phases_deg)
            ]))
        self._incident = jnp.asarray(
            np.stack([grid[:, columns] for columns in self._visible]))
        self._reflected = (orbital_distance is not None and
                           self.clouds is not None)
        self._solve_options = None
        if self.clouds is not None:
            self._solve_options = forward.Options(
                batch_size=DISC_BATCH,
                reflected=self._reflected,
                g0_weighting=self.clouds.asymmetry_weighting,
                delta_eddington=bool(delta_eddington))

    def _build_disc(self):
        """Sets each phase's visible columns and weights, stacked.

        Each phase's visible set is padded to the largest one's size by
        repeating its last column (forward.padded_visible does the same to
        a fixed size), with weight 0 and real False on the padding, so the
        phases stack and share one compiled program.
        """
        visible, weights, n_real, solids = [], [], [], []
        for phase in self.phases_deg:
            weight, solid = flux.projected_area_weights(
                self.lat, self.lon, phase)
            columns, n = forward.padded_visible(np.asarray(weight))
            visible.append(columns)
            weights.append(np.asarray(weight)[:, columns])
            n_real.append(n)
            solids.append(float(solid))
        self.ncol = max(c.size for c in visible)
        pad = [self.ncol - c.size for c in visible]
        self._visible = np.stack(
            [np.concatenate([c, np.repeat(c[-1:], p)])
             for c, p in zip(visible, pad)])
        self._disc_weight = jnp.asarray(
            np.stack([
                np.concatenate([w, np.repeat(w[:, -1:], p, axis=1)], axis=1)
                for w, p in zip(weights, pad)
            ]))
        self._disc_real = jnp.asarray(np.arange(self.ncol) < np.array(n_real)[:, None])
        self._disc_solid = jnp.asarray(solids)
        self._visible_lon = jnp.asarray(self.lon[self._visible])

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
        limb = fast_transit.limb_bytes_per_wavelength(*self._rows_shape,
                                                      self.clouds is not None)
        return self.dtype.itemsize * (_DISC_CELL_ARRAYS * cells + limb // 4)

    def _pick_chunk(self, chunk):
        """Returns chunk, or the most wavelengths that fit the budget.

        The batches are of near-equal size: the last one is padded to a full
        batch, so 49 wavelengths in batches of 47 would cost two full ones.
        """
        if chunk is None:
            chunk = (WORKING_MEMORY_GB * 1e9 * CHUNK_MEMORY_FRACTION //
                     self._memory_per_wavelength())
        chunk = int(min(max(chunk, 1), self.nw))
        return -(-self.nw // -(-self.nw // chunk))

    def _check_state(self, state, cloud_state, cloud_arrs):
        """Raises ValueError if the state's shapes do not fit the model, or
        the clouds are given when the model has none (or the reverse)."""
        shape = (self.nlat, self.nlon, self.nlev)
        for name in ('temperature', 'pressure_pa'):
            got = jnp.shape(getattr(state, name))
            if got != shape:
                raise ValueError(f'state.{name} has shape {got}; this model '
                                 f'needs (nlat, nlon, n_levels) = {shape}')
        if jnp.shape(state.altitude) != (self.nlev,):
            raise ValueError(
                f'state.altitude has shape {jnp.shape(state.altitude)}; '
                f'this model needs ({self.nlev},)')
        if self.clouds is None:
            if cloud_state is not None or cloud_arrs is not None:
                raise ValueError('cloud_state and cloud_arrs were given but '
                                 'the model was built without clouds: pass '
                                 'clouds= (an RMClouds) to Emission3D')
            return
        if cloud_state is None:
            raise ValueError('the model has clouds: pass cloud_state '
                             '(RMClouds.state(...) of this sample)')
        nspecies = len(self.clouds.species)
        for name, expected in (('extinction', (nspecies,) + shape),
                               ('row', shape)):
            got = jnp.shape(getattr(cloud_state, name))
            if got != expected:
                raise ValueError(
                    f'cloud_state.{name} has shape {got}; this model needs '
                    f'{expected} (the species, then (nlat, nlon, n_levels))')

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
          disc's reflected starlight, exactly 0 without orbital_distance or
          clouds, and on the kernel path. The diagnostics count the states
          whose top level is above zmax_ratio * r_planet (top_above_zmax);
          the Doppler count is 0.

        Raises:
          ValueError: If the state's shapes do not fit the model, or
            cloud_state is missing or given without clouds.
        """
        self._check_state(state, cloud_state, cloud_arrs)
        arrs = self.arrs if arrs is None else arrs
        fields = tuple(
            jnp.asarray(x) for x in (state.temperature, state.pressure_pa,
                                     state.altitude, state.r_planet))
        if self.uses_kernels and abundances is None and cloud_top_pa is None:
            thermal, limb = self._kernel_flux_vjp(*fields, arrs)
            reflected = radius = None
        else:
            cloud_arrs = self.cloud_arrs if cloud_arrs is None else cloud_arrs
            thermal, reflected, limb, radius = self._jax_flux(
                *fields, arrs, abundances, cloud_top_pa, cloud_state,
                cloud_arrs)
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
                doppler_over_vmax=jnp.zeros((), jnp.int32),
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

    def _jax_flux(self, temperature, pressure_pa, altitude, r_planet, arrs,
                  abundances, cloud_top_pa, cloud_state, cloud_arrs):
        """Computes the disc and limb fluxes in plain JAX.

        Args:
          temperature, pressure_pa, altitude, r_planet: The state's fields.
          arrs, abundances, cloud_top_pa, cloud_state, cloud_arrs: As
            model()'s; the arrays are already defaulted.

        Returns:
          (thermal, reflected, limb, radius): thermal and limb are (nphase,
          nw) float64 (_disc's and _limb's); reflected and radius are _disc's
          and _emitting_radius's, or None without reflected light.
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

        thermal, reflected = self._disc(ln_kappa, cloud_sums, cloud_state,
                                        temperature, temperature_solve, deck,
                                        altitude, r_planet)
        layouts = self._limb_layout(altitude, r_planet)
        linear = self._linear_kappa(cloud_sums, cloud_state, deck)
        limb = self._limb(ln_kappa, linear, temperature, layouts)
        radius = None
        if reflected is not None:
            radius = self._emitting_radius(ln_kappa, linear, layouts, altitude,
                                           r_planet)
        return thermal, reflected, limb, radius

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

    def _disc_path(self, altitude, r_planet):
        """Returns the (nphase, nlat, ncol, nlev) line-of-sight path length
        [m] through each cell of the visible columns, in dtype."""
        cells = forward.cell_widths(altitude)
        return rt_geometry.emission_path_length(
            cells, r_planet,
            jnp.asarray(self.lat)[None, :, None], self._visible_lon[:, None, :],
            jnp.asarray(self.phases_deg)[:, None, None]).astype(self.dtype)

    def _disc(self, ln_kappa, cloud_sums, cloud_state, temperature,
              temperature_solve, deck, altitude, r_planet):
        """Computes the disc's flux at each phase and wavelength.

        Without clouds the columns are thermal_intensity's pure-absorption
        solve. With them, each wavelength of a chunk is the forward code's
        scattering_solve (float64) on the cloud optics of the visible
        columns, which gives the reflected light too with orbital_distance.

        Args:
          ln_kappa: (start, n) -> (nlat, nlon, nlev, n) ln kappa [1/m].
          cloud_sums: (cloud state, start, n) -> the clouds' (k_ext, k_sca,
            g_sum), each (nlat, nlon, nlev, n) [1/m].
          cloud_state: A CloudState, or None.
          temperature: (nlat, nlon, nlev) [K], in dtype.
          temperature_solve: The same in solve_dtype.
          deck: None, or (nlat, nlon, nlev) gray-cloud kappa [1/m].
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (thermal, reflected), each (nphase, nw) float64 flux [W m^-2
          Hz^-1]: pi times the weighted mean intensity, to be spread over
          pi times a radius squared. reflected is None unless the model
          reflects starlight.
        """
        n, nw = self.chunk, self.nw
        path = self._disc_path(altitude, r_planet)
        per_phase = (jnp.asarray(self._visible), path, self._disc_weight,
                     self._disc_real, self._disc_solid, self._mu_0,
                     self._incident, jnp.asarray(self.phases_deg))
        star = (self.t_star, self.r_star, self.orbital_distance)
        options = self._solve_options

        def chunk_flux(start):
            kappa = jnp.exp(ln_kappa(start, n)).astype(self.dtype)
            if deck is not None:
                kappa = kappa + deck[..., None]
            kappa = jnp.moveaxis(kappa, -1, 0)  # (n, nlat, nlon, nlev)
            wavelength = self._wavelength_m[jnp.clip(
                start + jnp.arange(n), 0, nw - 1)]

            def phase_flux(x):
                columns, path_q, weight, real, solid, mu_0, incident, phase = x
                if cloud_state is None:
                    dtau = kappa[:, :, columns] * path_q
                    intensity = forward.thermal_intensity(
                        dtau, wavelength, temperature[:, columns], DISC_BATCH)
                    return forward.visible_flux(intensity, weight, real,
                                                solid), None
                visible = retrieval_clouds.CloudState(
                    cloud_state.extinction[:, :, columns],
                    cloud_state.row[:, columns])

                def wavelength_intensity(y):
                    gas, wl, i = y
                    sums = tuple(a[..., 0]
                                 for a in cloud_sums(visible, start + i, 1))
                    return forward.scattering_solve(
                        gas.astype(self.solve_dtype), sums, path_q,
                        temperature_solve[:, columns], wl, phase, incident,
                        mu_0, star, options)

                thermal, reflected = lax.map(wavelength_intensity,
                                             (kappa[:, :, columns], wavelength,
                                              jnp.arange(n)),
                                             batch_size=DISC_BATCH)
                return (forward.visible_flux(thermal, weight, real, solid),
                        forward.visible_flux(reflected, weight, real, solid)
                        if self._reflected else None)

            return lax.map(phase_flux, per_phase)

        out = lax.map(chunk_flux, jnp.arange(self.nchunk) * n)

        def by_phase(x):
            # (nchunk, nphase, n) -> (nphase, nw); the last chunk's padding
            # goes.
            return jnp.moveaxis(x, 0, 1).reshape(len(self.phases_deg),
                                                 -1)[:, :nw]

        return jax.tree_util.tree_map(by_phase, out)

    def _limb_layout(self, altitude, r_planet):
        """Lays out this call's limb crossings, as Transit3D does at build.

        Every (column, level) cell is a pair, so a crossing's source index
        is (latitude row) * nlon * nlev + column * nlev + level into the
        flattened opacities.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          A list over phases of (idx, wts, area2): (n_rows, width) int32
          sources and weights (fast_transit.crossing_rows), and the
          (nlat, 2, nf, 2) float64 ray areas / r_star^2 of each folded row.
        """
        nt, n_pair = self.nlev, self.nlon * self.nlev
        weights, phi = fast_transit.level_geometry(altitude, r_planet,
                                                   self.lat)
        radius = r_planet + altitude
        lat_cross = fast_transit.crossing_latitude(radius, radius, self.lat)
        row0, row1, frac = fast_transit.lat_bracket(self.lat, lat_cross)
        sources = [(row0, 1.0 - frac), (row1, frac)]
        idx, wts = jax.vmap(lambda centers: fast_transit.crossing_rows(
            weights, phi, sources, self.lon, centers, np.arange(n_pair), nt,
            n_pair))(self._centers)
        area, _ = fast_transit.limb_weights_levels(altitude, r_planet,
                                                   self.r_star, self.lat,
                                                   self.band_width)
        area2 = fast_transit.fold_ray_areas(area, nt)
        # (Both limbs have the same ray areas.)
        area2 = jnp.broadcast_to(area2[:, None],
                                 (self.nlat, 2) + area2.shape[1:])
        return [(idx[q], wts[q].astype(self.dtype), area2)
                for q in range(len(self.phases_deg))]

    def _limb(self, ln_kappa, linear, temperature, layouts):
        """Sums the limb rays' emission at each phase and wavelength.

        Runs the forward limb kernel (fast_transit.limb_sweep) in the model's
        precision, with the gas blended in ln kappa between a crossing's
        cells and the gray cloud and the RM clouds' extinction linearly, as
        Transit3D.limb_emission does by default. The clouds only absorb
        there, as in the forward code.

        Args:
          ln_kappa: As _disc's.
          linear: _linear_kappa's result.
          temperature: (nlat, nlon, nlev) [K], in dtype.
          layouts: _limb_layout's result.

        Returns:
          (nphase, nw) float64 sums of I * area / r_star^2
          [W m^-2 Hz^-1 sr^-1].
        """
        n, dtype = self.chunk, self.dtype
        n_cells = self.nlat * self.nlon * self.nlev
        layouts = [(idx, wts, area2, None) for idx, wts, area2 in layouts]
        pref, x0 = fast_transit.limb_planck_factors(self.wavelength_um, dtype)
        shared = (temperature.reshape(-1), pref, x0,
                  jnp.asarray(self._first), None, None, layouts)
        nb, sub = fast_transit.limb_batches(n, *self._rows_shape,
                                            linear is not None, False,
                                            WORKING_MEMORY_GB * 4 /
                                            dtype.itemsize)
        kern = (('nl', self.nlat), ('nt', self.nlev), ('n', n), ('nb', nb),
                ('sub', sub), ('return_rays', False), ('log_blend', True),
                ('pad', 0))

        def kappa(start):
            ln_gas = ln_kappa(start, n).reshape(1, n_cells, n)
            return ln_gas, None if linear is None else linear(start)

        return fast_transit.limb_sweep(kappa,
                                       jnp.arange(self.nchunk) * n, shared,
                                       self.nw, kern)

    def _emitting_radius(self, ln_kappa, linear, layouts, altitude, r_planet):
        """Computes the radius the reflected light is spread over.

        As emission's emitting_radius='limb': the radius where the limb
        rays' chord optical depth reaches 2/3 (rt.emission.tau_radius), on
        this call's crossings, with the gas blended in ln kappa as the limb
        kernel does. The forward code blends the radii's gas by
        fast_transit.DEFAULT_KAPPA_BLEND instead, 'log' only when that is
        set to it.

        Args:
          ln_kappa, linear, layouts: As _limb's.
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (nphase, nw) radius [m].
        """
        n, nw = self.chunk, self.nw
        n_cells = self.nlat * self.nlon * self.nlev
        r_level = r_planet + altitude
        band = jnp.asarray(self.band_width)

        def chunk_radius(start):
            gas = ln_kappa(start, n).reshape(n_cells, n)
            columns = (gas.T,) if linear is None else (gas.T, linear(start).T)
            tau = jnp.stack([
                self._chord_tau(columns, idx, wts) for idx, wts, _ in layouts
            ])
            # Without an opaque deck the core bounds the radius from below.
            return forward.tau_radius(tau, r_level, r_planet, band, r_planet)

        out = lax.map(chunk_radius, jnp.arange(self.nchunk) * n)
        return jnp.moveaxis(out, 0, 1).reshape(len(self.phases_deg), -1)[:, :nw]

    def _chord_tau(self, columns, idx, wts):
        """Computes every limb ray's chord optical depth, one wavelength at
        a time.

        Args:
          columns: (gas ln kappa,) or (gas ln kappa, linear kappa), each
            (n, nlat * nlon * nlev).
          idx, wts: One phase's crossings (_limb_layout).

        Returns:
          (nlat, 2 [east, west], nlev, n) optical depth of each ray, from
          the top down.
        """

        def one(x):
            linear = None if len(x) == 1 else x[1][:, None]
            dtau = fast_transit.crossing_dtau(
                lambda c: x[0][idx[:, c], None], linear, idx, wts, True)
            return fast_transit.ray_sums(dtau, self._first, self.nlat).reshape(
                self.nlat, 2, self.nlev)

        return jnp.moveaxis(lax.map(one, columns), 0, -1)
