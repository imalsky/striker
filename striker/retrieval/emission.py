"""3D thermal emission with the geometry rebuilt in every call, for retrievals.

Emission3D takes an AtmosphereState (its levels included) and returns the
planet-to-star flux ratio at each phase node. A call is pure JAX (jit, vmap
over samples, lax.map over vmap); host work happens when the model is built.

It adds no physics: the disc is spectra.emission(slant_sampling=False) and
the limb is Transit3D.limb_emission, each running the forward functions on
geometry computed in the call (rt.emission.cell_widths, thermal_intensity and
visible_flux; fast_transit.crossing_rows and limb_sweep). Not in it yet:
Doppler shifts, slant sampling, reflected light, scattering clouds, opaque
decks and the emitting-radius options.

Units: SI (K, Pa, m); wavelengths in um; phases in deg (0 = mid-transit, 180
= secondary eclipse). See docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import geometry as retrieval_geometry
from striker.retrieval.results import Diagnostics, EmissionResult
from striker.rt import emission as forward
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import geometry as rt_geometry

__all__ = ['Emission3D', 'DOPPLER_MODES']

DOPPLER_MODES = ('off',)
PPM = 1e6  # parts per million per unit fraction
M_PER_UM = 1e-6
# Pressures below this [Pa] are read as it: a column cooled far below the
# opacity table reaches 1e-43 Pa, which underflows float32, where kappa is
# negligible anyway (it falls as P below the table).
PRESSURE_FLOOR_PA = 1e-30
# Opacity of the gray cloud in the cells at or below its top [1/m]: tau >> 1
# on any path (as Transmission3D).
GRAY_DECK_KAPPA_PER_M = 1.0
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


class Emission3D:
    """3D emission with the geometry computed in every call.

    Fixed at construction: the latitudes, the longitude columns, the number
    of levels, the phase nodes, the wavelengths and the disc's visible
    columns and weights. Each call takes an AtmosphereState.

    Attributes:
      lat, lon: Latitudes and longitude columns [deg].
      phases_deg: (nphase,) phase nodes [deg].
      wavelength_um: (nw,) wavelengths [um].
      ncol: Visible columns kept per phase (padded to the same count).
      chunk, nchunk: Wavelengths per batch, and the number of batches.
      arrs: The provider's padded arrays (opacity.pad's result).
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
                 doppler='off',
                 chunk=None,
                 dtype=np.float32,
                 lat_weights=None):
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
          doppler: 'off'. Doppler shifts are not implemented yet.
          chunk: Wavelengths per batch. None picks the most whose
            estimated working memory (_memory_per_wavelength) fits
            CHUNK_MEMORY_FRACTION of WORKING_MEMORY_GB.
          dtype: Precision of the opacities, the disc's solve and the limb
            kernel (float32 or float64). Transit3D.limb_emission is float32,
            so float32 is the forward code's own precision.
          lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
            Gauss-Legendre). They set the limb rays' areas only; the disc's
            weights are the latitudes' cells, as in the forward code.

        Raises:
          ValueError: If an argument is out of range: lat or lon not
            ascending, a non-positive r_star, t_star, zmax_ratio or
            wavelength, an unknown or unimplemented doppler, a provider
            whose dtype or number of wavelengths does not match, or no
            visible column at a phase.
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
                    opacity, lat_weights, chunk)
        self.nlat, self.nlon = self.lat.size, self.lon.size
        self.nlev, self.nw = int(n_levels), self.wavelength_um.size
        self.r_star, self.zmax_ratio = float(r_star), float(zmax_ratio)
        self.dtype = np.dtype(dtype)
        self.opacity = opacity
        self.band_width = retrieval_geometry.band_widths(self.lat, lat_weights)
        wavelength_m = self.wavelength_um * M_PER_UM
        self._wavelength_m = jnp.asarray(wavelength_m)
        self._f_star = jnp.asarray(
            forward.star_flux(wavelength_m, float(t_star)))
        self._build_disc()
        self._first = fast_transit.limb_fold(self.nlev)[1]
        self._centers = jnp.asarray(
            [fast_transit.limb_centers(p) for p in self.phases_deg])
        self._rows_shape = fast_transit.crossing_layout_shape(
            self.nlat, self.nlev)
        self.chunk = self._pick_chunk(chunk)
        self.nchunk = -(-self.nw // self.chunk)
        self.arrs = opacity.pad(0, self.nchunk * self.chunk)

    def _check(self, n_levels, r_star, t_star, zmax_ratio, doppler, dtype,
               opacity, lat_weights, chunk):
        """Raises ValueError for an argument outside its range."""
        if doppler not in DOPPLER_MODES:
            raise ValueError(
                f'doppler={doppler!r} is not implemented in Emission3D yet; '
                "use doppler='off'")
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
        provider_dtype = getattr(opacity, 'dtype', dtype)
        if np.dtype(provider_dtype) != np.dtype(dtype):
            raise ValueError(
                f'dtype {dtype} must equal the opacity provider\'s dtype '
                f'({provider_dtype}); build the provider with the same dtype')
        n_provider = getattr(opacity, 'nw', wl.size)
        if n_provider != wl.size:
            raise ValueError(f'wavelength_um has {wl.size} values; the '
                             f'opacity provider has {n_provider}')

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
        estimate for 4-byte values; measured at 0.35 to 0.45 of it here).
        The two parts run one after the other, so the sum is an upper bound.
        """
        cells = self.nlat * self.nlon * self.nlev
        limb = fast_transit.limb_bytes_per_wavelength(*self._rows_shape)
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

    def _check_state(self, state):
        """Raises ValueError if the state's shapes do not fit the model."""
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

    def model(self, state, arrs=None, abundances=None, cloud_top_pa=None):
        """Computes the planet-to-star flux ratio at each phase node.

        Pure JAX: it can be jitted and vmapped over samples, with the
        provider's arrays passed as arrs.

        Args:
          state: An AtmosphereState on this model's grid and n_levels.
          arrs: The provider's padded arrays (default self.arrs).
          abundances: The provider's ln mixing ratios (default the
            provider's own). Not passed to TableOpacity, which has none.
          cloud_top_pa: Gray cloud top [Pa] (opaque at P >= cloud_top_pa),
            or None.

        Returns:
          An EmissionResult: fp_fs_ppm = disc_ppm + limb_ppm, each
          (nphase, nw) [ppm]. Its diagnostics count the states whose top
          level is above zmax_ratio * r_planet (top_above_zmax); the Doppler
          count is 0.

        Raises:
          ValueError: If the state's shapes do not fit the model.
        """
        self._check_state(state)
        kw = dict(arrs=self.arrs if arrs is None else arrs)
        if abundances is not None:
            kw['abundances'] = abundances
        temperature = jnp.asarray(state.temperature, self.dtype)
        pressure = jnp.maximum(jnp.asarray(state.pressure_pa, self.dtype),
                               PRESSURE_FLOOR_PA)
        # The geometry stays float64: a chord is a difference of nearly
        # equal radii.
        altitude = jnp.asarray(state.altitude, jnp.float64)
        r_planet = jnp.asarray(state.r_planet, jnp.float64)
        deck = None
        if cloud_top_pa is not None:
            deck = GRAY_DECK_KAPPA_PER_M * (pressure >= cloud_top_pa).astype(
                self.dtype)

        def ln_kappa(start, n):
            return self.opacity(temperature, pressure, start, n, **kw)

        disc = self._disc(ln_kappa, temperature, deck, altitude, r_planet)
        limb = self._limb(ln_kappa, temperature, deck, altitude, r_planet)
        disc_ppm = PPM * disc * (r_planet / self.r_star)**2 / self._f_star
        limb_ppm = PPM * limb / self._f_star
        top_above = (altitude[0] > self.zmax_ratio * r_planet).astype(
            jnp.int32)
        return EmissionResult(disc_ppm + limb_ppm, disc_ppm, limb_ppm,
                              Diagnostics(jnp.zeros((), jnp.int32), top_above))

    def _disc(self, ln_kappa, temperature, deck, altitude, r_planet):
        """Computes the disc's thermal flux at each phase and wavelength.

        Args:
          ln_kappa: (start, n) -> (nlat, nlon, nlev, n) ln kappa [1/m].
          temperature: (nlat, nlon, nlev) [K].
          deck: None, or (nlat, nlon, nlev) gray-cloud kappa [1/m].
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (nphase, nw) float64 flux [W m^-2 Hz^-1]: pi times the weighted
          mean intensity, to be spread over pi r_planet^2.
        """
        n, nw = self.chunk, self.nw
        cells = forward.cell_widths(altitude)
        # (nphase, nlat, ncol, nlev) line-of-sight path through each cell.
        path = rt_geometry.emission_path_length(
            cells, r_planet,
            jnp.asarray(self.lat)[None, :, None], self._visible_lon[:, None, :],
            jnp.asarray(self.phases_deg)[:, None, None]).astype(self.dtype)
        per_phase = (jnp.asarray(self._visible), path, self._disc_weight,
                     self._disc_real, self._disc_solid)

        def chunk_flux(start):
            kappa = jnp.exp(ln_kappa(start, n)).astype(self.dtype)
            if deck is not None:
                kappa = kappa + deck[..., None]
            kappa = jnp.moveaxis(kappa, -1, 0)  # (n, nlat, nlon, nlev)
            wavelength = self._wavelength_m[jnp.clip(
                start + jnp.arange(n), 0, nw - 1)]

            def phase_flux(x):
                columns, path_q, weight, real, solid = x
                dtau = kappa[:, :, columns] * path_q
                intensity = forward.thermal_intensity(dtau, wavelength,
                                                      temperature[:, columns],
                                                      DISC_BATCH)
                return forward.visible_flux(intensity, weight, real, solid)

            return lax.map(phase_flux, per_phase)

        out = lax.map(chunk_flux, jnp.arange(self.nchunk) * n)
        # (nchunk, nphase, n) -> (nphase, nw); the last chunk's padding goes.
        return jnp.moveaxis(out, 0, 1).reshape(len(self.phases_deg),
                                               -1)[:, :nw]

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
        area, _ = retrieval_geometry.disc_weights(altitude, r_planet,
                                                  self.r_star, self.band_width)
        area2 = fast_transit.fold_ray_areas(area, nt)
        # (Both limbs have the same ray areas.)
        area2 = jnp.broadcast_to(area2[:, None],
                                 (self.nlat, 2) + area2.shape[1:])
        return [(idx[q], wts[q].astype(self.dtype), area2)
                for q in range(len(self.phases_deg))]

    def _limb(self, ln_kappa, temperature, deck, altitude, r_planet):
        """Sums the limb rays' emission at each phase and wavelength.

        Runs the forward limb kernel (fast_transit.limb_sweep) in the model's
        precision, with the gas blended in ln kappa between a crossing's
        cells and the gray cloud linearly, as Transit3D.limb_emission does by
        default.

        Args: as _disc.

        Returns:
          (nphase, nw) float64 sums of I * area / r_star^2
          [W m^-2 Hz^-1 sr^-1].
        """
        n, dtype = self.chunk, self.dtype
        n_cells = self.nlat * self.nlon * self.nlev
        layouts = [(idx, wts, area2, None)
                   for idx, wts, area2 in self._limb_layout(
                       altitude, r_planet)]
        pref, x0 = fast_transit.limb_planck_factors(self.wavelength_um, dtype)
        shared = (temperature.reshape(-1), pref, x0,
                  jnp.asarray(self._first), None, None, layouts)
        nb, sub = fast_transit.limb_batches(n, *self._rows_shape,
                                            deck is not None, False,
                                            WORKING_MEMORY_GB * 4 /
                                            dtype.itemsize)
        kern = (('nl', self.nlat), ('nt', self.nlev), ('n', n), ('nb', nb),
                ('sub', sub), ('return_rays', False), ('log_blend', True),
                ('pad', 0))

        def kappa(start):
            ln_gas = ln_kappa(start, n).reshape(1, n_cells, n)
            if deck is None:
                return ln_gas, None
            return ln_gas, jnp.broadcast_to(
                deck.reshape(n_cells, 1), (n_cells, n))

        return fast_transit.limb_sweep(kappa,
                                       jnp.arange(self.nchunk) * n, shared,
                                       self.nw, kern)
