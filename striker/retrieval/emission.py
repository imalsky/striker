"""3D thermal emission with the geometry rebuilt in every call, for retrievals.

Emission3D takes an AtmosphereState (its levels included) and returns the
planet-to-star flux ratio at each phase node. A call is pure JAX (jit, vmap
over samples, lax.map over vmap); host work happens when the model is built.
A float32 table on a GPU runs the disc and the limb as CUDA kernels
(emission_kernels), with a gray deck and with Doppler shifts
(emission_doppler) too, and takes the gradient from the plain-JAX path.

Units: SI (K, Pa, m); wavelengths in um; phases in deg (0 = mid-transit, 180
= secondary eclipse). What it computes, and what it leaves out:
docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import (emission_disc, emission_doppler,
                               emission_kernels, emission_limb)
from striker.retrieval import geometry as retrieval_geometry
from striker.retrieval import state as state_lib
from striker.retrieval.grid import check_grid
from striker.retrieval.results import PPM, Diagnostics, EmissionResult
from striker.retrieval.settings import (DopplerSettings, Starlight,
                                        check_count, check_doppler,
                                        check_opacity, check_positive,
                                        check_x64)
from striker.rt import _cuda, _ffi, column_cuda, fast_transit, limb_cuda
from striker.rt import emission as forward
from striker.utils import constants, log

__all__ = ['Emission3D']

_logger = log.get_logger(__name__)

# Working-memory budget [GB] of a call (Transit3D's default), and the
# fraction of it one wavelength chunk may use (as Transit3D.limb_emission).
WORKING_MEMORY_GB = 2.0
CHUNK_MEMORY_FRACTION = 0.25
_BYTES_PER_GB = 1e9
# The limb kernel's memory estimates and budget (fast_transit.limb_bytes_per_
# wavelength, limb_batches) count 4-byte values.
_LIMB_VALUE_BYTES = 4
# Arrays of nlat x nlon x nlev values alive per wavelength of a chunk in the
# disc part (the opacity lookup and the visible columns' solve), in the
# model's precision: the slope of the compiled program's temporary memory
# with the chunk, 1.87 on 16 x 48 x 40 and 8 x 96 x 20 grids, in float32 and
# float64.
_DISC_CELL_ARRAYS = 2
# float64 arrays of the visible cells that one wavelength of the clouds'
# disc solve keeps on a GPU, without and with the reflected system. The
# largest measured slopes of the compiled program's temporary memory with
# the chunk are 25.5 and 59.4 (grids from 8 x 16 x 20 to 4 x 768 x 8, one
# and three phases, with and without slant sampling), rounded up here.
_SOLVE_CELL_ARRAYS = 28
_SOLVE_CELL_ARRAYS_REFLECTED = 62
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

    With slant_sampling (the default, as spectra.emission's) the cells of a
    disc column are taken where its line of sight crosses each level of the
    call: temperature, winds, cloud extinction and per-cell abundances
    blended between the four nearest columns, pressure in ln P, the opacity
    looked up on the blended state, and a gray deck placed by the blended
    pressure. Without it they are the column's own cells.

    The CUDA kernel path (emission_kernels) runs the disc and the limb in
    place of plain JAX when the provider is a float32 TableOpacity whose
    table is on a GPU and NVRTC is available. A gray deck (cloud_top_pa),
    Doppler shifts and clouds run in the kernels; the shifts widen each
    staged table row by twice their padding, so fewer rows fit a block's
    shared memory. With clouds the disc is solved in float32 (the
    scattering kernels, rt.scatter_cuda), not in solve_dtype, and the
    radius of the reflected light stays on the JAX path. A call with
    abundances takes the JAX path. If a
    float32 TableOpacity on a GPU cannot use the kernels (no NVRTC, no C++
    compiler for the launcher, or a table-row budget that does not fit a
    block's shared memory), the model logs why once and runs the JAX path.
    The gradient of the kernel path with respect to the state (its winds
    too) runs adjoint kernels (rt.column_cuda, rt.limb_cuda), so only
    reverse mode (jax.grad, jax.vjp, jax.jacrev) works on it, and only to
    first order. Its gradient with respect to the provider's arrays, and
    with clouds every gradient, is the JAX path's, recomputed in the
    backward pass, which is slow. The kernels
    run on the table's GPU: to call a model under jax.default_device(cpu),
    set uses_kernels to False first.

    Each kernel launch sizes its shared memory for the table rows the call
    uses, at most max_table_rows: every result is NaN if a call uses more.
    That budget must fit in a block's shared memory. It is the rows of the
    temperature nodes that bracket temperature_range, times all the pressure
    nodes (the pressure is part of the state, so it is not bounded here);
    None means all rows. It does not set the speed (docs/retrievals.rst).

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
      slant_sampling: Whether the disc's cells are sampled along each
        column's line of sight.
      solve_dtype: Precision of the disc's solve on the JAX path: float64
        with clouds, as the forward code, else dtype.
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
                 temperature_range=None,
                 slant_sampling=True):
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
          clouds: Optional RMClouds on the grid's wavelengths and in the
            provider's dtype, padded here (build one per model). Each call
            then takes the sample's CloudState. Their extinction adds to the
            gas's, and the mixture's single-scattering albedo and asymmetry
            go to the full two-stream solve of the disc: in float64 on the
            JAX path, and by the float32 scattering kernels on the kernel
            path (the forward code's rule with clouds). On the limb only
            their extinction counts, as in the forward code.
          chunk: Wavelengths per batch. None picks the most whose
            estimated working memory (_memory_per_wavelength) fits
            CHUNK_MEMORY_FRACTION of WORKING_MEMORY_GB. A value is also
            replaced by an equal-sized split (49 wavelengths with chunk=47
            give 2 batches of 25); the results do not change. With clouds
            on a GPU the disc's solve takes at most the wavelengths whose
            arrays (_solve_bytes) fit that budget together, whatever chunk.
          starlight: A Starlight, which adds the reflected starlight as
            spectra.emission's orbital_distance does, or None (none). Only
            clouds scatter, so without clouds it has no effect. The
            reflected light is spread over the radius where the limb rays'
            chord optical depth is 2/3 (emission's emitting_radius='limb').
          delta_eddington: Delta-Eddington scaling in the cloudy solve of
            the disc, thermal and reflected, as emission's.
          temperature_range: Optional (t_min, t_max) [K]: the temperatures of
            the states the model will see. It sets the CUDA kernels'
            table-row budget (see the class), which a table with more rows
            than fit in a block's shared memory needs, and
            temperature_outside_range counts the cells that leave it.
            Ignored without the kernel path.
          slant_sampling: True (default): each disc column's cells are
            taken where its line of sight crosses each level, as
            spectra.emission's slant_sampling. False: the column's own
            cells (the atmosphere thin against the planet's radius).

        Raises:
          TypeError: If grid is not a Grid, doppler not a DopplerSettings,
            starlight not a Starlight, slant_sampling not a bool, or the
            provider lacks dtype, nw or pad.
          ValueError: If an argument is out of range: a non-positive r_star
            or t_star, a doppler mode other than 'off' and 'exact', an
            'exact' doppler on a wavelength grid that is not ln-uniform, a
            provider whose dtype is not float32 or float64 or whose number
            of wavelengths does not match, clouds with another number of
            wavelengths or in another dtype than the provider, an
            orbital_distance not above r_star, an
            incident_frac array that is not on the grid, no visible column
            at a phase, a temperature_range that is not (t_min, t_max)
            with 0 < t_min <= t_max, finite, or slant_sampling on a grid
            with a latitude row within 0.1 deg of a pole.
          RuntimeError: If JAX's float64 support is off.
        """
        check_x64('Emission3D')
        check_grid(grid)
        if not isinstance(slant_sampling, (bool, np.bool_)):
            raise TypeError('slant_sampling must be True or False, not '
                            f'{slant_sampling!r}')
        self.slant_sampling = bool(slant_sampling)
        limit = emission_disc.MAX_SLANT_LAT_DEG
        if self.slant_sampling and np.abs(grid.lat).max() > limit:
            raise ValueError(
                f'slant_sampling needs every latitude row within +-{limit} '
                f'deg, but the grid reaches {np.abs(grid.lat).max():g} deg: '
                'a ray from a pole has no finite gradient. Use latitudes at '
                'cell centres, or slant_sampling=False')
        # A mode Emission3D lacks is reported before the wavelength grid.
        if (isinstance(doppler, DopplerSettings) and
                doppler.mode not in _DOPPLER_MODES):
            raise ValueError(
                f'doppler mode {doppler.mode!r} is not implemented in '
                "Emission3D yet: use 'exact' (each phase shifted at its own "
                "velocities) or 'off'")
        check_doppler(doppler, grid.wavelength_um)
        check_positive('r_star [m]', r_star)
        check_positive('t_star [K]', t_star)
        if chunk is not None:
            check_count('chunk', chunk)
        check_opacity(opacity, grid.wavelength_um)
        retrieval_clouds.check_clouds(clouds, opacity.dtype,
                                      grid.wavelength_um.size)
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
        # The clouds' solve batches its wavelengths where new arrays land on
        # a GPU (the opacity is padded onto that device below).
        self._solve_on_gpu = clouds is not None and _cuda.on_gpu(jnp.zeros(()))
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
        # One wavelength at a time on a CPU, where the solve is memory-bound
        # (as the forward code). On a GPU as many as fit the chunk's budget:
        # a default chunk's wavelengths together.
        batch = 1
        if self._solve_on_gpu:
            batch = max(1, int(self._chunk_budget() // self._solve_bytes()))
        options = forward.Options(batch_size=batch,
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
        the disc takes one wavelength at a time on a CPU, so it adds no
        slope there. On a GPU it takes the chunk's wavelengths together, and
        its arrays are added (_solve_bytes).

        The provider's tables are not counted. With slant sampling over
        more than one phase the batch's slice of them is a temporary too
        (XLA lifts it out of the loop over phases): one value per table row
        and wavelength, under 0.3% of the disc part on a 1372-row table
        and a 48 x 96 x 60 grid.
        """
        cells = self.nlat * self.nlon * self.nlev
        limb = fast_transit.limb_bytes_per_wavelength(
            *self._rows_shape, self.clouds is not None, self.pad > 0)
        return self._solve_bytes() + self.dtype.itemsize * (
            _DISC_CELL_ARRAYS * cells + limb // _LIMB_VALUE_BYTES)

    def _solve_bytes(self):
        """Working memory of one wavelength of the clouds' disc solve on a
        GPU [bytes]; 0 on a CPU and without clouds."""
        if not self._solve_on_gpu:
            return 0
        arrays = (_SOLVE_CELL_ARRAYS
                  if self.starlight is None else _SOLVE_CELL_ARRAYS_REFLECTED)
        return (arrays * self.nlat * self.ncol * self.nlev *
                self.solve_dtype.itemsize)

    @staticmethod
    def _chunk_budget():
        """Working memory one wavelength chunk may use [bytes]."""
        return WORKING_MEMORY_GB * _BYTES_PER_GB * CHUNK_MEMORY_FRACTION

    def _pick_chunk(self, chunk):
        """Returns chunk, or the most wavelengths that fit the budget.

        The batches are of near-equal size: the last one is padded to a full
        batch, so 49 wavelengths in batches of 47 would cost two full ones.
        With Doppler shifts a batch also looks up 2 pad padding pixels per
        cell, which count as wavelengths of the budget.
        """
        if chunk is None:
            chunk = (self._chunk_budget() // self._memory_per_wavelength() -
                     2 * self.pad)
        chunk = int(min(max(chunk, 1), self.nw))
        return -(-self.nw // -(-self.nw // chunk))

    def _choose_kernels(self):
        """Sets uses_kernels and max_table_rows, and logs once if a float32
        table on a GPU cannot use the kernels."""
        self._uses_kernels, self.max_table_rows = False, None
        self._kernels_unavailable = (
            'they need a float32 TableOpacity on a GPU')
        if not (self.dtype == np.float32 and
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
        shape = (self.nlat, self.nlon, self.nlev)
        cells = jax.ShapeDtypeStruct(shape, self.dtype)
        winds = None if self._shifts is None else (cells, cells)

        def shapes(arrays):
            return jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), arrays)

        cloud_state = None
        if self.clouds is not None:
            cloud_state = retrieval_clouds.CloudState(
                jax.ShapeDtypeStruct((len(self.clouds.species),) + shape,
                                     jnp.float64),
                jax.ShapeDtypeStruct(shape, jnp.int32))
        abstract = (
            cells, cells, jax.ShapeDtypeStruct((self.nlev,), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.float64), shapes(self.arrs), None,
            winds, cloud_state,
            None if self.clouds is None else shapes(self.cloud_arrs))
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
        temperature_range, or NaN.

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
        the model, a concrete altitude is not strictly descending to 0, or
        the clouds are given when the model has none (or the reverse). The
        winds count only with Doppler shifts."""
        shape = (self.nlat, self.nlon, self.nlev)
        state_lib.check_state(state,
                              shape,
                              self._shifts is not None,
                              bottom_at_zero=True)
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
          clouds. The diagnostics count the states
          whose top is above the Grid's zmax_ratio (top_above_zmax),
          and with Doppler the line-of-sight speeds above vmax
          (doppler_over_vmax: the disc's real cells and the limb's crossing
          cells at every phase; 0 without Doppler).

        Raises:
          ValueError: If the state's shapes do not fit the model, its
            altitude (when not traced) is not finite, strictly descending
            and ending at 0, or cloud_state is missing or given without
            clouds.
        """
        self._check_state(state, cloud_state, cloud_arrs)
        arrs = self.arrs if arrs is None else arrs
        fields = tuple(
            jnp.asarray(x) for x in (state.temperature, state.pressure_pa,
                                     state.altitude, state.r_planet))
        winds = (None if self._shifts is None else
                 (state.vel_ew, state.vel_ns))
        if cloud_arrs is None:
            cloud_arrs = self.cloud_arrs
        if self.uses_kernels and abundances is None and self.clouds is None:
            # The kernels have no gradient in the table: _table_terms adds
            # it.
            thermal, _, limb, _, over_vmax = self._kernel_flux(
                *fields, jax.lax.stop_gradient(arrs), cloud_top_pa, winds)
            table_terms = self._table_terms(arrs, fields, cloud_top_pa, winds)
            thermal, limb = thermal + table_terms[0], limb + table_terms[1]
            reflected = radius = None
        elif self.uses_kernels and abundances is None:
            # With clouds the kernels have no reverse mode at all:
            # _jax_terms carries every gradient.
            inputs = (arrs, fields, cloud_top_pa, cloud_state.extinction,
                      cloud_arrs, winds)
            arrs_0, fields_0, top_0, extinction_0, cloud_arrs_0, winds_0 = (
                jax.lax.stop_gradient(inputs))
            thermal, reflected, limb, radius, over_vmax = self._kernel_flux(
                *fields_0, arrs_0, top_0, winds_0,
                retrieval_clouds.CloudState(extinction_0, cloud_state.row),
                cloud_arrs_0)
            terms = self._jax_terms(inputs, cloud_state.row)
            thermal, limb = thermal + terms[0], limb + terms[1]
            if reflected is not None:
                reflected, radius = reflected + terms[2], radius + terms[3]
        else:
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
        top_above = retrieval_geometry.top_above_zmax(
            state.altitude, r_planet, self.zmax_ratio)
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
        pressure = state_lib.lookup_pressure(pressure_pa, self.dtype)
        return (jnp.asarray(temperature, self.dtype), temperature_solve,
                pressure, jnp.asarray(altitude, jnp.float64),
                jnp.asarray(r_planet, jnp.float64))

    def _kernel_flux(self, temperature, pressure_pa, altitude, r_planet, arrs,
                     cloud_top_pa, winds, cloud_state=None, cloud_arrs=None):
        """Computes the disc and limb fluxes with the CUDA kernels.

        With clouds the disc is the float32 scattering kernels' and has no
        reverse mode; the radius of the reflected light is the plain-JAX
        path's.

        Args:
          temperature, pressure_pa, altitude, r_planet: The state's fields.
          arrs: The provider's padded arrays.
          cloud_top_pa: Gray cloud top [Pa], or None.
          winds: With Doppler shifts, (vel_ew, vel_ns), each (nlat, nlon,
            nlev) [m/s]; else None.
          cloud_state, cloud_arrs: With clouds, the sample's CloudState and
            the clouds' padded arrays; else None.

        Returns:
          (thermal, reflected, limb, radius, over_vmax): _jax_flux's, to
          float32 rounding; thermal, reflected and limb are NaN if the call
          uses more table rows than max_table_rows.
        """
        fields = (temperature, pressure_pa)
        temperature, _, pressure, altitude, r_planet = self._cast(
            temperature, pressure_pa, altitude, r_planet)
        prep = self.opacity.prepare(temperature, pressure)
        tab = (self.opacity.T, self.opacity.logP, self._wavelength_pad,
               arrs['tab'])
        columns = self._disc.columns
        per_phase = (jnp.asarray(columns.index),
                     self._disc.path(altitude, r_planet), columns.weight,
                     columns.real, columns.solid)
        deck = None
        if cloud_top_pa is not None:
            deck = retrieval_clouds.gray_deck_kappa(pressure, cloud_top_pa,
                                                    self.dtype)
        samples = sampled = None
        if self.slant_sampling:
            samples = self._disc.samples(altitude, r_planet)
            cells = self._disc.cells(samples, *fields, self.solve_dtype,
                                     cloud_top_pa, cloud_state)
            sampled = (self.opacity.prepare(cells.temperature, cells.pressure),
                       cells.temperature, cells.deck)
            if cloud_state is not None:
                sampled += ((cells.cloud_state.extinction,
                             cells.cloud_state.row),)
        layouts = self._limb.layout(altitude, r_planet)
        disc_shift = limb_shift = limb_pixels = None
        over_vmax = jnp.zeros((), jnp.int32)
        if self._shifts is not None:
            disc_shift, limb_pixels, over_vmax = self._shifts.shifts(
                winds, altitude, r_planet, layouts, self.dtype, samples)
            disc_shift = (self._shifts, disc_shift)
            limb_shift = (self.pad, jnp.stack(limb_pixels))
        reflected = radius = limb_clouds = None
        if cloud_state is None:
            thermal = emission_kernels.disc_flux(
                prep, temperature, tab, per_phase, self.nw,
                self.max_table_rows, sampled, deck, disc_shift)
        else:
            scattering = self._disc.scattering
            starlight = None
            if scattering.options.reflected:
                starlight = (scattering.mu_0, scattering.incident)
            thermal, reflected = emission_kernels.cloudy_disc_flux(
                prep, temperature, tab, per_phase, self.nw,
                self.max_table_rows,
                emission_kernels.DiscClouds(
                    cloud_state.extinction, cloud_state.row, cloud_arrs,
                    starlight, scattering.options.delta_eddington,
                    scattering.options.g0_weighting), sampled, deck,
                disc_shift)
            limb_clouds = (cloud_state.extinction, cloud_state.row,
                           cloud_arrs['ext'])
        if reflected is not None:
            t_star, r_star, distance = scattering.star
            reflected = reflected * forward.two_stream.planck_nu(
                constants.C / self._disc.wavelength_m,
                jnp.asarray(t_star, jnp.float64)) * (r_star / distance)**2

            def ln_kappa(start, n):
                return self.opacity(temperature, pressure, start, n,
                                    arrs=arrs)

            def cloud_sums(sub_state, start, n):
                return self.clouds.cell_sums(sub_state, start, n, cloud_arrs)

            radius = self._limb.emitting_radius(
                ln_kappa, self._linear_kappa(cloud_sums, cloud_state, deck),
                layouts, altitude, r_planet, limb_pixels)
        crossings = (jnp.stack([c.idx for c in layouts]),
                     jnp.stack([c.wts for c in layouts]), layouts[0].area2)
        limb = emission_kernels.limb_sums(prep, temperature, arrs['tab'],
                                          self._planck, crossings,
                                          self._limb.first, self.nw,
                                          self.max_table_rows, deck,
                                          limb_shift, limb_clouds)
        return thermal, reflected, limb, radius, over_vmax

    def _jax_terms(self, inputs, row):
        """Returns zeros for the cloudy kernel path's (thermal, limb), and
        (reflected, radius) with reflected light, that carry the plain-JAX
        path's derivative.

        The kernels have no derivative with clouds. These zeros' tangent is
        the plain-JAX path's (jax.jvp of it, recomputed then), so forward
        and reverse mode both work, and a gradient costs what it does
        without the kernels.

        Args:
          inputs: (arrs, the state's four fields, cloud_top_pa or None, the
            CloudState's extinction, cloud_arrs, winds or None).
          row: The CloudState's row.
        """
        reflects = self._disc.scattering.options.reflected

        def plain(inputs, row):
            arrs, fields, top, extinction, cloud_arrs, winds = inputs
            thermal, reflected, limb, radius, _ = self._jax_flux(
                *fields, arrs, None, top,
                retrieval_clouds.CloudState(extinction, row), cloud_arrs,
                winds)
            return (thermal, limb) + ((reflected, radius) if reflects else ())

        @jax.custom_jvp
        def zeros(inputs, row):
            del inputs, row
            shape = (len(self.phases_deg), self.nw)
            return (jnp.zeros(shape),) * (4 if reflects else 2)

        def tangent(primals, tangents):
            inputs, row = primals
            log.warn_once(
                _logger, 'Emission3D with clouds takes its gradient on the '
                'plain-JAX path (the float64 scattering solve): the kernel '
                'path has no derivative with clouds, so a gradient takes '
                'far longer than a forward call')
            # Only the inputs with a tangent are differentiated: a tangent
            # of zeros for the opacity table would be computed like any
            # other.
            leaves, tree = jax.tree.flatten(inputs)
            dots = jax.tree.leaves(tangents[0])
            moving = [i for i, dot in enumerate(dots)
                      if not isinstance(dot, SymbolicZero)]

            def of_moving(*values):
                full = list(leaves)
                for i, value in zip(moving, values):
                    full[i] = value
                return plain(tree.unflatten(full), row)

            out = zeros(inputs, row)
            if not moving:
                return out, out
            return out, jax.jvp(of_moving, [leaves[i] for i in moving],
                                [dots[i] for i in moving])[1]

        zeros.defjvp(tangent, symbolic_zeros=True)
        return zeros(inputs, row)

    def _table_terms(self, arrs, fields, cloud_top_pa, winds):
        """Returns zeros for the kernel path's (thermal, limb) that carry
        its gradient with respect to the provider's arrays.

        The kernels do not differentiate the opacity table. In reverse mode
        these zeros' cotangent goes to arrs through jax.vjp of the plain-JAX
        path, recomputed then; a gradient that does not include arrs never
        runs it.
        """

        def plain(arrs, state):
            thermal, _, limb, _, _ = self._jax_flux(
                *state[0], arrs, None, state[1], None, None, state[2])
            return thermal, limb

        @jax.custom_vjp
        def zeros(arrs, state):
            del arrs, state
            shape = (len(self.phases_deg), self.nw)
            return jnp.zeros(shape), jnp.zeros(shape)

        def backward(inputs, cotangent):
            log.warn_once(
                _logger, 'Emission3D takes the gradient with respect to the '
                'opacity arrays on the plain-JAX path, which the kernel path '
                'has no adjoint kernel for: it takes far longer than the '
                'gradient with respect to the state')
            _, pullback = jax.vjp(lambda a: plain(a, inputs[1]), inputs[0])
            return (*pullback(cotangent),
                    jax.tree.map(jnp.zeros_like, inputs[1]))

        zeros.defvjp(lambda *inputs: (zeros(*inputs), inputs), backward)
        return zeros(
            arrs, jax.lax.stop_gradient((fields, cloud_top_pa, winds)))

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
        fields = (temperature, pressure_pa)
        temperature, temperature_solve, pressure, altitude, r_planet = (
            self._cast(temperature, pressure_pa, altitude, r_planet))
        deck = None
        if cloud_top_pa is not None:
            deck = retrieval_clouds.gray_deck_kappa(pressure, cloud_top_pa,
                                                    self.dtype)
        samples = cells = None
        if self.slant_sampling:
            samples = self._disc.samples(altitude, r_planet)
            cells = self._disc.cells(samples, *fields, self.solve_dtype,
                                     cloud_top_pa, cloud_state, abundances)

        def ln_kappa(start, n, on=None):
            """ln kappa of the grid's cells, or of one phase's DiscCells."""
            if on is None:
                return self.opacity(temperature, pressure, start, n, **kw)
            if on.abundances is None:
                return self.opacity(on.temperature, on.pressure, start, n,
                                    **kw)
            return self.opacity(on.temperature, on.pressure, start, n,
                                **dict(kw, abundances=on.abundances))

        def cloud_sums(sub_state, start, n):
            return self.clouds.cell_sums(sub_state, start, n, cloud_arrs)

        layouts = self._limb.layout(altitude, r_planet)
        disc_shift = limb_shift = None
        over_vmax = jnp.zeros((), jnp.int32)
        if self._shifts is not None:
            disc_shift, limb_shift, over_vmax = self._shifts.shifts(
                winds, altitude, r_planet, layouts, self.dtype, samples)
        thermal, reflected = self._disc.flux(ln_kappa, cloud_sums,
                                             cloud_state, temperature,
                                             temperature_solve, deck,
                                             altitude, r_planet, disc_shift,
                                             cells)
        linear = self._linear_kappa(cloud_sums, cloud_state, deck)
        # The limb kernel's budget is in 4-byte values.
        limb = self._limb.sums(
            ln_kappa, linear, temperature, layouts, limb_shift,
            WORKING_MEMORY_GB * _LIMB_VALUE_BYTES / self.dtype.itemsize)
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
