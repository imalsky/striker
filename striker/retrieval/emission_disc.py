"""The visible disc of Emission3D: its columns and their flux.

visible_columns fixes each phase's visible columns and projected-area weights
when the model is built (rt.flux.projected_area_weights,
emission.padded_visible). Disc solves the columns of a call as
spectra.emission does: thermal_intensity's pure-absorption solve without
clouds, scattering_solve (the full two-stream, with the reflected starlight)
with them, on line-of-sight path lengths from the call's levels. With slant
sampling each column's cells are taken where its line of sight crosses each
level (Disc.samples), else they are the column's own. See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import state as state_lib
from striker.rt import emission as forward
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import geometry as rt_geometry

__all__ = ['DISC_BATCH', 'Disc', 'DiscCells', 'RaySamples', 'Scattering',
           'VisibleColumns', 'visible_columns']

M_PER_UM = 1e-6
# Wavelengths the disc's clear thermal solve takes together (lax.map's
# batch_size). 1 is what the forward code uses on a CPU: the solve is
# memory-bound there.
DISC_BATCH = 1
# Slant sampling refuses latitude rows closer to a pole than this [deg]: at a
# pole the ray's latitude and longitude have no finite slope in the radii at
# the base level, and a base up to 1 m below r_planet puts arcsin above 1
# within 0.01 deg of it.
MAX_SLANT_LAT_DEG = 89.9


class VisibleColumns(NamedTuple):
    """The visible columns of each phase, padded to one count, ncol.

    Attributes:
      index: (nphase, ncol) int numpy array, the columns (indices into lon).
      lon: (nphase, ncol) their longitudes [deg].
      weight: (nphase, nlat, ncol) projected-area weights.
      real: (nphase, ncol) bool, False on the padding.
      solid: (nphase,) the weights' normalization
        (flux.projected_area_weights).
    """
    index: np.ndarray
    lon: jax.Array
    weight: jax.Array
    real: jax.Array
    solid: jax.Array


class RaySamples(NamedTuple):
    """Where the visible columns' lines of sight cross each level.

    The ray toward the observer from a column's base runs parallel to the
    line of sight, so at each level it is at another latitude and longitude
    (rt.emission._RaySampler, the forward code's sampler on fixed levels).
    All arrays are (nphase, nlat, ncol, nlev).

    Attributes:
      corners: Four int arrays, the bracketing cells as flat indices into a
        C-ordered (nlat, nlon, nlev) field: (south, west), (south, east),
        (north, west), (north, east).
      lon_weight: Weight of the east cells.
      lat_weight: Weight of the north cells.
      nearest: int, the nearest cell's flat index (for integer fields).
      phi_deg: The ray's viewing longitude angle at the level [deg].
      theta_deg: Its latitude there [deg].
    """
    corners: tuple
    lon_weight: jax.Array
    lat_weight: jax.Array
    nearest: jax.Array
    phi_deg: jax.Array
    theta_deg: jax.Array

    def __call__(self, field, log_space=False):
        """Samples a field bilinearly, as the forward code's sampler.

        Args:
          field: (..., nlat, nlon, nlev), any leading axes.
          log_space: Interpolate ln(field) (pressures).

        Returns:
          (..., nphase, nlat, ncol, nlev) float64 samples.
        """
        x = jnp.asarray(field, jnp.float64)
        if log_space:
            x = jnp.log(x)
        flat = x.reshape(x.shape[:-3] + (-1,))
        c00, c01, c10, c11 = (flat[..., i] for i in self.corners)
        f, g = self.lon_weight, self.lat_weight
        low = (1 - f) * c00 + f * c01
        high = (1 - f) * c10 + f * c11
        out = (1 - g) * low + g * high
        return jnp.exp(out) if log_space else out


class DiscCells(NamedTuple):
    """A call's fields on the sampled cells, (nphase, nlat, ncol, nlev).

    Attributes:
      temperature: [K], in the model's dtype.
      temperature_solve: The same in the cloudy solve's precision.
      pressure: [Pa], floored for the lookup, in the model's dtype.
      deck: Gray-cloud kappa [1/m] on the sampled pressures, or None.
      cloud_state: The CloudState on the sampled cells (extinction
        (nphase, nspecies, nlat, ncol, nlev), row (nphase, nlat, ncol,
        nlev)), or None.
      abundances: (nphase, S) + cells ln mixing ratios sampled from the
        ones given with cell axes, or None when they are one per species.
    """
    temperature: jax.Array
    temperature_solve: jax.Array
    pressure: jax.Array
    deck: jax.Array | None
    cloud_state: retrieval_clouds.CloudState | None
    abundances: jax.Array | None


class Scattering(NamedTuple):
    """The static inputs of the disc's cloudy solve (scattering_solve).

    Attributes:
      options: The forward.Options (reflected, g0_weighting,
        delta_eddington).
      star: (stellar temperature [K], stellar radius [m], star-planet
        separation [m]).
      mu_0: (nphase, nlat, ncol) cosine of the star's zenith angle on the
        visible columns, or None without reflected light.
      incident: (nphase, nlat, ncol) incident fraction on them, or None
        without reflected light.
    """
    options: forward.Options
    star: tuple
    mu_0: jax.Array | None
    incident: jax.Array | None


def visible_columns(lat, lon, phases_deg):
    """Finds each phase's visible columns and weights, stacked.

    Each phase's visible set is padded to the largest one's size by
    repeating its last column and that column's weights
    (forward.padded_visible does the same to a fixed size), with real False
    on the padding, so the phases stack and share one compiled program. The
    disc sums drop the padding by real (forward.visible_flux).

    Args:
      lat: (nlat,) latitudes [deg].
      lon: (nlon,) longitude columns [deg].
      phases_deg: (nphase,) phase nodes [deg].

    Returns:
      A VisibleColumns.
    """
    visible, weights, n_real, solids = [], [], [], []
    for phase in phases_deg:
        weight, solid = flux.projected_area_weights(lat, lon, phase)
        columns, n = forward.padded_visible(np.asarray(weight))
        visible.append(columns)
        weights.append(np.asarray(weight)[:, columns])
        n_real.append(n)
        solids.append(float(solid))
    ncol = max(c.size for c in visible)
    pad = [ncol - c.size for c in visible]
    index = np.stack([
        np.concatenate([c, np.repeat(c[-1:], p)]) for c, p in zip(visible, pad)
    ])
    weight = jnp.asarray(
        np.stack([
            np.concatenate([w, np.repeat(w[:, -1:], p, axis=1)], axis=1)
            for w, p in zip(weights, pad)
        ]))
    real = jnp.asarray(np.arange(ncol) < np.array(n_real)[:, None])
    return VisibleColumns(index, jnp.asarray(lon[index]), weight, real,
                          jnp.asarray(solids))


class Disc:
    """The visible disc of a model: its columns' flux at every phase node.

    Attributes:
      columns: The VisibleColumns.
      wavelength_m: (nw,) the wavelengths [m].
    """

    def __init__(self, grid, columns, dtype, chunk, pad, scattering, shifts):
        """Fixes the disc's columns, its solve and the wavelength batches.

        Args:
          grid: The model's Grid.
          columns: visible_columns' result on the grid.
          dtype: Precision of the opacities and of the clear solve.
          chunk: Wavelengths per batch.
          pad: Pixels the opacity is padded by on each side of a batch for
            Doppler shifts (0 without).
          scattering: A Scattering with clouds, else None.
          shifts: The model's emission_doppler.DopplerShifts, or None.
        """
        self.columns = columns
        self.lat, self.lon = grid.lat, grid.lon
        self.phases_deg = grid.phases_deg
        self.nlev = grid.n_levels
        self.nw = grid.wavelength_um.size
        self.dtype = np.dtype(dtype)
        self.chunk, self.pad = chunk, pad
        self.nchunk = -(-self.nw // chunk)
        self.scattering, self.shifts = scattering, shifts
        self.wavelength_m = jnp.asarray(grid.wavelength_um * M_PER_UM)

    def path(self, altitude, r_planet):
        """Line-of-sight path lengths through the visible columns' cells.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (nphase, nlat, ncol, nlev) path lengths [m], in dtype.
        """
        cells = forward.cell_widths(altitude)
        return rt_geometry.emission_path_length(
            cells, r_planet,
            jnp.asarray(self.lat)[None, :, None],
            self.columns.lon[:, None, :],
            jnp.asarray(self.phases_deg)[:, None, None]).astype(self.dtype)

    def samples(self, altitude, r_planet):
        """Finds where each visible column's ray crosses a call's levels.

        The angles and brackets are the forward sampler's
        (rt.emission._RaySampler), on levels that change from call to call.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0, float64.
          r_planet: Radius of altitude 0 [m], float64.

        Returns:
          The RaySamples.
        """
        nlat, nlon, nlev = self.lat.size, self.lon.size, self.nlev
        phases = jnp.asarray(self.phases_deg, jnp.float64)[:, None, None, None]
        theta, phi = flux.disk_viewing_angles(
            r_planet + altitude, r_planet,
            jnp.asarray(self.lat, jnp.float64)[None, :, None, None],
            self.columns.lon[:, None, :, None], phases)
        shape = self.columns.weight.shape + (nlev,)
        theta_deg = jnp.broadcast_to(jnp.degrees(theta), shape)
        phi_deg = jnp.broadcast_to(jnp.degrees(phi), shape)
        south, north, lat_weight = rt_geometry.lat_bracket(self.lat, theta_deg)
        west, east, lon_weight = rt_geometry.lon_bracket(
            self.lon, (phi_deg - phases) % 360.0)
        level = jnp.arange(nlev)

        def flat(row, column):
            return (row * nlon + column) * nlev + level

        # A tie goes to the south and west cells, as the forward sampler's.
        nearest = flat(jnp.where(lat_weight > 0.5, north, south),
                       jnp.where(lon_weight > 0.5, east, west))
        corners = (flat(south, west), flat(south, east), flat(north, west),
                   flat(north, east))
        return RaySamples(corners, lon_weight, lat_weight, nearest, phi_deg,
                          theta_deg)

    def cells(self, samples, temperature, pressure_pa, solve_dtype,
              cloud_top_pa=None, cloud_state=None, abundances=None):
        """Samples a call's fields on the rays, in float64 before the casts.

        Temperature, cloud extinction and per-cell abundances are blended
        linearly and the pressure in ln P, as the forward code does. The
        cloud rows take the nearest cell's. The gray deck is evaluated on
        the sampled pressure, so its top stays at its pressure. The forward
        code has no per-cell abundances: blending their ln mixing ratios is
        this model's choice.

        Args:
          samples: The call's RaySamples.
          temperature: (nlat, nlon, nlev) [K].
          pressure_pa: (nlat, nlon, nlev) [Pa].
          solve_dtype: Precision of the cloudy solve.
          cloud_top_pa: Gray cloud top [Pa], or None.
          cloud_state: The call's CloudState, or None.
          abundances: The provider's ln mixing ratios, or None. An array
            with cell axes ((S,) and a shape that broadcasts to (nlat,
            nlon, nlev)) is sampled; one value per species ((S,)) is not.

        Returns:
          The DiscCells.
        """
        sampled = samples(temperature)
        # (Floored before the log: a float32 state can hold P = 0.)
        pressure = state_lib.lookup_pressure(
            samples(jnp.maximum(jnp.asarray(pressure_pa, jnp.float64),
                                fast_transit.P_FLOOR),
                    log_space=True), self.dtype)
        deck = None
        if cloud_top_pa is not None:
            deck = retrieval_clouds.gray_deck_kappa(pressure, cloud_top_pa,
                                                    self.dtype)
        if cloud_state is not None:
            cloud_state = retrieval_clouds.CloudState(
                jnp.moveaxis(samples(cloud_state.extinction), 0, 1),
                cloud_state.row.reshape(-1)[samples.nearest])
        on_cells = None
        if abundances is not None and jnp.ndim(abundances) > 1:
            grid_shape = (self.lat.size, self.lon.size, self.nlev)
            on_cells = jnp.moveaxis(
                samples(jnp.broadcast_to(
                    abundances, jnp.shape(abundances)[:1] + grid_shape)), 0, 1)
        return DiscCells(sampled.astype(self.dtype),
                         sampled.astype(solve_dtype), pressure, deck,
                         cloud_state, on_cells)

    def flux(self, ln_kappa, cloud_sums, cloud_state, temperature,
             temperature_solve, deck, altitude, r_planet, shift, cells=None):
        """Computes the disc's flux at each phase and wavelength.

        Without clouds the columns are thermal_intensity's pure-absorption
        solve. With them, each wavelength of a chunk is the forward code's
        scattering_solve on the cloud optics of the visible columns, which
        gives the reflected light too with starlight. With Doppler shifts
        each visible cell's gas ln kappa is read at its own shift; the
        Planck function and the clouds stay at the observed wavelength.
        With cells (slant sampling) every phase looks its opacity up on its
        own sampled cells; without, the columns are gathered from one
        lookup on the grid.

        Args:
          ln_kappa: (start, n) -> (nlat, nlon, nlev, n) ln kappa [1/m]; with
            Doppler n is the chunk plus 2 pad (the padded pixels). With
            cells it also takes one phase's DiscCells as a third argument,
            and returns (nlat, ncol, nlev, n) on them.
          cloud_sums: (cloud state, start, n) -> the clouds' (k_ext, k_sca,
            g_sum), each (nlat, nlon, nlev, n) [1/m].
          cloud_state: A CloudState, or None.
          temperature: (nlat, nlon, nlev) [K], in dtype.
          temperature_solve: The same in the cloudy solve's precision.
          deck: None, or (nlat, nlon, nlev) gray-cloud kappa [1/m].
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].
          shift: None, or (nphase, nlat, ncol, nlev) the visible cells'
            shifts [pixels] (DopplerShifts.shifts).
          cells: The call's DiscCells with slant sampling, else None. The
            grid's temperature, temperature_solve, deck and cloud_state are
            then not read.

        Returns:
          (thermal, reflected), each (nphase, nw) float64 flux [W m^-2
          Hz^-1]: pi times the weighted mean intensity, to be spread over
          pi times a radius squared. reflected is None unless the disc
          reflects starlight.
        """
        n, nw, pad, dtype = self.chunk, self.nw, self.pad, self.dtype
        columns, scattering = self.columns, self.scattering
        path = self.path(altitude, r_planet)
        mu_0 = incident = None
        if scattering is not None:
            mu_0, incident = scattering.mu_0, scattering.incident
        per_phase = (jnp.asarray(columns.index), path, columns.weight,
                     columns.real, columns.solid, mu_0, incident,
                     jnp.asarray(self.phases_deg), shift, cells)

        def chunk_flux(start):
            if cells is None:
                lnk = ln_kappa(start, n + 2 * pad)
                if shift is None:
                    kappa = jnp.exp(lnk).astype(dtype)
                    if deck is not None:
                        kappa = kappa + deck[..., None]
                    kappa = jnp.moveaxis(kappa, -1, 0)  # (n, nlat, nlon, nlev)
            wavelength = self.wavelength_m[jnp.clip(
                start + jnp.arange(n), 0, nw - 1)]

            def sampled_kappa(cells_q, shift_q):
                """(n, nlat, ncol, nlev) kappa of one phase's sampled cells."""
                out = ln_kappa(start, n + 2 * pad, cells_q)
                if shift_q is not None:
                    out = self.shifts.read_disc_rows(out, shift_q, n)
                out = jnp.exp(out).astype(dtype)
                if cells_q.deck is not None:
                    out = out + cells_q.deck[..., None]
                return jnp.moveaxis(out, -1, 0)

            def gas_kappa(index, shift_q):
                """(n, nlat, ncol, nlev) kappa of one phase's columns."""
                if shift_q is None:
                    return kappa[:, :, index]
                shifted = self.shifts.read_disc_rows(lnk[:, index], shift_q, n)
                out = jnp.exp(shifted).astype(dtype)
                if deck is not None:
                    out = out + deck[:, index][..., None]
                return jnp.moveaxis(out, -1, 0)

            def phase_flux(x):
                (index, path_q, weight, real, solid, mu_0_q, incident_q,
                 phase, shift_q, cells_q) = x
                if cells_q is None:
                    kappa_q = gas_kappa(index, shift_q)
                    temperature_q = temperature[:, index]
                else:
                    kappa_q = sampled_kappa(cells_q, shift_q)
                    temperature_q = cells_q.temperature
                if cloud_state is None:
                    dtau = kappa_q * path_q
                    intensity = forward.thermal_intensity(
                        dtau, wavelength, temperature_q, DISC_BATCH)
                    return forward.visible_flux(intensity, weight, real,
                                                solid), None
                if cells_q is None:
                    visible = retrieval_clouds.CloudState(
                        cloud_state.extinction[:, :, index],
                        cloud_state.row[:, index])
                    solve_q = temperature_solve[:, index]
                else:
                    visible = cells_q.cloud_state
                    solve_q = cells_q.temperature_solve

                def wavelength_intensity(y):
                    gas, wl, i = y
                    # The lookup is in the model's precision; the solve is in
                    # temperature_solve's.
                    sums = tuple(
                        a[..., 0].astype(temperature_solve.dtype)
                        for a in cloud_sums(visible, start + i, 1))
                    return forward.scattering_solve(
                        gas.astype(temperature_solve.dtype), sums, path_q,
                        solve_q, wl, phase, incident_q, mu_0_q,
                        scattering.star, scattering.options)

                # As the forward code: one wavelength at a time on a CPU,
                # where the solve is memory-bound, and together on a GPU
                # (the model's chunk counts the solve's arrays there).
                thermal, reflected = lax.map(
                    wavelength_intensity,
                    (kappa_q, wavelength, jnp.arange(n)),
                    batch_size=1 if jax.default_backend() == 'cpu' else n)
                return (forward.visible_flux(thermal, weight, real, solid),
                        forward.visible_flux(reflected, weight, real, solid)
                        if scattering.options.reflected else None)

            return lax.map(phase_flux, per_phase)

        # Reverse mode recomputes each chunk in the backward pass instead of
        # keeping every chunk's intermediates: a gradient's memory is one
        # chunk's, not proportional to nw.
        out = lax.map(jax.checkpoint(chunk_flux),
                      jnp.arange(self.nchunk) * n)

        def by_phase(x):
            # (nchunk, nphase, n) -> (nphase, nw); the last chunk's padding
            # goes.
            return jnp.moveaxis(x, 0, 1).reshape(len(self.phases_deg),
                                                 -1)[:, :nw]

        return jax.tree_util.tree_map(by_phase, out)
