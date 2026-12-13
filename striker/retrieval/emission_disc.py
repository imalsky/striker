"""The visible disc of Emission3D: its columns and their flux.

visible_columns fixes each phase's visible columns and projected-area weights
when the model is built (rt.flux.projected_area_weights,
emission.padded_visible). Disc solves the columns of a call as
spectra.emission(slant_sampling=False) does: thermal_intensity's
pure-absorption solve without clouds, scattering_solve (the full two-stream,
with the reflected starlight) with them, on line-of-sight path lengths from
the call's levels. See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import clouds as retrieval_clouds
from striker.rt import emission as forward
from striker.rt import flux
from striker.rt import geometry as rt_geometry

__all__ = ['DISC_BATCH', 'Disc', 'Scattering', 'VisibleColumns',
           'visible_columns']

M_PER_UM = 1e-6
# Wavelengths the disc's thermal solve takes together (lax.map's batch_size).
# 1 is what the forward code uses on a CPU: the solve is memory-bound there.
DISC_BATCH = 1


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
        self.lat, self.phases_deg = grid.lat, grid.phases_deg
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

    def flux(self, ln_kappa, cloud_sums, cloud_state, temperature,
             temperature_solve, deck, altitude, r_planet, shift):
        """Computes the disc's flux at each phase and wavelength.

        Without clouds the columns are thermal_intensity's pure-absorption
        solve. With them, each wavelength of a chunk is the forward code's
        scattering_solve on the cloud optics of the visible columns, which
        gives the reflected light too with starlight. With Doppler shifts
        each visible cell's gas ln kappa is read at its own shift; the
        Planck function and the clouds stay at the observed wavelength.

        Args:
          ln_kappa: (start, n) -> (nlat, nlon, nlev, n) ln kappa [1/m]; with
            Doppler n is the chunk plus 2 pad (the padded pixels).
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
                     jnp.asarray(self.phases_deg), shift)

        def chunk_flux(start):
            lnk = ln_kappa(start, n + 2 * pad)
            if shift is None:
                kappa = jnp.exp(lnk).astype(dtype)
                if deck is not None:
                    kappa = kappa + deck[..., None]
                kappa = jnp.moveaxis(kappa, -1, 0)  # (n, nlat, nlon, nlev)
            wavelength = self.wavelength_m[jnp.clip(
                start + jnp.arange(n), 0, nw - 1)]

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
                 phase, shift_q) = x
                kappa_q = gas_kappa(index, shift_q)
                if cloud_state is None:
                    dtau = kappa_q * path_q
                    intensity = forward.thermal_intensity(
                        dtau, wavelength, temperature[:, index], DISC_BATCH)
                    return forward.visible_flux(intensity, weight, real,
                                                solid), None
                visible = retrieval_clouds.CloudState(
                    cloud_state.extinction[:, :, index],
                    cloud_state.row[:, index])

                def wavelength_intensity(y):
                    gas, wl, i = y
                    # The lookup is in the model's precision; the solve is in
                    # temperature_solve's.
                    sums = tuple(
                        a[..., 0].astype(temperature_solve.dtype)
                        for a in cloud_sums(visible, start + i, 1))
                    return forward.scattering_solve(
                        gas.astype(temperature_solve.dtype), sums, path_q,
                        temperature_solve[:, index], wl, phase, incident_q,
                        mu_0_q, scattering.star, scattering.options)

                thermal, reflected = lax.map(
                    wavelength_intensity,
                    (kappa_q, wavelength, jnp.arange(n)),
                    batch_size=DISC_BATCH)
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
