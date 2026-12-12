"""The limb rays of Emission3D: their crossings, emission and emitting radius.

Limb lays out a call's limb crossings on the call's level geometry, as
Transit3D does at build (fast_transit.crossing_rows), sums the rays'
emission with the forward limb kernel (fast_transit.limb_sweep), and finds
the radius where the rays' chord optical depth reaches 2/3, over which
Emission3D spreads its reflected light (emission's emitting_radius='limb').
With Doppler shifts the gas of every crossing cell is read at its own shift.
See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import emission_doppler
from striker.retrieval import geometry as retrieval_geometry
from striker.rt import emission as forward
from striker.rt import fast_transit

__all__ = ['Limb', 'LimbCrossings']


class LimbCrossings(NamedTuple):
    """One phase's limb crossings (Limb.layout): idx, wts (n_rows, width)
    flat cell indices and weights [m]; area2 (nlat, 2, nf, 2) ray areas /
    r_star^2; longitude (n_rows,) [deg], None without Doppler shifts.
    """
    idx: jax.Array
    wts: jax.Array
    area2: jax.Array
    longitude: jax.Array | None


class Limb:
    """The limb rays of a model: r_planet < b < r_top at every phase node.

    Every (column, level) cell is a pair, so a crossing's source index is
    (latitude row) * nlon * nlev + column * nlev + level into the flattened
    cells, and one opacity lookup on all cells serves the limb.

    Attributes:
      first: (nf, nlev + 1) bool, the folded rows' first rays
        (fast_transit.limb_fold).
      band_width: (nlat,) limb arc of each latitude [rad]: the grid's
        lat_weights, or the latitudes' cells.
    """

    def __init__(self, grid, r_star, dtype, chunk, pad, shifted):
        """Fixes the limb's layout options and the wavelength batches.

        Args:
          grid: The model's Grid.
          r_star: Stellar radius [m].
          dtype: Precision of the crossing weights and the limb kernel.
          chunk: Wavelengths per batch.
          pad: Pixels the opacity is padded by on each side of a batch for
            Doppler shifts (0 without).
          shifted: Whether the calls have Doppler shifts: the layout then
            holds each crossing's longitude.
        """
        self.lat, self.lon = grid.lat, grid.lon
        self.phases_deg, self.wavelength_um = (grid.phases_deg,
                                               grid.wavelength_um)
        self.nlat, self.nlon, self.nlev = (self.lat.size, self.lon.size,
                                           grid.n_levels)
        self.nw = self.wavelength_um.size
        self.r_star, self.dtype = r_star, np.dtype(dtype)
        self.chunk, self.pad, self.shifted = chunk, pad, shifted
        self.nchunk = -(-self.nw // chunk)
        self.band_width = retrieval_geometry.band_widths(self.lat,
                                                         grid.lat_weights)
        self.first = fast_transit.limb_fold(self.nlev)[1]
        self._centers = jnp.asarray(
            [fast_transit.limb_centers(p) for p in self.phases_deg])
        self._rows_shape = fast_transit.crossing_layout_shape(
            self.nlat, self.nlev)

    def layout(self, altitude, r_planet):
        """Lays out this call's limb crossings, as Transit3D does at build.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          A list over phases of LimbCrossings: sources and weights
          (fast_transit.crossing_rows), the ray areas, and with Doppler
          shifts the crossings' longitudes.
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
        return [
            LimbCrossings(
                idx[q], wts[q].astype(self.dtype), area2,
                emission_doppler.crossing_longitudes(
                    phi, self._centers[q], nt) if self.shifted else None)
            for q in range(len(self.phases_deg))
        ]

    def sums(self, ln_kappa, linear, temperature, layouts, shifts,
             max_memory_gb):
        """Sums the limb rays' emission at each phase and wavelength.

        Runs the forward limb kernel (fast_transit.limb_sweep) in the model's
        precision, with the gas blended in ln kappa between a crossing's
        cells and the gray cloud and the RM clouds' extinction linearly, as
        Transit3D.limb_emission does by default. The clouds only absorb
        there, as in the forward code. With Doppler shifts the kernel reads
        each crossing cell's ln kappa at its own shift.

        Args:
          ln_kappa: (start, n) -> (nlat, nlon, nlev, n) ln kappa [1/m] of
            the cells; with Doppler shifts n is the chunk plus 2 pad.
          linear: None, or start -> (nlat * nlon * nlev, chunk) the
            extinction [1/m] that blends linearly (gray deck and clouds).
          temperature: (nlat, nlon, nlev) [K], in dtype.
          layouts: layout's result.
          shifts: None, or a list over phases of (n_rows, width) shifts
            [pixels], in dtype, of the crossing cells (DopplerShifts.shifts).
          max_memory_gb: The kernel's memory budget [GB]
            (fast_transit.limb_batches).

        Returns:
          (nphase, nw) float64 sums of I * area / r_star^2
          [W m^-2 Hz^-1 sr^-1].
        """
        n, dtype, pad = self.chunk, self.dtype, self.pad
        n_cells = self.nlat * self.nlon * self.nlev
        layouts = [(c.idx, c.wts, c.area2, shift) for c, shift in zip(
            layouts, shifts or [None] * len(layouts))]
        pref, x0 = fast_transit.limb_planck_factors(self.wavelength_um, dtype)
        shared = (temperature.reshape(-1), pref, x0,
                  jnp.asarray(self.first), None, None, layouts)
        nb, sub = fast_transit.limb_batches(n, *self._rows_shape,
                                            linear is not None, pad > 0,
                                            max_memory_gb)
        kern = (('nl', self.nlat), ('nt', self.nlev), ('n', n), ('nb', nb),
                ('sub', sub), ('return_rays', False), ('log_blend', True),
                ('pad', pad))

        def kappa(start):
            ln_gas = ln_kappa(start, n + 2 * pad).reshape(
                1, n_cells, n + 2 * pad)
            if pad:
                # The last sub-batch reads past the padded end by the
                # batches' padding (a slice that overshoots is moved back).
                ln_gas = jnp.pad(ln_gas, ((0, 0), (0, 0), (0, nb * sub - n)),
                                 mode='edge')
            return ln_gas, None if linear is None else linear(start)

        return fast_transit.limb_sweep(kappa,
                                       jnp.arange(self.nchunk) * n, shared,
                                       self.nw, kern)

    def emitting_radius(self, ln_kappa, linear, layouts, altitude, r_planet,
                        shifts):
        """Computes the radius the reflected light is spread over.

        As emission's emitting_radius='limb': the radius where the limb
        rays' chord optical depth reaches 2/3 (rt.emission.tau_radius), on
        this call's crossings, with the gas blended in ln kappa as the limb
        kernel does. The forward code blends the radii's gas by
        fast_transit.DEFAULT_KAPPA_BLEND instead, 'log' only when that is
        set to it. With Doppler shifts the chords' gas is shifted as the
        limb's.

        Args:
          ln_kappa, linear, layouts, shifts: As sums'.
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (nphase, nw) radius [m].
        """
        n, nw, pad = self.chunk, self.nw, self.pad
        n_cells = self.nlat * self.nlon * self.nlev
        r_level = r_planet + altitude
        band = jnp.asarray(self.band_width)

        def chunk_radius(start):
            gas = ln_kappa(start, n + 2 * pad).reshape(n_cells, n + 2 * pad)
            if shifts is None:
                columns = ((gas.T,) if linear is None else
                           (gas.T, linear(start).T))
                tau = jnp.stack([
                    self._chord_tau(columns, c.idx, c.wts) for c in layouts
                ])
            else:
                extra = None if linear is None else linear(start)
                tau = jnp.stack([
                    self._shifted_chord_tau(gas, extra, c, shift)
                    for c, shift in zip(layouts, shifts)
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
          idx, wts: One phase's crossings (layout).

        Returns:
          (nlat, 2 [east, west], nlev, n) optical depth of each ray, from
          the top down.
        """

        def one(x):
            linear = None if len(x) == 1 else x[1][:, None]
            dtau = fast_transit.crossing_dtau(
                lambda c: x[0][idx[:, c], None], linear, idx, wts, True)
            return fast_transit.ray_sums(dtau, self.first, self.nlat).reshape(
                self.nlat, 2, self.nlev)

        return jnp.moveaxis(lax.map(one, columns), 0, -1)

    def _shifted_chord_tau(self, gas, linear, crossings, shift):
        """Computes every limb ray's chord optical depth with Doppler shifts,
        a whole chunk at a time.

        Args:
          gas: (nlat * nlon * nlev, n + 2 pad) gas ln kappa, padded.
          linear: None, or (nlat * nlon * nlev, n) linear kappa.
          crossings: One phase's LimbCrossings.
          shift: (n_rows, width) shifts [pixels] of the crossing cells.

        Returns:
          (nlat, 2 [east, west], nlev, n) optical depth of each ray, from
          the top down.
        """
        pixel, fraction = emission_doppler.split_shift(shift)

        def cell(c):
            return fast_transit.doppler_rows(gas[crossings.idx[:, c]],
                                             pixel[:, c], fraction[:, c],
                                             self.pad, self.chunk)

        dtau = fast_transit.crossing_dtau(cell, linear, crossings.idx,
                                          crossings.wts, True)
        rays = fast_transit.ray_sums(dtau, self.first, self.nlat)
        return rays.reshape(self.nlat, 2, self.nlev, -1)
