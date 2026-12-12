"""The emitting radius of Emission3D's reflected light, from the limb's chords.

EmittingRadius is the part of Emission3D that finds the radius where the limb
rays' chord optical depth reaches 2/3 (emission's emitting_radius='limb'), on
the call's crossings. It is mixed into the model, whose methods and arrays it
reads (_first, chunk, pad, band_width, ...). With Doppler shifts the chords'
gas is shifted as the limb kernel's. See docs/retrievals.rst.
"""
import jax.numpy as jnp
from jax import lax

from striker.retrieval import emission_doppler
from striker.rt import emission as forward
from striker.rt import fast_transit

__all__ = ['EmittingRadius']


class EmittingRadius:
    """Emission3D's reflected-light radius, and the chord optical depths it
    is found from."""

    def _emitting_radius(self, ln_kappa, linear, layouts, altitude, r_planet,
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
          ln_kappa, linear, layouts, shifts: As _limb's.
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
        rays = fast_transit.ray_sums(dtau, self._first, self.nlat)
        return rays.reshape(self.nlat, 2, self.nlev, -1)
