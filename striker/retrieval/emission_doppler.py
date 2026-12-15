"""Doppler shifts of Emission3D: the line-of-sight speed of every cell it reads.

DopplerShifts turns a call's winds and the planet's rotation into pixel shifts
of the opacity, for the disc's visible columns and for the limb's crossing
cells. The speeds are the forward code's: rt.doppler.line_of_sight_velocity on
the disc (as spectra.emission: at the ray's own angles on each level with slant
sampling, at the column's base angles without) and rt.fast_transit.
los_velocity on the limb (as Transit3D.limb_emission). The lookups read ln
kappa at its own shift from a table padded by fast_transit.doppler_pad, as
Transmission3D does. See docs/retrievals.rst.
"""
import jax.numpy as jnp
import numpy as np

from striker.retrieval import doppler as retrieval_doppler
from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit, flux

__all__ = ['DopplerShifts', 'crossing_longitudes', 'split_shift']


def crossing_longitudes(phi, centers, n_levels):
    """Lays out the longitude of every limb crossing, in the crossings' rows.

    The rows follow fast_transit.crossing_rows: (latitude, limb, folded ray
    pair, side, crossing). This is Transit3D._crossing_lon on traced input.

    Args:
      phi: (nlat, nlev, nlev) crossing longitude offsets [deg]
        (fast_transit.level_geometry).
      centers: (2,) the limb centres [deg], east first.
      n_levels: Number of levels.

    Returns:
      (n_rows,) longitudes [deg].
    """
    side = jnp.asarray([1.0, -1.0])
    longitude = (centers[None, :, None, None, None] +
                 side[None, None, :, None, None] * phi[:, None, None])
    _, _, ray_of, level_of, _ = fast_transit.limb_fold(n_levels)
    folded = longitude[:, :, :, ray_of, level_of].transpose(0, 1, 3, 2, 4)
    return folded.reshape(-1)


def split_shift(shift):
    """Splits shifts [pixels] into whole pixels and a fraction.

    Args:
      shift: Shifts [pixels], any shape.

    Returns:
      (pixel, fraction): the int32 floor of the shift, and shift - pixel in
      [0, 1).
    """
    pixel = jnp.floor(shift)
    return pixel.astype(jnp.int32), shift - pixel


class DopplerShifts:
    """The pixel shifts of the cells Emission3D reads, from a call's winds.

    Attributes:
      settings: The DopplerSettings (mode 'exact').
      pad: Pixels the opacity is padded by on each side, for vmax.
      dlnlam: The wavelength grid's ln-uniform step.
    """

    def __init__(self, settings, wavelength_um, lat, lon, phases_deg, visible,
                 real):
        """Fixes what does not change between calls: the step and the angles.

        Args:
          settings: A DopplerSettings with mode 'exact'.
          wavelength_um: (nw,) ln-uniform wavelengths [um].
          lat, lon: Latitudes and longitude columns [deg].
          phases_deg: (nphase,) phase nodes [deg].
          visible: (nphase, ncol) the disc's visible columns of each phase
            (indices into lon).
          real: (nphase, ncol) bool, False on the padding columns.
        """
        self.settings = settings
        self.dlnlam = retrieval_doppler.log_wavelength_step(wavelength_um)
        self.pad = fast_transit.doppler_pad(settings.vmax, self.dlnlam)
        self._lat = jnp.asarray(lat, float)
        self._phases = np.asarray(phases_deg, float)
        self._nlon = np.size(lon)
        self._visible = np.asarray(visible)
        self._real = jnp.asarray(real)
        # With slant_sampling off the forward code projects every level of a
        # column at the angles of its base (radius / r_planet = 1). They are
        # fixed by the grid, so they are made on the host: arccos has no
        # finite slope at the terminator, and r_planet must not meet it.
        theta, phi = flux.disk_viewing_angles(
            1.0, 1.0,
            np.asarray(lat, float)[None, :, None],
            np.asarray(lon, float)[self._visible][:, None, :],
            self._phases[:, None, None])
        self._angles = tuple(
            jnp.asarray(np.degrees(np.asarray(angle))[..., None])
            for angle in (phi, theta))

    def shifts(self, winds, altitude, r_planet, layouts, dtype, samples=None):
        """Computes the pixel shift of every disc and limb cell of a call.

        Args:
          winds: (vel_ew, vel_ns), each (nlat, nlon, nlev) [m/s].
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].
          layouts: One entry per phase, with the limb's crossings: idx
            (n_rows, width) flat indices into the cells, wts (n_rows,
            width) and longitude (n_rows,) [deg].
          dtype: Precision of the limb's shifts (the model's).
          samples: The disc's emission_disc.RaySamples with slant sampling,
            else None.

        Returns:
          (disc, limb, over_vmax): disc (nphase, nlat, ncol, nlev) and limb,
          a list of (n_rows, width) in dtype, the shifts [pixels] of ln kappa,
          positive where the gas moves toward the observer; and the int32
          count of speeds above vmax among the real disc cells and the limb
          cells with weight (their shifts read past the padded edge).
        """
        winds = tuple(jnp.asarray(w, jnp.float64) for w in winds)
        disc = self._disc_speed(winds, altitude, r_planet, samples)
        limb = [
            self._crossing_speed(winds, altitude, r_planet, layout, phase)
            for layout, phase in zip(layouts, self._phases)
        ]
        vmax = self.settings.vmax
        over = jnp.sum((jnp.abs(disc) > vmax) & self._real[:, None, :, None],
                       dtype=jnp.int32)
        for speed, layout in zip(limb, layouts):
            over += jnp.sum((jnp.abs(speed) > vmax) & (layout.wts > 0),
                            dtype=jnp.int32)
        pixels = retrieval_doppler.pixel_shift
        return (pixels(disc, self.dlnlam),
                [pixels(v, self.dlnlam).astype(dtype) for v in limb], over)

    def disc_blend(self, shift):
        """Splits the disc's shifts into a pixel and the next pixel's weight.

        The forward disc interpolates between the two table pixels linearly
        in wavelength (lookup_kappa), not in pixels as the limb does, so the
        fraction of a pixel is converted to the wavelength's.

        Args:
          shift: Shifts [pixels], any shape.

        Returns:
          (pixel, weight): the int32 floor of the shift, and the weight of
          pixel + 1 in the cell's ln kappa (pixel has the rest).
        """
        pixel, fraction = split_shift(shift)
        return pixel, (jnp.expm1(fraction * self.dlnlam) /
                       np.expm1(self.dlnlam))

    def read_disc_rows(self, ln_kappa, shift, n):
        """Reads each cell's ln kappa at its own shift, as the forward disc.

        Args:
          ln_kappa: (nlat, ncol, nlev, n + 2 pad) ln kappa of a wavelength
            batch, padded.
          shift: (nlat, ncol, nlev) shifts [pixels].
          n: Wavelengths in the batch.

        Returns:
          (nlat, ncol, nlev, n) ln kappa.
        """
        pixel, weight = self.disc_blend(shift.reshape(-1))
        rows = ln_kappa.reshape(-1, n + 2 * self.pad)
        shifted = fast_transit.doppler_rows(rows, pixel, weight, self.pad, n)
        return shifted.reshape(shift.shape + (n,))

    def _disc_speed(self, winds, altitude, r_planet, samples):
        """(nphase, nlat, ncol, nlev) speeds [m/s] of the visible columns'
        cells: with samples the winds where each ray crosses a level,
        projected at the ray's angles there, else the column's own winds at
        its base angles."""
        if samples is None:
            vel_ew, vel_ns = (jnp.moveaxis(w[:, self._visible], 1, 0)
                              for w in winds)
            angles = self._angles
        else:
            vel_ew, vel_ns = (samples(w) for w in winds)
            angles = (samples.phi_deg, samples.theta_deg)
        speed = doppler_lib.line_of_sight_velocity(
            vel_ew, vel_ns, *angles, altitude, r_planet,
            self.settings.rotation_period_days, self.settings.wind,
            self.settings.rotation)
        return jnp.broadcast_to(speed, vel_ew.shape)

    def _crossing_speed(self, winds, altitude, r_planet, layout, phase):
        """(n_rows, width) speeds [m/s] of one phase's crossing cells, each
        projected at its crossing's longitude."""
        row, pair = jnp.divmod(layout.idx, self._nlon * altitude.size)
        vel_ew, vel_ns = (w.reshape(-1)[layout.idx] for w in winds)
        speed = fast_transit.los_velocity(
            vel_ew, vel_ns, layout.longitude[:, None], self._lat[row],
            altitude[pair % altitude.size], r_planet,
            self.settings.rotation_period_days, phase, 'obs',
            self.settings.wind, self.settings.rotation)
        return jnp.broadcast_to(speed, layout.idx.shape)
