"""Doppler shifts of Emission3D: the line-of-sight speed of every cell it reads.

DopplerShifts turns a call's winds and the planet's rotation into pixel shifts
of the opacity, for the disc's visible columns and for the limb's crossing
cells. The speeds are the forward code's: rt.doppler.line_of_sight_velocity on
the disc (as spectra.emission with slant_sampling=False) and rt.fast_transit.
los_velocity on the limb (as Transit3D.limb_emission). The lookups read ln
kappa at its own shift from a table padded by fast_transit.doppler_pad, as
Transmission3D does. See docs/retrievals.rst.
"""
import jax.numpy as jnp
import numpy as np

from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit, flux
from striker.utils import constants

__all__ = ['DopplerShifts', 'check_settings', 'crossing_longitudes',
           'split_shift']

_MODES = ('off', 'exact')


def check_settings(doppler, wavelength_um):
    """Checks that Emission3D can apply a DopplerSettings on a wavelength grid.

    Args:
      doppler: A DopplerSettings.
      wavelength_um: (nw,) wavelengths [um].

    Raises:
      ValueError: If the mode is not 'off' or 'exact', or with 'exact' the
        grid has fewer than 2 wavelengths or is not ln-uniform (a shift is a
        whole number of pixels plus a fraction only on such a grid).
    """
    if doppler.mode not in _MODES:
        raise ValueError(
            f'doppler mode {doppler.mode!r} is not implemented in Emission3D '
            "yet: use 'exact' (each phase shifted at its own velocities) or "
            "'off'")
    if doppler.mode == 'off':
        return
    deviation = fast_transit.ln_uniform_deviation(wavelength_um)
    if (np.size(wavelength_um) < 2 or
            deviation > fast_transit.LN_UNIFORM_TOLERANCE):
        raise ValueError(
            'Doppler shifts need an ln-uniform wavelength grid with at least '
            f'2 values: this one has {np.size(wavelength_um)} and deviates by '
            f'{deviation:.2g} pixels (limit '
            f'{fast_transit.LN_UNIFORM_TOLERANCE:g}); resample the table '
            '(opacity.OpacityTable.to_ln_uniform)')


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
        self.dlnlam = float(np.diff(np.log(wavelength_um)).mean())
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

    def shifts(self, winds, altitude, r_planet, layouts, dtype):
        """Computes the pixel shift of every disc and limb cell of a call.

        Args:
          winds: (vel_ew, vel_ns), each (nlat, nlon, nlev) [m/s].
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].
          layouts: One entry per phase, with the limb's crossings: idx
            (n_rows, width) flat indices into the cells, wts (n_rows,
            width) and longitude (n_rows,) [deg].
          dtype: Precision of the limb's shifts (the model's).

        Returns:
          (disc, limb, over_vmax): disc (nphase, nlat, ncol, nlev) and limb,
          a list of (n_rows, width) in dtype, the shifts [pixels] of ln kappa,
          positive where the gas moves toward the observer; and the int32
          count of speeds above vmax among the real disc cells and the limb
          cells with weight (their shifts read past the padded edge).
        """
        winds = tuple(jnp.asarray(w, jnp.float64) for w in winds)
        disc = self._disc_speed(winds, altitude, r_planet)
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
        return (self._pixels(disc),
                [self._pixels(v).astype(dtype) for v in limb], over)

    def read_disc_rows(self, ln_kappa, shift, n):
        """Reads each cell's ln kappa at its own shift, as the forward disc.

        The forward disc interpolates between the two table pixels linearly
        in wavelength (lookup_kappa), not in pixels as the limb does, so the
        fraction of a pixel is converted to the wavelength's.

        Args:
          ln_kappa: (nlat, ncol, nlev, n + 2 pad) ln kappa of a wavelength
            batch, padded.
          shift: (nlat, ncol, nlev) shifts [pixels].
          n: Wavelengths in the batch.

        Returns:
          (nlat, ncol, nlev, n) ln kappa.
        """
        pixel, fraction = split_shift(shift.reshape(-1))
        weight = jnp.expm1(fraction * self.dlnlam) / np.expm1(self.dlnlam)
        rows = ln_kappa.reshape(-1, n + 2 * self.pad)
        shifted = fast_transit.doppler_rows(rows, pixel, weight, self.pad, n)
        return shifted.reshape(shift.shape + (n,))

    def _pixels(self, speed):
        """Shift [pixels] of the opacity of gas moving at speed [m/s]: it
        sees kappa(lambda (1 + v / c)), a step of ln(1 + v / c) in ln
        lambda."""
        return jnp.log1p(speed / constants.C_M_S) / self.dlnlam

    def _disc_speed(self, winds, altitude, r_planet):
        """(nphase, nlat, ncol, nlev) speeds [m/s] of the visible columns'
        cells."""
        vel_ew, vel_ns = (jnp.moveaxis(w[:, self._visible], 1, 0)
                          for w in winds)
        speed = doppler_lib.line_of_sight_velocity(
            vel_ew, vel_ns, *self._angles, altitude, r_planet,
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
