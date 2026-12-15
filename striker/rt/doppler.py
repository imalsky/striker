"""Line-of-sight Doppler shift for the radiative-transfer geometries.

Replaces the v_los / delta_lam computation inlined in
rt_transmission_doppler.c and rt_emission_2stream_multiphase.c.

More in docs/method_transmission.rst.
"""
import jax.numpy as jnp
import numpy as np

from striker.utils import checks
from striker.utils import constants
from striker.utils import log

_logger = log.get_logger(__name__)

SECONDS_PER_DAY = 86400.0
# Line-of-sight speeds at or above this fraction of c are rejected: the
# shifts are first order in v / c, and no planet's winds or rotation come
# close.
MAX_SPEED_FRACTION = 0.01
# Line-of-sight speeds above this [m/s] get a warning (unit hint).
PLAUSIBLE_SPEED = 20e3
# Rotation periods above this [days] get a warning (not in days?).
PLAUSIBLE_PERIOD_DAYS = 1000.0


def _as_scalar(name, value, hint):
    """Returns value as a float, or raises ValueError unless it is a single
    real number (not a bool, string or array)."""
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.ndim(
            value) != 0 or np.iscomplexobj(value):
        raise ValueError(f'{name} must be a single number {hint}, not '
                         f'{value!r}')
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{name} must be a single number {hint}, not '
                         f'{value!r}') from err


def check_rotation_period(p_rot_days):
    """Checks a rotation period [days].

    Args:
      p_rot_days: Rotation period [days].

    Returns:
      The period as a float.

    Raises:
      ValueError: If it is not a single finite positive number (bools,
        strings and arrays are rejected).
    """
    p_rot_days = _as_scalar('rotation_period_days', p_rot_days, '[days]')
    if not np.isfinite(p_rot_days) or p_rot_days <= 0:
        raise ValueError('rotation_period_days must be a finite, positive '
                         f'number of days, not {p_rot_days!r}')
    if p_rot_days > PLAUSIBLE_PERIOD_DAYS:
        log.warn_once(
            _logger, 'rotation_period_days=%g: a rotation period of more than '
            '%g days; is it in days (not hours or seconds)?', p_rot_days,
            PLAUSIBLE_PERIOD_DAYS,
            key=('long rotation period', log.magnitude(p_rot_days)))
    return p_rot_days


def rotation_period_from_omega(omega):
    """Returns the rotation period [days] of a rotation rate, checked.

    Args:
      omega: Rotation rate [rad/s] (e.g. atmosphere.meta['omega']).

    Returns:
      2 pi / omega, in days.

    Raises:
      ValueError: If omega is not a single finite positive number.
    """
    omega = _as_scalar('the rotation rate omega (atmosphere.meta["omega"])',
                       omega, '[rad/s]')
    if not np.isfinite(omega) or omega <= 0:
        raise ValueError('the rotation rate omega (atmosphere.meta["omega"]) '
                         f'must be a finite, positive number [rad/s], not '
                         f'{omega!r}; or pass rotation_period_days')
    checks.warn_if_omega_implausible(omega)
    return 2 * np.pi / omega / SECONDS_PER_DAY


def resolve_rotation_period(rotation_period_days, meta, needed):
    """Returns the rotation period of a spectrum call, checked.

    Args:
      rotation_period_days: The period given [days], or None.
      meta: The atmosphere's meta dict (its 'omega' [rad/s] is the default).
      needed: Whether the call needs a period (Doppler with rotation).

    Returns:
      rotation_period_days if given; else, when needed, the period of
      meta['omega']; else None.

    Raises:
      ValueError: If the given period, or meta['omega'], is not a finite
        positive number, or a needed period is missing.
    """
    if rotation_period_days is not None:
        return check_rotation_period(rotation_period_days)
    if not needed:
        return None
    omega = meta.get('omega')
    if omega is None:
        raise ValueError(
            'doppler with rotation needs rotation_period_days [days], or an '
            "atmosphere whose meta['omega'] holds the rotation rate [rad/s] "
            '(gcm.read_rm sets it); or pass rotation=False')
    return rotation_period_from_omega(omega)


def check_line_of_sight_speed(v_max, warn=True):
    """Checks the largest line-of-sight speed of a Doppler calculation.

    Args:
      v_max: The largest abs(line-of-sight velocity) [m/s] (or a bound on
        it).
      warn: Also log a warning (once) above PLAUSIBLE_SPEED.

    Raises:
      ValueError: If v_max is not finite, or is at least MAX_SPEED_FRACTION
        of the speed of light.
    """
    v_max = float(v_max)
    if not np.isfinite(v_max) or v_max >= MAX_SPEED_FRACTION * constants.C:
        raise ValueError(
            f'line-of-sight speeds reach {v_max:.3g} m/s, at least '
            f'{MAX_SPEED_FRACTION:g} c: check that the winds are in m/s and '
            'the rotation is right (rotation_period_days in days, '
            'meta["omega"] in rad/s)')
    if warn and v_max > PLAUSIBLE_SPEED:
        log.warn_once(
            _logger, 'line-of-sight speeds reach %.0f m/s (winds plus '
            'rotation); are the winds in m/s and the rotation period in '
            'days?', v_max, key=('fast line-of-sight speeds',
                                 log.magnitude(v_max, 2.0)))


def angular_rotation_rate(p_rot_days):
    """Returns the planetary angular rotation rate omega.

    Args:
      p_rot_days: Rotation period [days].

    Returns:
      Angular rotation rate omega [rad/s].
    """
    return 2.0 * jnp.pi / (p_rot_days * SECONDS_PER_DAY)


def line_of_sight_velocity(u_vel,
                           v_vel,
                           phi,
                           lat,
                           alt,
                           r_planet,
                           p_rot_days,
                           wind=True,
                           rotation=True):
    """Computes the line-of-sight velocity.

    Follows the v_los formula in rt_transmission_doppler.c /
    rt_emission_2stream_multiphase.c:

        v_los = u_vel*sin(phi) + v_vel*cos(phi)*sin(lat)       [wind]
              + omega*(r_planet + alt)*sin(phi)*cos(lat)       [rotation]

    The wind/rotation flags select which term(s) contribute; a term that is
    off costs nothing (its inputs are not touched).

    Args:
      u_vel: East-west wind velocity [m/s] (atmos.vel_ew), already sampled
        at the relevant grid point.
      v_vel: North-south wind velocity [m/s] (atmos.vel_ns), already
        sampled at the relevant grid point.
      phi: Viewing/limb angle [degrees].
      lat: Latitude [degrees].
      alt: Altitude [m] above r_planet.
      r_planet: Planet radius [m].
      p_rot_days: Rotation period [days].
      wind: Whether to include the wind term.
      rotation: Whether to include the rotation term.

    Returns:
      Line-of-sight velocity [m/s], broadcast over the inputs (or the
      scalar 0.0 if both terms are off).
    """
    phi_rad = jnp.radians(phi)
    lat_rad = jnp.radians(lat)

    v_los = 0.0
    if wind:
        v_los = v_los + u_vel * jnp.sin(phi_rad) + v_vel * jnp.cos(
            phi_rad) * jnp.sin(lat_rad)
    if rotation:
        omega = angular_rotation_rate(p_rot_days)
        v_los = v_los + omega * (r_planet +
                                 alt) * jnp.sin(phi_rad) * jnp.cos(lat_rad)
    return v_los


def doppler_shift_wavelength(wavelength, v_los):
    """Returns the rest-frame wavelength seen at an observed wavelength.

    Non-relativistic: lambda_rest = lambda_obs * (1 + v_los / c). With this
    module's sign convention (v_los > 0 toward the observer, a blueshift),
    gas observed at lambda_obs absorbs and emits at this longer rest
    wavelength, where its opacity is read.

    Args:
      wavelength: Observed wavelength (any length unit).
      v_los: Line-of-sight velocity [m/s], > 0 toward the observer.

    Returns:
      The rest-frame wavelength, in the same unit as `wavelength`.
    """
    return wavelength * (1.0 + v_los / constants.C)


def pixel_shift(speed, dlnlam):
    """Returns the shift of the opacity, in pixels, of gas moving at speed.

    Gas moving at a line-of-sight speed v is read at lambda (1 + v / c), a
    step of ln(1 + v / c) in ln lambda.

    Args:
      speed: Line-of-sight speeds [m/s], any shape, positive toward the
        observer.
      dlnlam: The wavelength grid's ln-uniform step.

    Returns:
      Shifts [pixels], the shape of speed.
    """
    return jnp.log1p(speed / constants.C_M_S) / dlnlam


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


def wavelength_weight(fraction, dlnlam):
    """Returns the next pixel's weight in a lookup linear in wavelength.

    opacity.lookup.lookup_kappa interpolates between two table pixels
    linearly in wavelength, not in pixels: on an ln-uniform grid a point a
    fraction of a pixel past a node lies expm1(fraction dlnlam) /
    expm1(dlnlam) of the way to the next node.

    Args:
      fraction: Fractions of a pixel in [0, 1), any shape.
      dlnlam: The wavelength grid's ln-uniform step.

    Returns:
      The weight of the next pixel, the shape of fraction (the pixel itself
      has the rest).
    """
    return jnp.expm1(fraction * dlnlam) / np.expm1(dlnlam)
