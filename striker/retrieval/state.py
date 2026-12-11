"""One sample's atmosphere on common altitude levels, and its construction.

AtmosphereState is what the retrieval models take. on_altitude_levels puts
columns given on pressure levels onto common altitude levels by hydrostatic
balance. Units: SI (K, Pa, m, m/s, kg); mean molecular weight in amu.
See docs/retrievals.rst.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from striker.atmosphere import gcm
from striker.utils import constants

__all__ = [
    'AtmosphereState', 'from_atmosphere', 'native_altitudes',
    'on_altitude_levels', 'level_altitudes', 'floor_columns'
]

# A column whose hydrostatic radius would pass 20 r_planet (1 / r <= 0.05 /
# r_planet: unbound gas) is capped there.
_INV_R_FLOOR = 0.05
# Relative slack when comparing a column's top with the cap: the cap goes
# through 1 / (1 / r) and loses a few ulp.
_FLOOR_RTOL = 1e-9
_FIELDS = ('temperature', 'pressure_pa', 'vel_ew', 'vel_ns', 'altitude',
           'r_planet')


@dataclasses.dataclass(frozen=True, eq=False)
class AtmosphereState:
    """One sample's atmosphere on common altitude levels.

    A JAX pytree: it passes through jit, vmap and lax.map, and a batch of
    samples is a state whose fields have a leading sample axis. Nothing is
    checked here (the fields may be tracers); the models check shapes.

    Attributes:
      temperature: (nlat, nlon, nlev) temperature [K].
      pressure_pa: (nlat, nlon, nlev) pressure [Pa].
      vel_ew: (nlat, nlon, nlev) eastward wind [m/s].
      vel_ns: (nlat, nlon, nlev) northward wind [m/s].
      altitude: (nlev,) level altitudes [m], descending, last 0.
      r_planet: Scalar, the radius of altitude 0 [m].
    """
    temperature: jax.Array
    pressure_pa: jax.Array
    vel_ew: jax.Array
    vel_ns: jax.Array
    altitude: jax.Array
    r_planet: jax.Array

    def astype(self, dtype):
        """Casts the temperature, pressure and winds to dtype.

        This is the one place a state changes precision. altitude and
        r_planet are left alone: the path weights are built from them in
        float64 and lose digits in float32 (a chord's s^2 = r^2 - a^2 is a
        difference of nearly equal numbers).

        Args:
          dtype: A floating dtype, e.g. np.float32.

        Returns:
          A new AtmosphereState.
        """
        return dataclasses.replace(
            self, **{
                f: jnp.asarray(getattr(self, f), dtype)
                for f in _FIELDS[:4]
            })


jax.tree_util.register_pytree_node(
    AtmosphereState,
    lambda s: (tuple(getattr(s, f) for f in _FIELDS), None),
    lambda _, children: AtmosphereState(*children))


def from_atmosphere(atm, r_planet):
    """Builds a state from a gcm.Atmosphere.

    Args:
      atm: A striker.gcm.Atmosphere (z, pressure [Pa], temperature,
        vel_ew, vel_ns on one altitude grid).
      r_planet: Radius of altitude 0 [m].

    Returns:
      The AtmosphereState, in float64.

    Raises:
      ValueError: If atm.z does not descend to 0, or a field's shape is not
        (nlat, nlon, len(atm.z)).
    """
    z = np.asarray(atm.z, float)
    if z.ndim != 1 or z[-1] != 0.0 or np.any(np.diff(z) >= 0.0):
        raise ValueError('atm.z must descend to 0 [m] (last value 0), not '
                         f'{z}')
    shape = np.shape(atm.pressure)
    for name in ('temperature', 'vel_ew', 'vel_ns'):
        if np.shape(getattr(atm, name)) != shape or shape[-1] != z.size:
            raise ValueError(
                f'atm.{name} has shape {np.shape(getattr(atm, name))}; '
                f'atm.pressure has {shape}; both must be (nlat, nlon, '
                f'{z.size}) to match atm.z')
    return AtmosphereState(*(jnp.asarray(x, float) for x in (
        atm.temperature, atm.pressure, atm.vel_ew, atm.vel_ns, z, r_planet)))


def _top_first(temperature, pressure_pa, mu_amu):
    """Checks native columns and orders them top first, in float64.

    Returns:
      (T (..., nP), P (nP,), mu (..., nP)), top level first.

    Raises:
      ValueError: If pressure_pa is not 1-D with temperature's last length.
    """
    temperature = jnp.asarray(temperature, jnp.float64)
    pressure_pa = jnp.asarray(pressure_pa, jnp.float64)
    if pressure_pa.ndim != 1 or pressure_pa.shape[-1] != temperature.shape[-1]:
        raise ValueError(
            f'pressure_pa must be (nP,) matching the last axis of '
            f'temperature; got {pressure_pa.shape} and {temperature.shape}')
    mu = jnp.broadcast_to(jnp.asarray(mu_amu, jnp.float64), temperature.shape)
    return temperature[..., ::-1], pressure_pa[::-1], mu[..., ::-1]


def _altitudes_top_first(temperature, pressure_pa, mu, r_planet, mass_kg):
    """Hydrostatic altitudes of top-first columns [m], decreasing along the
    last axis, with the radius capped as floor_columns counts."""
    mu_layer = 0.5 * (mu[..., 1:] + mu[..., :-1])
    z, _ = gcm.hydrostatic_columns(
        temperature,
        pressure_pa,
        float(constants.K_B) / (mu_layer * float(constants.AMU)),
        mass=mass_kg,
        r_ref=r_planet,
        inv_radius_floor=_INV_R_FLOOR / r_planet)
    return z


def native_altitudes(temperature, pressure_pa, r_planet, mass_kg, mu_amu):
    """Computes the altitudes of the native levels by hydrostatic balance.

    Per column, gravity G M / r^2 and the layer means of T and mu give 1 /
    r_i+1 = 1 / r_i - k T ln(P_i / P_i+1) / (mu m_u G M), from r_planet at
    the deepest level (:func:`striker.atmosphere.gcm.hydrostatic_columns`).
    The radius is capped at 20 r_planet; floor_columns counts the columns
    that reach the cap.

    Args:
      temperature: (..., nP) temperatures [K] on the native levels.
      pressure_pa: (nP,) native pressures [Pa], deepest first;
        pressure_pa[0] is at radius r_planet.
      r_planet: Radius of pressure_pa[0] [m].
      mass_kg: Planet mass [kg].
      mu_amu: Mean molecular weight [amu], a scalar or (..., nP) per level.

    Returns:
      (..., nP) altitudes [m] in float64, increasing along the last axis.

    Raises:
      ValueError: If pressure_pa is not 1-D with temperature's last length,
        or mu_amu does not broadcast to temperature.
    """
    t, p, mu = _top_first(temperature, pressure_pa, mu_amu)
    return _altitudes_top_first(t, p, mu, r_planet, mass_kg)[..., ::-1]


def on_altitude_levels(temperature, pressure_pa, altitude, r_planet, mass_kg,
                       mu_amu):
    """Puts columns on common altitude levels by hydrostatic balance.

    The native levels' altitudes are native_altitudes'. T and ln P are
    interpolated onto the levels (T linear in altitude, ln P linear in 1 / r,
    which is exact for an isothermal layer), and above each column's own top
    the column is isothermal at its top T and mu
    (:func:`striker.atmosphere.gcm.columns_on_levels`).

    Args:
      temperature: (..., nP) temperatures [K] on the native levels.
      pressure_pa: (nP,) native pressures [Pa], deepest first;
        pressure_pa[0] is at radius r_planet.
      altitude: (nlev,) altitudes [m] to put the columns on, descending.
      r_planet: Radius of pressure_pa[0] [m].
      mass_kg: Planet mass [kg].
      mu_amu: Mean molecular weight [amu], a scalar or (..., nP) per level.

    Returns:
      (T (..., nlev) [K], P (..., nlev) [Pa], z (..., nP) [m]): the columns
      on the levels, in the precision of temperature and pressure_pa, and the
      native levels' altitudes in float64 (increasing; native_altitudes).

    Raises:
      ValueError: If temperature or pressure_pa is not floating point, or
        pressure_pa is not 1-D with temperature's last length, or mu_amu
        does not broadcast to temperature.
    """
    dtype = jnp.result_type(temperature, pressure_pa)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError('temperature and pressure_pa must be floating point'
                         f', not {dtype}')
    t, p, mu = _top_first(temperature, pressure_pa, mu_amu)
    z = _altitudes_top_first(t, p, mu, r_planet, mass_kg)
    p_out, t_out = gcm.columns_on_levels(
        z,
        jnp.broadcast_to(jnp.log(p), t.shape),
        jnp.asarray(altitude, jnp.float64),
        t,
        gas_constant=float(constants.K_B) / (mu[..., :1] *
                                             float(constants.AMU)),
        mass=mass_kg,
        r_ref=r_planet)
    return t_out.astype(dtype), p_out.astype(dtype), z[..., ::-1]


def level_altitudes(z_native, r_planet, zmax_ratio, n_levels):
    """Chooses evenly spaced levels up to the highest column top.

    The top is the highest native column top, but at most zmax_ratio *
    r_planet (the largest the model's pair superset covers).

    Args:
      z_native: (..., nP) native altitudes [m] from on_altitude_levels.
      r_planet: Radius of altitude 0 [m].
      zmax_ratio: Largest z_top / r_planet.
      n_levels: Number of levels (a Python int, 2 or more).

    Returns:
      (n_levels,) altitudes [m], descending, from z_top to 0.

    Raises:
      ValueError: If n_levels is not an integer of at least 2.
    """
    if not isinstance(n_levels, (int, np.integer)) or n_levels < 2:
        raise ValueError(f'n_levels must be an integer >= 2, not {n_levels!r}')
    z_top = jnp.minimum(jnp.max(z_native[..., -1]), zmax_ratio * r_planet)
    return z_top * jnp.linspace(1.0, 0.0, n_levels)


def floor_columns(z_native, r_planet):
    """Counts the columns whose top hit the hydrostatic cap (20 r_planet).

    Such a column has no bound atmosphere at its top: the hydrostatic
    integral ran out of gravity. Check it beside on_altitude_levels, which
    cannot raise inside jitted code.

    Args:
      z_native: (..., nP) native altitudes [m] from on_altitude_levels.
      r_planet: Radius of altitude 0 [m].

    Returns:
      int32 count of columns at the cap.
    """
    cap = (1.0 / _INV_R_FLOOR - 1.0) * r_planet
    return jnp.sum(z_native[..., -1] >= cap * (1.0 - _FLOOR_RTOL),
                   dtype=jnp.int32)
