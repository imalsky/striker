"""One sample's atmosphere on common altitude levels, and its construction.

AtmosphereState is what the retrieval models take, and check_state is how they
check one. on_altitude_levels puts columns given on pressure levels onto
common altitude levels by hydrostatic balance. Units: SI (K, Pa, m, m/s, kg);
mean molecular weight in amu. See docs/retrievals.rst.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from striker.atmosphere import gcm
from striker.rt import fast_transit
from striker.utils import constants

__all__ = [
    'AtmosphereState', 'from_atmosphere', 'native_altitudes',
    'on_altitude_levels', 'level_altitudes', 'floor_columns', 'check_state',
    'lookup_pressure'
]

# A column whose hydrostatic radius would pass 20 r_planet (1 / r <= 0.05 /
# r_planet: unbound gas) is capped there.
_INV_R_FLOOR = 0.05
# Relative slack when comparing a column's top with the cap: the cap goes
# through 1 / (1 / r) and loses a few ulp.
_FLOOR_RTOL = 1e-9
_FIELDS = ('temperature', 'pressure_pa', 'vel_ew', 'vel_ns', 'altitude',
           'r_planet')
# How far above altitude 0 [m] the bottom level may be and still count as 0:
# about 1e-8 of a planet radius, whose effect on a disc area (2 b / r_planet)
# is below float32 rounding.
_BOTTOM_TOLERANCE_M = 1.0


@dataclasses.dataclass(frozen=True, eq=False)
class AtmosphereState:
    """One sample's atmosphere on common altitude levels.

    A JAX pytree: it passes through jit, vmap and lax.map, and a batch of
    samples is a state whose fields have a leading sample axis. Nothing is
    checked here (the fields may be tracers); the models call check_state.

    Attributes:
      temperature: (nlat, nlon, nlev) temperature [K].
      pressure_pa: (nlat, nlon, nlev) pressure [Pa].
      vel_ew: (nlat, nlon, nlev) eastward wind [m/s].
      vel_ns: (nlat, nlon, nlev) northward wind [m/s].
      altitude: (nlev,) level altitudes [m], strictly descending, last 0
        (Emission3D needs the 0; Transmission3D takes the last level as the
        bottom of the opaque core).
      r_planet: Scalar, the radius of altitude 0 [m].
    """
    temperature: jax.Array
    pressure_pa: jax.Array
    vel_ew: jax.Array
    vel_ns: jax.Array
    altitude: jax.Array
    r_planet: jax.Array

    def astype(self, dtype):
        """Casts the temperature, pressure and winds (those given) to dtype.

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
                if getattr(self, f) is not None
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
      ValueError: If atm.z is not finite and strictly descending to 0, or a
        field's shape is not (nlat, nlon, len(atm.z)).
    """
    z = np.asarray(atm.z, float)
    if (z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z)) or
            z[-1] != 0.0 or np.any(np.diff(z) >= 0.0)):
        raise ValueError('atm.z must descend to 0 [m]: finite, strictly '
                         'descending, at least 2 levels, last value 0; not '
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


def _is_traced(x):
    """Whether x is, or (as a list or tuple) contains, a tracer."""
    return any(isinstance(leaf, jax.core.Tracer)
               for leaf in jax.tree_util.tree_leaves(x))


def _check_altitude(altitude, bottom_at_zero):
    """Raises ValueError unless a concrete altitude is finite and strictly
    descending (and, with bottom_at_zero, ends at 0). Traced altitudes are
    not checked: their values are unknown."""
    if _is_traced(altitude):
        return
    z = np.asarray(altitude, float)
    bad = np.nonzero(~np.isfinite(z))[0]
    if bad.size:
        raise ValueError(f'state.altitude [m] must be finite; level {bad[0]} '
                         f'is {z[bad[0]]}')
    up = np.nonzero(np.diff(z) >= 0.0)[0]
    if up.size:
        k = up[0] + 1
        raise ValueError(
            'state.altitude [m] must be strictly descending (top level '
            f'first, as level_altitudes gives it): level {k} ({z[k]:.6g}) is '
            f'not below level {k - 1} ({z[k - 1]:.6g})')
    if bottom_at_zero and abs(z[-1]) > _BOTTOM_TOLERANCE_M:
        raise ValueError(
            f'state.altitude [m] must end at 0, not {z[-1]:.6g}: Emission3D '
            'scales the disc by r_planet ** 2, so r_planet must be the '
            "bottom level's radius; shift the altitudes and r_planet")


def _check_finite(name, x):
    """Raises ValueError unless a concrete field is finite, naming the first
    bad cell. Traced fields are not checked: their values are unknown."""
    if _is_traced(x):
        return
    v = np.asarray(x)
    bad = np.argwhere(np.logical_not(np.isfinite(v)))
    if bad.size:
        cell = tuple(int(i) for i in bad[0])
        raise ValueError(f'state.{name} must be finite; cell (lat, lon, '
                         f'level) {cell} is {v[cell]}')


def check_state(state, shape, with_winds, bottom_at_zero=False):
    """Raises ValueError unless a state fits a model.

    The shapes are static, so they are checked under jit and vmap too. The
    values of the altitude, temperature and pressure are checked only when
    they are concrete arrays: a traced one cannot be read, so build the
    levels with level_altitudes, or check them where you make them.

    Args:
      state: An AtmosphereState.
      shape: (nlat, nlon, n_levels) of the model.
      with_winds: Whether vel_ew and vel_ns are read (with Doppler shifts).
      bottom_at_zero: Whether the last level must be altitude 0.

    Raises:
      ValueError: If a field has another shape, r_planet is not a scalar, a
        concrete temperature or pressure is not finite, or a concrete
        altitude is not finite and strictly descending (or, with
        bottom_at_zero, does not end at 0 within 1 m).
    """
    shape = tuple(shape)
    # A list of scalars (traced ones too) is an array here.
    state = AtmosphereState(*(x if x is None or hasattr(x, 'shape') else
                              jnp.asarray(x)
                              for x in (getattr(state, f) for f in _FIELDS)))
    if with_winds and (state.vel_ew is None or state.vel_ns is None):
        raise ValueError(
            'Doppler shifts need the winds: state.vel_ew and state.vel_ns '
            '[m/s], each (nlat, nlon, n_levels), are None; give them, or '
            "build the model with DopplerSettings(mode='off')")
    for name in ('temperature', 'pressure_pa') + (('vel_ew', 'vel_ns')
                                                  if with_winds else ()):
        got = jnp.shape(getattr(state, name))
        if got != shape:
            raise ValueError(f'state.{name} has shape {got}; this model '
                             f'needs (nlat, nlon, n_levels) = {shape}')
    if jnp.shape(state.altitude) != (shape[2],):
        raise ValueError(f'state.altitude has shape '
                         f'{jnp.shape(state.altitude)}; this model needs '
                         f'({shape[2]},)')
    if jnp.shape(state.r_planet) != ():
        raise ValueError(f'state.r_planet has shape '
                         f'{jnp.shape(state.r_planet)}; it must be a scalar '
                         '[m]')
    _check_finite('temperature', state.temperature)
    _check_finite('pressure_pa', state.pressure_pa)
    _check_altitude(state.altitude, bottom_at_zero)


def lookup_pressure(pressure_pa, dtype):
    """Casts pressures to the lookup's dtype and floors them.

    A column cooled far below an opacity table reaches 1e-43 Pa, which is 0
    in float32, and log(0) has no gradient: the floor (fast_transit.P_FLOOR)
    keeps it finite, where kappa is negligible anyway.

    Args:
      pressure_pa: Pressures [Pa].
      dtype: The model's precision (the provider's dtype).

    Returns:
      The pressures [Pa] in dtype, at least P_FLOOR.
    """
    return jnp.maximum(jnp.asarray(pressure_pa, dtype), fast_transit.P_FLOOR)


def _check_native_pressures(pressure_pa):
    """Raises ValueError unless the native pressures are at least 2, finite,
    positive and strictly descending (deepest level first). Traced pressures
    are not checked: their values are unknown."""
    if _is_traced(pressure_pa):
        return
    p = np.asarray(pressure_pa, float)
    if p.ndim == 1 and not (p.size >= 2 and np.all(np.isfinite(p)) and
                            np.all(p > 0.0) and np.all(np.diff(p) < 0.0)):
        raise ValueError(
            'pressure_pa must have at least 2 levels, be finite, positive '
            'and strictly descending [Pa] (deepest level first, '
            'pressure_pa[0] at r_planet): pass the deepest level first, e.g. '
            f'pressure_pa[::-1]; got {p}')


def _check_native_inputs(temperature, r_planet, mass, mu_amu):
    """Raises ValueError unless each concrete temperature, radius, mass and
    mean molecular weight is finite and positive, naming the first bad value.
    Traced inputs are not checked: their values are unknown."""
    for name, unit, x in (('temperature', 'K', temperature),
                          ('r_planet', 'm', r_planet), ('mass', 'kg', mass),
                          ('mu_amu', 'amu', mu_amu)):
        if _is_traced(x):
            continue
        v = np.atleast_1d(np.asarray(x, float))
        bad = np.argwhere(np.logical_not(np.isfinite(v) & (v > 0.0)))
        if bad.size:
            cell = tuple(int(i) for i in bad[0])
            raise ValueError(
                f'{name} [{unit}] must be finite and positive, not '
                f'{v[cell]} (at index {cell} of {v.shape}): pass a physical '
                'value')


def _top_first(temperature, pressure_pa, mu_amu):
    """Checks native columns and orders them top first, in float64.

    Returns:
      (T (..., nP), P (nP,), mu (..., nP)), top level first.

    Raises:
      ValueError: If pressure_pa is not 1-D with temperature's last length,
        or (when not traced) not strictly descending.
    """
    _check_native_pressures(pressure_pa)
    temperature = jnp.asarray(temperature, jnp.float64)
    pressure_pa = jnp.asarray(pressure_pa, jnp.float64)
    if pressure_pa.ndim != 1 or pressure_pa.shape[-1] != temperature.shape[-1]:
        raise ValueError(
            f'pressure_pa must be (nP,) matching the last axis of '
            f'temperature; got {pressure_pa.shape} and {temperature.shape}')
    mu = jnp.broadcast_to(jnp.asarray(mu_amu, jnp.float64), temperature.shape)
    return temperature[..., ::-1], pressure_pa[::-1], mu[..., ::-1]


def _altitudes_top_first(temperature, pressure_pa, mu, r_planet, mass):
    """Hydrostatic altitudes of top-first columns [m], decreasing along the
    last axis, with the radius capped as floor_columns counts."""
    mu_layer = 0.5 * (mu[..., 1:] + mu[..., :-1])
    z, _ = gcm.hydrostatic_columns(
        temperature,
        pressure_pa,
        float(constants.K_B) / (mu_layer * float(constants.AMU)),
        mass=mass,
        r_ref=r_planet,
        inv_radius_floor=_INV_R_FLOOR / r_planet)
    return z


def native_altitudes(temperature, pressure_pa, r_planet, mass, mu_amu):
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
      mass: Planet mass [kg].
      mu_amu: Mean molecular weight [amu], a scalar or (..., nP) per level.

    Returns:
      (..., nP) altitudes [m] in float64, increasing along the last axis.

    Raises:
      ValueError: If pressure_pa is not 1-D with temperature's last length,
        or (when not traced) has fewer than 2 levels or is not finite,
        positive and strictly descending, or mu_amu does not broadcast to
        temperature, or (when not traced) a temperature, r_planet, mass or
        mu_amu is not finite and positive.
    """
    _check_native_inputs(temperature, r_planet, mass, mu_amu)
    t, p, mu = _top_first(temperature, pressure_pa, mu_amu)
    r_planet = jnp.asarray(r_planet, jnp.float64)
    return _altitudes_top_first(t, p, mu, r_planet, mass)[..., ::-1]


def on_altitude_levels(temperature, pressure_pa, altitude, r_planet, mass,
                       mu_amu):
    """Puts columns on common altitude levels by hydrostatic balance.

    The native levels' altitudes are native_altitudes' (choose the levels
    from them with level_altitudes). T and ln P are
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
      mass: Planet mass [kg].
      mu_amu: Mean molecular weight [amu], a scalar or (..., nP) per level.

    Returns:
      (T (..., nlev) [K], P (..., nlev) [Pa]): the columns on the levels, in
      the precision of temperature and pressure_pa.

    Raises:
      ValueError: If temperature or pressure_pa is not floating point, or
        pressure_pa is not 1-D with temperature's last length, or (when not
        traced) has fewer than 2 levels or is not finite, positive and
        strictly descending, or mu_amu does not broadcast to temperature, or
        (when not traced) a level is below altitude 0, under the native data,
        where it would get the deepest native level's T and P, or (when not
        traced) a temperature, r_planet, mass or mu_amu is not finite and
        positive.
    """
    dtype = jnp.result_type(jnp.asarray(temperature),
                            jnp.asarray(pressure_pa))
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError('temperature and pressure_pa must be floating point'
                         f', not {dtype}')
    if not _is_traced(altitude):
        lowest = float(np.min(np.asarray(altitude)))
        if lowest < -_BOTTOM_TOLERANCE_M:
            raise ValueError(
                f'altitude goes down to {lowest:.6g} m, below 0 (pressure_pa'
                "[0]'s level): the native data have nothing there. Choose "
                'levels at or above 0 (level_altitudes does)')
    _check_native_inputs(temperature, r_planet, mass, mu_amu)
    t, p, mu = _top_first(temperature, pressure_pa, mu_amu)
    r_planet = jnp.asarray(r_planet, jnp.float64)
    z = _altitudes_top_first(t, p, mu, r_planet, mass)
    p_out, t_out = gcm.columns_on_levels(
        z,
        jnp.broadcast_to(jnp.log(p), t.shape),
        jnp.asarray(altitude, jnp.float64),
        t,
        gas_constant=float(constants.K_B) / (mu[..., :1] *
                                             float(constants.AMU)),
        mass=mass,
        r_ref=r_planet)
    return t_out.astype(dtype), p_out.astype(dtype)


def level_altitudes(z_native, r_planet, zmax_ratio, n_levels):
    """Chooses evenly spaced levels up to the highest column top.

    The top is the highest native column top, but at most zmax_ratio *
    r_planet (the largest the model's pair superset covers).

    Args:
      z_native: (..., nP) native altitudes [m] from native_altitudes.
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
    r_planet = jnp.asarray(r_planet, jnp.float64)
    z_top = jnp.minimum(jnp.max(z_native[..., -1]), zmax_ratio * r_planet)
    return z_top * jnp.linspace(1.0, 0.0, n_levels)


def floor_columns(z_native, r_planet):
    """Counts the columns whose top hit the hydrostatic cap (20 r_planet).

    Such a column has no bound atmosphere at its top: the hydrostatic
    integral ran out of gravity. Check it beside native_altitudes, which
    cannot raise inside jitted code.

    Args:
      z_native: (..., nP) native altitudes [m] from native_altitudes.
      r_planet: Radius of altitude 0 [m].

    Returns:
      int32 count of columns at the cap.
    """
    # float64, as native_altitudes' cap: a float32 radius would round the two
    # caps differently by more than _FLOOR_RTOL.
    cap = (1.0 / _INV_R_FLOOR - 1.0) * jnp.asarray(r_planet, jnp.float64)
    return jnp.sum(z_native[..., -1] >= cap * (1.0 - _FLOOR_RTOL),
                   dtype=jnp.int32)
