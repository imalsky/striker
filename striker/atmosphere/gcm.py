"""Atmospheres for striker.

An Atmosphere is the 3D state the spectra are computed through: latitude,
longitude, a uniform altitude grid, and pressure, temperature and winds on
it, plus any clouds.

read_rm(run_dir)
    An RM GCM run (fort.7 / fort.26 / fort.50, or fort.2600 / fort.5000),
    with its Roman & Rauscher condensate clouds if it has them
    (rm_clouds.py).
read_tp_table(table, ...)
    A plain lat / lon / P / T [/ u / v] table, in hydrostatic balance.
atm.with_temperature(T)
    A new temperature field, re-balanced hydrostatically.

read_rm follows the GCM post-processing (sigma levels, the GCM's own
constant-gravity hydrostatics from the surface, a uniform altitude grid,
everything below the lowest p_bottom_bar altitude dropped: 10 bar by
default), except that the whole planet is kept (no hemisphere mirroring), and
above a column's own top T is held at its top value and P continues
isothermally, so spectra are smooth functions of the GCM fields.

Conventions: latitude / longitude in degrees, longitude 0 = substellar point,
east limb at 90 deg at phase 0; altitude in m, descending (index 0 = top,
last = 0 at the bottom level); pressure in Pa; winds in m/s (vel_ew eastward,
vel_ns northward).
"""
import dataclasses
import os
import re

import jax
import jax.numpy as jnp
import numpy as np

from striker.atmosphere import clouds as clouds_lib
from striker.atmosphere import rm_clouds
from striker.utils import checks
from striker.utils import constants
from striker.utils import interp
from striker.utils import log
from striker.utils import paths

_logger = log.get_logger(__name__)

# Sanity bounds for read_tp_table's and Atmosphere.validate's messages.
PA_PER_BAR = constants.PA_PER_BAR
_MAX_PLAUSIBLE_P_BAR = 1e4  # larger: the pressures are probably in Pa
_T_PLAUSIBLE_K = (50.0, 2e4)
# Plausible planet parameters: outside these the readers log a warning with
# a unit hint.
_MU_MIN_AMU = 0.5  # fully ionised hydrogen; less is impossible
_MU_MAX_AMU = 100.0
_GRAVITY_PLAUSIBLE = (0.5, 500.0)  # m/s^2
_GAS_CONSTANT_PLAUSIBLE = (100.0, 2e4)  # J/kg/K
_RADIUS_PLAUSIBLE_M = (1e6, 1e9)
_MASS_PLAUSIBLE_KG = (1e23, 1e29)
# fort.50's dp = p_surf / surfp - 1: a fraction of a percent on the RM runs
# (0.2% on the tutorial); a file in percent reaches ~0.2.
_MAX_PLAUSIBLE_DP = 0.05
# Fewer altitude levels than this get a warning (the fuzz tests: 2-3 levels
# move the transit depth by ~3%).
_MIN_LEVELS = 10
# A table whose shallowest pressure is at least this [bar] and whose deepest
# is at least _PA_LIKE_DEEP_BAR looks like it is in Pa or mbar.
_PA_LIKE_SHALLOW_BAR = 0.9e-3
_PA_LIKE_DEEP_BAR = 1e3
# ... and one this deep, but shallower than that, could be in mbar.
_MBAR_LIKE_DEEP_BAR = 10.0
# Atmosphere.validate's hydrostatic check, on the implied scale factor
# R / g = -dz / (T_layer d ln P) [m/K]. On the tutorial RM runs (n_levels
# 20-120, with_temperature, p_bottom_bar=1) and read_tp_table round trips the
# median is within 0.6% of meta's R / g and the 1st-99th percentiles within
# a factor 2.5 of the median (g = GM / r^2 tables included), so these leave
# a wide margin.
_HYDROSTATIC_META_FACTOR = 1.5  # median vs meta['gas_constant'] / g
_HYDROSTATIC_SPREAD_FACTOR = 3.0  # 1st / 99th percentile vs the median
_SCALE_PLAUSIBLE_M_PER_K = (0.3, 3e4)  # R / g of any planet
# Validate's coverage warning: the largest longitude gap [deg].
_MAX_LON_GAP_DEG = 60.0
# check_substellar needs at least this east-west temperature contrast [K].
_MIN_LON_CONTRAST_K = 5.0
# Grids whose latitudes all lie within this [deg] of the equator get a
# warning (the spectra stretch the outer rows to the poles).
_MIN_POLEWARD_LAT_DEG = 60.0
# An Atmosphere whose deepest pressure [Pa] is below this (0.01 bar) is
# probably in bar.
_MAX_P_LOOKS_LIKE_BAR = 1e3


def _pad_cloud_top(cloud, n_new):
    """Returns a cloud with n_new clear levels added above its top.

    Array extinction fields get zeros; per-cell arrays that only matter
    where there is cloud (bins, albedo / asymmetry factors) repeat their
    top level. Callable fields are evaluated on the new grid anyway.
    """
    changes = {}
    for name in ('field', 'bin', 'albedo_field', 'asymmetry_field'):
        value = getattr(cloud, name, None)
        if value is None or callable(value) or np.ndim(value) != 3:
            continue
        value = np.asarray(value)
        if name == 'field':
            top = np.zeros(value.shape[:-1] + (n_new,), value.dtype)
        else:
            top = np.repeat(value[..., :1], n_new, axis=-1)
        changes[name] = np.concatenate([top, value], axis=-1)
    return dataclasses.replace(cloud, **changes) if changes else cloud


# eq=False: identity equality (== on numpy fields is ambiguous) and hashable.
@dataclasses.dataclass(eq=False)
class Atmosphere:
    """A 3D atmosphere on a latitude / longitude / altitude grid.

    The readers and rebuild_hydrostatic make the altitude grid uniform (and
    the backends are tested on such grids); validate only requires it to
    descend to 0.

    Attributes:
        lat: (nlat,) latitudes [deg].
        lon: (nlon,) longitudes [deg], ascending.
        z: (ntau,) altitudes [m], descending, z[-1] = 0.
        pressure: (nlat, nlon, ntau) pressure [Pa].
        temperature: (nlat, nlon, ntau) temperature [K].
        vel_ew: (nlat, nlon, ntau) eastward wind [m/s].
        vel_ns: (nlat, nlon, ntau) northward wind [m/s].
        meta: Provenance and planet parameters (e.g. r_bottom, gravity,
            gas_constant, omega).
        clouds: One clouds.BinnedCloud per condensate species
            (read_rm(clouds=...)).
        native_top_z: (nlat, nlon) altitude [m], on the z axis, of each
            column's own top level before the columns were put on one
            altitude grid, or None if unknown. Above it the column is the
            isothermal extension regrid_uniform_altitude made (see
            native_mask). The readers set it.
    """
    lat: np.ndarray
    lon: np.ndarray
    z: np.ndarray
    pressure: np.ndarray
    temperature: np.ndarray
    vel_ew: np.ndarray
    vel_ns: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)
    clouds: list = dataclasses.field(default_factory=list)
    native_top_z: np.ndarray = None

    @property
    def shape(self):
        """The grid shape, (nlat, nlon, ntau)."""
        return self.pressure.shape

    @property
    def native_mask(self):
        """Which cells hold their column's own data.

        regrid_uniform_altitude extends every column isothermally up to the
        highest column's top, so a cold column's top cells can reach far
        lower pressures than any of the input data. Those cells add almost
        nothing to the spectra; opacity.OpacityTable.check_covers takes this
        mask so that they do not set off its out-of-range warning.

        Returns:
            (nlat, nlon, ntau) bool, True where a cell is at or below its
            column's native top (native_top_z); or None if that is unknown
            or does not fit the grid (another shape, or a column with no
            native cell).
        """
        if self.native_top_z is None:
            return None
        z = np.asarray(self.z, float)
        top = np.asarray(self.native_top_z, float)
        if z.ndim != 1 or top.shape != np.shape(self.pressure)[:2]:
            return None
        mask = z <= top[..., None] + 1e-9 * abs(z[0] - z[-1])
        if not np.all(mask.any(axis=-1)):
            return None
        return mask

    def with_rotation_only(self):
        """Returns the same atmosphere with the winds set to zero.

        Doppler shifts then come from planetary rotation only.
        """
        return dataclasses.replace(self,
                                   vel_ew=np.zeros_like(self.vel_ew),
                                   vel_ns=np.zeros_like(self.vel_ns),
                                   meta=dict(self.meta),
                                   clouds=list(self.clouds))

    def extend_top(self, scale_heights=5.0, kind='isothermal'):
        """Returns the atmosphere with levels added above its top.

        GCMs stop at a finite pressure; strong lines can still be optically
        thick there, which clips their transit depths and emission (the
        transmission backend warns). The new levels continue the grid's top
        spacing upward until every column has gained at least scale_heights
        scale heights (a drop of ln P of at least scale_heights; with
        g = GM / r^2 the scale height grows with height, and the extension
        is sized for that). Each column stays isothermal at its own top
        temperature, with P falling hydrostatically: dz = (R T / g) d ln P,
        with g constant or GM / r^2 as meta says (meta gas_constant with
        gravity, or mass with r_bottom); without them, each column's scale
        height comes from its top layer (less accurate on coarse grids: off
        by up to ~5% at 20 levels, converging with more). The winds above
        the top are:

        - 'isothermal': zero (gas at rest);
        - 'barotropic': the top level's winds, constant with height. (With
          read_rm's default zero_top_winds=True the top level's winds are
          zero, so 'barotropic' is the same as 'isothermal': pass
          zero_top_winds=False to carry real winds up.)

        Clouds are clear above the old top (zero extinction). native_top_z
        is unchanged: where the atmosphere has one (the readers set it), the
        opacity-range check ignores the new cells; where it is None, that
        check sees them.

        Args:
            scale_heights: How far to extend: every column's ln P drops by at
                least this much (sized by the column with the largest scale
                height at the top).
            kind: 'isothermal' or 'barotropic'.

        Returns:
            A new Atmosphere; meta['extend_top'] records what was done.

        Raises:
            ValueError: For an unknown kind, scale_heights not finite and
                positive, fewer than two levels, or (with g = GM / r^2) more
                scale heights than a column holds up to infinity.
        """
        if kind not in ('isothermal', 'barotropic'):
            raise ValueError("kind must be 'isothermal' or 'barotropic', not "
                             f'{kind!r}')
        if not np.isfinite(scale_heights) or scale_heights <= 0:
            raise ValueError('scale_heights must be a finite positive number, '
                             f'not {scale_heights!r}')
        z = np.asarray(self.z, float)
        if z.size < 2:
            raise ValueError('extend_top needs at least two levels')
        T, P = (np.asarray(x, float) for x in (self.temperature, self.pressure))
        t_top, lnp_top = T[..., 0], np.log(P[..., 0])
        dz = z[0] - z[1]
        meta = self.meta
        R, g, mass = (meta.get(k) for k in ('gas_constant', 'gravity', 'mass'))
        r_bottom = meta.get('r_bottom')
        gm_gravity = (R is not None and g is None and mass is not None and
                      r_bottom is not None)
        if R is not None and g is not None:
            h_top = R * t_top / g
            height = scale_heights * h_top
        elif gm_gravity:
            r_top = r_bottom + z[0]
            gm = constants.G * mass
            h_top = R * t_top * r_top**2 / gm
            # g falls with height, so a scale height grows: the extension
            # that drops ln P by scale_heights solves
            # GM / (R T) (1 / r_top - 1 / (r_top + height)) = scale_heights.
            frac = scale_heights * h_top / r_top
            if np.any(frac >= 1.0):
                raise ValueError(
                    f'extend_top: scale_heights={scale_heights:g} cannot be '
                    'reached: with g = GM / r^2 a column drops ln P by at '
                    f'most r / H = {np.min(r_top / h_top):.4g} going up to '
                    'infinity (hot or light for this mass); ask for fewer '
                    'scale heights')
            height = scale_heights * h_top / (1.0 - frac)
        else:
            # Each column's top layer: H = dz / d ln P at its mean T, scaled
            # to the top level's T.
            t_layer = 0.5 * (T[..., 0] + T[..., 1])
            h_top = dz / np.log(P[..., 1] / P[..., 0]) * t_top / t_layer
            height = scale_heights * h_top
        n_new = int(np.ceil(np.max(height) / dz))
        # (n_new,) new altitudes above the old top, highest first.
        dz_new = dz * np.arange(n_new, 0, -1, dtype=float)
        if gm_gravity:
            # g = GM / r^2, integrated exactly: d ln P = -GM / (R T) d(-1/r).
            dlnp = gm / (R * t_top[..., None]) * (1.0 / r_top - 1.0 /
                                                  (r_top + dz_new))
        else:
            dlnp = dz_new / h_top[..., None]
        # Floored as the readers' regrid floors (P ~ constants.TINY, falling
        # very slightly with height so P still increases with depth): a
        # cold column's P can otherwise underflow to 0.
        floor = (np.minimum(np.log(constants.TINY), lnp_top)[..., None] -
                 1e-6 * np.arange(n_new, 0, -1))
        P_new = np.exp(np.maximum(lnp_top[..., None] - dlnp, floor))
        T_new = np.repeat(t_top[..., None], n_new, axis=-1)

        def winds(v):
            v = np.asarray(v, float)
            above = (np.repeat(v[..., :1], n_new, axis=-1) if kind
                     == 'barotropic' else np.zeros(v.shape[:-1] + (n_new,)))
            return np.concatenate([above, v], axis=-1)

        out = dataclasses.replace(
            self,
            lat=np.array(self.lat, float),
            lon=np.array(self.lon, float),
            z=np.concatenate([z[0] + dz_new, z]),
            pressure=np.concatenate([P_new, P], axis=-1),
            temperature=np.concatenate([T_new, T], axis=-1),
            vel_ew=winds(self.vel_ew),
            vel_ns=winds(self.vel_ns),
            meta=dict(meta,
                      extend_top=dict(kind=kind,
                                      scale_heights=float(scale_heights),
                                      n_levels=n_new)),
            clouds=[_pad_cloud_top(c, n_new) for c in self.clouds])
        out.validate(check_substellar_point=False)
        return out

    def with_temperature(self, temperature, **kw):
        """Returns the atmosphere with a new, hydrostatically balanced T.

        The altitude grid is rebuilt by hydrostatic balance
        (rebuild_hydrostatic), each column anchored at the atmosphere's
        reference pressure (read_rm: the GCM's surface at its radius;
        read_tp_table: p_ref_bar at r_planet; or pass p_ref_bar= and
        r_ref=). Use this, not
        dataclasses.replace(atm, temperature=...), which keeps every cell's
        altitude and pressure and so leaves out the change in scale height.

        It is not an exact identity for an unchanged T: the regrid moves the
        grid's cells, so with_temperature(atm.temperature) changes P at fixed
        altitude by up to a few % near the columns' top kinks at 40 levels
        (0.5% at 160), the transit depth by ~0.2 ppm (mean) and emission by
        ~0.3% on the tutorial. Compare a modified T with
        with_temperature(atm.temperature), not with atm itself.

        Args:
            temperature: See rebuild_hydrostatic.
            **kw: Passed on to rebuild_hydrostatic.

        Returns:
            A new Atmosphere.
        """
        return rebuild_hydrostatic(self, temperature, **kw)

    def validate(self, check_substellar_point=True):
        """Checks the grid and fields are what the spectra code assumes.

        The readers (read_rm, read_tp_table, with_temperature) call this;
        call it yourself on an Atmosphere you build by hand.

        Checks: the field shapes agree with (lat, lon, z); lat is ascending
        within [-90, 90]; lon is ascending and spans less than 360 deg; z is
        descending and ends at 0; P and T are finite and positive, and P
        increases with depth (level index) in every column; the winds are
        finite; each cloud's arrays are on the same cells; meta['r_bottom'],
        if set, is a positive number.

        Then it logs a warning (once per message per session) for what is
        legal but suspicious: a pressure range that looks like bar rather
        than Pa; latitudes that look like radians; a grid covering one
        hemisphere, a single latitude or longitude, fewer than 10 levels, or a
        longitude gap over 60
        deg; altitudes and pressures out of hydrostatic balance with the
        temperature (the implied R / g = -dz / (T_layer d ln P) far from
        meta's gas_constant / gravity, implausible, or very non-uniform:
        z in km or cm, or T replaced without atm.with_temperature); an
        r_bottom that does not look like metres. Unless
        check_substellar_point is False, check_substellar also logs a
        warning if the hottest part of the atmosphere is far from
        longitude 0.

        Args:
            check_substellar_point: Also run check_substellar.

        Returns:
            self, so it can be chained.

        Raises:
            ValueError: If any check fails.
        """
        lat, lon, z = (
            np.asarray(a, float) for a in (self.lat, self.lon, self.z))
        if lat.ndim != 1 or lon.ndim != 1 or z.ndim != 1:
            raise ValueError('lat, lon and z must be 1-D')
        shape = (lat.size, lon.size, z.size)
        for name in ('pressure', 'temperature', 'vel_ew', 'vel_ns'):
            s = np.shape(getattr(self, name))
            if s != shape:
                raise ValueError(f'{name} has shape {s}; the grid (lat, lon, '
                                 f'z) is {shape}')
        if z.size < 2:
            raise ValueError('need at least 2 altitude levels')
        if not np.all(np.isfinite(lat)) or np.any(np.abs(lat) > 90):
            raise ValueError(f'latitudes must be in [-90, 90] deg; found '
                             f'{lat.min():g} to {lat.max():g}')
        if np.any(np.diff(lat) <= 0):
            raise ValueError('latitudes must be strictly ascending (sort '
                             'the grid, and the fields with it)')
        if not np.all(np.isfinite(lon)) or np.any(np.diff(lon) <= 0):
            raise ValueError('longitudes must be finite and strictly '
                             'ascending (sort the grid, and the fields with '
                             'it)')
        if lon[-1] - lon[0] >= 360:
            raise ValueError(f'longitudes span {lon[-1] - lon[0]:g} deg; '
                             'they must span less than 360 (drop a repeated '
                             'column, e.g. 360 = 0)')
        if not np.all(np.isfinite(z)) or np.any(np.diff(z) >= 0):
            raise ValueError('altitudes z must be finite and strictly '
                             'descending (index 0 = the top)')
        if abs(z[-1]) > 1e-9 * (z[0] - z[-1]):
            raise ValueError(f'the bottom altitude z[-1] must be 0, not '
                             f'{z[-1]:g} m')
        for name in ('pressure', 'temperature'):
            a = np.asarray(getattr(self, name), float)
            if not np.all(np.isfinite(a)) or np.any(a <= 0):
                raise ValueError(f'{name} must be finite and positive')
        for name in ('vel_ew', 'vel_ns'):
            if not np.all(np.isfinite(np.asarray(getattr(self, name), float))):
                raise ValueError(f'{name} must be finite')
        t_min = float(np.min(self.temperature))
        if t_min < _PLAUSIBLE_T_MIN:
            log.warn_once(
                _logger, 'the temperature falls to %.3g K: below %g K the '
                'scale height all but vanishes (is T in K?)', t_min,
                _PLAUSIBLE_T_MIN)
        for c in clouds_lib.as_list(self.clouds):
            _check_cloud_shape(c, shape)
        P = np.asarray(self.pressure, float)
        _check_pressure_increases(P, lat, lon)
        _check_r_bottom(self.meta)
        _warn_grid_coverage(lat, lon)
        if P.shape[-1] < _MIN_LEVELS:
            log.warn_once(
                _logger, 'only %d altitude levels: the spectra change by '
                'percents at this resolution; use %d or more (n_levels)',
                P.shape[-1], _MIN_LEVELS)
        if P.max() < _MAX_P_LOOKS_LIKE_BAR:
            log.warn_once(
                _logger, 'the deepest pressure is %.3g Pa: is the pressure '
                'in bar? An Atmosphere stores Pa', P.max())
        _check_hydrostatic(self, P)
        if check_substellar_point:
            check_substellar(self)
        return self


def _check_cloud_shape(cloud, shape):
    """Raises ValueError if a cloud's arrays are not on the grid's cells."""
    arrays = [('field', cloud.field)]
    if isinstance(cloud, clouds_lib.BinnedCloud):
        arrays.append(('bin', cloud.bin))
    else:
        arrays += [('albedo_field', cloud.albedo_field),
                   ('asymmetry_field', cloud.asymmetry_field)]
    for name, a in arrays:
        if a is not None and not callable(a) and np.shape(a) != shape:
            raise ValueError(f'cloud {cloud.name!r}: {name} has shape '
                             f'{np.shape(a)}; the atmosphere is {shape}')
    if isinstance(cloud, clouds_lib.BinnedCloud) and np.size(cloud.bin):
        b = np.asarray(cloud.bin)
        n_rows = np.shape(cloud.ext)[0]
        # A table with no rows is allowed while there is no extinction
        # (clouds.prepare leaves such a cloud out).
        if n_rows == 0 and not np.any(np.asarray(cloud.field) != 0):
            return
        if b.min() < 0 or b.max() >= n_rows:
            raise ValueError(f'cloud {cloud.name!r}: bin indices '
                             f'{b.min()}..{b.max()} are outside its '
                             f'{np.shape(cloud.ext)[0]} table rows')


def _check_pressure_increases(P, lat, lon):
    """Raises ValueError unless P increases with level index in each column.

    Args:
        P: (nlat, nlon, ntau) pressure [Pa].
        lat: (nlat,) latitudes [deg], to name a column.
        lon: (nlon,) longitudes [deg], to name a column.

    Raises:
        ValueError: If some column's pressure does not strictly increase
            from the top (index 0) down.
    """
    bad = np.any(np.diff(P, axis=-1) <= 0, axis=-1)
    if np.any(bad):
        i, j = np.argwhere(bad)[0]
        raise ValueError(
            f'pressure must increase with depth (level index; index 0 is '
            f'the top) in every column; it does not in {bad.sum()} of the '
            f'{bad.size} columns, e.g. lat {lat[i]:g}, lon {lon[j]:g}. Is '
            'the pressure axis flipped (P[..., ::-1])?')


def _check_r_bottom(meta):
    """Checks meta['r_bottom'], if set: positive, and plausibly in metres.

    Args:
        meta: An Atmosphere's meta.

    Raises:
        ValueError: If r_bottom is set but is not a finite positive number.
    """
    r = meta.get('r_bottom') if isinstance(meta, dict) else None
    if r is None:
        return
    _require_positive(r, "meta['r_bottom'] (the bottom level's radius, m)")
    _warn_outside(r, "the planet's radius (meta['r_bottom'], from r_planet or "
                  'RADEA) [m]',
                  _RADIUS_PLAUSIBLE_M,
                  'is it in metres?',
                  once=True)


def _warn_grid_coverage(lat, lon):
    """Logs a warning (once) for grids that look like a unit or a slice slip.

    Latitudes spanning no more than pi (in radians?); latitudes in one
    hemisphere only; latitudes all within 60 deg of the equator; longitudes
    spanning no more than 2 pi (in radians?); a single longitude; the
    largest longitude gap,
    including the one across the wrap, over _MAX_LON_GAP_DEG (the spectra
    interpolate across it).

    Args:
        lat: (nlat,) latitudes [deg], ascending.
        lon: (nlon,) longitudes [deg], ascending.
    """
    if lat.size > 2 and lat[-1] - lat[0] <= np.pi + 1e-6:
        log.warn_once(
            _logger, 'the latitudes span only %.3g (%.3g to %.3g): are they '
            'in radians? An Atmosphere stores degrees', lat[-1] - lat[0],
            lat[0], lat[-1])
    elif lat.size > 1 and (lat[0] >= 0 or lat[-1] <= 0):
        log.warn_once(
            _logger, 'the latitudes (%g to %g deg) cover one hemisphere only; '
            'the spectra treat the grid as the whole planet', lat[0], lat[-1])
    elif lat.size > 1 and np.max(np.abs(lat)) < _MIN_POLEWARD_LAT_DEG:
        log.warn_once(
            _logger, 'the latitudes stop at %g to %g deg: the spectra stretch '
            'the outermost rows to the poles. Is part of the planet missing?',
            lat[0], lat[-1])
    if lat.size == 1:
        log.warn_once(
            _logger, 'the grid has a single latitude (%g deg): every '
            'latitude gets that row', lat[0])
    if lon.size == 1:
        log.warn_once(
            _logger, 'the grid has a single longitude (%g deg): every '
            'longitude gets that column', lon[0])
        return
    if lon.size > 2 and lon[-1] - lon[0] <= 2 * np.pi + 1e-6:
        log.warn_once(
            _logger, 'the longitudes span only %.3g (%.3g to %.3g): are they '
            'in radians? An Atmosphere stores degrees', lon[-1] - lon[0],
            lon[0], lon[-1])
        return
    gaps = np.append(np.diff(lon), lon[0] + 360.0 - lon[-1])
    k = int(np.argmax(gaps))
    if gaps[k] > _MAX_LON_GAP_DEG:
        log.warn_once(
            _logger, 'the longitudes leave a %.0f deg gap (from %g to %g deg):'
            ' the spectra interpolate across it. Is part of the planet '
            'missing?', gaps[k], lon[k], lon[(k + 1) % lon.size])


def _hydrostatic_reference(meta, z):
    """Returns meta's R / g [m/K] per layer, or None if meta lacks it.

    Args:
        meta: An Atmosphere's meta: gas_constant, and gravity (constant g)
            or mass and r_bottom (g = GM / r^2 at each layer's middle).
        z: (ntau,) altitudes [m].

    Returns:
        A scalar or (ntau - 1,) R / g, or None.
    """
    if not isinstance(meta, dict) or meta.get('gas_constant') is None:
        return None
    R = float(meta['gas_constant'])
    if meta.get('gravity') is not None:
        return R / float(meta['gravity'])
    if meta.get('mass') is not None and meta.get('r_bottom') is not None:
        r_mid = float(meta['r_bottom']) + 0.5 * (z[1:] + z[:-1])
        return R * r_mid**2 / (constants.G * float(meta['mass']))
    return None


def _check_hydrostatic(atm, P):
    """Logs a warning (once) if z, P and T are not in hydrostatic balance.

    Each layer implies R / g = -dz / (T_layer d ln P), T_layer the mean of
    its two levels. Only layers inside the columns' native data count
    (native_mask), where there is one. The warning names z in km or cm, or
    T replaced without with_temperature, as the likely cause.

    Args:
        atm: The Atmosphere (validated up to its pressure ordering).
        P: atm.pressure as a float array.
    """
    z = np.asarray(atm.z, float)
    T = np.asarray(atm.temperature, float)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        h = -np.diff(z) / (0.5 * (T[..., 1:] + T[..., :-1]) *
                           np.diff(np.log(P), axis=-1))
        ref = _hydrostatic_reference(atm.meta, z)
        ratio = None if ref is None else h / ref
    mask = atm.native_mask
    if mask is not None:
        layer = mask[..., 1:] & mask[..., :-1]
        if np.any(layer):
            h = h[layer]
            ratio = None if ratio is None else ratio[layer]
    # With meta's R / g, compare to it (g = GM / r^2 varies with height);
    # without, to the median.
    lo, med, hi = np.percentile(h if ratio is None else ratio,
                                [1.0, 50.0, 99.0])
    cause = ('Is z in other units than m (km? cm?), or was the temperature '
             'replaced (dataclasses.replace) without rebuilding the '
             'altitudes (atm.with_temperature)?')
    if ratio is not None and not (1.0 / _HYDROSTATIC_META_FACTOR <= med <=
                                  _HYDROSTATIC_META_FACTOR):
        log.warn_once(
            _logger, 'the altitudes, pressures and temperatures imply a '
            'scale R / g = -dz / (T d ln P) %.3g times what meta\'s '
            'gas_constant and gravity (or mass) give: they are not in '
            'hydrostatic balance. %s', med, cause)
    elif ratio is None and not (_SCALE_PLAUSIBLE_M_PER_K[0] <= med <=
                                _SCALE_PLAUSIBLE_M_PER_K[1]):
        log.warn_once(
            _logger, 'the altitudes, pressures and temperatures imply R / g '
            '= -dz / (T d ln P) = %.3g m/K, implausible for a planet '
            '(%g-%g). %s', med, *_SCALE_PLAUSIBLE_M_PER_K, cause)
    elif (hi > _HYDROSTATIC_SPREAD_FACTOR * med or
          lo * _HYDROSTATIC_SPREAD_FACTOR < med):
        log.warn_once(
            _logger, 'the implied scale R / g = -dz / (T d ln P) varies by '
            'more than a factor %g either side of its median across the '
            'atmosphere (1st-99th percentile: %.3g to %.3g times the '
            'median): it is not in hydrostatic balance. %s',
            _HYDROSTATIC_SPREAD_FACTOR, lo / med, hi / med, cause)


def check_substellar(atm, tolerance_deg=90.0, p_check_bar=1e-4):
    """Logs a warning if the substellar point does not look like longitude 0.

    striker assumes the substellar point is at longitude 0 (the east limb is
    at 90 deg at mid-transit, and phase 180 shows the hemisphere centred on
    longitude 0). This finds where the atmosphere is hottest near
    p_check_bar, where it is close to radiative equilibrium: the longitude
    of the cos(lat)-weighted centroid of the temperature excess over the
    mean (a circular mean). A hot spot shifted east by tens of degrees is
    normal (the tutorial HAT-P-12b runs: ~66 deg at 1e-4 bar, ~76 deg at
    1e-3 bar); one more than tolerance_deg from longitude 0 more likely
    means the grid's longitudes are measured from somewhere else (or the
    nightside is at 0), so this logs a warning (once per session for the
    same atmosphere: validate, which every spectrum call runs, calls this).
    Deeper, where heat is carried far
    downwind, the hottest longitude says little about the substellar point.

    Args:
        atm: An Atmosphere.
        tolerance_deg: Largest accepted distance of the centroid from 0.
        p_check_bar: Pressure [bar] at which to compare temperatures.

    Returns:
        The centroid longitude [deg] in (-180, 180], or None if there is no
        east-west temperature contrast to locate (under _MIN_LON_CONTRAST_K
        along every latitude row).
    """
    lon = np.asarray(atm.lon, float)
    if lon.size < 3:
        return None
    lnP = np.log(np.asarray(atm.pressure, float))
    T = np.asarray(atm.temperature, float)
    # T at p_check in each column (levels are top-first, so ln P ascends
    # along the last axis); clamped at the column's ends.
    lnp = np.log(p_check_bar * PA_PER_BAR)
    k = np.clip((lnP < lnp).sum(-1), 1, lnP.shape[-1] - 1)
    lo, hi = _take_level(lnP, k - 1), _take_level(lnP, k)
    w = np.clip((lnp - lo) / (hi - lo), 0.0, 1.0)
    t = _take_level(T, k - 1) + w * (_take_level(T, k) - _take_level(T, k - 1))
    # No east-west structure to locate (e.g. a latitude-only temperature
    # field): the centroid would only follow rounding noise.
    zonal = t - t.mean(axis=1, keepdims=True)
    if np.ptp(zonal) < _MIN_LON_CONTRAST_K:
        return None
    excess = np.maximum(t - t.mean(), 0.0)
    weight = excess * np.cos(np.radians(np.asarray(atm.lat, float)))[:, None]
    if not np.any(weight > 1e-6 * max(t.mean(), 1.0)):
        return None
    phi = np.radians(lon)[None, :]
    centroid = float(
        np.degrees(
            np.arctan2((weight * np.sin(phi)).sum(),
                       (weight * np.cos(phi)).sum())))
    if abs(centroid) > tolerance_deg:
        log.warn_once(
            _logger, 'the atmosphere is hottest around longitude %.0f deg '
            '(near %g bar), but striker assumes the substellar point is at '
            'longitude 0 (east limb at 90 deg at mid-transit). If the grid '
            'measures longitude from elsewhere, shift it (e.g. lon - 180 for '
            'a grid with the antistellar point at 0).', centroid, p_check_bar)
    return centroid


def _require_positive(value, what):
    """Raises ValueError unless value is a finite positive number.

    Args:
        value: The value to check.
        what: What the value is, for the message.

    Raises:
        ValueError: If value is not a number, not finite, or <= 0.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a number, not {value!r}') from None
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f'{what} must be a finite positive number, not '
                         f'{value!r}')


def _warn_outside(value, what, bounds, hint, once=False):
    """Logs a warning with a unit hint if value is outside bounds.

    Args:
        value: The value (a number).
        what: What the value is, for the message.
        bounds: (low, high), the plausible range.
        hint: The likely slip, e.g. 'is it in metres?'.
        once: Warn once per session (log.warn_once), for checks that run on
            every spectrum call.
    """
    low, high = bounds
    if low <= value <= high:
        return
    args = ('%s = %.4g is outside the plausible %g-%g: %s', what, value, low,
            high, hint)
    if once:
        log.warn_once(_logger, *args)
    else:
        _logger.warning(*args)


def _check_n_levels(n_levels, caller, or_none=''):
    """Raises ValueError unless n_levels is an integer >= 2 (not a bool)."""
    if (isinstance(n_levels, bool) or
            not isinstance(n_levels, (int, np.integer)) or n_levels < 2):
        raise ValueError(f'{caller}: n_levels must be an integer >= 2'
                         f'{or_none}, not {n_levels!r}')


def _fort7_value(p7, key, path, what, positive=False):
    """Returns a required numeric fort.7 value, or raises a clear error.

    Args:
        p7: read_fort7's {NAME: value}.
        key: The namelist variable.
        path: The fort.7 path, for the message.
        what: What the value is, for the message.
        positive: Also require a finite value > 0.

    Raises:
        ValueError: If key is missing, not a number or not finite, or
            positive is True and the value is not > 0.
    """
    if key not in p7:
        raise ValueError(f'{path}: no {key} ({what}); read_rm needs it. Is '
                         'this an RM GCM run directory?')
    v = p7[key]
    if isinstance(v, str):
        raise ValueError(f'{path}: {key} = {v!r} is not a number ({what})')
    if not np.isfinite(v):
        raise ValueError(f'{path}: {key} = {v:g} is not finite ({what})')
    if positive and v <= 0:
        raise ValueError(f'{path}: {key} = {v:g}, but it must be a positive '
                         f'number ({what})')
    return v


def _rm_cloud_settings(p7, fort7):
    """Returns (MTLX, AERLAYERS, metallicity [x solar]) for rm_cloud_tau.

    Raises:
        ValueError: If MTLX or AERLAYERS is missing, not a number or not
            positive, AERLAYERS is not a whole number, or METALLICITY is
            present but not a finite number.
    """
    mtlx = _fort7_value(p7, 'MTLX', fort7, "the clouds' metallicity "
                        'multiplier', positive=True)
    layers = _fort7_value(p7, 'AERLAYERS', fort7,
                          'the number of levels a cloud spans',
                          positive=True)
    if layers != int(layers):
        raise ValueError(f'{fort7}: AERLAYERS = {layers:g} must be a whole '
                         'number of levels')
    dex = (_fort7_value(p7, 'METALLICITY', fort7, 'metallicity [dex]')
           if 'METALLICITY' in p7 else 0.0)
    return mtlx, int(layers), 10.0**dex


# ------------------------------------------------------ fort-file reading
# One namelist entry: `NAME =` or `NAME(...) =`, anywhere on a line.
_NAMELIST_NAME = re.compile(
    r'([A-Za-z_][A-Za-z0-9_.%]*)\s*(?:\(([^)]*)\))?\s*=')
# The end of a namelist group: a line starting with '/' or '&'.
_NAMELIST_GROUP_END = re.compile(r'(?:^|\n)\s*[/&]')


def _read_namelist(path):
    """Reads a Fortran namelist file into its entries' raw value text.

    Entries may share a line (`GA=6.03, GASCON=3523.`) or continue a list
    onto the following lines; each entry's text runs to the next `NAME =`
    or to the end of its group (a line starting with '/' or '&'). '!' starts
    a comment.

    Args:
        path: The file.

    Returns:
        A list of (NAME, text, index) in file order, with upper-case names;
        index is the text inside `NAME(...)` (e.g. '2'), or None.
    """
    with open(path, encoding='utf-8') as f:
        text = '\n'.join(line.split('!')[0] for line in f.read().splitlines())
    matches = list(_NAMELIST_NAME.finditer(text))
    out = []
    for m, nxt in zip(matches, matches[1:] + [None]):
        value = text[m.end():nxt.start() if nxt else len(text)]
        end = _NAMELIST_GROUP_END.search(value)
        out.append((m.group(1).upper(), value[:end.start()] if end else value,
                    m.group(2)))
    return out


def read_fort7(path):
    """Reads a Fortran-namelist fort.7.

    Lists keep their first number (a repeat count `65*1700.` gives 1700.);
    entries that are not numbers keep their first token as a string. Several
    entries may share a line, and '!' starts a comment. A name given twice
    keeps its last value.

    Args:
        path: Path of the fort.7 file.

    Returns:
        {NAME: value}, with upper-case names.
    """
    out = {}
    for name, text, _ in _read_namelist(path):
        tokens = [t for t in re.split(r'[,\s]+', text.strip()) if t]
        if not tokens:
            continue
        numbers = _parse_fortran_numbers(tokens[0])
        out[name] = numbers[0] if numbers else tokens[0]
    return out


def _read_tokens(path, skip_lines, n):
    """Reads the first n numbers after skip_lines header lines.

    The files end with a text trailer (e.g. 'OUTPUTS FOR DAY'), which is not
    read (see _read_tokens_and_rest).

    Args:
        path: The file.
        skip_lines: Header lines to skip.
        n: Numbers to read.

    Returns:
        (n,) floats.

    Raises:
        ValueError: If the file holds fewer than n numbers.
    """
    return _read_tokens_and_rest(path, skip_lines, n)[0]


def _read_tokens_and_rest(path, skip_lines, n):
    """_read_tokens, plus the file's text after the n numbers.

    Returns:
        ((n,) floats, the rest of the file as a str).

    Raises:
        ValueError: If the file holds fewer than n numbers.
    """
    with open(path, encoding='utf-8') as f:
        for _ in range(skip_lines):
            next(f)
        tok = f.read().split(maxsplit=n)
    rest = tok[n] if len(tok) > n else ''
    tok = tok[:n]
    if len(tok) < n:
        raise ValueError(f'{path}: expected {n} numbers, found {len(tok)}')
    try:
        return np.array(tok, dtype=float), rest
    except ValueError:
        pass
    # Fortran 'D' exponents, or a field that is not a number ('******', a
    # Fortran overflow).
    out = np.empty(n)
    for i, t in enumerate(tok):
        try:
            out[i] = float(_FORTRAN_EXPONENT.sub('e', t))
        except ValueError:
            raise ValueError(
                f'{path}: number {i + 1} after the header, {t!r}, is not a '
                'number' + (' (a Fortran overflow: the value did not fit its '
                            'format)' if set(t) == {'*'} else '')) from None
    return out, rest


def read_fort26(path):
    """Reads temperature and winds from a fort.26 file.

    The file has a header 'nlat nlon nlev', then per point two lines,
    'lon lat level u v' and 'T'.

    Args:
        path: Path of the fort.26 (or fort.2600) file.

    Returns:
        (lat, lon, temperature, u, v); the fields are (nlat, nlon, nlev),
        level 1 (the top) first.

    Raises:
        ValueError: If the grid does not match the header or has missing
            points.
    """
    return _read_fort26(path)[:5]


# The trailer the RM GCM writes after each fort.26 snapshot.
_FORT26_TRAILER = re.compile(r'SUBSTELLAR\s+LON\s*,\s*LAT\s*:\s*(\S+)\s+(\S+)',
                             re.IGNORECASE)


def _fort26_substellar_point(rest, path):
    """Parses the substellar point from the text after a fort.26 snapshot.

    The RM GCM ends each snapshot with a line such as
    'OUTPUTS FOR DAY   999.0110, SUBSTELLAR LON, LAT:   0.000   0.000'.
    Logs a warning if numbers follow that line (a second snapshot appended:
    read_rm reads the first).

    Args:
        rest: The file's text after the snapshot's numbers.
        path: The file, for messages.

    Returns:
        (lon, lat) [deg] of the substellar point, or None if there is no
        such trailer.
    """
    m = _FORT26_TRAILER.search(rest)
    if m is None or not (_is_number(m.group(1)) and _is_number(m.group(2))):
        return None
    after = rest[m.end():].split(maxsplit=1)
    if after and _is_number(after[0]):
        _logger.warning(
            '%s holds more than one snapshot; reading the first (the one '
            'right after the header)', path)
    return float(m.group(1)), float(m.group(2))


def _read_fort26(path):
    """read_fort26, plus the file's text after the snapshot.

    Returns:
        (lat, lon, temperature, u, v, rest).

    Raises:
        ValueError: As read_fort26.
    """
    with open(path, encoding='utf-8') as f:
        header = f.readline().split()
    if len(header) != 3 or not all(h.isdigit() for h in header):
        raise ValueError(
            f'{path}: the first line should be the grid size "nlat nlon '
            f'nlev" (three integers), not {" ".join(header)!r}')
    nlat, nlon, nlev = (int(x) for x in header)
    n = nlat * nlon * nlev
    # Columns: lon, lat, level, u, v, T.
    rec, rest = _read_tokens_and_rest(path, 1, 6 * n)
    rec = rec.reshape(n, 6)
    nxt = rest.split(maxsplit=3)
    if nxt and _is_number(nxt[0]) and not (len(nxt) >= 3 and [
            t for t in nxt[:3]
    ] == header):
        # More records than the header's grid holds (a header with too few
        # levels reads the first levels and stops); a second snapshot
        # starts with its own header instead.
        raise ValueError(
            f'{path}: more numbers follow the {nlat} x {nlon} x {nlev} '
            'points its header announces; is the header\'s level count '
            'right?')
    if nxt and _is_number(nxt[0]):
        _logger.warning(
            '%s holds more than one snapshot; reading the first (the one '
            'right after the header)', path)
    lon_u, ilon = np.unique(np.round(rec[:, 0], 4), return_inverse=True)
    lat_u, ilat = np.unique(np.round(rec[:, 1], 4), return_inverse=True)
    lev_u, ilev = np.unique(rec[:, 2].astype(int), return_inverse=True)
    if (lon_u.size, lat_u.size, lev_u.size) != (nlon, nlat, nlev):
        raise ValueError(
            f'{path}: grid {lat_u.size} x {lon_u.size} x {lev_u.size} does '
            f'not match its header {nlat} x {nlon} x {nlev}')
    fields = np.full((3, nlat, nlon, nlev), np.nan)
    fields[:, ilat, ilon, ilev] = rec[:, [5, 3, 4]].T
    bad = ~np.isfinite(rec[:, 3:])
    if bad.any():
        i = int(np.argwhere(bad)[0][0])
        raise ValueError(
            f'{path}: {int(bad.sum())} non-finite (NaN or inf) values of u, '
            f'v or T, the first at lon {rec[i, 0]:g}, lat {rec[i, 1]:g}, '
            f'level {rec[i, 2]:g}')
    if np.isnan(fields).any():
        raise ValueError(f'{path}: missing grid points')
    T, u, v = fields
    return lat_u, lon_u, T, u, v, rest


def read_fort50(path, lat, lon):
    """Reads the surface-pressure perturbation from a fort.50 file.

    The file has a header, then 'lon lat dp' per point; the surface pressure
    is p_surf = (1 + dp) * surfp.

    Args:
        path: Path of the fort.50 (or fort.5000) file.
        lat: (nlat,) latitudes of the grid [deg], ascending.
        lon: (nlon,) longitudes of the grid [deg], ascending.

    Returns:
        (nlat, nlon) dp.

    Raises:
        ValueError: If a point is not on the grid, or a grid point is
            missing.
    """
    n = lat.size * lon.size
    rec = _read_tokens(path, 1, 3 * n).reshape(n, 3)
    ilon = _grid_index(lon, np.round(rec[:, 0], 4), path, 'longitude')
    ilat = _grid_index(lat, np.round(rec[:, 1], 4), path, 'latitude')
    dp = np.full((lat.size, lon.size), np.nan)
    dp[ilat, ilon] = rec[:, 2]
    if np.isnan(dp).any():
        raise ValueError(f'{path}: missing grid points')
    return dp


def _grid_index(grid, values, path, what, tol=1e-3):
    """Returns the index of each value's grid point.

    Args:
        grid: (n,) ascending grid coordinates [deg].
        values: Coordinates read from a file [deg].
        path: The file, for the error message.
        what: 'longitude' or 'latitude', for the error message.
        tol: Largest allowed distance from a grid point [deg].

    Returns:
        Integer indices into grid, the same shape as values.

    Raises:
        ValueError: If any value is farther than tol from every grid point.
    """
    upper = np.clip(np.searchsorted(grid, values), 1, grid.size - 1)
    lower = upper - 1
    index = np.where(
        np.abs(grid[lower] - values) <= np.abs(grid[upper] - values), lower,
        upper)
    off = np.abs(grid[index] - values)
    if np.any(off > tol):
        bad = values[np.argmax(off)]
        raise ValueError(f'{path}: {what} {bad} is not on the grid '
                         f'(nearest {grid[index[np.argmax(off)]]})')
    return index


def sigma_levels(nlev, oom):
    """Returns the GCM's sigma levels.

    The levels are log-uniform over `oom` decades, level 1 (index 0) at the
    top.

    Args:
        nlev: Number of levels.
        oom: Decades of pressure the levels span.

    Returns:
        (nlev,) sigma (pressure / surface pressure).
    """
    stp = -float(oom) / nlev
    sigma = np.empty(nlev)
    sigma[-1] = 10.0**(stp / 2.0)
    for k in range(nlev - 2, -1, -1):
        sigma[k] = sigma[k + 1] * 10.0**stp
    return sigma


def native_altitudes(T,
                     dp,
                     sigma,
                     surfp,
                     t_ground,
                     gas_constant,
                     gravity,
                     r_surface=None):
    """Computes the altitude of each sigma level by the GCM's hydrostatics.

    Altitudes are above the p = surfp surface, by the GCM's own hydrostatics
    (constant gravity, layer-mean T, ground temperature t_ground below the
    lowest level), as the post-processing does; with r_surface, gravity
    falls as GM / r^2 instead (GM = gravity r_surface^2: gravity is the
    surface value), each layer integrated exactly in 1 / r.

    Args:
        T: (nlat, nlon, nlev) temperature [K], top level first.
        dp: (nlat, nlon) surface-pressure perturbation (see read_fort50).
        sigma: (nlev,) sigma levels.
        surfp: Reference surface pressure [Pa].
        t_ground: Ground temperature [K].
        gas_constant: Specific gas constant [J/kg/K].
        gravity: Gravity [m/s^2] (at the surfp surface).
        r_surface: Radius [m] of the surfp surface, for g = GM / r^2; None:
            constant gravity (the RM GCM's own).

    Returns:
        (nlat, nlon, nlev) altitude [m].

    Raises:
        ValueError: If, with r_surface, a column is not bound (1/r <= 0).
    """
    if r_surface is not None:
        # The same layers, in 1 / r: d(1/r) = -R T_layer d ln P / GM.
        gm = gravity * r_surface**2
        sp = (1.0 + dp) * surfp
        inv = np.empty_like(T)
        inv[..., -1] = 1.0 / r_surface - gas_constant * 0.5 * (
            T[..., -1] + t_ground) * np.log(surfp / sp / sigma[-1]) / gm
        for k in range(T.shape[-1] - 2, -1, -1):
            inv[..., k] = inv[..., k + 1] - gas_constant * 0.5 * (T[..., k] + T[
                ..., k + 1]) * np.log(sigma[k + 1] / sigma[k]) / gm
        if np.any(inv <= 0):
            raise ValueError('the atmosphere is not bound with g = GM / r^2 '
                             '(1/r <= 0): too hot or too light')
        return 1.0 / inv - r_surface
    # Hypsometric equation: dz = (R / g) T_layer dln P, with T_layer the mean
    # of the two bounding levels.
    h = gas_constant / gravity
    sp = (1.0 + dp) * surfp  # each column's surface pressure
    z = np.empty_like(T)
    # Lowest level, above the surfp reference surface (layer T: lowest level
    # and the ground).
    z[...,
      -1] = h * 0.5 * (T[..., -1] + t_ground) * np.log(surfp / sp / sigma[-1])
    # Then upward, level by level.
    for k in range(T.shape[-1] - 2, -1, -1):
        z[...,
          k] = z[..., k + 1] + h * 0.5 * (T[..., k] + T[..., k + 1]) * np.log(
              sigma[k + 1] / sigma[k])
    return z


def _take_level(a, kk):
    """Picks a[..., kk[...]] along the last axis, one level per column."""
    return np.take_along_axis(a, kk[..., None], -1)[..., 0]


def regrid_uniform_altitude(z_nat,
                            P_nat,
                            T_nat,
                            u_nat,
                            v_nat,
                            n_levels,
                            *,
                            gas_constant,
                            gravity,
                            p_bottom_pa=None,
                            lat=None,
                            lon=None,
                            p_bottom=None,
                            mass=None,
                            r_ref=None,
                            z_floor=None):
    """Regrids native (per-column altitude) fields onto one altitude grid.

    The uniform grid runs from the highest column top down to the lowest
    altitude at which any column reaches p_bottom_pa. T, u, v are linear in
    altitude, and ln P too with constant gravity; with mass (g = GM / r^2)
    ln P is linear in 1 / r, as hydrostatic balance makes it in an
    isothermal layer. Above a column's top the column is isothermal at its
    top T (ln P falls by g dz / (R T), or GM (1 / r_top - 1 / r) / (R T)),
    with the top winds; ln P is floored at log(1e-300) so that very cold
    columns don't underflow to P = 0. Every column must reach down to the
    grid's bottom (and so to p_bottom_pa): below a column's deepest level
    there is nothing to interpolate.

    Args:
        z_nat: (nlat, nlon, nlev) native altitudes [m], top level first.
        P_nat: Native pressures [Pa], broadcastable to z_nat.
        T_nat: (nlat, nlon, nlev) temperature [K].
        u_nat: (nlat, nlon, nlev) eastward wind [m/s].
        v_nat: (nlat, nlon, nlev) northward wind [m/s].
        n_levels: Number of levels of the uniform grid.
        gas_constant: Specific gas constant [J/kg/K].
        gravity: Gravity [m/s^2] for the isothermal extension.
        p_bottom_pa: Pressure of the grid's bottom [Pa] (default 1e5, 1
            bar).
        lat: (nlat,) latitudes [deg], only to name columns in errors.
        lon: (nlon,) longitudes [deg], only to name columns in errors.
        p_bottom: Deprecated name of p_bottom_pa.
        mass: Planet mass [kg] for g = GM / r^2 (with r_ref); None:
            constant gravity.
        r_ref: Radius [m] of the native z = 0.
        z_floor: If given [m, native frame], the grid's bottom is raised to
            at least this altitude (rebuild_hydrostatic passes the highest
            column bottom, so that columns anchored at a deep reference
            pressure, whose bottoms no longer line up, all reach it).

    Returns:
        ((z, P, T, u, v), z_bot): z descending and relative to the bottom
        (z[-1] = 0), the fields (nlat, nlon, n_levels), and the bottom's
        altitude above the native surface.

    Raises:
        ValueError: If p_bottom_pa is above the top of any column, or some
            column does not reach p_bottom_pa or ends above the grid's
            bottom.
    """
    p_bottom = checks.renamed_argument('regrid_uniform_altitude', 'p_bottom',
                                       p_bottom, 'p_bottom_pa', p_bottom_pa)
    p_bottom = PA_PER_BAR if p_bottom is None else p_bottom
    lnP = np.log(np.broadcast_to(P_nat, z_nat.shape))
    # Altitude of p_bottom in each column (levels are top-first, so ln P
    # increases along the last axis).
    lnpb = np.log(p_bottom)
    # Above a column's top there are no levels to interpolate: the grid
    # would lie above the data (z_pb extrapolated past the top).
    P_top = np.exp(lnP[..., 0])
    too_deep = P_top > p_bottom * (1 + _P_REF_TOL)
    if np.any(too_deep):
        raise ValueError(
            f'p_bottom_bar={p_bottom / PA_PER_BAR:.4g} is above the top of '
            f'{int(too_deep.sum())} of the {too_deep.size} columns (the '
            f'shallowest column top is {P_top.min() / PA_PER_BAR:.4g} bar, '
            f'the deepest {P_top.max() / PA_PER_BAR:.4g} bar). The grid '
            'bottom must lie within every column: use p_bottom_bar >= '
            f'{P_top.max() / PA_PER_BAR:.4g}.')
    # First level with lnP >= lnpb.
    k = np.clip((lnP < lnpb).sum(-1), 1, lnP.shape[-1] - 1)
    w = (lnpb - _take_level(lnP, k - 1)) / (_take_level(lnP, k) -
                                            _take_level(lnP, k - 1))
    z_pb = _take_level(
        z_nat, k - 1) + w * (_take_level(z_nat, k) - _take_level(z_nat, k - 1))
    z_bot, z_top = z_pb.min(), z_nat[..., 0].max()
    if z_floor is not None:
        z_bot = max(z_bot, float(z_floor))
    # Columns that end above the grid's bottom (np.interp would hold their
    # deepest P and T constant down to it).
    short = (lnP[..., -1] < lnpb) | (z_nat[..., -1] > z_bot + 1e-9 *
                                     (z_top - z_bot))
    if np.any(short):
        raise ValueError(
            'some columns do not reach the bottom of the altitude grid '
            f'({p_bottom / PA_PER_BAR:.3g} bar in the deepest-reaching '
            'column): '
            f'{_name_columns(short, lnP, lat, lon)}. Give them deeper '
            'levels, or use a shallower bottom pressure (and a reference '
            'pressure no shallower than it).')
    zq = np.linspace(z_top, z_bot, n_levels)  # descending
    p, t, u, v = columns_on_levels(z_nat,
                                   lnP,
                                   zq,
                                   T_nat,
                                   u_nat,
                                   v_nat,
                                   gas_constant=gas_constant,
                                   gravity=gravity,
                                   mass=mass,
                                   r_ref=r_ref)
    return (zq - z_bot, p, t, u, v), z_bot


def columns_on_levels(z_nat,
                      ln_p,
                      zq,
                      temperature,
                      *others,
                      gas_constant,
                      gravity=None,
                      mass=None,
                      r_ref=None):
    """Puts columns on common altitude levels: pressure, T and other fields.

    T and the other fields are linear in altitude, and held at a column's
    top values above it. ln P is linear in altitude with constant gravity, or
    in 1 / r with mass (g = GM / r^2, exact for an isothermal layer), and
    continues isothermally above the column's top (at its top T), floored
    at log(1e-300) so that very cold columns don't underflow to P = 0.

    NumPy in, NumPy out; with a JAX array among the arguments the same
    arithmetic runs in JAX and can be traced.

    Args:
        z_nat: (..., n) native altitudes [m], top level first.
        ln_p: (..., n) ln of the native pressures [Pa].
        zq: (nq,) altitudes [m], in the frame of z_nat, descending (the
            floor on ln P that keeps P increasing with depth assumes it).
        temperature: (..., n) temperature [K].
        *others: (..., n) further fields linear in altitude (winds).
        gas_constant: Specific gas constant [J/kg/K], a scalar or an array
            broadcastable to temperature[..., :1] (the top level).
        gravity: Constant gravity [m/s^2]; used if mass is None.
        mass: Planet mass [kg], for g = GM / r^2 (needs r_ref); takes
            precedence over gravity.
        r_ref: Radius [m] of the frame's z = 0.

    Returns:
        (P, temperature, *others): P [Pa] and the fields, each (..., nq).
    """
    xp = jnp if any(
        isinstance(a, jax.Array)
        for a in (z_nat, ln_p, zq, temperature) + others) else np
    # Linear in altitude (columns flipped to ascending z); np.interp's
    # holding the top value above a column's top is right for T, u, v.
    fields = interp.interp_columns(z_nat[..., ::-1], zq,
                                   temperature[..., ::-1],
                                   *(f[..., ::-1] for f in others))
    # ln P continues isothermally above each column's top.
    z_top_col = z_nat[..., :1]
    if mass is None:
        # ln P linear in altitude.
        lp = interp.interp_columns(z_nat[..., ::-1], zq, ln_p[..., ::-1])[0]
        lp_up = ln_p[..., :1] - (zq - z_top_col) * gravity / (
            gas_constant * temperature[..., :1])
    else:
        # ln P linear in 1 / r (exact for an isothermal layer in GM / r^2);
        # -1 / r ascends with z, as interp_columns needs.
        gm = constants.G * mass
        x_nat = -1.0 / (r_ref + z_nat[..., ::-1])
        lp = interp.interp_columns(x_nat, -1.0 / (r_ref + zq),
                                   ln_p[..., ::-1])[0]
        lp_up = ln_p[..., :1] - gm / (gas_constant * temperature[..., :1]) * (
            1.0 / (r_ref + z_top_col) - 1.0 / (r_ref + zq))
    # The floor falls very slightly with height, so that floored levels
    # still have P increasing with depth.
    floor = np.log(constants.TINY) - 1e-6 * np.arange(zq.size)[::-1]
    lp = xp.maximum(xp.where(zq > z_top_col, lp_up, lp), floor)
    return (xp.exp(lp), *fields)


def _name_columns(mask, lnP, lat=None, lon=None, limit=5):
    """Describes the (lat, lon) columns where mask is True, with P ranges.

    Args:
        mask: (nlat, nlon) bool.
        lnP: (nlat, nlon, nlev) ln pressure [Pa], ascending along the last
            axis.
        lat: (nlat,) latitudes [deg], or None to give indices.
        lon: (nlon,) longitudes [deg], or None to give indices.
        limit: Most columns to list.

    Returns:
        A string such as 'lat 0, lon 180 (1e-05-1 bar), ... (3 columns)'.
    """
    idx = np.argwhere(mask)
    parts = []
    for i, j in idx[:limit]:
        where = (f'lat {lat[i]:g}, lon {lon[j]:g}' if lat is not None and
                 lon is not None else f'column [{i}, {j}]')
        parts.append(f'{where} ({np.exp(lnP[i, j, 0]) / PA_PER_BAR:.3g}-'
                     f'{np.exp(lnP[i, j, -1]) / PA_PER_BAR:.3g} bar)')
    more = f', ... ({len(idx)} columns)' if len(idx) > limit else ''
    return '; '.join(parts) + more


def read_fort7_list(path, name):
    """Reads all numbers of fort.7's `name = a, b, c, ...` entry.

    For example MOLEF, which has one entry per condensate species. A list
    may continue onto the following lines (up to the next `NAME =`, `/` or
    `&`); Fortran repeat counts (`3*0.0`) are expanded, and entries that are
    not numbers (e.g. T / F) are skipped. As Fortran reads a namelist, a
    name given twice overwrites the elements it lists (the last wins), and
    indexed entries `MOLEF(2) = 0.5` set elements from that index on
    (elements never set are 0).

    Args:
        path: Path of the fort.7 file.
        name: Namelist variable name (case-insensitive).

    Returns:
        List of floats.

    Raises:
        KeyError: If name is not in the file.
    """
    out, found = [], False
    for entry, text, index in _read_namelist(path):
        if entry != name.upper():
            continue
        found = True
        values = _parse_fortran_numbers(text)
        start = 0
        if index is not None:
            first = index.split(':')[0].strip()
            if not first.isdigit() or int(first) < 1:
                raise ValueError(f'{path}: {name}({index}) has an index '
                                 'read_fort7_list does not understand')
            start = int(first) - 1
        out.extend([0.0] * max(0, start + len(values) - len(out)))
        out[start:start + len(values)] = values
    if not found:
        raise KeyError(f'{name} not in {path}')
    return out


def _parse_fortran_numbers(text):
    """Parses a Fortran list ('1.0, 2d-3, 3*0.0, T') into its numbers."""
    out = []
    for tok in re.split(r'[,\s]+', text.strip()):
        count, _, value = tok.rpartition('*')
        try:
            x = float(value.replace('D', 'E').replace('d', 'e'))
        except ValueError:
            continue
        out.extend([x] * (int(count) if count.isdigit() else 1))
    return out


# Temperatures below this [K] get a warning from Atmosphere.validate.
_PLAUSIBLE_T_MIN = 1.0
# Grid depth / radius above which constant gravity gets a warning.
_EXTENDED_FRACTION = 0.05


def read_rm(run_dir,
            n_levels=60,
            surfp_bar=None,
            t_ground=None,
            p_bottom_bar=10.0,
            zero_top_winds=True,
            clouds=False,
            cloud_data_dir=None,
            cloud_qext_reference=10,
            extend_top=None,
            extend_top_kind='isothermal',
            vary_gravity=False,
            verbose=True):
    """Reads an RM GCM run directory into an Atmosphere.

    The directory holds fort.7, and fort.26 + fort.50 or fort.2600 +
    fort.5000.

    Args:
        run_dir: The run directory.
        n_levels: Uniform altitude levels between the highest column top
            and the lowest p_bottom_bar altitude. 40-60 is plenty with
            shell='linear' (either backend; shell='c' or 'mid' are first
            order and need more for the same accuracy): on the tutorial
            run the transit depth's bias against 200 levels is +17 / +4.6 /
            +2.0 / +0.4 ppm at 20 / 40 / 60 / 120 levels (always positive,
            roughly second order; ~25% more with vary_gravity).
        surfp_bar: The GCM's reference surface pressure [bar]. None
            (default): fort.7's P0 (in Pa), else 100 bar (the RM runs' usual
            value, with a warning). A value that disagrees with fort.7's P0
            is used, with a warning.
        t_ground: Temperature [K] below the lowest level for the
            bottom-layer hydrostatics (default: fort.7's TGR, else 1500 K).
        p_bottom_bar: The grid's bottom (z = 0) is the lowest altitude where
            any column reaches this pressure [bar]. 10 bar (default) is deep
            enough that emission windows see the atmosphere rather than the
            grid's floor; transmission probes no deeper than ~1 bar, so
            p_bottom_bar=1 gives it finer levels for the same n_levels.
            It must be no shallower than the run's top level (the grid
            cannot start above the data); read_rm refuses it otherwise.
        zero_top_winds: Zero the winds on GCM level 1, as the
            post-processing does.
        clouds: The run's Roman & Rauscher condensate clouds (species with
            MOLEF > 0 in fort.7), computed on the native levels as the GCM
            post-processing does (rm_clouds.rm_cloud_tau) and regridded with
            the temperature; returned in atm.clouds (one clouds.BinnedCloud
            per species), which spectra.transmission / emission use unless
            given clouds= themselves. False (default): none, so an
            atmosphere is cloud-free unless asked; 'auto': the run's clouds
            if it has any (a fort.7 without MOLEF has none), skipping with
            a warning any species whose scattering tables are missing;
            True: required (an error if the run has none or a table is
            missing).
        cloud_data_dir: The Mie scattering tables
            (<species>_wav_qext/pi0/gg.txt and their pressure / wavelength
            grids); default: $STRIKER_CLOUD_DATA, else
            cloud_scattering_data/ next to the run directory.
        cloud_qext_reference: As in the C pipeline's cloud files (the
            post-processing's wav_loc), each native layer's optical depth is
            first multiplied by Q_ext at this column of the Mie table (10:
            0.111 um, what the HAT-P-12b files used) and the level's nearest
            table pressure; the spectra then multiply by Q_ext(P, lambda)
            again, as the C code does. None: geometric optical depth
            (Q_ext = 1) times Q_ext(P, lambda) only.
        extend_top: Add levels above the top, this many scale heights
            (Atmosphere.extend_top); None (default) adds none.
        extend_top_kind: 'isothermal' (winds 0 above the top) or
            'barotropic' (the top winds carried up; with zero_top_winds=True,
            the default, those are zero, so it is the same as
            'isothermal').
        vary_gravity: False (default): constant gravity GA, as the RM GCM
            itself assumes. True: g = GM / r^2 with GM = GA RADEA^2 (GA at
            the GCM's surface radius RADEA), for the columns' hydrostatics
            and the grid's extension; meta then holds mass (and
            surface_gravity) instead of gravity, as for
            read_tp_table(mass=...). For an extended atmosphere this matters:
            the tutorial HAT-P-12b's features grow ~20%. A warning says so
            when constant gravity meets a grid more than 5% of the radius
            deep.
        verbose: Log INFO notes (the longitude shift below).

    The atmosphere's meta keeps the GCM's anchor (p_ref_bar = surfp_bar at
    r_ref = RADEA) and, in meta['deep_columns'], the native levels between
    the grid's bottom and the GCM's surface (temperatures and the surface
    pressure perturbation; ~0.3 MB on the tutorial run), so that
    with_temperature keeps the GCM's own hydrostatics below the grid.

    If fort.26 ends with the RM trailer ('... SUBSTELLAR LON, LAT: x y')
    and x is not 0, the longitudes are shifted so that the substellar point
    is at 0 (striker's convention): an info message says so, and
    meta['substellar_lon_file'] keeps x. Implausible planet values (GA,
    GASCON, RADEA, WW in fort.7, fort.50's dp, surfp_bar) are logged as
    warnings with a unit hint.

    Returns:
        An Atmosphere, with meta['r_bottom'] set if fort.7 has RADEA.

    Raises:
        FileNotFoundError: If clouds is True and a cloud species' scattering
            tables are not found.
        ValueError: If run_dir is a file; clouds is True and the run has no
            clouds; fort.7 lacks a value read_rm needs, or GA, GASCON,
            OOM_IN or RADEA is not positive; a surface pressure
            (1 + dp) * surfp is not positive; a temperature, surfp_bar,
            p_bottom_bar or t_ground is not positive; p_bottom_bar is above
            the run's top level; or the result fails Atmosphere.validate.
    """
    if os.path.isfile(run_dir):
        raise ValueError(f'{run_dir} is a file: run_dir must be the '
                         'directory holding fort.7 / fort.26 / fort.50')
    _check_n_levels(n_levels, 'read_rm')
    if not (clouds is True or clouds is False or
            (isinstance(clouds, str) and clouds == 'auto')):
        raise ValueError(
            f"read_rm: clouds must be 'auto', True or False, not {clouds!r}")
    fort7 = os.path.join(run_dir, 'fort.7')
    p7 = read_fort7(fort7)
    surfp_bar = _rm_surface_pressure(p7, fort7, surfp_bar)
    _check_rm_arguments(surfp_bar, p_bottom_bar)
    grav, gascon, oom = _rm_planet(p7, fort7)
    if t_ground is None:
        t_ground = p7.get('TGR')
        if t_ground is None or isinstance(t_ground, str):
            t_ground = _RM_DEFAULT_TGR
            _logger.warning(
                '%s has no TGR: using a ground temperature of %g K for the '
                'layer below the lowest level (pass t_ground= if the run used '
                'another; on the tutorial run 600 K less lowers the grid '
                '~20 km, ~14 ppm in transit depth)', fort7, _RM_DEFAULT_TGR)
    _require_positive(t_ground, 't_ground (fort.7 TGR) [K]')
    f26, f50 = ('fort.2600', 'fort.5000') if os.path.exists(
        os.path.join(run_dir, 'fort.2600')) else ('fort.26', 'fort.50')
    path26 = os.path.join(run_dir, f26)
    lat, lon, T, u, v, rest = _read_fort26(path26)
    _check_rm_temperature(T, path26)
    _check_rm_levels(fort7, T.shape[-1], path26)
    dp = read_fort50(os.path.join(run_dir, f50), lat, lon)
    _check_dp(dp, os.path.join(run_dir, f50))
    substellar = _fort26_substellar_point(rest, path26)
    shift = substellar is not None and _off_zero(substellar[0])
    if substellar is not None:
        _check_substellar_lat(substellar[1], path26)
    if shift:
        lon, (T, u, v, dp) = _shift_longitudes(lon, (T, u, v, dp),
                                               substellar[0])
    if shift and verbose:
        _logger.info(
            '%s: the trailer puts the substellar point at longitude %g; '
            'shifted the longitudes by %g deg so it is at 0, striker\'s '
            'convention (the file\'s value is in '
            'atm.meta[\'substellar_lon_file\'])', path26, substellar[0],
            -substellar[0])
    if zero_top_winds:
        u[..., 0] = 0.0
        v[..., 0] = 0.0
    # Native grid: sigma levels (pressure / surfp), altitudes from each
    # column's own hydrostatics; then one shared uniform altitude grid, z = 0
    # at the lowest altitude where any column reaches p_bottom_bar.
    surfp = surfp_bar * PA_PER_BAR
    sigma = sigma_levels(T.shape[-1], oom)
    radea = p7.get('RADEA')
    mass = None
    if vary_gravity:
        if radea is None:
            raise ValueError(
                f'{fort7}: vary_gravity needs the planet radius RADEA (for '
                'GM = GA RADEA^2)')
        _require_positive(radea, f'{fort7}: RADEA [m]')
        mass = grav * radea**2 / constants.G
    z_nat = native_altitudes(T,
                             dp,
                             sigma,
                             surfp,
                             t_ground,
                             gascon,
                             grav,
                             r_surface=radea if vary_gravity else None)
    # Pa: sigma x the *reference* surface pressure, as the post-processing
    # stores it. The altitudes above use each column's own surface pressure,
    # sigma x surfp (1 + dp), as the GCM's hydrostatics do; the two differ by
    # dp (<= 0.2% on the tutorial runs).
    P_nat = sigma * surfp
    (z, P, Tq, uq,
     vq), z_bot = regrid_uniform_altitude(z_nat,
                                          P_nat,
                                          T,
                                          u,
                                          v,
                                          n_levels,
                                          gas_constant=gascon,
                                          gravity=grav,
                                          p_bottom_pa=p_bottom_bar * PA_PER_BAR,
                                          lat=lat,
                                          lon=lon,
                                          mass=mass,
                                          r_ref=radea)
    if not vary_gravity and radea is not None:
        _warn_constant_gravity(z[0], radea + z_bot, run_dir,
                               'pass vary_gravity=True')
    cloud_list = []
    molef = _run_molef(fort7, run_dir, clouds) if clouds else []
    if clouds and any(m > 0 for m in molef):
        cdir = (cloud_data_dir or os.environ.get('STRIKER_CLOUD_DATA') or
                os.path.join(os.path.dirname(os.path.abspath(run_dir)),
                             'cloud_scattering_data'))
        molef = _molef_with_tables(molef, cdir, run_dir, clouds)
        if any(m > 0 for m in molef):
            # Under vary_gravity the clouds' dp / g uses each level's own
            # g = GA (RADEA / r)^2, as the gas's hydrostatics do.
            g_cloud = (grav * (radea / (radea + z_nat))**2
                       if vary_gravity else grav)
            mtlx, aerosol_layers, met_x_solar = _rm_cloud_settings(p7, fort7)
            tau = rm_clouds.rm_cloud_tau(T,
                                         sigma * surfp_bar,
                                         gravity=g_cloud,
                                         gas_constant=gascon,
                                         molef=molef,
                                         mtlx=mtlx,
                                         aerosol_layers=aerosol_layers,
                                         met_x_solar=met_x_solar)
            cloud_list = rm_clouds.binned_clouds(
                tau,
                z_nat,
                zq_abs=z + z_bot,
                P=P,
                cdir=cdir,
                p_native_pa=sigma * surfp,
                qext_reference=cloud_qext_reference)
    elif clouds is True:
        raise ValueError(
            f'{run_dir}: no clouds in this run (MOLEF is 0 for every species)')
    meta = dict(
        source=paths.portable_path(run_dir),
        gas_constant=gascon,
        oom=oom,
        t_ground=t_ground,
        # Radius of the bottom level (z = 0): the GCM's radius (at the surfp
        # surface) + the bottom's altitude.
        r_bottom=None if radea is None else radea + z_bot,
        surfp_bar=surfp_bar,
        p_bottom_bar=float(p_bottom_bar),
        n_native_levels=T.shape[-1],
        metallicity_dex=p7.get('METALLICITY'),
        radius_gcm=p7.get('RADEA'),
        omega=p7.get('WW'),
        cloud_species=[c.name for c in cloud_list],
        # The anchor rebuild_hydrostatic / with_temperature keep: the GCM's
        # surface, at its radius, with the native levels below the grid.
        p_ref_bar=surfp_bar,
        r_ref=radea,
        anchor_gcm_surface=True,
        deep_columns=_deep_columns(
            P_nat,
            T,
            max(0, int(np.sum(P_nat < p_bottom_bar * PA_PER_BAR)) - 1),
            surface=dict(p=surfp / (1.0 + dp), t=t_ground)))
    if vary_gravity:
        meta.update(mass=float(mass), surface_gravity=float(grav))
    else:
        meta['gravity'] = grav
    if shift:
        meta['substellar_lon_file'] = substellar[0]
    atm = Atmosphere(lat,
                     lon,
                     z,
                     P,
                     Tq,
                     uq,
                     vq,
                     meta=meta,
                     clouds=cloud_list,
                     native_top_z=z_nat[..., 0] - z_bot).validate()
    if extend_top is not None:
        atm = atm.extend_top(extend_top, kind=extend_top_kind)
    return atm


# Default reference surface pressure [bar] when fort.7 has no P0.
_RM_DEFAULT_SURFP_BAR = 100.0
# Default ground temperature [K] when fort.7 has no TGR.
_RM_DEFAULT_TGR = 1500.0
# fort.7 lists with one entry per level, to check fort.26's level count.
_RM_LEVEL_LISTS = ('T0', 'RESTIM')


def _check_rm_levels(fort7, nlev, path26):
    """Warns if fort.7's per-level lists disagree with fort.26's levels."""
    for name in _RM_LEVEL_LISTS:
        try:
            n = len(read_fort7_list(fort7, name))
        except (KeyError, ValueError):
            continue
        if n > 1 and n != nlev:
            _logger.warning(
                '%s has %d levels, but fort.7\'s %s lists %d: is fort.26\'s '
                'header right, and are both files from the same run?', path26,
                nlev, name, n)
            return


def _rm_surface_pressure(p7, fort7, surfp_bar):
    """Returns the reference surface pressure [bar] read_rm uses.

    Args:
        p7: read_fort7's {NAME: value}.
        fort7: Its path (for messages).
        surfp_bar: read_rm's argument [bar], or None for fort.7's P0 [Pa].

    Returns:
        surfp_bar [bar]: the argument if given (with a warning if fort.7's
        P0 differs by more than 1e-6 relative), else P0 / 1e5, else 100 bar
        (with a warning).
    """
    p0 = p7.get('P0')
    if isinstance(p0, str):
        p0 = None
    if surfp_bar is None:
        if p0 is None:
            _logger.warning(
                '%s has no P0: using a reference surface pressure of %g bar '
                '(pass surfp_bar= if the run used another)', fort7,
                _RM_DEFAULT_SURFP_BAR)
            return _RM_DEFAULT_SURFP_BAR
        _require_positive(p0, f'{fort7}: P0 [Pa]')
        return float(p0) / PA_PER_BAR
    if p0 is not None and np.isfinite(p0) and p0 > 0 and not np.isclose(
            surfp_bar * PA_PER_BAR, p0, rtol=1e-6, atol=0.0):
        _logger.warning(
            'surfp_bar = %g bar, but %s has P0 = %g Pa (%g bar): using '
            'surfp_bar (every pressure scales with it)', surfp_bar, fort7,
            p0, p0 / PA_PER_BAR)
    return surfp_bar


def _warn_constant_gravity(depth, r_bottom, source, remedy):
    """Warns (once) when constant gravity meets an extended atmosphere.

    Args:
        depth: The grid's depth (its top's altitude above the bottom) [m].
        r_bottom: The bottom's radius [m].
        source: What was read (for the message).
        remedy: How to use g = GM / r^2 instead, e.g. 'pass
            vary_gravity=True'.
    """
    if depth > _EXTENDED_FRACTION * r_bottom:
        log.warn_once(
            _logger, '%s: the atmosphere is extended (its grid is %.0f%% of '
            'the radius deep), and constant gravity puts it too low there; '
            '%s to use g = GM / r^2 (for this kind of planet, features '
            '~10-20%% larger)',
            source,
            100 * depth / r_bottom,
            remedy,
            key=('extended, constant gravity', str(source),
                 log.magnitude(depth / r_bottom, 2)))


def _check_rm_arguments(surfp_bar, p_bottom_bar):
    """Checks read_rm's pressure arguments.

    Raises:
        ValueError: If either is not a finite positive number.
    """
    _require_positive(surfp_bar, 'surfp_bar [bar]')
    _require_positive(p_bottom_bar, 'p_bottom_bar [bar]')
    if surfp_bar > _MAX_PLAUSIBLE_P_BAR:
        _logger.warning(
            'surfp_bar = %.4g: is it in Pa? read_rm wants bar (100 for the '
            'RM runs)', surfp_bar)


def _rm_planet(p7, fort7):
    """Returns fort.7's (GA, GASCON, OOM_IN), checked.

    Also checks RADEA (if present) is positive, and logs a warning with a
    unit hint for implausible GA, GASCON, RADEA or WW.

    Args:
        p7: read_fort7's {NAME: value}.
        fort7: The fort.7 path, for messages.

    Returns:
        (gravity [m/s^2], specific gas constant [J/kg/K], decades of the
        sigma levels).

    Raises:
        ValueError: If a value is missing, not a number, or not positive.
    """
    grav = _fort7_value(p7, 'GA', fort7, 'gravity [m/s^2]', positive=True)
    gascon = _fort7_value(p7,
                          'GASCON',
                          fort7,
                          'specific gas constant [J/kg/K]',
                          positive=True)
    oom = _fort7_value(p7,
                       'OOM_IN',
                       fort7,
                       'decades of pressure the sigma levels span',
                       positive=True)
    _warn_outside(grav, f'{fort7}: GA', _GRAVITY_PLAUSIBLE,
                  'is it in m/s^2 (SI, not cgs)?')
    _warn_outside(gascon, f'{fort7}: GASCON', _GAS_CONSTANT_PLAUSIBLE,
                  'is it in J/kg/K (SI, not cgs)?')
    if p7.get('RADEA') is not None:
        _fort7_value(p7, 'RADEA', fort7, 'planet radius [m]', positive=True)
        _warn_outside(p7['RADEA'], f'{fort7}: RADEA', _RADIUS_PLAUSIBLE_M,
                      'is it in metres?')
    _check_omega(p7.get('WW'), f'{fort7}: WW')
    return grav, gascon, oom


def _check_omega(omega, what):
    """Checks a rotation rate [rad/s]: finite; a warning if implausible.

    Raises:
        ValueError: If omega is given but is not a finite number.
    """
    if omega is None:
        return
    if isinstance(omega, str) or not np.isfinite(omega):
        raise ValueError(f'{what} (rotation rate, rad/s) must be a finite '
                         f'number, not {omega!r}')
    checks.warn_if_omega_implausible(omega)


def _check_rm_temperature(T, path):
    """Checks fort.26's temperatures: positive; a warning if implausible.

    Raises:
        ValueError: If any temperature is <= 0.
    """
    if np.any(T <= 0):
        raise ValueError(f'{path}: temperatures reach {T.min():.4g}; they '
                         'must be positive, in K (in Celsius?)')
    if T.min() < _T_PLAUSIBLE_K[0] or T.max() > _T_PLAUSIBLE_K[1]:
        _logger.warning(
            '%s: temperatures run %.4g to %.4g K, outside %g-%g K: in K?', path,
            T.min(), T.max(), *_T_PLAUSIBLE_K)


def _check_dp(dp, path):
    """Checks fort.50's dp = p_surf / surfp - 1.

    Raises:
        ValueError: If some surface pressure (1 + dp) * surfp is not
            positive.
    """
    if np.any(1.0 + dp <= 0):
        raise ValueError(
            f'{path}: dp reaches {dp.min():.4g}, making the surface pressure '
            '(1 + dp) * surfp <= 0; fort.50 holds dp = p_surf / surfp - 1, '
            'a small fraction')
    if np.abs(dp).max() > _MAX_PLAUSIBLE_DP:
        _logger.warning(
            '%s: |dp| reaches %.4g; fort.50 holds dp = p_surf / surfp - 1, '
            'normally well below 1 (is it the surface pressure itself, or in '
            'percent?)', path,
            np.abs(dp).max())


def _off_zero(lon_deg, tol=1e-3):
    """Returns whether a longitude [deg] is more than tol from 0 mod 360."""
    return abs((lon_deg + 180.0) % 360.0 - 180.0) > tol


def _check_substellar_lat(lat_deg, path):
    """Logs a warning if fort.26's substellar latitude is not 0."""
    if abs(lat_deg) > 1e-3:
        _logger.warning(
            '%s: the trailer puts the substellar point at latitude %g; '
            'striker assumes it is on the equator (zero obliquity)', path,
            lat_deg)


def _shift_longitudes(lon, fields, lon0):
    """Relabels longitudes so that lon0 becomes longitude 0.

    The new longitudes, lon - lon0, are put on the grid's own branch,
    [lon[0], lon[0] + 360), and sorted; the fields' longitude axis (axis 1)
    is reordered with them.

    Args:
        lon: (nlon,) ascending longitudes [deg].
        fields: Arrays with longitude on axis 1, e.g. (nlat, nlon, nlev).
        lon0: The longitude [deg] to make 0, e.g. the substellar point.

    Returns:
        (new lon, [field reordered, ...]).
    """
    lon = np.asarray(lon, float)
    new = lon[0] + np.mod(lon - lon0 - lon[0], 360.0)
    # np.mod can round a tiny negative up to 360.
    new = np.where(new >= lon[0] + 360.0, new - 360.0, new)
    order = np.argsort(new, kind='stable')
    return new[order], [np.asarray(f)[:, order] for f in fields]


def _run_molef(fort7, run_dir, clouds):
    """Returns fort.7's MOLEF list; [] if it has none and clouds is 'auto'.

    Raises:
        ValueError: If fort.7 has no MOLEF and clouds is True.
    """
    try:
        return read_fort7_list(fort7, 'MOLEF')
    except KeyError:
        if clouds is True:
            raise ValueError(
                f'{run_dir}: no clouds in this run (fort.7 has no MOLEF, the '
                'condensate mole fractions of the cloud module)') from None
        return []


def _molef_with_tables(molef, cdir, run_dir, clouds):
    """Zeroes the MOLEF of species without Mie tables in cdir.

    Args:
        molef: fort.7's MOLEF, in rm_clouds.CLOUD_SPECIES order.
        cdir: Directory of the Mie scattering tables.
        run_dir: The run directory, for messages.
        clouds: read_rm's clouds argument: True makes a missing table an
            error; 'auto' skips the species with a warning.

    Returns:
        molef, with 0 for each species that is skipped.

    Raises:
        FileNotFoundError: If clouds is True and a table is missing.
    """
    grids = [
        os.path.join(cdir, f)
        for f in ('pressure_array_for_cloud_scattering_data_in_pascals.txt',
                  'wavelength_array_for_cloud_scattering_data_in_microns.txt')
    ]
    out = list(molef)
    missing = {}
    for c, m in enumerate(molef[:len(rm_clouds.CLOUD_SPECIES)]):
        if m > 0:
            species = rm_clouds.CLOUD_SPECIES[c]
            files = grids + [
                rm_clouds.table_path(cdir, species, q)
                for q in ('qext', 'pi0', 'gg')
            ]
            gone = [os.path.basename(f) for f in files if not os.path.isfile(f)]
            if gone:
                missing[species] = gone
                out[c] = 0.0
    if missing:
        what = '; '.join(f'{k}: {", ".join(v)}' for k, v in missing.items())
        if clouds is True:
            raise FileNotFoundError(
                f'{run_dir}: cloud scattering tables missing in {cdir} '
                f'({what}); set cloud_data_dir, or pass clouds=\'auto\' to '
                'skip those species')
        _logger.warning(
            '%s: reading it without the clouds of %s: no scattering tables '
            'for them in %s (%s); set cloud_data_dir to include them', run_dir,
            ', '.join(missing), cdir, what)
    return out


def hydrostatic_columns(T,
                        P,
                        gas_constant,
                        *,
                        gravity=None,
                        mass=None,
                        r_ref=None,
                        p_ref=None,
                        inv_radius_floor=None):
    """Integrates each column's altitudes from its temperatures and pressures.

    Each layer is isothermal at the mean of its two levels' T:
    dz = (R T / g) d ln P, with g either constant or GM / r^2 (integrated
    exactly, in 1/r). read_tp_table and rebuild_hydrostatic share this, and
    retrieval.state does too.

    NumPy in, NumPy out; with a JAX array among T and P the same arithmetic
    runs in JAX and can be traced (then pass inv_radius_floor).

    Args:
        T: (..., nlev) temperature [K], top level first.
        P: (..., nlev) or (nlev,) pressure [Pa], ascending along the last
            axis (p_ref needs the full shape).
        gas_constant: Specific gas constant [J/kg/K]: a scalar, or an array
            broadcastable to the layers (..., nlev - 1).
        gravity: Constant gravity [m/s^2]; give this or mass.
        mass: Planet mass [kg], for g = GM / r^2 (needs r_ref).
        r_ref: Radius [m] at z = 0 (for mass).
        p_ref: Pressure [Pa] of z = 0 in every column; None puts z = 0 at
            each column's deepest level. It must lie within every column's
            pressures (checked when P is concrete; under jit a traced P
            is not checked, and a p_ref outside the columns is clamped to
            the nearest end level).
        inv_radius_floor: For mass: if given [1/m], an unbound column's 1/r
            is held at this value instead of raising an error, which a
            traced call needs (the radius is capped at 1 / inv_radius_floor).

    Returns:
        (z, g_top): (..., nlev) altitudes [m] relative to z = 0, and
        the gravity [m/s^2] at the highest column's top (for the isothermal
        extension above the columns).

    Raises:
        ValueError: If p_ref is outside some column's pressures (P concrete
            only), or the atmosphere is not bound (1/r <= 0) for mass
            and inv_radius_floor is None.
    """
    xp = jnp if isinstance(T, jax.Array) or isinstance(P, jax.Array) else np
    # A traced P has no values to check; then p_ref outside a column's range
    # is clamped to its end by the interpolation. (p_ref itself is always
    # concrete: it goes through np.log.)
    if p_ref is not None and not isinstance(P, jax.core.Tracer):
        _check_p_ref_in_range(P, p_ref)
    Tl = 0.5 * (T[..., 1:] + T[..., :-1])
    dlnp = xp.log(P[..., 1:] / P[..., :-1])  # > 0 (level k+1 deeper than k)
    lnP = xp.log(P)
    lnp_ref = None if p_ref is None else np.log(p_ref)
    if gravity is not None:
        z = _sum_up_from_bottom(gas_constant * Tl * dlnp / gravity, xp)
        if lnp_ref is not None:
            z = z - interp.interp_columns(lnP, [lnp_ref], z)[0]
        return z, float(gravity)
    # Isothermal layer in g = GM/r^2:
    # 1/r_k = 1/r_(k+1) - R T ln(P_(k+1)/P_k) / GM. Start at r_ref at p_ref
    # by first integrating from the deepest level with an arbitrary radius,
    # then rescaling once (1/r is exact in differences, so shift 1/r rather
    # than r).
    inv = _sum_up_from_bottom(-(gas_constant * Tl * dlnp /
                                (constants.G * mass)), xp)
    if lnp_ref is not None:
        inv = inv - interp.interp_columns(lnP, [lnp_ref], inv)[0]
    inv = inv + 1.0 / r_ref
    if inv_radius_floor is not None:
        inv = xp.maximum(inv, inv_radius_floor)
    elif np.any(inv <= 0):
        raise ValueError('the atmosphere is not bound (1/r <= 0): too hot or '
                         'too light for this mass (mass is in kg)')
    z = 1.0 / inv - r_ref
    return z, constants.G * mass / (r_ref + z[..., 0].max())**2


def _check_p_ref_in_range(P, p_ref):
    """Raises ValueError unless p_ref lies within every column's pressures."""
    P = np.asarray(P, float)
    p_ref = np.asarray(p_ref, float)
    outside = (p_ref < P[..., 0] * (1 - _P_REF_TOL)) | (
        p_ref > P[..., -1] * (1 + _P_REF_TOL))
    if np.any(outside):
        raise ValueError(
            f'hydrostatic_columns: p_ref={p_ref.min() / PA_PER_BAR:.4g}-'
            f'{p_ref.max() / PA_PER_BAR:.4g} bar is outside the pressure '
            f'range of {int(np.sum(outside))} column(s) (tops reach '
            f'{P[..., 0].min() / PA_PER_BAR:.4g}-'
            f'{P[..., 0].max() / PA_PER_BAR:.4g} bar, bottoms '
            f'{P[..., -1].min() / PA_PER_BAR:.4g}-'
            f'{P[..., -1].max() / PA_PER_BAR:.4g} bar). Choose p_ref '
            'inside every column, or extend the columns.')


def _sum_up_from_bottom(layers, xp):
    """Sums (..., n - 1) layer values from the deepest level up.

    Returns:
        (..., n): the running sum at each level, 0 at the last (deepest)
        one.
    """
    total = xp.cumsum(layers[..., ::-1], axis=-1)[..., ::-1]
    return xp.concatenate([total, xp.zeros(total.shape[:-1] + (1,))], axis=-1)


# Relative slack on comparing p_ref_bar with a column's top pressure.
_P_REF_TOL = 1e-12

# The coldest temperature rebuild_hydrostatic accepts [K].
_MIN_REBUILD_T = 1e-3


def _anchored_columns(T, P, gas_constant, *, p_ref, r_ref, gravity=None,
                      mass=None):
    """Altitudes of each column, z = 0 where P = p_ref (radius r_ref).

    Like hydrostatic_columns (each layer isothermal at the mean of its two
    levels' T; constant g, or g = GM / r^2 integrated exactly in 1/r), but
    p_ref may differ between columns, and P may repeat (a zero-thickness
    layer). Every column must reach p_ref.

    Args:
        T: (nlat, nlon, n) temperature [K], top level first.
        P: (nlat, nlon, n) pressure [Pa], non-decreasing along the last axis.
        gas_constant: Specific gas constant [J/kg/K].
        p_ref: Reference pressure [Pa], a scalar or (nlat, nlon).
        r_ref: Radius [m] at p_ref (needed with mass; else only reported).
        gravity: Constant gravity [m/s^2]; give this or mass.
        mass: Planet mass [kg], for g = GM / r^2.

    Returns:
        (z, g_top): altitudes [m] above the r_ref sphere, and the gravity at
        the highest column top (for the isothermal extension above it).

    Raises:
        ValueError: If the atmosphere is not bound (1/r <= 0) for mass.
    """
    Tl = 0.5 * (T[..., 1:] + T[..., :-1])
    dlnp = np.log(P[..., 1:] / P[..., :-1])
    lnP = np.log(P)
    q = np.broadcast_to(np.log(p_ref), P.shape[:-1])[..., None]
    if gravity is not None:
        z = np.zeros(np.shape(T))
        z[..., :-1] = np.cumsum((gas_constant * Tl * dlnp / gravity)[..., ::-1],
                                axis=-1)[..., ::-1]
        z = z - interp.interp_columns(lnP, q, z)[0]
        return z, float(gravity)
    inv = np.zeros(np.shape(T))
    inv[..., :-1] = -np.cumsum(
        (gas_constant * Tl * dlnp /
         (constants.G * mass))[..., ::-1], axis=-1)[..., ::-1]
    inv = inv - interp.interp_columns(lnP, q, inv)[0] + 1.0 / r_ref
    if np.any(inv <= 0):
        raise ValueError('the atmosphere is not bound (1/r <= 0): too hot or '
                         'too light for this mass (mass is in kg)')
    z = 1.0 / inv - r_ref
    return z, float(constants.G * mass / (r_ref + z[..., 0].max())**2)


def _deep_columns(levels_p, T, k0, surface=None):
    """The levels below a grid's bottom that rebuild_hydrostatic needs.

    Args:
        levels_p: (n,) or (nlat, nlon, n) native pressures [Pa], ascending.
        T: (nlat, nlon, n) native temperatures [K].
        k0: First level kept (the one just above the grid's bottom in the
            column that reaches it highest).
        surface: None, or dict(p=(nlat, nlon) Pa, t=K): a GCM's surface, the
            last level (z = 0 of its hydrostatics).

    Returns:
        A dict for Atmosphere.meta['deep_columns'].
    """
    out = dict(pressure=np.array(levels_p[..., k0:], float),
               temperature=np.array(T[..., k0:], float))
    if surface is not None:
        out['surface_pressure'] = np.array(surface['p'], float)
        out['surface_temperature'] = float(surface['t'])
    return out


def _with_deep_levels(P, T, deep, p_ref):
    """Appends the deep levels (and an isothermal one down to p_ref).

    Each column gets every deep level, those above its own bottom cell
    pressed onto it (a negligible thickness, 1e-9 in ln P, so that the
    nodes stay strictly ascending), then the GCM surface if there is one,
    then a level at p_ref held at the deepest level's T (again negligibly
    thin where the column already reaches p_ref).

    Returns:
        (P, T, n_iso): the extended columns, and how many columns needed the
        isothermal extension.
    """
    Ps, Ts = [np.asarray(P, float)], [np.asarray(T, float)]
    if deep is not None:
        dp_ = np.broadcast_to(deep['pressure'],
                              P.shape[:-1] + np.shape(deep['pressure'])[-1:])
        Ps.append(np.array(dp_, float))
        Ts.append(np.broadcast_to(deep['temperature'],
                                  dp_.shape).astype(float))
        if 'surface_pressure' in deep:
            ps = np.asarray(deep['surface_pressure'], float)[..., None]
            Ps.append(np.array(np.broadcast_to(ps, P.shape[:-1] + (1,))))
            Ts.append(np.full(P.shape[:-1] + (1,),
                              deep['surface_temperature']))
    pr = np.broadcast_to(p_ref, P.shape[:-1])[..., None]
    Ps.append(np.array(pr, float))
    Pc, Tc = np.concatenate(Ps, -1), np.concatenate(Ts, -1)
    need = pr[..., 0] > Pc[..., -2] * (1 + 1e-12)
    Tc = np.concatenate([Tc, Tc[..., -1:]], -1)
    # Strictly ascending: a level shallower than the one above it is put
    # just below it.
    lnp = np.log(Pc)
    lnp = np.maximum.accumulate(lnp - 1e-9 * np.arange(lnp.shape[-1]),
                                axis=-1) + 1e-9 * np.arange(lnp.shape[-1])
    return np.exp(lnp), Tc, int(need.sum())


def _rebuild_anchor(atm, meta, p_ref_bar, r_ref, scale):
    """The reference pressure and radius rebuild_hydrostatic anchors at.

    Args:
        scale: (R, g, mass) of the rebuild.

    Returns:
        (p_ref, r_ref, explicit): p_ref [Pa] a scalar or (nlat, nlon), r_ref
        [m] or None, and whether the anchor is a reference pressure to keep
        in meta (False: the fallback, each column's bottom cell at
        meta['r_bottom']).
    """
    P = np.asarray(atm.pressure, float)
    deep = meta.get('deep_columns')
    if meta.get('anchor_gcm_surface') and deep is not None and (
            'surface_pressure' in deep):
        default = (np.asarray(deep['surface_pressure'], float),
                   meta.get('r_ref'), True)
    elif meta.get('p_ref_bar') is not None and meta.get('r_ref') is not None:
        default = (float(meta['p_ref_bar']) * PA_PER_BAR, float(meta['r_ref']),
                   True)
    else:
        default = (P[..., -1], meta.get('r_bottom'), False)
    if p_ref_bar is None and r_ref is None:
        return default
    if r_ref is not None:
        _require_positive(r_ref, 'r_ref [m]')
    if p_ref_bar is None:
        if not default[2]:
            raise ValueError(
                'rebuild_hydrostatic: r_ref needs p_ref_bar here (the '
                'atmosphere has no reference pressure in its meta)')
        return default[0], float(r_ref), True
    _require_positive(p_ref_bar, 'p_ref_bar')
    p_ref = float(p_ref_bar) * PA_PER_BAR
    top = P[..., 0]
    if np.any(p_ref < top * (1 - _P_REF_TOL)):
        i, j = np.unravel_index(np.argmax(top), top.shape)
        raise ValueError(
            f'rebuild_hydrostatic: p_ref_bar={p_ref_bar:g} is above the top '
            f'of {int(np.sum(p_ref < top * (1 - _P_REF_TOL)))} column(s); '
            f'the worst is lat index {i}, lon index {j} (lat '
            f'{np.asarray(atm.lat)[i]:g}, lon {np.asarray(atm.lon)[j]:g}), '
            f'whose top is {top[i, j] / PA_PER_BAR:.4g} bar. No radius can '
            'be placed above a column. Use p_ref_bar >= '
            f'{top.max() / PA_PER_BAR:.4g} bar, or build the atmosphere '
            'with a lower top pressure')
    if r_ref is None and default[1] is not None:
        # The current atmosphere's mean radius at p_ref.
        T = np.asarray(atm.temperature, float)
        Pc, Tc, _ = _with_deep_levels(P, T, deep, np.maximum(p_ref, default[0]))
        R, g, mass = scale
        z, _ = _anchored_columns(Tc, Pc, R, p_ref=default[0],
                                 r_ref=default[1], gravity=g, mass=mass)
        zq = interp.interp_columns(np.log(Pc),
                                   np.full(P.shape[:-1] + (1,), np.log(p_ref)),
                                   z)[0]
        r_ref = float(default[1] + np.mean(zq))
    return p_ref, (None if r_ref is None else float(r_ref)), True


def rebuild_hydrostatic(atm,
                        temperature,
                        n_levels=None,
                        *,
                        gas_constant=None,
                        gravity=None,
                        p_ref_bar=None,
                        r_ref=None,
                        verbose=True):
    """Returns an Atmosphere with a new temperature, in hydrostatic balance.

    Each cell keeps its pressure and gets the new T, and the columns'
    altitudes follow from the hypsometric equation, dz = (R / g) T_layer
    d ln P with T_layer the mean of the two bounding levels: constant g (as
    read_rm / the GCM, and read_tp_table(gravity=...)), or g = GM / r^2 for
    a read_tp_table(mass=...) or read_rm(vary_gravity=True) atmosphere
    (meta['mass']). Every column is anchored at a reference pressure: its
    radius there is r_ref (the reference surface is a sphere), and the
    layers above it respond to the new temperature.

    The anchor (p_ref_bar, r_ref) defaults to the one the atmosphere was
    built with:

    - read_rm: the GCM's own surface (surfp_bar, 100 bar on the RM runs,
      at each column's surface-pressure perturbation, as the GCM's
      hydrostatics have it) at the GCM's radius RADEA. read_rm keeps the
      native levels between the grid's bottom (p_bottom_bar) and that
      surface in meta['deep_columns'], so the layers below the grid also
      respond, and with_temperature(lambda T: T + 300) matches re-reading
      a GCM run whose fort.26 is 300 K hotter (to ~2 ppm in transit depth
      on the tutorial run), whatever p_bottom_bar.
    - read_tp_table: its p_ref_bar and r_planet (with the table's deeper
      levels kept the same way).
    - Otherwise (an atmosphere built by hand): each column's bottom cell
      stays at meta['r_bottom'].

    How the deep levels' temperatures change: a callable temperature is
    applied to them too; for an array, each column's deep levels shift by
    its bottom cell's change. Below the deepest level the data reach (e.g.
    a p_ref_bar deeper than a table), the column is isothermal at that
    level's T (with an INFO note).

    The reference pressure is a modelling choice: on the tutorial run,
    anchoring at 10 instead of 1 bar (the old behaviour, with the grid's
    bottom pinned) moves a T + 300 K transit depth by ~230 ppm. In a
    retrieval, fix p_ref_bar and fit r_ref (they are degenerate). This
    function is NumPy, not JAX: r_ref is not differentiable here (with
    constant g it only shifts meta['r_bottom'], which the spectra take as a
    plain number).

    The columns are then regridded onto one uniform altitude grid
    (regrid_uniform_altitude) that reaches the new highest column top, so a
    hotter atmosphere gets a taller grid; above a column's own top P
    continues isothermally. Its bottom is the lowest altitude where a column
    reaches the old grid's bottom pressure, raised if needed to the highest
    column bottom (anchored columns no longer line up). Winds are carried
    along with their cells. The mean molecular weight does not change
    (chemistry that changes mu is not followed). Clouds made of per-cell
    arrays (read_rm's condensate clouds) are dropped, since their placement
    follows the temperature; clouds that are functions of (T, P)
    (gray_deck, power_law_haze) are kept and evaluated on the new grid. The
    R and g (or mass) and the anchor used are written to the new meta.

    Args:
        atm: The Atmosphere.
        temperature: (nlat, nlon, ntau) array on atm's cells, or a function
            of the temperature (e.g. lambda T: T + 1000), applied to atm's
            cells and to its deep levels.
        n_levels: Levels of the new grid (an integer >= 2; None, the
            default: as atm).
        gas_constant: Specific gas constant [J/kg/K]; default atm.meta's
            (set by read_rm and read_tp_table).
        gravity: Constant gravity [m/s^2]; default atm.meta's (set by
            read_rm and read_tp_table(gravity=...)). Given here, it replaces
            a meta['mass'].
        p_ref_bar: Reference pressure [bar] (default: see above). It must
            not lie above any column's top (the pressure of its level 0).
        r_ref: Radius [m] at p_ref_bar. Default: the atmosphere's own (with
            a p_ref_bar given here, the mean radius of that pressure over
            the columns of atm).
        verbose: Log the INFO note about an isothermal extension below the
            data.

    Returns:
        A new Atmosphere.

    Raises:
        ValueError: If the temperature has the wrong shape or is not
            positive, gas_constant, gravity, p_ref_bar or r_ref is not
            positive, p_ref_bar lies above the top of any column, r_ref is
            given without a reference pressure, or only
            one of the gas constant and gravity (or mass) is known. With
            neither, R / g is measured from atm's own columns.
    """
    if n_levels is not None:
        _check_n_levels(n_levels, 'rebuild_hydrostatic', ' (or None: as atm)')
    kept, dropped = _rebuildable_clouds(getattr(atm, 'clouds', None) or [])
    if dropped:
        _logger.warning(
            'rebuild_hydrostatic: dropping %s (their placement follows the '
            'temperature; re-read or rebuild them for the new temperature '
            'field)', ', '.join(dropped))
    T_old = np.asarray(atm.temperature, float)
    T = np.asarray(
        temperature(T_old) if callable(temperature) else temperature, float)
    if T.shape != T_old.shape:
        raise ValueError(
            f'temperature has shape {T.shape}, the atmosphere {T_old.shape}')
    if not np.all(np.isfinite(T)):
        raise ValueError(f'temperature has {np.sum(~np.isfinite(T))} '
                         'non-finite (NaN or inf) cells')
    if np.any(T <= 0):
        raise ValueError('temperature must be positive')
    if T.min() < _MIN_REBUILD_T:
        raise ValueError(
            f'temperature reaches {T.min():.3g} K: below {_MIN_REBUILD_T:g} K '
            'the scale height vanishes and the column collapses (is it in '
            'the right units?)')
    P = np.asarray(atm.pressure, float)
    meta = dict(atm.meta, hydrostatic_rebuild=True)
    meta.pop('cloud_species', None)
    if isinstance(meta.get('extend_top'), dict):
        # Its levels are regridded with the rest: only what was done holds.
        meta['extend_top'] = {
            k: v for k, v in meta['extend_top'].items() if k != 'n_levels'
        }
    R = gas_constant if gas_constant is not None else meta.get('gas_constant')
    g = gravity if gravity is not None else meta.get('gravity')
    mass = meta.get('mass') if g is None else None
    if R is not None and (g is not None or mass is not None):
        _require_positive(R, 'gas_constant [J/kg/K]')
        meta['gas_constant'] = float(R)
        if g is not None:
            _require_positive(g, 'gravity [m/s^2]')
            meta['gravity'] = float(g)
            meta.pop('mass', None)
            meta.pop('surface_gravity', None)
    elif R is None and g is None and mass is None:
        # R / g = dz / (T_layer d ln P), measured from the old columns; the
        # regrid only uses the ratio, so it gets gas_constant = R / g and
        # gravity = 1.
        dz = np.diff(np.asarray(atm.z, float))[None, None, :]
        dlnp = np.diff(np.log(P), axis=-1)
        R = float(
            np.median(-dz / (0.5 * (T_old[..., 1:] + T_old[..., :-1]) * dlnp)))
        g = 1.0
    else:
        known = 'the gas constant' if R is not None else 'gravity (or mass)'
        missing = 'gravity=' if R is not None else 'gas_constant='
        raise ValueError(
            f'rebuild_hydrostatic: only {known} is known (from the arguments '
            f'or atm.meta); pass {missing} too, so the scale height R T / g '
            'is not half guessed')
    p_ref, r_anchor, explicit = _rebuild_anchor(atm, meta, p_ref_bar, r_ref,
                                                (R, g, mass))
    if mass is not None and r_anchor is None:
        raise ValueError(
            "rebuild_hydrostatic: meta['mass'] needs meta['r_bottom'] "
            '(the radius of the grid\'s bottom [m]) or r_ref for '
            'g = GM / r^2')
    # The deep levels, with the new temperature.
    deep = meta.get('deep_columns')
    if deep is not None:
        Td = np.asarray(deep['temperature'], float)
        Td = (np.asarray(temperature(Td), float) if callable(temperature) else
              Td + (T[..., -1] - T_old[..., -1])[..., None])
        if Td.shape != np.shape(deep['temperature']) or np.any(
                ~np.isfinite(Td)) or np.any(Td <= 0):
            raise ValueError(
                'the temperature function gives invalid (non-finite, '
                'non-positive or reshaped) temperatures on the deep levels '
                "kept in atm.meta['deep_columns']")
        deep = dict(deep, temperature=Td)
        meta['deep_columns'] = deep
    Pc, Tc, n_iso = _with_deep_levels(P, T, deep, p_ref)
    if n_iso and verbose:
        _logger.info(
            'rebuild_hydrostatic: %d of %d columns end above the reference '
            'pressure (%.4g bar); they are taken as isothermal (at their '
            'deepest T) down to it', n_iso, P[..., 0].size,
            np.max(p_ref) / PA_PER_BAR)
    z_all, g_top = _anchored_columns(Tc,
                                     Pc,
                                     R,
                                     p_ref=p_ref,
                                     r_ref=r_anchor,
                                     gravity=g,
                                     mass=mass)
    z_nat = z_all[..., :P.shape[-1]]
    scale = dict(gas_constant=R, gravity=g_top)
    if mass is not None:
        scale.update(mass=mass, r_ref=r_anchor)
    (z, Pq, Tq, uq,
     vq), z_bot = regrid_uniform_altitude(z_nat,
                                          P,
                                          T,
                                          np.asarray(atm.vel_ew, float),
                                          np.asarray(atm.vel_ns, float),
                                          n_levels or T.shape[-1],
                                          p_bottom_pa=P[..., -1].min(),
                                          lat=np.asarray(atm.lat),
                                          lon=np.asarray(atm.lon),
                                          z_floor=z_nat[..., -1].max(),
                                          **scale)
    if r_anchor is not None:
        meta['r_bottom'] = float(r_anchor + z_bot)
    else:
        meta.pop('r_bottom', None)
    if explicit:
        meta['p_ref_bar'] = (meta.get(
            'p_ref_bar',
            float(np.median(p_ref)) / PA_PER_BAR) if p_ref_bar is None else
                             float(p_ref_bar))
        meta['r_ref'] = r_anchor
        if p_ref_bar is not None:
            meta['anchor_gcm_surface'] = False
    return Atmosphere(np.array(atm.lat, float),
                      np.array(atm.lon, float),
                      z,
                      Pq,
                      Tq,
                      uq,
                      vq,
                      meta=meta,
                      clouds=kept,
                      native_top_z=_rebuilt_native_top(atm, z_nat, T) -
                      z_bot).validate()


def _rebuildable_clouds(cloud_list):
    """Splits clouds into those valid on a rebuilt grid and the rest.

    A clouds.Cloud whose fields are all functions of (T, P) (gray_deck,
    power_law_haze, user callables) is evaluated on whatever grid it meets,
    so it stays; clouds with per-cell arrays (read_rm's BinnedCloud, array
    fields) are placed on the old grid and are dropped.

    Returns:
        (kept, dropped_names).
    """
    kept, dropped = [], []
    for c in cloud_list:
        fields = [getattr(c, n, None) for n in ('field', 'albedo_field',
                                                 'asymmetry_field')]
        if isinstance(c, clouds_lib.Cloud) and callable(fields[0]) and all(
                f is None or callable(f) for f in fields[1:]):
            kept.append(c)
        else:
            dropped.append(getattr(c, 'name', 'a cloud'))
    return kept, dropped


def _rebuilt_native_top(atm, z_nat, temperature=None):
    """Returns the altitude of atm's native tops in rebuilt columns.

    Args:
        atm: The Atmosphere before rebuild_hydrostatic.
        z_nat: (nlat, nlon, ntau) the rebuilt altitudes of atm's cells.
        temperature: (nlat, nlon, ntau) the new temperature, or None. A
            column whose cells above its old native top are no longer
            isothermal (the caller wrote its own temperatures there) is
            all its own data now: its native top is its top cell, so the
            opacity-range check sees those cells.

    Returns:
        (nlat, nlon) altitude [m], in z_nat's frame: the rebuilt altitude of
        each column's native top (at the same fraction of the way between
        the two cells around it), or of its top cell if atm has no
        native_mask (every cell is its own data).
    """
    mask = getattr(atm, 'native_mask', None)
    if mask is None:
        return z_nat[..., 0]
    written = np.zeros(mask.shape[:2], bool)
    if temperature is not None:
        # The extension's cells were written by the caller if they changed
        # differently from the column's top native cell (a uniform change,
        # T + 100 or T * 1.1, moves both alike).
        change = np.asarray(temperature, float) - np.asarray(
            atm.temperature, float)
        ext = ~mask
        top_native = np.argmax(mask, axis=-1)
        d_top = _take_level(change, top_native)[..., None]
        t_top = _take_level(np.asarray(temperature, float), top_native)
        tol = np.maximum(1.0, 0.01 * np.abs(t_top))[..., None]
        written = np.any(ext & (np.abs(change - d_top) > tol), axis=-1)
    z = np.asarray(atm.z, float)
    top = np.asarray(atm.native_top_z, float)
    # Old cells strictly above the native top; the top lies between cells
    # k - 1 and k.
    k = (z > top[..., None] + 1e-9 * abs(z[0] - z[-1])).sum(-1)
    kk = np.maximum(k, 1)
    w = (top - z[kk]) / (z[kk - 1] - z[kk])
    lower = _take_level(z_nat, kk)
    upper = _take_level(z_nat, kk - 1)
    return np.where((k == 0) | written, z_nat[..., 0],
                    lower + w * (upper - lower))


_TABLE_ALIASES = {
    'lat': ('lat', 'latitude'),
    'lon': ('lon', 'longitude'),
    'p_bar': ('p_bar', 'p', 'pressure', 'pressure_bar', 'press'),
    'T': ('t', 'temp', 'temperature', 't_k'),
    'u': ('u', 'vel_ew', 'u_wind'),
    'v': ('v', 'vel_ns', 'v_wind')
}

# Units a text table's header may give in brackets, e.g. 'P (bar)', per
# column; any other unit on these columns is an error.
_TABLE_UNITS = {
    'lat': ('deg', 'degree', 'degrees', 'degrees_north'),
    'lon': ('deg', 'degree', 'degrees', 'degrees_east'),
    'p_bar': ('bar',),
    'T': ('k', 'kelvin'),
    'u': ('m/s', 'm s-1', 'm s^-1', 'ms-1'),
    'v': ('m/s', 'm s-1', 'm s^-1', 'ms-1')
}
# A Fortran double-precision exponent, '1.5D+03'.
# A whitespace-separated header name, with a unit in brackets after it.
_HEADER_TOKEN = re.compile(r'\S+(?:\s*[(\[][^)\]]*[)\]])?')
_FORTRAN_EXPONENT = re.compile(r'(?<=[0-9.])[dD](?=[+-]?[0-9])')


def _table_columns(source, delimiter=None):
    """Extracts lat, lon, p_bar, T[, u, v] arrays from a table.

    Args:
        source: A path, or a mapping (dict, DataFrame, structured array).
        delimiter: Column delimiter of a text file; None means detect comma,
            semicolon or whitespace.

    Returns:
        {name: array} for the columns found, keyed by the _TABLE_ALIASES
        names.

    Raises:
        ValueError: If a required column (lat, lon, p_bar, T) is missing, a
            header gives a column in other units, or a text line is not a
            row of numbers.
    """
    units = {}
    if isinstance(source, (str, os.PathLike)):
        source, units = _read_text_table(source, delimiter)
    given = {}
    keys = {
        str(k).lower(): k
        for k in (source.columns if hasattr(source, 'columns') else source.
                  dtype.names if hasattr(source, 'dtype') else source.keys())
    }
    out = {}
    for name, aliases in _TABLE_ALIASES.items():
        hit = next((keys[a] for a in aliases if a in keys), None)
        if hit is None and name in ('lat', 'lon', 'p_bar', 'T'):
            raise ValueError(f'table has no {name} column (looked for '
                             f'{aliases}; found {sorted(keys)})')
        if hit is not None:
            _check_header_unit(name, hit, units.get(hit))
            given[name] = units.get(hit)
            out[name] = np.asarray(source[hit], float).ravel()
    n = {k: v.size for k, v in out.items()}
    if len(set(n.values())) != 1:
        raise ValueError(f'table columns have different lengths: {n}')
    if not next(iter(n.values())):
        raise ValueError('the table has no rows')
    for k, v in out.items():
        bad = ~np.isfinite(v)
        if np.any(bad):
            raise ValueError(f'table column {k} has {bad.sum()} non-finite '
                             f'values (nan / inf), first in row '
                             f'{np.argmax(bad)} (counting data rows from 0)')
    return out, given


def _read_text_table(path, delimiter):
    """Reads a text table into columns.

    The file may start with a byte-order mark, use ',', ';' or whitespace
    between columns, write Fortran exponents ('1.5D+03'), and give units
    in the header ('P (bar)'). '#' starts a comment, also at the end of a
    line. With no header line, a comment line right before the data that
    names at least four known columns ('# lat lon p T u v', as
    np.savetxt(header=...) writes) is taken as the header.

    Args:
        path: The file.
        delimiter: Column delimiter; None means detect it from the first
            line.

    Returns:
        ({lower-case column name: array}, {column name: unit or None}).

    Raises:
        ValueError: If the file has no data, or a line is not a row of
            numbers.
    """
    rows, comment = [], None
    with open(path, encoding='utf-8-sig') as fh:
        for n, ln in enumerate(fh):
            text, _, note = ln.partition('#')
            if text.strip():
                rows.append((n + 1, _FORTRAN_EXPONENT.sub('e', text)))
            elif note.strip() and not rows:
                comment = (n + 1, note)
    if not rows:
        raise ValueError(f'{path}: no data (the file is empty, or all '
                         'comments)')
    if delimiter is None:
        delimiter = next((d for d in (',', ';') if d in rows[0][1]), None)
    first = rows[0][1].split(delimiter)
    # A header has a token that is not a number ('nan' and 'inf' are
    # numbers here: rows holding them are data, rejected later).
    has_header = not all(_is_number(tok) for tok in first)
    if not has_header and comment is not None and _names_columns(
            comment[1], delimiter, len(first)):
        # np.savetxt's commented header: the column names, as a header.
        rows.insert(0, comment)
        has_header = True
        first = comment[1].split(delimiter)
    if has_header and len(rows) < 2:
        raise ValueError(f'{path}: a header but no data rows')
    body = rows[1:] if has_header else rows
    try:
        data = np.loadtxt([ln for _, ln in body], delimiter=delimiter, ndmin=2)
    except ValueError as e:
        bad = _bad_table_line(body, delimiter)
        if bad is None:
            raise
        raise ValueError(f'{path}: {bad}') from e
    if not has_header:
        names = ['lat', 'lon', 'p_bar', 't', 'u', 'v'][:data.shape[1]]
        return {n: data[:, i] for i, n in enumerate(names)}, {}
    # With whitespace between columns, a unit after a space ('P (bar)')
    # belongs to the name before it.
    names = (first
             if delimiter is not None else _HEADER_TOKEN.findall(rows[0][1]))
    header = [_split_unit(t.strip().strip('"').lower()) for t in names]
    if len(header) > data.shape[1]:
        raise ValueError(f'{path}: the header names {len(header)} columns '
                         f'({rows[0][1].strip()[:60]!r}), the rows have '
                         f'{data.shape[1]}')
    return ({n: data[:, i] for i, (n, _) in enumerate(header)}, dict(header))


def _names_columns(text, delimiter, n_columns):
    """Whether a comment line is a header for n_columns columns.

    It must name >= 4 of read_tp_table's columns and have exactly one token
    per data column (as np.savetxt(header=...) writes), so a descriptive
    comment ('# GCM output: lat lon p T u v (deg, deg, bar, ...)') is left
    alone and the file reads in the default column order.
    """
    tokens = (text.split(delimiter)
              if delimiter is not None else _HEADER_TOKEN.findall(text))
    tokens = [t for t in tokens if t.strip()]
    names = {_split_unit(t.strip().strip('"').lower())[0] for t in tokens}
    known = {a for aliases in _TABLE_ALIASES.values() for a in aliases}
    return len(tokens) == n_columns and len(names & known) >= 4


def _split_unit(token):
    """Splits a header token such as 'p (bar)' into ('p', 'bar').

    Returns:
        (name, unit), unit None if the token has no bracketed suffix.
    """
    m = re.fullmatch(r'(.*?)\s*[(\[]\s*([^)\]]*?)\s*[)\]]', token)
    if m is None or not m.group(1):
        return token, None
    return m.group(1).strip('"'), m.group(2)


def _check_header_unit(name, column, unit):
    """Raises ValueError if a header gives a column in other units.

    Args:
        name: The _TABLE_ALIASES name the column was taken as.
        column: The header's column name, for the message.
        unit: The unit the header gives (lower case), or None.

    Raises:
        ValueError: If unit is not one read_tp_table reads for name.
    """
    if unit is None or unit in _TABLE_UNITS[name]:
        return
    raise ValueError(f'the header gives column {column!r} in {unit!r}; '
                     f'read_tp_table reads it in {_TABLE_UNITS[name][0]!r}: '
                     'convert the column (and its header)')


def _bad_table_line(rows, delimiter):
    """Describes the first line that is not a row of numbers like the first.

    Args:
        rows: [(line number, text)] of the data lines.
        delimiter: The column delimiter (None: whitespace).

    Returns:
        A message naming the line, or None if every line looks fine.
    """
    ncol = len(rows[0][1].split(delimiter))
    for n, text in rows:
        tokens = text.split(delimiter)
        if not all(_is_number(t) for t in tokens):
            return (f'line {n} ({text.strip()[:60]!r}) is not a row of '
                    'numbers; remove it (or start it with #)')
        if len(tokens) != ncol:
            return (f'line {n} has {len(tokens)} columns, the first data '
                    f'row {ncol}')
    return None


def _is_number(token):
    """Returns whether a text token parses as a float."""
    try:
        float(token)
    except ValueError:
        return False
    return True


def read_tp_table(source,
                  r_planet,
                  gravity=None,
                  mass=None,
                  mu=2.3,
                  p_ref_bar=None,
                  n_levels=60,
                  p_bottom_bar=None,
                  omega=None,
                  delimiter=None,
                  extend_top=None,
                  extend_top_kind='isothermal'):
    """Builds a 3D atmosphere from a plain table of temperature on levels.

    The table holds temperature (and optionally winds) on pressure levels;
    no GCM files are needed.

    Hydrostatics are per column, each layer isothermal at the mean of its
    two levels' T: dz = (k T / mu m_u g) d ln P, with g either constant
    (gravity=) or GM / r^2 integrated exactly (mass=). Then the columns are
    put on one uniform altitude grid
    from the highest column top to the bottom (regrid_uniform_altitude:
    ln P, T, winds linear in altitude; above a column's top, isothermal at
    the top T).

    Args:
        source: A text file (comma-, semicolon- or whitespace-separated,
            '#' comments; Fortran 'D' exponents are read)
            or a dict / pandas DataFrame / structured array, in long format:
            one row per (lat, lon, pressure), with columns lat [deg], lon
            [deg] (0 = substellar), p_bar [bar], T [K], and optionally u, v
            [m/s] (east, north). A header line names the columns (aliases
            accepted: latitude, longitude, pressure, temperature, vel_ew,
            vel_ns, ...), optionally with units in brackets, which must be
            these ('P (bar)', 'T [K]'); without one they are taken in that
            order. Every
            (lat, lon) column needs the same number of pressure levels; the
            pressures themselves may differ between columns. Rows can come
            in any order.
        r_planet: Radius [m] at pressure p_ref_bar. Every column is put at
            this radius at p_ref_bar, i.e. the p_ref_bar surface is taken to
            be a sphere. That is best where the atmosphere is close to
            horizontally uniform, i.e. deep: a GCM anchors its columns at its
            own deep surface (100 bar for the RM runs), and higher up its
            isobars are not spheres. The tutorial GCM's 1-bar level spans
            0-205 km in altitude, so writing it to a table that stops at 1
            bar and reading it back (p_ref = 1 bar) lowers the limb by ~130
            km: ~80 ppm in transit depth. So include the deep levels in the
            table when you have them; p_ref_bar itself must be a pressure
            every column reaches (the default, p_bottom_bar, is).
        gravity: Constant gravity [m/s^2] (as the RM GCM, and read_rm's
            default). Give exactly one of gravity and mass. A warning says
            when the grid is more than 5% of the radius deep, where constant
            g puts the upper atmosphere too low (use mass= there).
        mass: Planet mass [kg], for g = GM / r^2 (as read_rm's
            vary_gravity=True): hydrostatics, the regrid (ln P linear in
            1 / r) and the extension above each column all use it.
        mu: Mean molecular weight [amu], a scalar.
        p_ref_bar: Pressure [bar] at which the columns are at r_planet
            (default: p_bottom_bar). It must lie within every column's
            pressure range, and should be no shallower than p_bottom_bar
            (else columns of different depths can end above the grid's
            bottom, which is an error). with_temperature keeps this anchor
            (meta['p_ref_bar'], meta['r_ref']), and the table's levels below
            the grid (meta['deep_columns']), so that they respond to a new
            temperature too.
        n_levels: Levels of the uniform altitude grid the columns are put
            on.
        p_bottom_bar: Pressure of the grid's bottom (z = 0) [bar]. Default:
            the shallowest of the columns' deepest pressures, so every
            column reaches it; a larger value is an error.
        omega: Rotation rate [rad/s], stored in meta for Doppler (else pass
            rotation_period_days to the spectra).
        delimiter: Column delimiter of a text file; None means detect it.
        extend_top: Add levels above the top, this many scale heights
            (Atmosphere.extend_top); None (default) adds none.
        extend_top_kind: 'isothermal' (winds 0 above the top) or
            'barotropic' (the top winds carried up).

    Returns:
        An Atmosphere with meta['r_bottom'] set, ready for
        spectra.transmission / spectra.emission.

    Raises:
        ValueError: If not exactly one of gravity and mass is given, mu is
            not a scalar or below 0.5 amu, r_planet, gravity or mass is not
            positive, rows repeat a (lat, lon, p) or coordinates differ only
            by float noise, a line of the file is not numbers, the columns
            have different level counts,
            p_ref_bar or p_bottom_bar is outside some column's pressures,
            the table looks like it is in other units (P in Pa, longitude in
            radians) or has non-finite values, or it is otherwise invalid.
    """
    if (gravity is None) == (mass is None):
        raise ValueError(
            'give exactly one of gravity= (constant g) or mass= (g = GM/r^2)')
    if np.ndim(mu) != 0:
        raise ValueError('mu must be a scalar')
    _check_table_planet(r_planet, gravity, mass, mu, omega)
    _check_n_levels(n_levels, 'read_tp_table')
    for name, value in (('p_bottom_bar', p_bottom_bar), ('p_ref_bar',
                                                          p_ref_bar)):
        if value is not None:
            _require_positive(value, f'{name} [bar]')
    cols, units = _table_columns(source, delimiter)
    _check_table_units(cols, units)
    lat, lon = np.unique(cols['lat']), np.unique(cols['lon'])
    _check_distinct(lat, 'latitude')
    _check_distinct(lon, 'longitude')
    il, jl = np.searchsorted(lat,
                             cols['lat']), np.searchsorted(lon, cols['lon'])
    # Rows by column, then by pressure ascending (top first, the package's
    # level order).
    order = np.lexsort((cols['p_bar'], jl, il))
    _check_duplicate_rows(cols, il[order], jl[order], order, lat, lon)
    counts = np.zeros((lat.size, lon.size), int)
    np.add.at(counts, (il, jl), 1)
    if counts.min() == 0 or counts.min() != counts.max():
        raise ValueError(
            'every (lat, lon) column needs the same number of pressure '
            f'levels; found {counts.min()} to {counts.max()} on a '
            f'{lat.size} x {lon.size} grid')
    nP = counts[0, 0]
    shape = (lat.size, lon.size, nP)
    P = cols['p_bar'][order].reshape(shape) * PA_PER_BAR  # Pa
    T = cols['T'][order].reshape(shape)
    u = cols['u'][order].reshape(shape) if 'u' in cols else np.zeros(shape)
    v = cols['v'][order].reshape(shape) if 'v' in cols else np.zeros(shape)
    if np.any(np.diff(P, axis=-1) <= 0):
        raise ValueError('repeated pressure within a column')
    if np.any(T <= 0) or np.any(P <= 0):
        raise ValueError('T and P must be positive')

    # Specific gas constant [J/kg/K].
    gas_constant = constants.K_B / (mu * constants.AMU)
    p_bottom = P[
        ..., -1].min() if p_bottom_bar is None else p_bottom_bar * PA_PER_BAR
    p_ref = p_bottom if p_ref_bar is None else p_ref_bar * PA_PER_BAR
    for name, p in (('p_bottom_bar', p_bottom), ('p_ref_bar', p_ref)):
        # np.interp would silently clamp outside a column's range.
        outside = (p < P[..., 0] * (1 - 1e-12)) | (p > P[..., -1] * (1 + 1e-12))
        if np.any(outside):
            raise ValueError(
                f'{name}={p / PA_PER_BAR:.4g} is outside the pressure range of '
                f'{outside.sum()} of the {outside.size} columns: '
                f'{_name_columns(outside, np.log(P), lat, lon)}. Choose a '
                'pressure every column reaches (deepest common: '
                f'{P[..., -1].min() / PA_PER_BAR:.4g} bar), or extend the '
                'table.')
    # Each column's altitudes, z = 0 at p_ref (radius r_planet).
    z_nat, g_top = hydrostatic_columns(T,
                                       P,
                                       gas_constant,
                                       gravity=gravity,
                                       mass=mass,
                                       r_ref=r_planet,
                                       p_ref=p_ref)
    (zq, Pq, Tq, uq, vq), z_bot = regrid_uniform_altitude(
        z_nat,
        P,
        T,
        u,
        v,
        n_levels,
        gas_constant=gas_constant,
        gravity=g_top,
        p_bottom_pa=p_bottom,
        lat=lat,
        lon=lon,
        mass=mass if gravity is None else None,
        r_ref=r_planet)
    meta = dict(source=paths.portable_path(source) if isinstance(
        source, (str, os.PathLike)) else 'table',
                r_bottom=float(r_planet + z_bot),
                mu=float(mu),
                gas_constant=gas_constant,
                omega=omega,
                p_ref_bar=p_ref / PA_PER_BAR,
                r_ref=float(r_planet),
                p_bottom_bar=p_bottom / PA_PER_BAR,
                # The table's levels below the grid, for rebuild_hydrostatic.
                deep_columns=_deep_columns(
                    P, T, max(0, int(np.min(np.sum(P < p_bottom, -1))) - 1)))
    if gravity is not None:
        # rebuild_hydrostatic reads gravity / gas_constant.
        meta['gravity'] = float(gravity)
        _warn_constant_gravity(
            zq[0], r_planet + z_bot, meta['source'],
            'pass mass= (GM / r^2 = gravity at r_planet: mass = gravity '
            'r_planet^2 / G)')
    else:
        meta['mass'] = float(mass)
    atm = Atmosphere(lat,
                     lon,
                     zq,
                     Pq,
                     Tq,
                     uq,
                     vq,
                     meta=meta,
                     native_top_z=z_nat[..., 0] - z_bot).validate()
    if extend_top is not None:
        atm = atm.extend_top(extend_top, kind=extend_top_kind)
    return atm


def _check_table_planet(r_planet, gravity, mass, mu, omega):
    """Checks read_tp_table's planet parameters.

    Logs a warning with a unit hint for implausible values.

    Raises:
        ValueError: If r_planet, gravity or mass (whichever is given) or mu
            is not a finite positive number, mu is below 0.5 amu, or omega
            is not finite.
    """
    # Atmosphere.validate warns if the radius (meta['r_bottom']) does not
    # look like metres.
    _require_positive(r_planet, 'r_planet [m]')
    if gravity is not None:
        _require_positive(gravity, 'gravity [m/s^2]')
        _warn_outside(gravity, 'gravity [m/s^2]', _GRAVITY_PLAUSIBLE,
                      'is it in m/s^2 (SI, not cgs; not log g)?')
    else:
        _require_positive(mass, 'mass [kg]')
        _warn_outside(mass, 'mass [kg]', _MASS_PLAUSIBLE_KG, 'is it in kg?')
    _require_positive(mu, 'mu [amu]')
    if mu < _MU_MIN_AMU:
        raise ValueError(f'mu = {mu:.4g}, but no gas has a mean molecular '
                         f'weight below {_MU_MIN_AMU} amu (fully ionised '
                         'hydrogen): mu is in amu (e.g. 2.3), not kg/mol or '
                         'kg')
    _warn_outside(mu, 'mu [amu]', (_MU_MIN_AMU, _MU_MAX_AMU),
                  'is it in amu (H2/He gas: ~2.3)?')
    _check_omega(omega, 'omega')


def _check_distinct(values, what, tol=1e-4):
    """Raises ValueError if two grid coordinates differ only by float noise.

    Args:
        values: Sorted unique coordinates [deg].
        what: 'latitude' or 'longitude', for the message.
        tol: Smallest real grid spacing [deg].

    Raises:
        ValueError: If two values are closer than tol.
    """
    gaps = np.diff(values)
    if gaps.size and gaps.min() < tol:
        k = int(np.argmin(gaps))
        raise ValueError(
            f'the {what}s {values[k]:.10g} and {values[k + 1]:.10g} differ by '
            f'only {gaps[k]:.2g} deg: float noise in the coordinates? Each '
            f'grid {what} must be written the same way in every row (round '
            'them, e.g. np.round(x, 4))')


def _check_duplicate_rows(cols, il, jl, order, lat, lon):
    """Raises ValueError if two rows share (lat, lon, p).

    Args:
        cols: _table_columns' {name: array}.
        il: Each sorted row's latitude index.
        jl: Each sorted row's longitude index.
        order: The rows' order, by column, then pressure.
        lat: (nlat,) the grid latitudes.
        lon: (nlon,) the grid longitudes.

    Raises:
        ValueError: If a (lat, lon, p) triple repeats: duplicated rows if
            the temperatures agree too, else two temperatures at one point
            (are the T and p columns swapped?).
    """
    p = cols['p_bar'][order]
    same = (np.diff(il) == 0) & (np.diff(jl) == 0) & (np.diff(p) == 0)
    if not np.any(same):
        return
    k = int(np.argmax(same))
    where = f'lat {lat[il[k]]:g}, lon {lon[jl[k]]:g}, p {p[k]:g} bar'
    T = cols['T'][order]
    if np.all(np.diff(T)[same] == 0):
        raise ValueError(
            f'{same.sum()} duplicate rows (the same lat, lon, p and T), e.g. '
            f'{where}: is (part of) the table in the file twice?')
    raise ValueError(
        f'repeated pressure within a column: {same.sum()} rows repeat the '
        f'(lat, lon, p) of another with a different T, e.g. {where}. Are the '
        'T and p columns swapped?')


def _check_table_units(cols, units=None):
    """Catches tables in other units than read_tp_table's.

    Args:
        cols: _table_columns' {name: array}.
        units: _table_columns' {name: unit the header gives, or None}.

    Logs a warning for pressures that look like Pa or mbar without being
    deep enough to be sure, and for implausible temperatures.

    Raises:
        ValueError: If the pressures look like Pa, the longitudes like
            radians, a latitude is outside [-90, 90], or a temperature is
            not positive.
    """
    p_max = cols['p_bar'].max()
    if p_max > _MAX_PLAUSIBLE_P_BAR:
        raise ValueError(
            f'the deepest pressure is {p_max:.3g} bar: is the table in Pa? '
            'read_tp_table wants bar (divide by 1e5)')
    lat, lon = np.unique(cols['lat']), np.unique(cols['lon'])
    if np.any(np.abs(lat) > 90):
        raise ValueError(f'latitudes run {lat.min():g} to {lat.max():g}; '
                         'they must be in [-90, 90] deg')
    if lon.size > 2 and lon[-1] - lon[0] < 7:
        raise ValueError(
            f'longitudes span only {lon[-1] - lon[0]:.3g}: are they in '
            'radians? read_tp_table wants degrees, with the substellar '
            'point at 0')
    p_min = cols['p_bar'].min()
    if (units or {}).get('p_bar') is None and p_min >= _PA_LIKE_SHALLOW_BAR:
        if p_max >= _PA_LIKE_DEEP_BAR:
            _logger.warning(
                'the pressures run %.3g to %.3g bar: that looks like Pa or '
                'mbar (a GCM usually reaches 1e-5 bar or less). '
                'read_tp_table wants bar', p_min, p_max)
        elif p_max >= _MBAR_LIKE_DEEP_BAR:
            _logger.warning(
                'the pressures run %.3g to %.3g bar: if the table is in mbar, '
                'its bottom is %.3g bar, not %.3g (a GCM usually reaches 1e-5 '
                'bar or less). read_tp_table wants bar; a header "p (bar)" '
                'says so and silences this', p_min, p_max, p_max / 1e3, p_max)
    t_lo, t_hi = cols['T'].min(), cols['T'].max()
    if t_lo <= 0:
        raise ValueError(f'temperatures reach {t_lo:.4g}; they must be '
                         'positive, in K (in Celsius?)')
    if t_lo < _T_PLAUSIBLE_K[0] or t_hi > _T_PLAUSIBLE_K[1]:
        _logger.warning(
            'temperatures run %.4g to %.4g K, outside %g-%g K: check the T '
            'column (in K?)', t_lo, t_hi, *_T_PLAUSIBLE_K)
