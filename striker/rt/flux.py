"""Disk / solid-angle flux integration.

Turns per-ray transmittance (transmission) or per-column emergent intensity
(emission) into a single observed spectrum. Replaces the flux-summing loops
at the end of rt_transmission_doppler.c and
rt_emission_2stream_multiphase.c.

More in docs/method_transmission.rst.
"""
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.utils import constants
from striker.utils import log
from striker.rt import two_stream

_logger = log.get_logger(__name__)

# Radii [m] outside these ranges get a warning with a unit hint.
# Up to ~14 R_sun: an M dwarf's radius in cm (~1e10) then warns.
PLAUSIBLE_R_STAR = (1e7, 1e10)
PLAUSIBLE_R_PLANET = (1e6, 1e9)
# Below this fraction of the stellar disc, r_star is probably in cm
# (HAT-P-12b with r_star in cm covers 2e-6) ...
MIN_PLAUSIBLE_AREA_RATIO = 1e-5
# ... and below this one for a planet larger than GIANT_RADIUS [m] (~3
# R_earth): a Jupiter around a 0.12 R_sun M dwarf given in cm covers 1.5e-5,
# while a real Earth around the Sun covers 8e-5.
MIN_PLAUSIBLE_GIANT_AREA_RATIO = 1e-4
GIANT_RADIUS = 2e7
# The widest longitude gap [deg] projected_area_weights takes, and the slack
# for rounding in it. Past 180 deg a whole visible hemisphere can hold no
# column's centre, and the weights then miss part of the disc.
MAX_LONGITUDE_GAP_DEG = 180.0
_LONGITUDE_GAP_SLACK_DEG = 1e-9


def _check_radius(name, value, plausible, hint):
    """Raises unless value is a finite positive radius; warns if implausible.

    Args:
        name: The argument's name, for the messages.
        value: The radius [m].
        plausible: (low, high) range [m] outside which to warn.
        hint: A reference radius for the warning, e.g. 'R_sun = 6.957e8 m'.

    Returns:
        The radius as a float.

    Raises:
        ValueError: If value is not a single finite positive number (bools,
            strings and arrays are rejected).
    """
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.ndim(
            value) != 0 or np.iscomplexobj(value):
        raise ValueError(
            f'{name} must be a single finite, positive radius [m], not '
            f'{value!r}')
    try:
        value = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{name} must be a single finite, positive radius '
                         f'[m], not {value!r}') from err
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f'{name} must be a finite, positive radius [m], not {value!r}')
    if value < plausible[0]:
        log.warn_once(_logger, '%s=%g m is below %g m; is it in metres? (%s)',
                      name, value, plausible[0], hint)
    elif value > plausible[1]:
        log.warn_once(_logger,
                      '%s=%g m is above %g m; is it in metres (not cm)? (%s)',
                      name, value, plausible[1], hint)
    return value


def check_star_and_planet(r_star, r_planet, r_top):
    """Checks the stellar and planetary radii of a spectrum call.

    Warns (once) about radii outside PLAUSIBLE_R_STAR / PLAUSIBLE_R_PLANET,
    which usually means a unit mistake.

    Args:
        r_star: Stellar radius [m].
        r_planet: Radius of the bottom of the atmosphere [m].
        r_top: Radius of the top of the atmosphere [m].

    Raises:
        ValueError: If r_star or r_planet is not a finite positive number,
            or the planet (r_top) is not smaller than the star.

    Also warns (once) if the planet covers less than
    MIN_PLAUSIBLE_AREA_RATIO of the stellar disc, or a planet larger than
    GIANT_RADIUS less than MIN_PLAUSIBLE_GIANT_AREA_RATIO.
    """
    r_star = _check_radius('r_star', r_star, PLAUSIBLE_R_STAR,
                           'R_sun = 6.957e8 m')
    _check_radius('r_planet', r_planet, PLAUSIBLE_R_PLANET, 'R_Jup = 7.149e7 m')
    if r_top >= r_star:
        raise ValueError(
            f'the planet (top of the atmosphere r_top = {r_top:.4g} m) is not '
            f'smaller than the star (r_star = {r_star:.4g} m): check the '
            'units of r_star, r_planet (or meta["r_bottom"]) and the '
            'altitudes z, all in metres')
    ratio = (r_top / r_star)**2
    if ratio < MIN_PLAUSIBLE_AREA_RATIO or (
            ratio < MIN_PLAUSIBLE_GIANT_AREA_RATIO and r_top > GIANT_RADIUS):
        log.warn_once(
            _logger, 'the planet covers only %.2g of the star\'s disc '
            '(r_top = %.4g m, r_star = %.4g m): is r_star in cm? (all radii '
            'are in metres)', ratio, r_top, r_star)


# ---------------- transmission ----------------


def limb_angles(ds, r_planet, r_star):
    """Disk-integration angles of the limb rays.

    Follows Angles3d in geometry.c. Independent of latitude: Angles3d takes a
    lat argument but never uses it, since neither the atmosphere radius R nor
    R_STAR depend on it.

    Args:
        ds: (ntau,) layer thicknesses [m], top first.
        r_planet: Radius of the bottom of the atmosphere [m].
        r_star: Stellar radius [m].

    Returns:
        (theta, dtheta), each (ntau,) [radians]: the angle and its width for
        the disk-integration weight of a limb ray tangent at level j.
    """
    ds = jnp.asarray(ds)
    R = r_planet + jnp.sum(ds)
    h = R - jnp.cumsum(ds)
    theta = jnp.arcsin(h / r_star)

    dtheta_first = (jnp.arcsin(R / r_star) - theta[0])[None]
    dtheta_rest = theta[:-1] - theta[1:]
    dtheta = jnp.concatenate([dtheta_first, dtheta_rest])
    return theta, dtheta


def latitude_dphi(lat):
    """Latitude-direction angular weight for the transmission disk integral.

    Follows the dphi[l] loop in rt_transmission_doppler.c.

    Args:
        lat: (nlat,) latitudes [deg], ascending.

    Returns:
        (nlat,) dphi [radians].
    """
    lat_rad = jnp.radians(jnp.asarray(lat))
    if lat_rad.size == 1:
        # One latitude spans the whole limb.
        return jnp.full((1,), jnp.pi, lat_rad.dtype)
    first = (0.5 * (lat_rad[0] + lat_rad[1]) + jnp.pi / 2.0)[None]
    middle = 0.5 * (lat_rad[2:] - lat_rad[:-2])
    last = (jnp.pi / 2.0 - 0.5 * (lat_rad[-1] + lat_rad[-2]))[None]
    return jnp.concatenate([first, middle, last])


def transmission_spectrum(tau_east,
                          tau_west,
                          ds,
                          r_planet,
                          r_star,
                          t_star,
                          lat,
                          wavelength,
                          limb_darken_factor=1.0):
    """Transit depth (%) at each wavelength.

    Follows the flux_pl/flux_st/flux_tr loop at the end of
    rt_transmission_doppler.c.

    Args:
        tau_east: Line-of-sight optical depth through the east limb, shape
            (..., nlat, ntau): wavelength-batched (leading dims), latitude l,
            tangent level j. nlat rides along as an ordinary batch dim, so
            every latitude is handled at once.
        tau_west: The same for the west limb.
        ds: (ntau,) layer thicknesses [m], top first.
        r_planet: Radius of the bottom of the atmosphere [m].
        r_star: Stellar radius [m].
        t_star: Stellar temperature [K].
        lat: (nlat,) latitudes [deg], ascending.
        wavelength: Wavelengths [m], shape (...,) matching tau's leading
            batch dims.
        limb_darken_factor: Factor on the stellar area the atmosphere
            covers.

    Returns:
        (...,) transit depth [%].
    """
    theta, dtheta = limb_angles(ds, r_planet, r_star)  # (ntau,)
    dphi = latitude_dphi(lat)  # (nlat,)
    # (nlat, ntau)
    weight = dphi[:, None] * (jnp.cos(theta) * jnp.sin(theta) * dtheta)[None, :]

    # The intensity multiplies every term inside the C code's flux_pl sum too
    # (rt_transmission_doppler.c: `flux_pl[i] += intensity[i] * exp(...) *
    # ...`). Omitting it here isn't just a missing constant, since flux_st
    # below also carries an intensity factor: dropping it from flux_pl alone
    # mismatches the two terms' scale and blows up the depth% ratio, since
    # the intensity is tiny for a cool star observed at short wavelengths.
    intensity = two_stream.planck_nu(constants.C / wavelength,
                                     jnp.asarray(t_star, jnp.float64))
    flux_pl = intensity * jnp.sum(
        (jnp.exp(-tau_east) + jnp.exp(-tau_west)) * weight, axis=(-2, -1))
    flux_st = jnp.pi * intensity
    radius_atm = r_planet + jnp.sum(ds)
    flux_tr = (
        1.0 - (radius_atm / r_star)**2 * limb_darken_factor) * flux_st + flux_pl
    return 100.0 * (1.0 - flux_tr / flux_st)


# ---------------- emission ----------------


def disk_viewing_angles(radius, r_planet, lat, lon, phase):
    """Viewing angles of each (lat, lon) point on the disk.

    Matches rt_emission_2stream_multiphase.c's per-(lat, lon) viewing-angle
    trig (evaluated at j=0, i.e. b=R).

    Args:
        radius: Radius to evaluate at [m] (e.g. a level's radius, for the
            ray's angles where it crosses that level).
        r_planet: Radius of the bottom of the atmosphere [m].
        lat: Latitudes [deg].
        lon: Longitudes [deg], broadcastable with lat (e.g. a full
            (nlat, nlon) grid via jnp.meshgrid).
        phase: Orbital phase [deg].

    Returns:
        (theta_lat_solid, phi_lon_solid) [radians], with lat and lon's
        broadcast shape.
    """
    lat_rad = jnp.radians(jnp.asarray(lat))
    lon_rad = jnp.radians(jnp.asarray(lon))
    phase_rad = jnp.radians(phase)

    theta = jnp.arcsin(r_planet * jnp.sin(lat_rad) / radius)
    cos_arg = (r_planet * jnp.cos(-jnp.pi / 2.0 + lon_rad + phase_rad) *
               jnp.cos(lat_rad)) / jnp.sqrt(radius**2 -
                                            (r_planet * jnp.sin(lat_rad))**2)
    # arccos has no finite slope at +-1, which cos_arg reaches at the base
    # radius (radius = r_planet) of a column on the edge of the visible
    # disc. The angle there does not depend on r_planet. Its slope in the
    # base radius itself is infinite and is set to 0: the retrieval state
    # fixes that level at altitude 0.
    inside = jnp.abs(cos_arg) < 1.0
    edge = lax.stop_gradient(jnp.arccos(jnp.clip(cos_arg, -1.0, 1.0)))
    phi = jnp.pi / 2.0 + jnp.where(
        inside, jnp.arccos(jnp.where(inside, cos_arg, 0.0)), edge)
    return theta, phi


def _cell_edges_lat(lat):
    """Latitude cell edges [rad]: midpoints, the end rows out to +-90 deg."""
    lat = np.radians(np.asarray(lat, float))
    mid = 0.5 * (lat[1:] + lat[:-1])
    return np.concatenate([[-np.pi / 2], mid, [np.pi / 2]])


def _cell_edges_lon(lon):
    """(nlon, 2) longitude cell edges [rad] on a periodic grid (midpoints)."""
    lon = np.radians(np.asarray(lon, float))
    if lon.size == 1:
        return np.array([[lon[0] - np.pi, lon[0] + np.pi]])
    nxt = np.concatenate([lon[1:], [lon[0] + 2 * np.pi]])
    prv = np.concatenate([[lon[-1] - 2 * np.pi], lon[:-1]])
    return np.stack([0.5 * (prv + lon), 0.5 * (lon + nxt)], axis=-1)


def _check_longitude_gaps(lon):
    """Raises ValueError for several longitudes with a gap over 180 deg."""
    lon = np.asarray(lon, float)
    if lon.size < 2:
        return
    gaps = np.append(np.diff(lon), lon[0] + 360.0 - lon[-1])
    k = int(np.argmax(gaps))
    if gaps[k] > MAX_LONGITUDE_GAP_DEG + _LONGITUDE_GAP_SLACK_DEG:
        raise ValueError(
            f'the longitudes leave a {gaps[k]:.6g} deg gap (from '
            f'{lon[k]:g} to {lon[(k + 1) % lon.size]:g} deg), over '
            f'{MAX_LONGITUDE_GAP_DEG:g} deg: the disc weights would miss part '
            'of the visible hemisphere. Add columns across the gap, or pass '
            'one column for a planet that is uniform in longitude')


def projected_area_weights(lat, lon, phase):
    """Each column's share of the planet's disc, as seen at this phase.

    A column stands for the patch of the sphere between the midpoints to
    its neighbours (the rows next to the poles out to +-90 deg). Its weight
    is the patch's exact projected area on the sky, on the unit sphere:
    int cos^2(lat) dlat * int max(cos(lon - lon_obs), 0) dlon over the
    patch, with lon_obs = 180 - phase the sub-observer longitude. The
    weights of a grid that covers the whole sphere (longitudes all round,
    latitudes out to the poles) sum to pi (the disc's area), whatever the
    phase. They change smoothly as the hemisphere's edge moves across the
    columns. Columns whose centre is behind the limb get no weight; their
    sliver of visible area goes to the neighbouring visible column. With
    a single longitude column the sum depends on the phase: for latitudes
    -45 and 45 and one column at longitude 0 it is 1.5708 at phase 0, 2.6815
    at 45 and pi from 90 to 270. disc_flux divides by the sum, so the flux
    is still a weighted mean.

    (The C code instead maps each latitude onto the top-of-atmosphere
    sphere, asin(r_bottom sin(lat) / R_top), stretching the polar rows to
    +-90 deg, and differences the viewing angles at the cell centres:
    ~1-2% wrong for an extended atmosphere, and it jumped when the
    hemisphere's edge landed on a column.)

    Args:
        lat: (nlat,) ascending latitudes [deg].
        lon: (nlon,) ascending longitudes [deg] (periodic).
        phase: Orbital phase [deg] (180: the dayside faces the observer).

    Returns:
        (weight, solid): (nlat, nlon) weights, 0 behind the limb, and their
        sum.

    Raises:
        ValueError: If lon has several columns and a gap between neighbours
            (the one across the wrap too) is over MAX_LONGITUDE_GAP_DEG.
    """
    _check_longitude_gaps(lon)
    edges = _cell_edges_lat(lat)
    a, b = edges[:-1], edges[1:]
    # int cos^2 = lat / 2 + sin(2 lat) / 4.
    w_lat = 0.5 * (b - a) + 0.25 * (np.sin(2 * b) - np.sin(2 * a))
    lon_obs = np.radians(180.0 - float(phase))
    lon_edges = _cell_edges_lon(lon)
    centre = np.radians(np.asarray(lon, float))
    # Each cell relative to the sub-observer longitude, its centre in
    # (-pi, pi].
    shift = lon_obs + 2 * np.pi * np.round((centre - lon_obs) / (2 * np.pi))
    lo, hi = lon_edges[:, 0] - shift, lon_edges[:, 1] - shift
    # int max(cos, 0) over [lo, hi] (a cell is narrower than pi, so only
    # the window [-pi/2, pi/2] can overlap it).
    w_lon = np.sin(np.clip(hi, -np.pi / 2, np.pi / 2)) - np.sin(
        np.clip(lo, -np.pi / 2, np.pi / 2))
    w_lon = np.maximum(w_lon, 0.0)
    # A column whose centre is behind the limb can still overlap the
    # visible hemisphere: its sliver goes to its neighbour on the visible
    # side (dropping it made the weights jump when a centre crossed the
    # limb).
    # A single column covers the whole sphere, so some of it is always
    # visible: it is never hidden.
    hidden = (w_lon.size > 1) & (np.abs(centre - shift) > np.pi / 2 + 1e-12)
    nlon = w_lon.size
    for m in np.flatnonzero(hidden & (w_lon > 0)):
        towards = -1 if centre[m] - shift[m] > 0 else 1
        w_lon[(m + towards) % nlon] += w_lon[m]
    w_lon = np.where(hidden, 0.0, w_lon)
    weight = w_lat[:, None] * w_lon[None, :]
    return jnp.asarray(weight), jnp.asarray(weight.sum())


def disc_flux(intensity, weight, solid):
    """Observed flux of one intensity field: the weighted disc sum.

    Args:
        intensity: Per-column emergent intensity, shape (..., nlat, nlon).
        weight: (nlat, nlon) weights from projected_area_weights.
        solid: Their sum, from projected_area_weights.

    Returns:
        The flux, with intensity's leading (...) shape.
    """
    return jnp.sum(intensity * weight, axis=(-2, -1)) * jnp.pi / solid


def transmission_depth_levels(tau_east, tau_west, r_levels, r_star, lat):
    """Transit depth (fraction) for the second-order level scheme.

    For geometry.transmission_level_weights: ray j sits AT level radius
    r_levels[j] (descending), and the disc integral over impact parameter is
    the trapezoid rule in r^2 between levels. Opaque below the deepest
    level. Compare transmission_spectrum (the C code), where each ray stands
    for the whole annulus of its shell. No stellar intensity: it cancels.

    Args:
        tau_east: (..., nlat, ntau) optical depth through the east limb.
        tau_west: (..., nlat, ntau) optical depth through the west limb.
        r_levels: (ntau,) level radii [m], descending.
        r_star: Stellar radius [m].
        lat: (nlat,) latitudes [deg], ascending.

    Returns:
        (...,) transit depth as a fraction.
    """
    h2 = (jnp.asarray(r_levels) / r_star)**2
    # Each annulus between levels j-1 and j (area pi dh2 in units of
    # pi R*^2, split over 2 pi of azimuth) gives half its weight to each of
    # its two bounding rays.
    dh2 = h2[:-1] - h2[1:]
    zero = jnp.zeros(1)
    trap = 0.5 * (jnp.concatenate([dh2, zero]) + jnp.concatenate([zero, dh2]))
    # Azimuth: each limb covers pi; each latitude row covers dphi of it (sum
    # dphi = pi), so the (absorbed fraction) * (annulus fraction) is weighted
    # by dphi / (2 pi) per limb.
    weight = latitude_dphi(lat)[:, None] * trap[None, :] / (2.0 * jnp.pi)
    absorbed = -(jnp.expm1(-tau_east) + jnp.expm1(-tau_west))
    return h2[-1] + jnp.sum(absorbed * weight, axis=(-2, -1))
