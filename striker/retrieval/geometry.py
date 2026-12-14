"""Ray geometry of the retrieval models, rebuilt in every call.

The (column, level) pairs a ray can reach are fixed when a model is built
(pair_superset). The path weights and the level geometry are functions of
the call's level altitudes. The scheme is the forward code's shell='linear':
kappa at the levels, linear in radius between them, chords integrated
exactly, trapezoid in r^2 over the disc (rt.geometry.limb_weights_levels).
See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

# The level geometry is rt.geometry's own: one copy for both backends.
from striker.rt.geometry import (
    latitude_band_widths,
    level_geometry,
    limb_centers,
    lon_bracket)

__all__ = [
    'Pairs', 'band_widths', 'check_lat_weights', 'pair_superset',
    'column_weight', 'path_weights', 'phase_distance_deg'
]

# Relative tolerance of the limb-arc weights' sum against pi [rad]: the
# weights are arcs of a half limb, whatever the quadrature.
LAT_WEIGHTS_SUM_RTOL = 1e-6


class Pairs(NamedTuple):
    """The (column, level) pairs of a model, east limb first.

    Both limbs are padded to nh pairs (repeating the last, with zero path
    weight), so the pair axis splits into (limb, nh) without a copy and both
    limbs go through one batched product. A pair both limbs reach is listed
    twice.

    Attributes:
      nh: Pairs per limb.
      column: (2 nh,) longitude column index of each pair.
      level: (2 nh,) level index of each pair.
      valid: (2, nh) False on the padding.
    """
    nh: int
    column: np.ndarray
    level: np.ndarray
    valid: np.ndarray


def phase_distance_deg(phase_a_deg, phase_b_deg):
    """Returns the angular distance between phases, periodic in 360 deg.

    For phases at most 180 deg apart it is ``|a - b|`` to the last bit.

    Args:
      phase_a_deg, phase_b_deg: Phases [deg], broadcastable.

    Returns:
      Distance [deg] in [0, 180], the shape of the broadcast.
    """
    gap = np.abs(np.asarray(phase_a_deg) - np.asarray(phase_b_deg)) % 360.0
    return np.minimum(gap, 360.0 - gap)


def band_widths(lat, lat_weights=None):
    """Returns the limb arc each latitude stands for.

    Args:
      lat: (nlat,) latitudes [deg].
      lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
        Gauss-Legendre).

    Returns:
      (nlat,) weights [rad]: lat_weights, or the latitudes' Voronoi cells.
    """
    if lat_weights is not None:
        return np.asarray(lat_weights, float)
    return latitude_band_widths(lat)


def check_lat_weights(lat_weights, lat):
    """Raises ValueError unless the limb-arc weights fit the latitudes.

    Args:
      lat_weights: Limb-arc weights [rad], one per latitude (e.g.
        Gauss-Legendre, scaled to sum to pi).
      lat: (nlat,) latitudes [deg].

    Raises:
      ValueError: If lat_weights does not have lat's shape, is not finite and
        positive, or does not sum to pi within LAT_WEIGHTS_SUM_RTOL. Raw
        Gauss-Legendre weights (on [-1, 1]) sum to 2: multiply them by pi / 2.
    """
    weights = np.asarray(lat_weights, float)
    if weights.shape != np.shape(lat):
        raise ValueError(f'lat_weights {weights.shape} must match lat '
                         f'{np.shape(lat)}')
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError('lat_weights must be finite and positive [rad], '
                         f'not {weights}')
    if not np.isclose(weights.sum(), np.pi, rtol=LAT_WEIGHTS_SUM_RTOL, atol=0):
        raise ValueError(
            f'lat_weights sum to {weights.sum():.6g}, not pi [rad]: they are '
            'the limb arc of each latitude. Raw Gauss-Legendre weights sum '
            'to 2: multiply them by pi / 2')


def pair_superset(lat, lon, dlon, n_levels, zmax_ratio, phases_deg):
    """Finds every pair some ray can reach, for any atmosphere up to zmax_ratio.

    A ray crosses a level at a longitude offset phi from its limb centre,
    and the offset grows with the level's height above the ray's tangent
    point. Levels can be spaced in any way, so every level but the bottom
    one can be crossed at any offset from 0 up to phi_max, the offset at
    which a ray tangent at altitude 0 crosses altitude zmax_ratio r_planet
    at the highest latitude. The bottom level is crossed only at offset 0.
    A column is reached where its interpolation weight (column_weight, nonzero
    within dlon) overlaps those offsets on either side of a limb centre.
    Pairs are listed east limb first.

    Args:
      lat: (nlat,) latitudes [deg].
      lon: (nlon,) longitude columns [deg], uniform and periodic.
      dlon: Longitude spacing [deg].
      n_levels: Number of levels.
      zmax_ratio: Largest z_top / r_planet.
      phases_deg: (nphase,) phase nodes [deg].

    Returns:
      A Pairs.
    """
    _, phi = level_geometry(np.array([zmax_ratio, 0.0]), 1.0, lat)
    phi_max = float(np.max(np.asarray(phi)[:, 1, 0]))
    used = np.zeros((2, lon.size, n_levels), bool)
    for phase in phases_deg:
        for limb, center in enumerate(limb_centers(phase)):
            d = np.abs((lon - center + 180.0) % 360.0 - 180.0)
            used[limb, :, :-1] |= (d <= phi_max + dlon)[:, None]
            used[limb, :, -1] |= d <= dlon
    east, west = np.nonzero(used[0]), np.nonzero(used[1])
    nh = max(east[0].size, west[0].size)

    def padded(p):
        k = nh - p[0].size
        return (np.concatenate([p[0], np.repeat(p[0][-1:], k)]),
                np.concatenate([p[1], np.repeat(p[1][-1:], k)]),
                np.arange(nh) < p[0].size)

    (me, ke, ve), (mw, kw, vw) = padded(east), padded(west)
    return Pairs(nh, np.concatenate([me, mw]), np.concatenate([ke, kw]),
                 np.stack([ve, vw]))


def top_above_zmax(altitude, r_planet, zmax_ratio):
    """Flags a state whose top is above the Grid's zmax_ratio.

    pair_superset reads only the ratio of the top radius to the bottom
    radius, and holds up to 1 + zmax_ratio. So that ratio is the test, for a
    bottom at any altitude. For a bottom at altitude 0 it is a top above
    zmax_ratio * r_planet.

    Args:
      altitude: (nlev,) level altitudes [m], descending.
      r_planet: Radius of altitude 0 [m].
      zmax_ratio: The Grid's largest z_top / r_planet.

    Returns:
      int32: 1 if the top radius is above (1 + zmax_ratio) times the bottom
      radius, else 0.
    """
    radius = jnp.asarray(r_planet, jnp.float64) + jnp.asarray(
        altitude, jnp.float64)
    return (radius[0] > (1.0 + zmax_ratio) * radius[-1]).astype(jnp.int32)


def column_weight(lon, column, target):
    """Linear-interpolation weight of longitude columns at target longitudes.

    This is rt.geometry.lon_bracket's weights, spread over the pair axis.

    Args:
      lon: (nlon,) uniform periodic longitude grid [deg].
      column: (npair,) column index of each pair.
      target: (..., npair) longitudes to interpolate at [deg].

    Returns:
      (..., npair) weight in [0, 1] of each pair's column at its target.
    """
    below, above, frac = lon_bracket(lon, target)
    return (jnp.where(column == below, 1.0 - frac, 0.0) +
            jnp.where(column == above, frac, 0.0))


def path_weights(altitude, r_planet, lat, lon, pairs, phases_deg, dtype):
    """Computes the path weights of each limb's rays on that limb's pairs.

    Args:
      altitude: (nlev,) level altitudes [m], descending, last 0.
      r_planet: Radius of altitude 0 [m].
      lat: (nlat,) latitudes [deg].
      lon: (nlon,) longitude columns [deg], uniform and periodic.
      pairs: The model's Pairs.
      phases_deg: (nphase,) phase nodes [deg].
      dtype: Precision of the result.

    Returns:
      W (nlat, 2, nphase, nlev, nh) [m]: the optical depth of ray j at
      latitude l is the sum over pairs of W kappa [1/m].
    """
    wlev, phi = level_geometry(altitude, r_planet, lat)
    nh = pairs.nh
    out = []
    for k, sl in enumerate((slice(0, nh), slice(nh, 2 * nh))):
        column = pairs.column[sl]
        wl_a = wlev[:, pairs.level[sl]] * jnp.asarray(pairs.valid[k],
                                                      wlev.dtype)
        phi_a = phi[:, :, pairs.level[sl]]  # (l, j, nh)
        per_phase = []
        for phase in phases_deg:
            center = limb_centers(phase)[k]
            w = (column_weight(lon, column, center + phi_a) +
                 column_weight(lon, column, center - phi_a))
            per_phase.append(wl_a[None] * w)  # (l, j, nh)
        out.append(jnp.stack(per_phase, axis=1))  # (l, q, j, nh)
    return jnp.stack(out, axis=1).astype(dtype)
