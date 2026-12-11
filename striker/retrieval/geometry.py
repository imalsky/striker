"""Ray geometry of the retrieval models, rebuilt in every call.

The (column, level) pairs a ray can reach are fixed when a model is built
(pair_superset). The path weights, the disc weights and the level geometry
are functions of the call's level altitudes. The scheme is fast_transit's
shell='linear': kappa at the levels, linear in radius between them, chords
integrated exactly, trapezoid in r^2 over the disc. See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

# The level geometry is fast_transit's own: one copy for both backends.
from striker.rt.fast_transit import (
    _latitude_band_widths,  # pylint: disable=protected-access
    level_geometry,
    limb_centers,
    lon_bracket)

__all__ = [
    'Pairs', 'band_widths', 'pair_superset', 'tent_weight', 'path_weights',
    'disc_weights'
]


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
    return _latitude_band_widths(lat)


def _reached_pairs(alt, lat, lon, phase):
    """(2, nlon, n): the (column, level) pairs some ray of each limb (east,
    west) reaches at this phase, with r_planet 1 and alt in its units."""
    wlev, phi = level_geometry(alt, 1.0, lat)
    wlev = np.asarray(wlev)
    used = []
    for center in limb_centers(phase):
        hit = np.zeros((lon.size, wlev.shape[1]), bool)
        for sgn in (1.0, -1.0):
            m, mn, w = (np.asarray(x) for x in lon_bracket(
                jnp.asarray(lon), (center + sgn * phi) % 360.0))
            # (nlat, j, i): the two bracketing columns and their weights.
            for col, wt in ((m, 1.0 - w), (mn, w)):
                on = (wlev[None] * wt) != 0
                np.logical_or.at(hit, (col[on], np.nonzero(on)[2]), True)
        used.append(hit)
    return np.stack(used)


def pair_superset(lat, lon, n_levels, zmax_ratio, phases_deg):
    """Finds every pair some ray reaches for any atmosphere up to zmax_ratio.

    The reach grows with z_top / r_planet, so the largest atmosphere sets
    the superset. Pairs are listed east limb first.

    Args:
      lat: (nlat,) latitudes [deg].
      lon: (nlon,) longitude columns [deg].
      n_levels: Number of levels.
      zmax_ratio: Largest z_top / r_planet.
      phases_deg: (nphase,) phase nodes [deg].

    Returns:
      A Pairs.
    """
    alt_max = np.linspace(zmax_ratio, 0.0, n_levels)
    used = np.zeros((2, lon.size, n_levels), bool)
    for phase in phases_deg:
        used |= _reached_pairs(alt_max, lat, lon, phase)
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


def tent_weight(target, lon_m, dlon):
    """Linear-interpolation weight of a column in longitude.

    Args:
      target: Longitude(s) to interpolate at [deg].
      lon_m: Column longitude(s) [deg] on a uniform periodic grid.
      dlon: Grid spacing [deg].

    Returns:
      The weight in [0, 1] of the column at target.
    """
    d = (target - lon_m + 180.0) % 360.0 - 180.0
    return jnp.clip(1.0 - jnp.abs(d) / dlon, 0.0, 1.0)


def path_weights(altitude, r_planet, lat, lon, dlon, pairs, phases_deg, dtype):
    """Computes the path weights of each limb's rays on that limb's pairs.

    Args:
      altitude: (nlev,) level altitudes [m], descending, last 0.
      r_planet: Radius of altitude 0 [m].
      lat: (nlat,) latitudes [deg].
      lon: (nlon,) longitude columns [deg].
      dlon: Longitude spacing [deg].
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
        lon_a = jnp.asarray(lon[pairs.column[sl]])
        wl_a = wlev[:, pairs.level[sl]] * jnp.asarray(pairs.valid[k],
                                                      wlev.dtype)
        phi_a = phi[:, :, pairs.level[sl]]  # (l, j, nh)
        per_phase = []
        for phase in phases_deg:
            center = limb_centers(phase)[k]
            w = (tent_weight(center + phi_a, lon_a, dlon) +
                 tent_weight(center - phi_a, lon_a, dlon))
            per_phase.append(wl_a[None] * w)  # (l, j, nh)
        out.append(jnp.stack(per_phase, axis=1))  # (l, q, j, nh)
    return jnp.stack(out, axis=1).astype(dtype)


def disc_weights(altitude, r_planet, r_star, band_width):
    """Computes the disc weights (trapezoid in r^2) and the opaque core.

    depth = core + sum over limbs, latitudes and levels of (1 - e^-tau) w /
    pi. The same numbers as fast_transit.limb_weights_levels, which cannot
    be traced (it takes host arrays).

    Args:
      altitude: (nlev,) level altitudes [m], descending, last 0.
      r_planet: Radius of altitude 0 [m].
      r_star: Stellar radius [m].
      band_width: (nlat,) limb arc of each latitude [rad] (band_widths).

    Returns:
      (w (nlat, nlev), core): the weights and the opaque-core depth
      (r at the deepest level / r_star)^2.
    """
    h2 = ((r_planet + jnp.asarray(altitude)) / r_star)**2
    d_area = 0.5 * (h2[:-1] - h2[1:])  # per unit azimuth, annulus j-1..j
    c = jnp.zeros_like(h2).at[:-1].add(0.5 * d_area).at[1:].add(0.5 * d_area)
    return jnp.asarray(band_width)[:, None] * c[None, :], h2[-1]
