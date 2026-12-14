"""Dense reference build of the fast transmission backend's path matrix.

Builds the dense path matrix W column by column: tau = W kappa is what
Transit3D's ray crossings sum, crossing by crossing, with
kappa_blend='linear' (the backend's former, path-matrix formulation). Kept
here as the reference the crossings are tested against.
"""
import jax
import jax.numpy as jnp
import numpy as np

from striker.rt import fast_transit


def _spread_over_columns(w, phi, lon, phase, lat=None, lat_cross=None):
    """Builds the path matrix W (2, nlat, nj, nlat, nlon, nk).

    The limbs are (east, west); the 4th axis is the source latitude row.

    Each ray crosses every radius twice, at longitudes centre + phi and
    centre - phi (near and far side of the limb). The crossing's weight
    w[j, k] is shared, linearly in longitude, between the two GCM columns that
    bracket each of those longitudes and, with lat_cross, linearly in
    latitude between the two rows that bracket the crossing latitude
    (otherwise all on the ray's own row), so that
    tau[l, j] = sum_{s, m, k} W[., l, j, s, m, k] kappa[s, m, k].
    """
    nlon = len(lon)
    nlat = phi.shape[0]
    if lat_cross is None:
        # (nlat_ray, 1, 1, nlat_src): the ray's own row.
        rows = jnp.eye(nlat)[:, None, None, :]
    else:
        s0, s1, g = fast_transit.lat_bracket(lat, np.asarray(lat_cross))
        rows = (1.0 - g)[..., None] * jax.nn.one_hot(
            s0, nlat) + g[..., None] * jax.nn.one_hot(s1, nlat)
    out = []
    for center in fast_transit.limb_centers(phase):
        Wl = 0.0
        # Near and far side of the limb.
        for sgn in (1.0, -1.0):
            # m, mn, f are (nlat, j, k).
            m, mn, f = fast_transit.lon_bracket(lon,
                                                (center + sgn * phi) % 360.0)
            columns = (1.0 - f)[..., None] * jax.nn.one_hot(
                m, nlon) + f[..., None] * jax.nn.one_hot(mn, nlon)
            # (nlat, j, k, nlat_src, nlon)
            Wl = Wl + w[None, :, :, None,
                        None] * rows[..., None] * columns[..., None, :]
        # (nlat, j, nlat_src, nlon, k)
        out.append(jnp.moveaxis(Wl, 2, 4))
    return jnp.stack(out)


def path_weights(ds, r_planet, lat, lon, phase, latitude_drift=False):
    """Builds the dense path matrix for shell='c'.

    With kbar the per-shell opacity (level_average(..., 'c')),
    tau = sum_{s,m,k} W kbar.

    Args:
        ds: Shell thicknesses, as passed to fast_transit.ray_geometry.
        r_planet: Planet radius at the bottom of the grid.
        lat: Latitude grid [deg].
        lon: Longitude grid [deg].
        phase: Orbital phase [deg].
        latitude_drift: Spread each crossing over the latitude rows around
            the latitude where the ray crosses (Transit3D's default).

    Returns:
        W of shape (2, nlat, ntau_j, nlat, nlon, ntau_k), limbs (east, west).
    """
    dl, phi = fast_transit.ray_geometry(ds, r_planet, lat)
    lat_cross = None
    if latitude_drift:
        ds = np.asarray(ds, float)
        r_top = r_planet + ds.sum()
        lat_cross = fast_transit.crossing_latitude(r_top - np.cumsum(ds),
                                                   r_top - (np.cumsum(ds) - ds),
                                                   lat)
    return _spread_over_columns(dl, phi, lon, phase, lat, lat_cross)


def path_weights_levels(alt, r_planet, lat, lon, phase, latitude_drift=False):
    """Builds the dense path matrix for shell='linear' (second order).

    Here kappa is taken at the LEVELS and assumed linear in radius between
    adjacent levels. Each chord segment between levels i and i-1 is integrated
    exactly, which splits its length into a weight on each of the two levels,
    and each level's weight is placed at the longitude (and, with
    latitude_drift, the latitude) where the ray crosses that level. Level 0
    is the top of the atmosphere; the ray j is tangent at level j.

    Args:
        alt: Level altitudes, as passed to fast_transit.level_geometry.
        r_planet: Planet radius at the bottom of the grid.
        lat: Latitude grid [deg].
        lon: Longitude grid [deg].
        phase: Orbital phase [deg].
        latitude_drift: As for path_weights.

    Returns:
        W of shape (2, nlat, ntau_j, nlat, nlon, ntau_i), limbs (east, west).
    """
    r = r_planet + np.asarray(alt, float)
    lat_cross = (fast_transit.crossing_latitude(r, r, lat)
                 if latitude_drift else None)
    return _spread_over_columns(
        *fast_transit.level_geometry(alt, r_planet, lat), lon, phase, lat,
        lat_cross)


def kappa_on_pairs(model, pre, arrs, start):
    """kappa [1/m] on a Transit3D's used pairs for one wavelength batch.

    The gas and the clouds, unshifted, as the model's own batches build them
    (Transit3D._kappa_parts). Returns (nlat, npair, chunk).
    """
    # pylint: disable-next=protected-access
    lnk, klin = model._kappa_parts(pre, arrs, start, None, gas=True)
    lnk = lnk[0, :, model.pad:model.pad + model.chunk]
    kappa = jnp.exp(lnk)
    if klin is not None:
        kappa = kappa + klin
    return kappa.reshape(model.nlat, model.npair, -1)
