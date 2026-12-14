"""Transmission and emission path lengths through spherical shells.

Also the limb geometry the fast backend and the retrievals share: level
weights, crossing angles, longitude and latitude brackets and disc weights.

More in docs/method_transmission.rst.
"""
import numpy as np
import jax
import jax.numpy as jnp


def sqrt_pos(x):
    """sqrt(max(x, 0)) with a finite gradient (0) where x <= 0.

    A NaN x gives 0 (it is not > 0): callers check their inputs.
    """
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def arccos_le1(x):
    """arccos(clip(x, -1, 1)) with a finite gradient (0) where ``|x| >= 1``.

    A NaN x gives pi (it is not inside): callers check their inputs.
    """
    inside = jnp.abs(x) < 1
    # Outside: arccos(+-1) = 0 or pi, as constants (no gradient path).
    return jnp.where(inside, jnp.arccos(jnp.where(inside, x, 0.0)),
                     jnp.where(x > 0, 0.0, jnp.pi))


def arcsin_le1(x):
    """arcsin(clip(x, -1, 1)) with a finite gradient (0) where ``|x| >= 1``.

    A NaN x gives -pi / 2 (it is not inside): callers check their inputs.
    """
    inside = jnp.abs(x) < 1
    return jnp.where(inside, jnp.arcsin(jnp.where(inside, x, 0.0)),
                     jnp.where(x > 0, jnp.pi / 2, -jnp.pi / 2))


def check_lat_lon(lat, lon):
    """Checks a transmission grid's latitudes and longitudes.

    The ray geometry assumes both are strictly ascending: latitude band
    widths come from neighbouring rows (descending rows give negative
    weights), and longitudes are bracketed with searchsorted on a periodic
    grid spanning less than 360 deg.

    Args:
      lat: Latitudes [deg].
      lon: Longitudes [deg].

    Raises:
      ValueError: If lat is not strictly ascending within [-90, 90], or lon
        is not strictly ascending with a span under 360 deg.
    """
    lat = np.atleast_1d(np.asarray(lat, float))
    lon = np.atleast_1d(np.asarray(lon, float))
    if not np.all(np.isfinite(lat)) or np.any(np.diff(lat) <= 0):
        raise ValueError(
            'latitudes must be finite and strictly ascending (south to '
            f'north); got {lat[:3]}...{lat[-3:]}. Reverse the latitude '
            'axis (and the fields with it).')
    if lat[0] < -90 or lat[-1] > 90:
        raise ValueError(
            f'latitudes must lie in [-90, 90] deg; got {lat[0]}...{lat[-1]}')
    if not np.all(np.isfinite(lon)) or np.any(np.diff(lon) <= 0):
        raise ValueError(
            'longitudes must be finite and strictly ascending; got '
            f'{lon[:3]}...{lon[-3:]}. Sort (or un-roll) the longitude axis '
            'and the fields with it, e.g. order = np.argsort(lon).')
    if lon[-1] - lon[0] >= 360:
        raise ValueError(
            'longitudes must span less than 360 deg (one periodic copy of '
            f'each column; drop a duplicate wrap-around column); got '
            f'{lon[0]}...{lon[-1]}')


def radius_of_atmosphere(ds, r_planet):
    """Returns the top-of-atmosphere radius.

    Args:
      ds: Shell thicknesses [m].
      r_planet: Planet radius [m].

    Returns:
      The planet radius plus the full shell stack [m].
    """
    return r_planet + jnp.sum(ds)


def transmission_path_length(ds, r_planet):
    """Computes per-tangent-level, per-shell chord lengths for limb rays.

    Follows rt_transmission_doppler.c's inline a/b/dl loop.

    Args:
      ds: Shell thicknesses, index 0 = top of atmosphere, ascending index =
        deeper (same convention as atmos.alt, with ds[j] = alt[j-1] -
        alt[j]).
      r_planet: Planet radius.

    Returns:
      A tuple (R, dl). R is the top-of-atmosphere radius (scalar). dl is an
      (ntau, ntau) array where dl[j, k] is the path length a ray tangent at
      level j spends crossing shell k. It is defined (nonzero) only for
      k <= j; entries with k > j are zeroed, mirroring the C loop only ever
      reading dl[0..j] for a ray tangent at j.
    """
    ds = jnp.asarray(ds)
    ntau = ds.shape[0]
    R = radius_of_atmosphere(ds, r_planet)

    cumsum_inclusive = jnp.cumsum(ds)
    cumsum_exclusive = cumsum_inclusive - ds

    # a[j]: tangent height for a ray grazing level j.
    a = R - cumsum_inclusive
    # b[k]: outer radius of shell k.
    b = R - cumsum_exclusive

    # raw[j, k] = half-chord length from the tangent plane out to the outer
    # radius of shell k, for a ray tangent at level j.
    raw = sqrt_pos(b[None, :]**2 - a[:, None]**2)

    # dl[j, k] = raw[j, k] - raw[j, k+1] for k < ntau-1 (differenced), or
    # raw[j, j] on the diagonal (the innermost shell of a ray is not
    # differenced). This is built without item assignment: pad a zero
    # column onto raw's right edge so the shifted subtraction is defined
    # everywhere, then use jnp.where for the diagonal case. The padded
    # column only feeds row ntau-1's diagonal entry, which the where()
    # below overrides with raw directly, so the padding value never
    # actually surfaces.
    raw_next = jnp.concatenate([raw[:, 1:], jnp.zeros((ntau, 1))], axis=1)
    diffed = raw - raw_next

    idx = jnp.arange(ntau)
    is_diag = idx[None, :] == idx[:, None]
    dl = jnp.where(is_diag, raw, diffed)

    # k <= j.
    valid = idx[None, :] <= idx[:, None]
    dl = jnp.where(valid, dl, 0.0)

    return R, dl


def transmission_ray_strike_phi(ds, r_planet, lat):
    """Computes the day/night ray-strike angle phi for every limb crossing.

    phi[l, j, k] is the angle for a limb chord tangent at level j as it
    crosses shell k, at latitude lat[l]. This follows RAYSTRIKE==1's

        phi[k] = acos((a*cos(lat_rad)) / sqrt(b^2 - (a*sin(lat_rad))^2))
                 * 180/PI

    in rt_transmission_doppler.c. A ray tangent at level j crosses each
    shallower-or-equal shell k twice (a near and a far crossing, symmetric
    about the tangent point) at two different longitudes on a
    non-axisymmetric atmosphere. 90+phi/90-phi (east limb) or
    270+phi/270-phi (west limb) are those two crossing longitudes, used
    directly by raystrike.py to sample T/P/winds on both sides instead of
    assuming one representative longitude for the whole ray (a
    single-longitude approximation undersamples the real day/night
    asymmetry).

    a[j]/b[k] are the exact same tangent-height/shell-outer-radius arrays
    transmission_path_length computes. They are duplicated here (4 cheap
    lines) rather than factored into a shared helper, to avoid touching
    that already-tested function.

    Only entries with k <= j are valid (used), the same convention as
    transmission_path_length's dl (zeroed there for k > j). Entries with
    k > j are not masked here (cos_arg is clipped to +-1 before arccos, so
    they are finite, never NaN), but they are physically meaningless and
    callers must mask them out via the same dl-based k <= j rule.

    Args:
      ds: Shell thicknesses, index 0 = top of atmosphere.
      r_planet: Planet radius.
      lat: 1-D array of latitudes [degrees].

    Returns:
      phi [degrees], shape (nlat, ntau, ntau).
    """
    ds = jnp.asarray(ds)
    R = radius_of_atmosphere(ds, r_planet)
    cumsum_inclusive = jnp.cumsum(ds)
    cumsum_exclusive = cumsum_inclusive - ds
    # a[j]: tangent height for a ray grazing level j.
    a = R - cumsum_inclusive
    # b[k]: outer radius of shell k.
    b = R - cumsum_exclusive

    lat_rad = jnp.radians(jnp.asarray(lat))
    sin_lat = jnp.sin(lat_rad)[:, None, None]
    cos_lat = jnp.cos(lat_rad)[:, None, None]
    a_j = a[None, :, None]
    b_k = b[None, None, :]

    denom = jnp.sqrt(jnp.maximum(b_k**2 - (a_j * sin_lat)**2, 1e-30))
    return jnp.degrees(arccos_le1((a_j * cos_lat) / denom))


def emission_path_length(ds, r_planet, lat, lon, phase):
    """Computes per-layer line-of-sight path lengths for emission columns.

    Each column is a disk-resolved emission column at (lat, lon), viewed at
    the given orbital phase, following rt_emission_2stream_multiphase.c's
    b/dl loop. Angles are converted to radians internally, as the C code
    does with atmos.lat*PI/180 etc.

    Args:
      ds: Shell thicknesses, same top-to-bottom convention as
        transmission_path_length (index 0 = top of atmosphere).
      r_planet: Planet radius.
      lat: Latitude [degrees], the atmosphere's grid. May be a
        broadcastable array (e.g. a full (nlat, nlon) grid).
      lon: Longitude [degrees], the atmosphere's grid. May be a
        broadcastable array.
      phase: Orbital phase [degrees], a scalar, matching the PHASE global
        in the C code.

    Returns:
      dl with shape broadcast(lat, lon).shape + (ntau,).
    """
    ds = jnp.asarray(ds)
    lat_rad = jnp.radians(jnp.asarray(lat))
    lon_rad = jnp.radians(jnp.asarray(lon))
    phase_rad = jnp.radians(phase)

    # b[..., j]: radius from planet center up to the top of layer j,
    # accumulated from the surface (index ntau-1) up to the top (index 0).
    reversed_cumsum = jnp.cumsum(ds[..., ::-1], axis=-1)[..., ::-1]
    b = r_planet + reversed_cumsum

    offset_sq = (r_planet * jnp.sin(lat_rad))**2 + (
        r_planet * jnp.cos(lat_rad) *
        jnp.cos(-jnp.pi / 2.0 + lon_rad + phase_rad))**2
    offset_sq = jnp.asarray(offset_sq)[..., None]

    raw = sqrt_pos(b**2 - offset_sq)

    # Differenced increments for all but the last layer, then the last
    # layer's bottom-boundary correction, concatenated (no item
    # assignment).
    diffed = raw[..., :-1] - raw[..., 1:]
    last = raw[...,
               -1] - r_planet * jnp.cos(lat_rad) * jnp.sin(lon_rad + phase_rad -
                                                           jnp.pi / 2.0)
    dl = jnp.concatenate([diffed, last[..., None]], axis=-1)

    return dl


def transmission_level_weights(r_levels, lat):
    """Computes second-order ("linear") limb-ray path weights.

    Here kappa is taken AT the levels and assumed linear in radius between
    adjacent levels, and each chord segment is integrated exactly. Compare
    transmission_path_length, the C code's first-order scheme, which gives
    each shell one opacity (that of the layer below it) and lets each ray
    stand for its shell's annulus.

    Ray j is tangent at r_levels[j]; it crosses every level i <= j twice
    (near and far side of the limb). Along the ray, s = sqrt(r^2 - a^2) is
    the distance from the tangent point (a = r_levels[j]). On the segment
    between levels i (radius r_lo) and i-1 (r_up),

        kappa(r) = kappa_i + (kappa_{i-1} - kappa_i)(r - r_lo)/dr,

    so its (one-sided) optical depth is w_up kappa_{i-1} + w_lo kappa_i
    with

        w_up = int (r - r_lo) ds / dr,   w_lo = L - w_up,   L = s_up - s_lo,

    using int r ds = (s r + a^2 ln(s + r)) / 2.

    Args:
      r_levels: (ntau,) level radii [m], descending (index 0 = top).
      lat: 1-D array of latitudes [degrees].

    Returns:
      A tuple (w, phi):

      - w[j, i]: path weight [m] of level i's opacity for ray j, one side
        of the tangent point (0 for i > j); tau_j = sum_i w[j, i] (kappa
        at the near crossing + kappa at the far crossing).
      - phi[l, j, i] [deg]: longitude offset, either side of the limb
        centre, at which ray j (latitude lat[l]) crosses level i. This is
        the same formula as transmission_ray_strike_phi, evaluated at the
        level radius rather than the shell's outer radius.
    """
    r = jnp.asarray(r_levels)
    n = r.shape[0]
    # (j, 1) tangent radius.
    a = r[:, None]
    # Segment i = 1..n-1: levels i-1 (up) and i (lo).
    r_up, r_lo = r[None, :-1], r[None, 1:]
    s_up = sqrt_pos(r_up**2 - a**2)
    s_lo = sqrt_pos(r_lo**2 - a**2)
    L = s_up - s_lo
    # int_{lo}^{up} r ds. w_up below subtracts r_lo * L from it, i.e. works
    # relative to r_lo to keep precision: int (r - r_lo) ds.
    int_r = 0.5 * (s_up * r_up - s_lo * r_lo + a**2 * jnp.log(
        (s_up + r_up) / (s_lo + r_lo)))
    w_up = (int_r - r_lo * L) / (r_up - r_lo)
    # Ray j reaches segment i iff i <= j.
    crossed = jnp.arange(1, n)[None, :] <= jnp.arange(n)[:, None]
    w_up = jnp.where(crossed, w_up, 0.0)
    w_lo = jnp.where(crossed, L, 0.0) - w_up
    zero = jnp.zeros((n, 1))
    w = jnp.concatenate([w_up, zero], axis=1) + jnp.concatenate([zero, w_lo],
                                                                axis=1)

    lat_rad = jnp.radians(jnp.asarray(lat))
    sin_lat = jnp.sin(lat_rad)[:, None, None]
    cos_lat = jnp.cos(lat_rad)[:, None, None]
    a_j, r_i = r[None, :, None], r[None, None, :]
    denom = jnp.sqrt(jnp.maximum(r_i**2 - (a_j * sin_lat)**2, 1e-30))
    phi = jnp.degrees(arccos_le1(a_j * cos_lat / denom))
    return w, phi


def limb_centers(phase):
    """Returns the longitudes of the east and west limb centres.

    Args:
      phase: Orbital phase [deg].

    Returns:
      (east, west) longitudes [deg]; (90, 270) at mid-transit.
    """
    return (90.0 - phase) % 360.0, (270.0 - phase) % 360.0


def lon_bracket(lon, target):
    """Brackets a longitude on a periodic grid.

    target is mapped onto the grid's own branch [lon0, lon0 + 360), so grids
    that don't start at 0 (e.g. -178.6...178.6) are bracketed correctly
    instead of extrapolated.

    Args:
      lon: Ascending, periodic longitude grid [deg].
      target: Longitude(s) to bracket [deg].

    Returns:
      (m, m_next, f): the two columns bracketing target, and the linear
      weight of the second. NumPy arrays when lon and target are host
      (non-JAX) values, so host callers don't dispatch to the device.
    """
    xp = jnp if isinstance(lon, jax.Array) or isinstance(
        target, jax.Array) else np
    lon = xp.asarray(lon, float)
    nlon = lon.shape[0]
    t = lon[0] + (target - lon[0]) % 360.0
    m = xp.clip(xp.searchsorted(lon, t, side='right') - 1, 0, nlon - 1)
    # Wrap: the last column's neighbour is the first.
    mn = xp.where(m == nlon - 1, 0, m + 1)
    hi = xp.where(m == nlon - 1, 360.0 + lon[0], lon[mn])
    return m, mn, (t - lon[m]) / (hi - lon[m])


def _crossing_angle(r_tangent, r_cross, lat):
    """Returns the ray-crossing longitude offset phi[l, j, k] [deg].

    phi is how far in longitude, either side of the limb centre, the ray
    tangent at radius r_tangent[j] (in the plane of latitude lat[l]) is when
    it crosses radius r_cross[k] (geometry.transmission_ray_strike_phi). It
    is 0 at the tangent point, growing toward the top of the atmosphere.
    """
    lr = jnp.radians(jnp.asarray(lat))
    s, c = jnp.sin(lr)[:, None, None], jnp.cos(lr)[:, None, None]
    den = jnp.sqrt(
        jnp.maximum(
            r_cross[None, None, :]**2 - (r_tangent[None, :, None] * s)**2,
            1e-30))
    return jnp.degrees(
        arccos_le1(r_tangent[None, :, None] * c / den))


def crossing_latitude(r_tangent, r_cross, lat):
    """Returns the latitude lat_c[l, j, k] [deg] at which a ray crosses r_cross.

    A ray tangent at radius r_tangent[j] at latitude lat[l] runs parallel to
    the equatorial plane at a fixed height r_tangent sin(lat) above it, so
    where it crosses radius r_cross[k] it is at latitude
    asin(r_tangent sin(lat) / r_cross): closer to the equator than its
    tangent point. (Entries with r_cross < r_tangent, which the ray never
    reaches, are clipped and have zero path weight.)
    """
    s = jnp.sin(jnp.radians(jnp.asarray(lat)))[:, None, None]
    y = jnp.asarray(r_tangent)[None, :, None] * s
    return jnp.degrees(
        arcsin_le1(y / jnp.asarray(r_cross)[None, None, :]))


def lat_bracket(lat, target):
    """Brackets latitudes on an ascending (non-periodic) latitude grid.

    Beyond the first or last row the end row takes all the weight.

    Args:
      lat: Ascending latitude grid [deg].
      target: Latitude(s) to bracket [deg].

    Returns:
      (i, i_next, f): the two rows bracketing target, and the linear weight
      of the second. NumPy arrays for a host target, JAX arrays for a JAX
      one (the same arithmetic; lat is always a host grid).
    """
    xp = jnp if isinstance(target, jax.Array) else np
    lat = np.asarray(lat, float)
    target = xp.asarray(target, float)
    if lat.size == 1:
        zero = xp.zeros(target.shape, np.int64)
        return zero, zero, xp.zeros(target.shape)
    lat = xp.asarray(lat)
    i = xp.clip(xp.searchsorted(lat, target, side='right') - 1, 0, lat.size - 2)
    f = xp.clip((target - lat[i]) / (lat[i + 1] - lat[i]), 0.0, 1.0)
    return i, i + 1, f


def level_geometry(alt, r_planet, lat):
    """Computes the second-order (shell='linear') level geometry.

    This is the geometry before it is spread over longitude columns (by
    Transit3D._crossing_rows, or densely by tests/reference_geometry.py).

    Args:
      alt: Level altitudes [m], descending (top first).
      r_planet: Planet radius [m].
      lat: Latitudes [deg].

    Returns:
      A tuple (wlev, phi):

      - wlev[j, i]: the weight of level i on ray j.
      - phi[l, j, i] [deg]: the longitude offset at which ray j crosses
        level i.
    """
    # (n,) level radii, descending.
    r = r_planet + jnp.asarray(alt)
    n = r.shape[0]
    # Tangent radius of ray j.
    a = r[:, None]
    # Shell i (1..n-1) spans levels i (lo) and i-1 (up).
    lo, up = r[None, 1:], r[None, :-1]
    # Ray j crosses shell i only if i <= j.
    valid = jnp.arange(1, n)[None, :] <= jnp.arange(n)[:, None]

    def s_of(rr):
        """Half-chord: distance along the ray from its tangent point to rr."""
        return sqrt_pos(rr**2 - a**2)

    def F(rr, ss):
        """Antiderivative of r ds along the ray.

        int r ds = (s r + a^2 ln((s + r) / a)) / 2.
        """
        return 0.5 * (ss * rr + a**2 * jnp.log((ss + rr) / a))

    s_lo, s_up = s_of(lo), s_of(up)
    # Chord length in shell i (one side).
    L = s_up - s_lo
    # int (r - r_lo) ds over the segment.
    I = F(up, s_up) - F(lo, s_lo) - lo * L
    # kappa(r) = kappa_lo + (kappa_up - kappa_lo) (r - r_lo) / (r_up - r_lo),
    # so the segment's optical depth is w_lo kappa_lo + w_up kappa_up with:
    w_up = jnp.where(valid, I / (up - lo), 0.0)
    w_lo = jnp.where(valid, L, 0.0) - w_up
    # (j, level i).
    wlev = jnp.zeros((n, n)).at[:, 1:].add(w_lo).at[:, :-1].add(w_up)
    return wlev, _crossing_angle(r, r, lat)


def latitude_band_widths(lat):
    """Returns dphi[l], the angle around the limb [rad] each row stands for.

    Bands are bounded by the midpoints between rows, with the rows next to
    the poles extended to +-90 deg; a single row stands for the whole
    half-limb, pi.
    """
    lat = np.radians(np.asarray(lat, float))
    if lat.size == 1:
        return np.array([np.pi])
    return np.concatenate([[0.5 * (lat[0] + lat[1]) + np.pi / 2],
                           0.5 * (lat[2:] - lat[:-2]),
                           [np.pi / 2 - 0.5 * (lat[-1] + lat[-2])]])


def limb_weights_levels(alt, r_planet, r_star, lat, band_width=None):
    """Computes trapezoid-in-r^2 disc weights for shell='linear'.

    depth = core + sum_{limb,l,j} (1 - e^-tau) w[l, j] / pi, with
    core = (r at the deepest level / R*)^2 (opaque below).

    NumPy in, NumPy out; with a JAX array for alt or r_planet it runs on JAX
    (traceable, same arithmetic).

    Args:
      alt: Level altitudes [m], descending (top first).
      r_planet: Planet radius [m].
      r_star: Stellar radius [m].
      lat: Latitudes [deg].
      band_width: Optional (nlat,) limb arc of each latitude [rad] (default
        latitude_band_widths(lat)), e.g. Gauss-Legendre weights.

    Returns:
      A tuple (w, core): (nlat, ntau) disc weights and the opaque-core
      depth (fraction).
    """
    xp = jnp if isinstance(alt, jax.Array) or isinstance(
        r_planet, jax.Array) else np
    h2 = ((r_planet + xp.asarray(alt, float)) / r_star)**2
    # Trapezoid, per unit azimuth: half of the annulus between levels j-1
    # and j goes to each of its two end levels.
    half = 0.5 * (0.5 * (h2[:-1] - h2[1:]))
    zero = xp.zeros(1)
    c = xp.concatenate([half, zero]) + xp.concatenate([zero, half])
    if band_width is None:
        band_width = latitude_band_widths(lat)
    return xp.asarray(band_width)[:, None] * c[None, :], h2[-1]
