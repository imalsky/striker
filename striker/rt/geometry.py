"""Transmission and emission path lengths through spherical shells.

Both RT modes peel the atmosphere into concentric spherical shells from the
top of atmosphere down to the planet radius, and turn cumulative
chord/radial lengths into per-shell path-length increments by differencing
adjacent shells. transmission_path_length ports the a/b/dl loop inlined in
rt_transmission_doppler.c (lines ~183-218); emission_path_length ports the
b/dl loop in rt_emission_2stream_multiphase.c (lines ~1092-1110). Neither
depends on which longitude bin's opacity gets sampled (day/night, east/west,
RAYSTRIKE): that is an RT-level concern layered on top of these lengths,
not a geometry one.

JAX-backed. Written as vectorized array ops, with no per-shell Python loop
and no in-place mutation. Because jnp arrays are immutable, the
diagonal-override and last-column tricks that an item-assignment version
would use are expressed here with jnp.where/concatenate instead, so the
module is jit/vmap/grad-able as-is. The square roots and arccos that
vanish at a ray's tangent point use the double-where pattern (sqrt_pos,
arccos_le1, arcsin_le1), so gradients are finite there: 0 at exactly the tangent
point, where the true derivative is infinite. Precision (float32/float64)
follows the process-global JAX setting (importing striker enables float64; see
opacity/lookup.py's docstring); this module does not touch dtype itself.
"""
import numpy as np
import jax.numpy as jnp


def sqrt_pos(x):
    """sqrt(max(x, 0)) with a finite gradient (0) where x <= 0.

    A NaN x gives 0 (it is not > 0): callers check their inputs.
    """
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def arccos_le1(x):
    """arccos(clip(x, -1, 1)) with a finite gradient (0) where |x| >= 1.

    A NaN x gives pi (it is not inside): callers check their inputs.
    """
    inside = jnp.abs(x) < 1
    # Outside: arccos(+-1) = 0 or pi, as constants (no gradient path).
    return jnp.where(inside, jnp.arccos(jnp.where(inside, x, 0.0)),
                     jnp.where(x > 0, 0.0, jnp.pi))


def arcsin_le1(x):
    """arcsin(clip(x, -1, 1)) with a finite gradient (0) where |x| >= 1.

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
