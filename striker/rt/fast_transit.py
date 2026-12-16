# size-limit-ok: one backend (crossing geometry, opacity, Transit3D); the
# maintainer's module (2903 lines upstream), kept whole.
"""Fast 3D transmission backend: opacities on columns, summed per crossing.

This is the ray-strike geometry of the Kempton/Rauscher C code
(RAYSTRIKE==1, as in raystrike.py), with the opacity looked up once per
(column, level) pair rather than once per ray sample.

More in docs/method_transmission.rst.
"""
import functools
import weakref

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from striker.opacity import lookup as opacity_lookup
from striker.rt import _ffi
from striker.rt import doppler as doppler_lib
from striker.rt import flux
from striker.rt import geometry
from striker.rt import limb_cuda
from striker.rt.geometry import (_crossing_angle, crossing_latitude,
                                 lat_bracket, latitude_band_widths,
                                 level_geometry, limb_centers,
                                 limb_weights_levels, lon_bracket)
from striker.utils import constants
from striker.utils import log as log_lib

_logger = log_lib.get_logger(__name__)

# Memory model for max_memory_gb, calibrated on the tutorial grid (CPU):
# JAX's own fixed overhead [GB]; the crossing layout, kept for the model's
# lifetime (an int32 index and a weight per crossing cell, on the device);
# while one phase's layout is built, ~_BUILD_COPIES copies of it are alive
# on the host. A wavelength batch adds ~_PAIR_ARRAYS arrays of (nlat x npair)
# values (the opacity lookup's temporaries; 2 more per phase with Doppler)
# and ~_ROW_ARRAYS arrays of (crossing rows) values per wavelength, plus
# one per cell of a crossing (the gathered opacities).
_FIXED_GB = 0.1
_BUILD_COPIES = 6
_PAIR_ARRAYS = 8
_ROW_ARRAYS = 6
# How the gas's opacity is blended between a crossing's cells: 'state' (T
# and ln P blended, then one lookup per crossing; default), 'log' (a
# geometric mean) or 'linear'. See docs/method_transmission.rst.
KAPPA_BLENDS = ('log', 'linear', 'state')
DEFAULT_KAPPA_BLEND = 'state'
# Pressures below this [the table's units, Pa] are read as it (Transit3D.
# prepare): only a pressure of 0 is affected in practice.
P_FLOOR = 1e-30
# Doppler padding beyond the largest shift [pixels]: one for the pixel the
# linear blend reads past the shifted window, one spare for the rounding of
# a shift.
DOPPLER_PAD_MARGIN = 2

# ---------------------------------------------------------------- geometry
# Conventions: levels / shells are indexed from the top (index 0) down; j
# indexes the ray (tangent at level or shell j), k (or i) the shell or level
# it crosses, l the latitude, m the longitude column. A ray tangent at depth
# j only crosses shells k <= j (those at or above its tangent point).


# Largest deviation from an ln-uniform grid [pixels] a Doppler run accepts
# (file rounding of a uniform grid is ~1e-3).
LN_UNIFORM_TOLERANCE = 0.01

# Optical depth an opaque deck adds to a limb crossing one full layer below
# its top (in proportion for less): limb_emission.
DECK_TAU = 1e6
# Rows with cos(latitude) below this (within ~6e-5 degrees of a pole) have no
# longitude spacing to measure a deck's slope along (deck_weights).
MIN_COS_LAT = 1e-6


def ln_uniform_deviation(wl):
    """The grid's largest deviation from ln-uniform spacing [pixels].

    Measured against the straight line through its end points in ln(wl),
    in units of its mean step; 0 for fewer than 3 points.
    """
    lnw = np.log(np.asarray(wl, float))
    if lnw.size < 3:
        return 0.0
    step = (lnw[-1] - lnw[0]) / (lnw.size - 1)
    return float(
        np.abs(lnw - lnw[0] - step * np.arange(lnw.size)).max() / abs(step))


def ds_from_alt(alt):
    """Returns shell thicknesses from level altitudes.

    Uses raystrike's ds[0] = ds[1] convention.

    Args:
      alt: Level altitudes, descending (top first).

    Returns:
      Shell thicknesses, same length as alt.
    """
    alt = np.asarray(alt, float)
    d = alt[:-1] - alt[1:]
    return np.concatenate([d[:1], d])


def top_radius(r_planet, z, shell):
    """The largest radius [m] the rays reach.

    The top level for shell='linear'; the outer edge of the top shell,
    r_planet + sum(ds), for 'c' and 'mid' (at least two levels).

    Args:
      r_planet: Radius of z = 0 [m].
      z: (ntau,) level altitudes [m], top first.
      shell: 'linear', 'c' or 'mid'.

    Returns:
      The radius [m].
    """
    if shell != 'linear' and np.size(z) >= 2:
        return r_planet + ds_from_alt(z).sum()
    return r_planet + np.max(z)


def ray_geometry(ds, r_planet, lat):
    """Computes raystrike.py's (first-order) ray geometry.

    Args:
      ds: Shell thicknesses, top first.
      r_planet: Planet radius [m].
      lat: Latitudes [deg].

    Returns:
      A tuple (dl, phi):

      - dl[j, k]: chord length of the ray tangent at the bottom of shell j
        inside shell k (0 for k > j; geometry.transmission_path_length).
      - phi[l, j, k] [deg]: longitude offset at which that ray enters
        shell k (see _crossing_angle).
    """
    ds = jnp.asarray(ds)
    n = ds.shape[0]
    # Top of the atmosphere.
    R = r_planet + jnp.sum(ds)
    cs = jnp.cumsum(ds)
    # Bottom of shell j = tangent radius of ray j.
    a = R - cs
    # Top of shell k.
    b = R - (cs - ds)
    # Half-chord from the tangent point out to radius b[k]. The chord inside
    # shell k, on one side of the tangent point, is the difference between
    # consecutive half-chords; the near and far crossings each take it.
    raw = jnp.sqrt(jnp.maximum(b[None, :]**2 - a[:, None]**2, 0.0))
    raw_next = jnp.concatenate([raw[:, 1:], jnp.zeros((n, 1))], axis=1)
    idx = jnp.arange(n)
    dl = jnp.where(idx[None, :] == idx[:, None], raw, raw - raw_next)
    dl = jnp.where(idx[None, :] <= idx[:, None], dl, 0.0)
    return dl, _crossing_angle(a, b, lat)


def _used_pairs(w, phi, lon, phases, lat_cross, lat):
    """The (column, level) pairs some crossing uses, as a flat mask.

    Args:
      w: (nj, nk) path weights.
      phi: (nlat, nj, nk) crossing longitude offsets [deg].
      lon: Longitude grid [deg].
      phases: Orbital phases [deg].
      lat_cross: Crossing latitudes [deg], or None.
      lat: Latitude grid [deg].

    Returns:
      (nlon * nk,) bool, True at column * nk + level for every pair with a
      nonzero entry.
    """
    nk = phi.shape[2]
    if lat_cross is None:
        sws = (1.0,)
    else:
        _, _, g = lat_bracket(lat, lat_cross)
        sws = (1.0 - g, g)
    kk = np.arange(nk)[None, None, :]
    used = np.zeros(lon.size * nk, bool)
    for phase in np.atleast_1d(phases):
        for center in limb_centers(float(phase)):
            for sgn in (1.0, -1.0):
                m, mn, f = lon_bracket(lon, (center + sgn * phi) % 360.0)
                for col, fw in ((m, 1.0 - f), (mn, f)):
                    nz = np.zeros(phi.shape, bool)
                    for sw in sws:
                        nz |= (w[None] * sw * fw) != 0
                    used[(col * nk + kk)[nz]] = True
    return used


def kappa_blend_of(kappa_blend):
    """Returns kappa_blend, or DEFAULT_KAPPA_BLEND for None; checks it."""
    blend = DEFAULT_KAPPA_BLEND if kappa_blend is None else kappa_blend
    if not isinstance(blend, str) or blend not in KAPPA_BLENDS:
        raise ValueError(f"kappa_blend must be one of {KAPPA_BLENDS}, not "
                         f'{kappa_blend!r}')
    return blend


def limb_fold(nt):
    """The folded-ray layout of a limb's crossings.

    Rays r and nt - 1 - r share a row of nt + 1 crossings (ray j crosses
    only levels k <= j): the first r + 1 are ray r's, the rest ray
    nt - 1 - r's (with nt odd the middle ray pairs with itself; its second
    copy is a duplicate).

    Args:
      nt: Number of levels.

    Returns:
      (r, first, j_of, k_of, dup): r (nf,) the rows' first ray; first (nf,
      nt + 1) bool, True at ray r's crossings; j_of, k_of (nf, nt + 1) each
      crossing's ray and level; dup (nf, nt + 1) bool, the middle ray's
      second copy.
    """
    nf = -(-nt // 2)
    r = np.arange(nf)
    p = np.arange(nt + 1)
    first = p[None, :] <= r[:, None]
    j_of = np.where(first, r[:, None], nt - 1 - r[:, None])
    k_of = np.where(first, p[None, :], p[None, :] - r[:, None] - 1)
    dup = (~first) & (nt - 1 - r[:, None] == r[:, None])
    return r, first, j_of, k_of, dup


def crossing_rows(w, phi, sources, lon, centers, lookup, nt, n_pair):
    """One phase's ray crossings, laid out for depth() and limb_emission.

    Row (latitude, limb, folded ray pair, side, crossing) blends `width`
    cells: (2 columns) x (len(sources) latitude rows), each with weight
    w[j, k] x (its bilinear weight) (0 where a crossing doesn't exist; index
    0 then). The rows follow limb_fold. NumPy arrays for host w and phi;
    traced JAX arrays (the same arithmetic) for JAX ones, for geometry
    computed in every call.

    Args:
      w: (nt, nt) path weights (level_geometry or ray_geometry).
      phi: (nlat, nt, nt) crossing longitude offsets [deg].
      sources: List of (rows, weight): each crossing's source latitude rows
        (nlat, nt, nt) and their weights (a number or (nlat, nt, nt)).
      lon: (nlon,) longitude grid [deg] (host).
      centers: The two limb centres [deg] (limb_centers), east first.
      lookup: (nlon * nt,) pair index of each (column, level) cell.
      nt: Number of levels.
      n_pair: Number of pairs (the stride of a source row in the opacities).

    Returns:
      (idx, wts): (n_rows, width) flat (source row, pair) indices into the
      (nlat * n_pair) opacities (int32), and their weights (float64).
    """
    xp = jnp if isinstance(phi, jax.Array) or isinstance(w, jax.Array) else np
    nl = phi.shape[0]
    _, _, j_of, k_of, dup = limb_fold(nt)
    lookup = xp.asarray(lookup)
    kk = xp.arange(nt)[None, None, :]
    idx, wts = [], []
    for center in centers:
        for sgn in (1.0, -1.0):
            m, mn, f = lon_bracket(lon, (center + sgn * phi) % 360.0)
            i_c, w_c = [], []
            for col, fw in ((m, 1.0 - f), (mn, f)):
                a = lookup[col * nt + kk]
                for src, sw in sources:
                    # (Latitude weight first: as the dense reference.)
                    v = w[None] * sw * fw
                    i_c.append(
                        xp.where(v != 0, src * n_pair + a,
                                 0).astype(xp.int32))
                    w_c.append(v)
            idx.append(xp.stack(i_c, axis=-1))
            wts.append(xp.stack(w_c, axis=-1))
    width = idx[0].shape[-1]
    # (limb, side, l, j, k, width) -> (l, limb, side, j, k, width).
    idx = xp.stack(idx).reshape((2, 2, nl, nt, nt, width))
    wts = xp.stack(wts).reshape((2, 2, nl, nt, nt, width))
    idx = xp.transpose(idx, (2, 0, 1, 3, 4, 5))
    wts = xp.transpose(wts, (2, 0, 1, 3, 4, 5))
    # Fold to (l, limb, side, nf, nt + 1, width), then put the side after
    # the ray pair.
    idx = idx[:, :, :, j_of, k_of].transpose(0, 1, 3, 2, 4, 5)
    wts = wts[:, :, :, j_of, k_of]
    wts = xp.where(dup[:, :, None], 0.0, wts).transpose(0, 1, 3, 2, 4, 5)
    return idx.reshape(-1, width), wts.reshape(-1, width)


def fold_ray_areas(area, nt):
    """Each folded row's two rays' areas.

    Args:
      area: (nlat, nt) each ray's disc weight (limb_weights_levels), NumPy
        or JAX.
      nt: Number of levels.

    Returns:
      (nlat, nf, 2): [ray r, ray nt - 1 - r] of each row; the second is 0
      for the middle ray of an odd nt, which pairs with itself.
    """
    xp = jnp if isinstance(area, jax.Array) else np
    r, _, _, _, _ = limb_fold(nt)
    mate = nt - 1 - r
    second = xp.where((mate == r)[None, :], 0.0, area[:, mate])
    return xp.stack([area[:, r], second], -1)


def limb_planck_factors(wl, dtype=np.float32):
    """Planck's frequency factors for the limb kernel.

    B_nu(T) = pref / expm1(x0 / T), the factors formed in float64 (nu^3
    overflows float32), then cast.

    Args:
      wl: (nw,) wavelengths [um].
      dtype: Precision of the result.

    Returns:
      (pref, x0): (nw,) 2 h nu^3 / c^2 [W m^-2 Hz^-1 sr^-1] and h nu / k
      [K], device arrays.
    """
    nu = constants.C_M_S / (np.asarray(wl, float) * 1e-6)
    pref = jnp.asarray(
        (2.0 * constants.H * nu**3 / constants.C**2).astype(dtype))
    x0 = jnp.asarray((constants.H * nu / constants.K_B).astype(dtype))
    return pref, x0


def limb_batches(n, n_rows, width, linear, doppler, max_memory_gb):
    """Splits a wavelength chunk into the limb kernel's sub-batches.

    Args:
      n: Wavelengths per chunk.
      n_rows, width: The crossing layout's shape (crossing_layout_shape).
      linear: Whether clouds add a linearly blended opacity.
      doppler: Whether the opacities are Doppler-shifted.
      max_memory_gb: Budget [GB]; the kernel's working arrays may use a
        quarter of it.

    Returns:
      (nb, sub): the number of sub-batches and their size (nb x sub >= n,
      as few padded wavelengths as possible).
    """
    budget = max_memory_gb * 1e9 / 4
    per_wl = limb_bytes_per_wavelength(n_rows, width, linear, doppler)
    sub = int(min(n, budget // per_wl))
    if sub < 1:
        log_lib.warn_once(
            _logger,
            'limb emission: one wavelength already needs %.2f GB of '
            'working memory, above a quarter of max_memory_gb (%.2f GB); '
            'running one wavelength at a time, over budget',
            per_wl / 1e9,
            budget / 1e9,
            key=('limb over budget',
                 log_lib.magnitude(per_wl / max(budget, 1.0), 2.0)),
            tag='budget')
        sub = 1
    # As few padded wavelengths as possible for this many batches.
    nb = -(-n // sub)
    return nb, -(-n // nb)


def crossing_layout_shape(nlat, ntau, latitude_drift=True):
    """The crossing layout's (rows, width) per phase.

    Rows: (latitude, limb, folded ray pair, side, crossing), i.e. nlat x 2 x
    ceil(ntau / 2) x 2 x (ntau + 1); width: the cells a crossing blends, 2
    columns x (2 latitude rows with latitude_drift, else 1).
    """
    return (nlat * 2 * -(-ntau // 2) * 2 * (ntau + 1),
            4 if latitude_drift else 2)


def _geometry_of(alt, r_planet, lat, shell, latitude_drift):
    """The path weights, crossing offsets and crossing latitudes.

    Returns:
      (w (nj, nk), phi (nlat, nj, nk) [deg], lat_cross (nlat, nj, nk) [deg]
      or None): level_geometry for shell='linear', ray_geometry otherwise.
    """
    check_shell(shell)
    alt = np.asarray(alt, float)
    if shell == 'linear':
        w, phi = level_geometry(alt, r_planet, lat)
        r_tangent = r_cross = r_planet + alt
    else:
        ds = ds_from_alt(alt)
        w, phi = ray_geometry(ds, r_planet, lat)
        # As in ray_geometry: ray j is tangent at the bottom of shell j and
        # crosses shell k at its top.
        r_top = r_planet + ds.sum()
        r_tangent = r_top - np.cumsum(ds)
        r_cross = r_top - (np.cumsum(ds) - ds)
    lat_cross = (np.asarray(crossing_latitude(r_tangent, r_cross, lat))
                 if latitude_drift else None)
    return np.asarray(w), np.asarray(phi), lat_cross


def _layout_bytes(rows, width, itemsize, doppler):
    """One phase's crossing layout [bytes]: an int32 index and a weight per
    crossing cell, and with Doppler each crossing's float32 longitude."""
    return rows * width * (4 + itemsize) + (rows * 4 if doppler else 0)


def batch_bytes_per_wavelength(nlat, npair, rows, width, nphase, doppler,
                               itemsize, kappa_blend='log'):
    """A wavelength batch's working memory per wavelength [bytes].

    'log' / 'linear': the opacity lookup on the used pairs (_PAIR_ARRAYS
    arrays of nlat x npair) and one phase's crossings at a time
    (_ROW_ARRAYS arrays of rows, plus the gathered cells; with Doppler each
    cell is read at two pixels). 'state': the lookup is on one phase's
    crossings instead (_PAIR_ARRAYS arrays of rows, two more with Doppler).
    """
    del nphase
    if kappa_blend == 'state':
        look = rows * (_PAIR_ARRAYS + (2 if doppler else 0))
    else:
        look = nlat * npair * _PAIR_ARRAYS + (2 * rows if doppler else 0)
    return itemsize * (look + rows * (width + _ROW_ARRAYS))


def limb_weights(ds, r_planet, r_star, lat):
    """Computes the disc weights of flux.transmission_spectrum (shell='c').

    Each ray stands for the annulus of its shell, of area ~ cos(theta)
    sin(theta) dtheta per unit azimuth, theta being the angular radius seen
    from the star's centre in units of R*.

    Args:
      ds: Shell thicknesses [m], top first.
      r_planet: Planet radius [m].
      r_star: Stellar radius [m].
      lat: Latitudes [deg].

    Returns:
      A tuple (w, core): (nlat, ntau) disc weights and the opaque-core
      depth (fraction).
    """
    ds = np.asarray(ds, float)
    R = r_planet + ds.sum()
    theta = np.arcsin((R - np.cumsum(ds)) / r_star)
    dtheta = np.concatenate([[np.arcsin(R / r_star) - theta[0]],
                             theta[:-1] - theta[1:]])
    w = latitude_band_widths(lat)[:, None] * (np.cos(theta) * np.sin(theta) *
                                              dtheta)[None, :]
    core = (R / r_star)**2 - 2.0 * w.sum() / np.pi
    return w, core


SHELLS = ('linear', 'c', 'mid')
CONVENTIONS = ('obs', 'c')


def check_shell(shell):
    """Raises ValueError unless shell is exactly one of SHELLS."""
    if not isinstance(shell, str) or shell not in SHELLS:
        raise ValueError(f"shell must be 'linear', 'c' or 'mid' (exactly, "
                         f'lower case), not {shell!r}')


def check_convention(convention):
    """Raises ValueError unless convention is exactly one of CONVENTIONS."""
    if not isinstance(convention, str) or convention not in CONVENTIONS:
        raise ValueError(f"convention must be 'obs' or 'c' (exactly, lower "
                         f'case), not {convention!r}')


def level_average(T, P, shell='c'):
    """Returns the per-shell state (T, P).

    Shell k lies between levels k-1 (above) and k (its tangent level; shell
    0 lies above the top level).

    Args:
      T: Temperature [K], levels on the last axis.
      P: Pressure, levels on the last axis.
      shell: One of:

        - 'c': raystrike.py's (T_k + T_k+1) / 2, sqrt(P_k P_k+1) (k+1
          clamped), i.e. the layer BELOW shell k, one level deeper than
          the gas the shell contains (first-order error in the level
          spacing);
        - 'mid': (T_k-1 + T_k) / 2, sqrt(P_k-1 P_k), with level -1
          extrapolated isothermally (``P_-1 = P_0^2 / P_1``);
        - 'linear': the level states themselves (level_geometry's weights
          interpolate between levels).

    The geometric means are taken in log space: the product P_k P_k+1
    underflows in float32 once P drops below ~1e-19 (isothermal extensions
    reach far lower), which would make every depth NaN.

    Returns:
      A tuple (T, P) of per-shell (or per-level) states.
    """
    check_shell(shell)
    if shell == 'linear':
        return T, P
    lnP = jnp.log(P)
    if shell == 'c':
        Tn = jnp.concatenate([T[..., 1:], T[..., -1:]], axis=-1)
        lnPn = jnp.concatenate([lnP[..., 1:], lnP[..., -1:]], axis=-1)
    else:  # 'mid'
        Tn = jnp.concatenate([T[..., :1], T[..., :-1]], axis=-1)
        lnPn = jnp.concatenate(
            [2.0 * lnP[..., :1] - lnP[..., 1:2], lnP[..., :-1]], axis=-1)
    return 0.5 * (T + Tn), jnp.exp(0.5 * (lnP + lnPn))


def los_velocity(u,
                 v,
                 lon,
                 lat,
                 alt,
                 r_planet,
                 p_rot_days,
                 phase,
                 convention='obs',
                 wind=True,
                 rotation=True):
    """Computes the line-of-sight velocity [m/s].

    Positive is toward the observer: kappa_obs(lam) = kappa(lam (1 + v/c)),
    as in doppler.py.

    Args:
      u: Eastward wind [m/s].
      v: Northward wind [m/s].
      lon: Longitude [deg], broadcastable against u and v.
      lat: Latitude [deg], broadcastable against u and v.
      alt: Altitude [m], broadcastable against u and v.
      r_planet: Planet radius [m].
      p_rot_days: Rotation period [days].
      phase: Orbital phase [deg].
      convention: 'obs' (project on the observer direction at this phase)
        or 'c' (project with sin(lon), as the C code).
      wind: Whether to include the wind term.
      rotation: Whether to include the rotation term.

    Returns:
      The line-of-sight velocity [m/s].

    Raises:
      ValueError: If rotation is on and p_rot_days is None.
    """
    if rotation and p_rot_days is None:
        raise ValueError('the rotation term needs p_rot_days (the rotation '
                         'period [days]), or pass rotation=False')
    check_convention(convention)
    ang = jnp.radians(
        jnp.asarray(lon) + (phase if convention == 'obs' else 0.0))
    lr = jnp.radians(jnp.asarray(lat))
    out = 0.0
    if wind:
        out = out + u * jnp.sin(ang) + v * jnp.cos(ang) * jnp.sin(lr)
    if rotation:
        omega = 2.0 * np.pi / (p_rot_days * doppler_lib.SECONDS_PER_DAY)
        out = out + omega * (r_planet +
                             jnp.asarray(alt)) * jnp.sin(ang) * jnp.cos(lr)
    return out


def resample_lon(x, lon, lon_new, log=False):
    """Resamples a field from one periodic longitude grid to another.

    Linear in longitude (in ln x with log=True), as raystrike.py
    interpolates T (linear) and P (in log) between longitude nodes.

    Args:
      x: (..., nlon, ntau) field on the periodic grid lon.
      lon: Source longitude grid [deg].
      lon_new: Target longitude grid [deg].
      log: Interpolate in ln x instead of x.

    Returns:
      The field on lon_new, (..., len(lon_new), ntau).
    """
    m, mn, w = (np.asarray(a) for a in lon_bracket(lon,
                                                   np.asarray(lon_new) % 360.0))
    y = jnp.log(x) if log else x
    out = y[..., m, :] * (1 - w)[:, None] + y[..., mn, :] * w[:, None]
    return jnp.exp(out) if log else out


def fine_lon(step):
    """Returns a periodic longitude grid with the given spacing.

    The number of columns is round(360 / step), so the actual spacing is
    360 / n: a step that does not divide 360 is rounded (with a warning if
    it moves by more than 1%).

    Args:
      step: Grid spacing [deg].

    Returns:
      Cell-centre longitudes [deg], starting from -180.
    """
    n = max(1, int(round(360.0 / step)))
    actual = 360.0 / n
    if abs(actual - step) > 0.01 * abs(step):
        log_lib.warn_once(
            _logger, 'lon_step=%g deg does not divide 360; using %d columns '
            '%.4g deg apart', step, n, actual)
    return -180.0 + (np.arange(n) + 0.5) * actual


# ---------------------------------------------------------------- opacity
class TableOpacity:
    """A log10 kappa table, looked up with raystrike.py's blend.

    The blend is P then T, clamped to the table edges outside the grid,
    except below its lowest pressure, where kappa falls as P
    (opacity.lookup.low_pressure_log10_shift), as in every lookup.

    It follows the provider protocol of the retrieval models (as
    opacity.providers does), without abundances. The provider itself is never
    changed by a model: each model gets its own padded device copy from
    pad(), so pad() can be called any number of times (models with different
    padding can share one TableOpacity), and the arrays are passed to every
    call as arrs.

    Attributes:
      table: (nT, nP, nw) log10 kappa [1/m] table, as given (not copied),
        unless it held -inf (kappa = 0): then a copy floored at
        constants.LOG10_TINY, as an opacity.OpacityTable floors it.
      T: Linear temperature nodes [K].
      logP: log10 pressure nodes [Pa] (for an opacity.OpacityTable:
        its pressures_log10).
      nw: Number of wavelengths in the table.
      dtype: Precision of the padded tables and nodes.
    """

    def __init__(self, table, T, logP, dtype=np.float32):
        """Initializes the table.

        Args:
          table: (nT, nP, nw) log10 kappa [1/m].
          T: Linear temperature nodes [K].
          logP: log10 pressure nodes [Pa] (an opacity.OpacityTable's
            pressures_log10).
          dtype: Precision of the padded tables and nodes.

        Raises:
          ValueError: If the table is not 3-D or holds NaN or +inf, or T or
            logP is not finite and strictly ascending with one value per row
            of the table's first or second axis (the lookup brackets them by
            binary search, so another order gives wrong values, not an
            error).
        """
        if isinstance(table, (list, tuple)):
            # (Arrays and h5py datasets are kept as given: pad() slices them.)
            table = np.asarray(table)
        shape = np.shape(table)
        if len(shape) != 3:
            raise ValueError(f'table must be (nT, nP, nw), not shape {shape}')
        opacity_lookup.check_ascending('T', T, shape[0])
        opacity_lookup.check_ascending('logP', logP, shape[1])
        self.table = opacity_lookup.floor_log10_kappa(table)
        self.dtype = dtype
        self.T, self.logP = jnp.asarray(T, dtype), jnp.asarray(logP, dtype)
        self.nw = shape[-1]

    def pad(self, lo, total):
        """Returns the table padded along wavelength with its edge values.

        Built in one host buffer (cast on the fly) and moved to the device;
        the provider is not modified, so this can be repeated.

        Args:
          lo: Number of pixels to add before the first wavelength.
          total: Total padded length along wavelength.

        Returns:
          dict(tab=(nT, nP, total) device array): the arrays to pass as
          __call__'s arrs.
        """
        nT, nP, nw = np.shape(self.table)
        out = np.empty((nT, nP, total), self.dtype)
        n = min(nw, total - lo)
        out[..., lo:lo + n] = self.table[..., :n]
        out[..., :lo] = out[..., lo:lo + 1]
        out[..., lo + n:] = out[..., lo + n - 1:lo + n]
        return dict(tab=jnp.asarray(out))

    def prepare(self, temperature, pressure_pa):
        """Computes the wavelength-independent part of a lookup.

        These are the table brackets and weights, computed once per model
        call rather than once per wavelength batch.

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa].

        Returns:
          (m, wt, q, wp, shift): T bracket and weight, P bracket and weight,
          and the ln kappa extrapolation below the table's lowest pressure
          (opacity.lookup.low_pressure_log10_shift, times ln 10).
        """
        m, wt = opacity_lookup.bracket_weight(self.T, temperature)
        logp = jnp.log10(pressure_pa)
        q, wp = opacity_lookup.bracket_weight(self.logP, logp)
        shift = (opacity_lookup.low_pressure_log10_shift(self.logP, logp) *
                 constants.LN10)
        return m, wt, q, wp, shift.astype(self.dtype)

    def __call__(self,
                 temperature,
                 pressure_pa,
                 start,
                 n,
                 abundances=None,
                 arrs=None,
                 prep=None):
        """Computes ln kappa [1/m] of a wavelength batch.

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa], temperature's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths in the batch.
          abundances: Not used: a table has no species. Must be None.
          arrs: pad()'s dict(tab=...), the padded table, passed as an
            argument of a jitted function rather than compiled in.
          prep: prepare(temperature, pressure_pa), if already computed.

        Returns:
          ln kappa [1/m], shape temperature.shape + (n,).

        Raises:
          RuntimeError: If arrs is None: a TableOpacity keeps no padded
            table, so pass pad()'s result.
          ValueError: If abundances is given.
        """
        if arrs is None:
            raise RuntimeError('TableOpacity keeps no padded table: pass '
                               'arrs=pad(lo, total) (the models do)')
        if abundances is not None:
            raise ValueError('a TableOpacity has no abundances: its table '
                             'holds one fixed composition (got '
                             f'abundances of shape {np.shape(abundances)})')
        return _table_ln_kappa(
            arrs['tab'],
            self.prepare(temperature, pressure_pa) if prep is None else prep,
            start, n)


def _table_ln_kappa(tab, prep, start, n):
    """TableOpacity's lookup: ln kappa (prep's shape + (n,)) from a padded
    table tab (nT, nP, nw_padded) and prep = TableOpacity.prepare(...)."""
    m, wt, q, wp, shift = prep
    seg = lax.dynamic_slice_in_dim(tab, start, n, axis=2)
    return (opacity_lookup.blend_bilinear(seg, m, wt, q, wp) * constants.LN10 +
            shift[..., None])


def _prepare_still(T, P, m):
    """Transit3D m's prepare(T, P) without Doppler, for a jit."""
    return m.prepare(T, P)


def _deck_depth(P, deck, m):
    """Transit3D m's deck_top_altitude(P, deck) and its _limb_deck_depth,
    for a jit."""
    z_deck = m.deck_top_altitude(P, deck)
    # pylint: disable-next=protected-access
    return z_deck, m._limb_deck_depth(P, deck, z_deck)


def _crossing_shifts(m, pre, xing):
    """Each phase's crossing-cell Doppler shifts of Transit3D m, (n_rows,
    width) float32 [pixels]: the cell's wind projected at the crossing's
    longitude."""
    # pylint: disable-next=protected-access
    speeds = (m._cell_velocities(pre, idx, lon, q)
              for q, (idx, lon) in enumerate(zip(xing['idx'], xing['lon'])))
    return [doppler_lib.pixel_shift(v, m.dlnlam).astype(jnp.float32)
            for v in speeds]


def _prepare_moving(T, P, u, v, arrs, m):
    """Transit3D m's prepare(T, P, u, v, arrs) with Doppler and its
    _crossing_shifts, for a jit."""
    pre = m.prepare(T, P, u, v, arrs)
    return pre, _crossing_shifts(m, pre, arrs['xing'])


def doppler_pad(vmax, dlnlam, margin=DOPPLER_PAD_MARGIN):
    """Returns the pixels to pad each side of the wavelength grid for Doppler.

    Args:
      vmax: Largest line-of-sight speed [m/s].
      dlnlam: The grid's ln-uniform wavelength step (a ratio, ln(w[i+1] /
        w[i])).
      margin: Pixels beyond the largest shift.

    Returns:
      The padding [pixels].
    """
    # A redshift (v = -vmax) shifts farther in ln(lam) than a blueshift.
    return int(np.ceil(-np.log1p(-vmax / constants.C_M_S) / dlnlam)) + margin


def doppler_rows(rows, i0, f, pad, n):
    """Shifts each row of ln kappa by its own Doppler shift.

    Args:
      rows: (R, n + 2 pad) ln kappa, the batch with pad pixels each side.
      i0: (R,) integer part of each row's shift [pixels]. A shift that
        would read outside the row is clipped to the row's edge.
      f: (R,) fractional part, interpolated linearly in ln kappa.

    Returns:
      (R, n): row r's n pixels from pad + i0[r].
    """
    # (lax.dynamic_slice would take a negative start from the row's end.)
    start = jnp.clip(pad + i0.reshape(-1), 0, rows.shape[1] - (n + 1))
    seg = jax.vmap(lambda r, o: lax.dynamic_slice_in_dim(r, o, n + 1))(
        rows, start)
    f = f.reshape(-1, 1).astype(rows.dtype)
    return seg[:, :-1] * (1 - f) + seg[:, 1:] * f


def _cloud_kappa(cpairs, start, n):
    """Cloud extinction (..., n) [1/m] for one wavelength batch.

    cpairs: (fields (ncloud, ...), bins (ncloud, ...), ext (ncloud, nbin,
    nw_padded)) as Transit3D.cloud_pairs returns.
    """
    f, b, tab = cpairs
    seg = lax.dynamic_slice_in_dim(tab, start, n, axis=2)
    rows = jax.vmap(lambda s, bb: s[bb])(seg, b)
    return (f[..., None] * rows).sum(axis=0)


@functools.partial(jax.jit, static_argnames=('shell', 'dtype'))
def _cloud_fields_on_pairs(f, b, pm, pk, *, shell, dtype):
    """Transit3D.cloud_pairs' fields and bins: the fields in dtype, averaged
    over each shell's two levels with shell 'c' or 'mid', both on the pairs
    (columns pm, levels pk). One program instead of several eager gathers."""
    f = jnp.asarray(f, dtype)
    if shell == 'c':
        f = 0.5 * (f + jnp.concatenate([f[..., 1:], f[..., -1:]], axis=-1))
    elif shell == 'mid':
        f = 0.5 * (f + jnp.concatenate([f[..., :1], f[..., :-1]], axis=-1))
    return f[:, :, pm, pk], b[:, :, pm, pk]


def crossing_dtau(cell_ln_kappa, klin, idx, wts, log_blend, gas=None):
    """Each crossing's optical depth (n_rows, n) for one phase.

    Args:
      cell_ln_kappa: c -> (n_rows, n) gas ln kappa of every crossing's
        cell c (unused if gas is given).
      klin: None, or (nlat * A, n) cloud extinction [1/m], blended
        linearly.
      idx: (n_rows, width) cell indices (crossing_rows).
      wts: (n_rows, width) cell weights (path weight x bilinear weight).
      log_blend: Blend the gas between a crossing's cells in ln kappa (a
        geometric mean), else linearly.
      gas: None, or the gas's (n_rows, n) optical depths already computed
        (kappa_blend='state').
    """
    width = idx.shape[-1]
    if gas is not None:
        dtau = gas
    elif log_blend:
        wsum = wts.sum(-1)
        pos = wsum > 0
        what = jnp.where(pos[:, None],
                         wts / jnp.where(pos, wsum, 1.0)[:, None], 0.0)
        mix = sum(what[:, c, None] * cell_ln_kappa(c) for c in range(width))
        dtau = wsum[:, None] * jnp.exp(mix)
    else:
        dtau = sum(wts[:, c, None] * jnp.exp(cell_ln_kappa(c))
                   for c in range(width))
    if klin is not None:
        dtau = dtau + sum(wts[:, c, None] * klin[idx[:, c]]
                          for c in range(width))
    return dtau


def ray_sums(dtau, first, nlat, precision='highest'):
    """Sums each ray's crossings: (n_rows, n) -> (nlat, 2 ntau, n).

    Args:
      dtau: (n_rows, n) crossing optical depths (crossing_dtau), in the
        rows' order (crossing_rows).
      first: (nf, ntau + 1) 1 / 0 (or bool), which crossings are ray r's
        (limb_fold).
      nlat: Number of latitudes.
      precision: The sums' matrix-product precision.

    Returns:
      (nlat, 2 ntau, n): rows [east levels, west levels], rays from the top
      down.
    """
    nf, nt = first.shape[0], first.shape[1] - 1
    d = dtau.reshape(nlat, 2, nf, 2, nt + 1, -1).sum(axis=3)
    in_a = jnp.asarray(first, d.dtype)
    ia = jnp.einsum('fp,lkfpn->lkfn', in_a, d, precision=precision)
    ib = jnp.einsum('fp,lkfpn->lkfn', 1.0 - in_a, d, precision=precision)
    # Rays 0..nf-1 are the rows' first rays; nt-1-r their second (with nt
    # odd the middle ray pairs with itself and its second copy is 0).
    rays = jnp.concatenate([ia, ib[:, :, :nt - nf][:, :, ::-1]], axis=2)
    return rays.reshape(nlat, 2 * nt, -1)


def _cell_los(vs, vc, idx, xlon, phase, obs):
    """Each crossing cell's line-of-sight velocity [m/s] (n_rows, width).

    The cell's wind and rotation (vs, vc: Transit3D._velocity_parts, flat
    over (latitude row, pair)) projected at the crossing's own longitude
    xlon (n_rows,) [deg], as los_velocity: v = vs sin(a) + vc cos(a), a =
    xlon (+ phase with obs, the 'obs' convention).
    """
    a = jnp.radians(jnp.asarray(xlon) + (phase if obs else 0.0))[:, None]
    return vs[idx] * jnp.sin(a) + vc[idx] * jnp.cos(a)


@functools.partial(jax.jit, static_argnames=('obs',))
def _los_extremes(vs, vc, idx, wts, xlon, phases, obs):
    """(min, max) line-of-sight velocity over every used crossing cell of
    every phase (lists idx, wts, xlon: the stored layout)."""
    lo, hi = [], []
    for q, (i, w, x) in enumerate(zip(idx, wts, xlon)):
        v = _cell_los(vs, vc, i, x, phases[q], obs)
        used = w > 0
        lo.append(jnp.min(jnp.where(used, v, jnp.inf)))
        hi.append(jnp.max(jnp.where(used, v, -jnp.inf)))
    lo, hi = jnp.min(jnp.stack(lo)), jnp.max(jnp.stack(hi))
    return jnp.where(jnp.isfinite(lo), lo, 0.0), jnp.where(jnp.isfinite(hi),
                                                          hi, 0.0)


def _shifted_cells(lk, idx, i0, f, pad, n):
    """Each crossing cell's ln kappa read at its own Doppler shift.

    Args:
      lk: (R, n + 2 pad) unshifted ln kappa rows (the batch with pad
        pixels each side).
      idx: (n_rows,) rows of lk.
      i0: (n_rows,) integer part of each shift [pixels].
      f: (n_rows,) fractional part (linear in ln kappa between pixels).

    Returns:
      (n_rows, n): from pixel pad + i0 on, as doppler_rows.
    """
    # One contiguous (1, n + 1) slice per crossing: XLA gathers whole
    # slices far faster than element by element.
    seg = _row_slices(lk, idx, pad + i0, n + 1)
    f = f[:, None].astype(lk.dtype)
    return seg[:, :-1] * (1 - f) + seg[:, 1:] * f


def _row_slices(a, rows, starts, size):
    """(len(rows), size): a[rows[i], starts[i]:starts[i] + size], starts
    clipped into a (lax.dynamic_slice would take a negative one from a's
    end)."""
    starts = jnp.clip(starts.reshape(-1).astype(jnp.int32), 0,
                      a.shape[1] - size)
    return jax.vmap(lambda r, o: lax.dynamic_slice(a, (r, o), (1, size))[0])(
        rows.reshape(-1).astype(jnp.int32), starts)


class Transit3D:
    """The transit-depth model on a fixed grid.

    Grid: lat, lon [deg] (lon ascending, periodic: the columns at which the
    atmosphere is evaluated; use a fine grid, fine_lon(), and resample_lon()
    from a coarse GCM grid), level altitudes alt [m] (descending, top first,
    last 0 at r_planet), orbital phases [deg], ln-uniform wavelengths
    wl [um].

    Construction lays out every phase's ray crossings (see
    docs/method_transmission.rst). Only the (column, level) pairs that some
    crossing uses are kept ("used pairs": self.pm columns, self.pk levels,
    self.npair of them; A in the shape comments), and opacities are
    evaluated only there.
    Then depth(T, P[, u, v]) -> (nphase, nw) transit depth [ppm], with T,
    P, u, v of shape (nlat, nlon, ntau), processed in batches ("chunks") of
    wavelengths, one phase's crossings at a time.

    Attributes:
      lat: Latitudes [deg].
      lon: Longitude columns [deg].
      alt: Level altitudes [m], descending.
      ds: Shell thicknesses [m] (ds_from_alt).
      nlat: Number of latitudes.
      nlon: Number of longitude columns.
      ntau: Number of levels.
      r_planet: Planet radius [m].
      r_star: Stellar radius [m].
      phases: Orbital phases [deg].
      wl: Wavelengths [um].
      dlnlam: ln-wavelength spacing.
      nw: Number of wavelengths.
      doppler: Whether lookups are Doppler-shifted.
      p_rot: Rotation period [days].
      convention: Velocity projection convention ('obs' or 'c').
      wind: Whether the wind term is included.
      rotation: Whether the rotation term is included.
      dtype: Precision of the opacities and the optical depths.
      precision: einsum precision.
      shell: Shell scheme ('linear', 'c' or 'mid').
      kappa_blend: How the gas's kappa is blended between a crossing's
        cells ('log', 'linear' or 'state').
      latitude_drift: Whether crossings take their latitude rows from the
        latitude where the ray is.
      pm: Column index of each used pair.
      pk: Level index of each used pair.
      cols: Columns with at least one used pair.
      npair: Number of used pairs (A).
      n_rows: Crossing rows per phase (crossing_layout_shape).
      width: Cells per crossing.
      xing_gb: Size of the stored crossing layout [GB].
      table_gb: Size of the opacity table, padded for Doppler shifts [GB]
        (negligible for a provider without a table).
      build_gb: Memory the build needs [GB]: the layout and its host copies
        while it is built, plus table_gb.
      core: Opaque-core depth (fraction).
      wgt: (nlat, ntau) disc weights divided by pi.
      alt_shell: Altitude of each level (shell='linear') or the top of each
        shell ('c', 'mid') [m], used for the rotation term (as raystrike).
      pad: Wavelength padding [pixels] on each side of a batch.
      max_memory_gb: Memory budget for the layout plus one batch [GB].
      vmax: Largest abs(line-of-sight velocity) [m/s] the padding allows for.
      chunk: Wavelengths per batch.
      nchunk: Number of batches.
      opacity: The opacity provider (e.g. a TableOpacity).
    """

    # size-limit-ok: one ordered build (262 lines upstream)
    def __init__(self,
                 lat,
                 lon,
                 alt,
                 r_planet,
                 r_star,
                 phases,
                 wl,
                 opacity,
                 chunk=None,
                 doppler=False,
                 p_rot=None,
                 convention='obs',
                 wind=True,
                 rotation=True,
                 vmax=30e3,
                 dtype=np.float32,
                 precision='highest',
                 shell='linear',
                 max_memory_gb=2.0,
                 latitude_drift=True,
                 kappa_blend=None):
        """Lays out the ray crossings and the disc weights.

        Args:
          lat: Latitudes [deg].
          lon: Longitude columns [deg], ascending, periodic.
          alt: Level altitudes [m], descending, top first, last 0.
          r_planet: Planet radius [m].
          r_star: Stellar radius [m].
          phases: Orbital phase(s) [deg].
          wl: Wavelengths [um]; ln-uniform for Doppler.
          opacity: Opacity provider (e.g. TableOpacity).
          chunk: Wavelengths per batch. None (default) picks the largest
            batch whose working set (batch_bytes_per_wavelength) fits in
            what max_memory_gb leaves after the crossing layout. A fixed
            chunk can exhaust RAM on a fine grid.
          doppler: Shift each crossing cell's opacity by its line-of-sight
            velocity, its wind (and rotation) projected at the crossing's
            own longitude.
          p_rot: Rotation period [days].
          convention: 'obs' or 'c' (see los_velocity).
          wind: Include the wind term in the velocities.
          rotation: Include the rotation term in the velocities.
          vmax: Largest abs(line-of-sight velocity) [m/s] the wavelength
            padding allows for.
          dtype: Precision of the opacities and the optical depths.
          precision: einsum precision.
          shell: 'linear', 'c' or 'mid' (see level_average).
          max_memory_gb: Memory budget [GB] for the crossing layout (kept
            for the model's lifetime: nphase x nlat x 2 ntau (ntau + 1)
            crossings of 4 cells with latitude_drift, ~11 MB per phase on a
            48 x 96 x 60 grid in float32; it grows as ntau^2) plus one
            wavelength batch.
          latitude_drift: A ray tangent at latitude lat runs at a fixed
            height above the equatorial plane, so away from its tangent
            point it crosses the atmosphere closer to the equator
            (crossing_latitude). True (default): each crossing takes its
            opacity from the two latitude rows around its true latitude.
            False: from the ray's own (tangent) row for the whole path, as
            raystrike.py and the C code do; that cannot tell a hot equator
            from hot poles and its error does not shrink with the grid
            (~1-2% of a scale height).
          kappa_blend: 'state' (default, DEFAULT_KAPPA_BLEND), 'log' or
            'linear': how the gas's kappa is blended between a crossing's
            cells (docs/method_transmission.rst). 'state' needs an opacity
            provider called with nothing but T and P (no extra keywords).

        Raises:
          ValueError: If the planet's top (the top level, or for shell 'c'
            and 'mid' the outer edge of the top shell) is not smaller than
            the star, or r_star or r_planet is not finite and positive; if
            doppler is on and the wavelength grid is not
            ln-uniform, vmax is not finite and below 0.01 c, or (with
            rotation) p_rot is missing or not a finite positive number; if
            lat or lon is not strictly ascending; if kappa_blend is
            unknown; or if the crossing layout exceeds max_memory_gb.
        """
        # ---- grid and wavelengths
        geometry.check_lat_lon(lat, lon)
        if doppler and rotation:
            if p_rot is None:
                raise ValueError(
                    'doppler with rotation needs the rotation period p_rot '
                    '[days] (or pass rotation=False)')
            doppler_lib.check_rotation_period(p_rot)
        if doppler and (not np.isfinite(vmax) or vmax < 0 or
                        vmax >= doppler_lib.MAX_SPEED_FRACTION *
                        constants.C_M_S):
            raise ValueError(
                f'vmax={vmax!r} m/s: it must be finite, >= 0 and below '
                f'{doppler_lib.MAX_SPEED_FRACTION:g} c')
        self.lat, self.lon, self.alt = (
            np.asarray(x, float) for x in (lat, lon, alt))
        self.ds = ds_from_alt(self.alt)
        self.nlat, self.nlon, self.ntau = len(self.lat), len(self.lon), len(
            self.alt)
        self.r_planet, self.r_star = float(r_planet), float(r_star)
        self.phases = np.atleast_1d(np.asarray(phases, float))
        self.wl = np.asarray(wl, float)
        if doppler and (self.wl.ndim != 1 or not np.all(np.isfinite(self.wl))
                        or np.any(self.wl <= 0) or
                        np.any(np.diff(self.wl) <= 0)):
            raise ValueError(
                'Doppler shifts need wavelengths [um] that are finite, '
                'positive and strictly ascending (a 1-D array); got shape '
                f'{self.wl.shape}, starting {self.wl.ravel()[:3]}; sort '
                'them or drop the bad ones')
        lnw = np.log(self.wl)
        self.dlnlam = float(
            (lnw[-1] - lnw[0]) /
            max(self.wl.size - 1, 1)) if self.wl.size > 1 else 1.0
        dev = ln_uniform_deviation(self.wl)
        if doppler and dev > LN_UNIFORM_TOLERANCE:
            raise ValueError(
                'Doppler shifts need an ln-uniform wavelength grid (this one '
                f'deviates by {dev:.2g} pixels; see '
                'opacity.OpacityTable.to_ln_uniform)')
        self.nw = self.wl.size
        check_shell(shell)
        check_convention(convention)
        flux.check_star_and_planet(self.r_star, self.r_planet,
                                   top_radius(self.r_planet, self.alt, shell))
        self.kappa_blend = kappa_blend_of(kappa_blend)
        self.doppler, self.p_rot, self.convention = doppler, p_rot, convention
        self.wind, self.rotation = wind, rotation
        self.dtype, self.precision, self.shell = dtype, precision, shell
        self.vmax = float(vmax)
        itemsize = np.dtype(dtype).itemsize
        nq = len(self.phases)

        # ---- crossing layout: every crossing's cells and weights.
        self.latitude_drift = bool(latitude_drift)
        w, phi, lat_cross = _geometry_of(self.alt, self.r_planet, self.lat,
                                         shell, self.latitude_drift)
        self.n_rows, self.width = crossing_layout_shape(
            self.nlat, self.ntau, self.latitude_drift)
        per_phase_gb = _layout_bytes(self.n_rows, self.width, itemsize,
                                     doppler) / 1e9
        self.xing_gb = nq * per_phase_gb
        build_gb = _FIXED_GB + self.xing_gb + _BUILD_COPIES * per_phase_gb
        if build_gb > max_memory_gb:
            raise ValueError(
                f'the crossing layout needs ~{build_gb:.2f} GB ({nq} '
                f'phase(s) x {self.n_rows} crossings x {self.width} cells, '
                f'{self.xing_gb:.2f} GB kept, plus building one phase), above '
                f'max_memory_gb={max_memory_gb:g}. Use fewer phases per '
                'call or fewer levels, or a larger max_memory_gb.')
        # (column, level) pairs crossed by any ray at any latitude, limb or
        # phase: only these need opacities. Ordered by column, then level.
        u = np.flatnonzero(
            _used_pairs(w, phi, self.lon, self.phases, lat_cross, self.lat))
        self.pm, self.pk = u // self.ntau, u % self.ntau
        self.cols = np.unique(self.pm)
        self.npair = u.size
        # Kept for the layout and the decks (small: nlat x ntau^2).
        self._geometry = (w, phi, lat_cross)
        # Opaque decks are hard surfaces (deck_weights): they need each
        # level crossing's longitude offset and latitude rows (shell='linear'
        # only; the C shells keep the deck as extinction).
        self._deck_geometry = None
        if shell == 'linear':
            nl, nt = self.nlat, self.ntau
            if lat_cross is None:
                s0 = np.broadcast_to(
                    np.arange(nl)[:, None, None], (nl, nt, nt)).astype(np.int32)
                s1, g = s0, np.zeros((nl, nt, nt))
            else:
                s0, s1, g = lat_bracket(self.lat, lat_cross)
            self._deck_geometry = dict(phi=jnp.asarray(phi, jnp.float64),
                                       s0=jnp.asarray(s0, jnp.int32),
                                       s1=jnp.asarray(s1, jnp.int32),
                                       g=jnp.asarray(g, jnp.float64))
        self._xing = self._crossing_layout(dtype)

        # ---- disc integral: depth = core + sum (1 - exp(-tau)) wgt
        if shell == 'linear':
            wgt, self.core = limb_weights_levels(self.alt, self.r_planet,
                                                 self.r_star, self.lat)
        else:
            wgt, self.core = limb_weights(self.ds, self.r_planet, self.r_star,
                                          self.lat)
        self.wgt = jnp.asarray(wgt / np.pi, dtype)

        # ---- Doppler: the opacity table is read pad pixels beyond each
        # batch on both sides, enough for |v| <= vmax.
        if shell == 'linear':
            # The pairs are levels: each level's own altitude (as raystrike
            # with shell='linear').
            self.alt_shell = self.alt.copy()
        else:
            # The pairs are shells: the top of shell k (raystrike's, and the
            # C code's, rotation altitude).
            r_top = self.r_planet + self.ds.sum()
            self.alt_shell = (r_top -
                              (np.cumsum(self.ds) - self.ds)) - self.r_planet
        self.pad = doppler_pad(vmax, self.dlnlam) if doppler else 0

        # ---- wavelength batches, sized to the memory budget left after the
        # layout (and the padded opacity table).
        table_gb = (np.prod(np.shape(getattr(opacity, 'table', ()))[:-1]) *
                    (self.nw + 2 * self.pad) * itemsize / 1e9)
        self.table_gb = table_gb
        self.build_gb = build_gb + table_gb
        if chunk is None:
            per_wl = batch_bytes_per_wavelength(self.nlat, self.npair,
                                                self.n_rows, self.width, nq,
                                                doppler, itemsize,
                                                self.kappa_blend)
            fixed = _FIXED_GB + self.xing_gb + table_gb
            left = max_memory_gb - fixed
            budget_wl = int(max(left, 0.0) * 1e9 // per_wl)
            chunk = max(1, budget_wl - 2 * self.pad)
            over = budget_wl < 1 + 2 * self.pad
            if over or (doppler and chunk < self.pad):
                # What a batch costs is one looked-up pixel (per_wl) times
                # its wavelengths plus, with Doppler, 2 pad padding pixels.
                # Batches of ~pad wavelengths keep the padding to 2/3 of
                # the lookups.
                good = fixed + per_wl * (3 * self.pad if doppler else 1) / 1e9
                peak = fixed + per_wl * (chunk + 2 * self.pad) / 1e9
                if doppler:
                    _logger.warning(
                        'max_memory_gb=%g: after the crossing layout and the '
                        'opacity table (~%.2f GB), each wavelength in a batch '
                        'costs ~%.0f MB, and with Doppler every batch also '
                        'looks up %d padding pixels on each side (for '
                        'vmax=%.0f m/s), ~%.2f GB per batch before its own '
                        'wavelengths. That leaves %d wavelength(s) per batch, '
                        'so ~%.0f%% of the opacity work is padding%s. '
                        'max_memory_gb >= ~%.1f gives batches of ~%d '
                        'wavelengths (fewer levels, or a smaller vmax, also '
                        'help).',
                        max_memory_gb, fixed, per_wl / 1e6, self.pad, vmax,
                        per_wl * 2 * self.pad / 1e9, chunk,
                        100.0 * 2 * self.pad / (chunk + 2 * self.pad),
                        (', and even that is over budget: the peak may '
                         f'reach ~{peak:.2f} GB') if over else '',
                        good, self.pad,
                        extra={'striker_tag': 'budget'})
                else:
                    _logger.warning(
                        'max_memory_gb=%g leaves no room for a wavelength '
                        'batch after the crossing layout and the opacity '
                        'table (~%.2f GB; one wavelength costs ~%.0f MB): '
                        'running one wavelength per batch, the peak may reach '
                        '~%.2f GB. max_memory_gb >= ~%.2f fits it.',
                        max_memory_gb, fixed, per_wl / 1e6, peak, good,
                        extra={'striker_tag': 'budget'})
        self.max_memory_gb = max_memory_gb
        self.chunk = min(int(chunk), self.nw)
        self.nchunk = -(-self.nw // self.chunk)
        # Batches of near-equal size: the last one is padded to a full
        # batch, so 49 wavelengths in batches of 47 would cost two full
        # batches; in batches of 25, about one.
        self.chunk = -(-self.nw // self.nchunk)
        self.opacity = opacity
        # This model's own padded copy: the provider is left unchanged, so
        # models with different padding can share it.
        self._opac_arrs = opacity.pad(self.pad,
                                      self.nchunk * self.chunk + 2 * self.pad)
        # limb_emission's areas and compiled opacity function, made on
        # first use. The function refers to this model only through a weak
        # proxy: a jit closing over the model and stored on it would make a
        # cycle the garbage collector can't break (JAX's compiled functions
        # don't expose their references), leaking the model on every call.
        self._limb_geo = None
        self._limb_sweep_jits = {}
        self._limb_prepare_jit = None
        self._limb_cuda = None
        self._limb_ffi_jit = None
        self._cloud_table = None  # cloud_pairs' (tables, device copy)
        self._limb_moving_jit = None
        self._limb_deck_jit = None
        self._limb_xla_calls = 0  # calls limb_cuda could not do
        # limb_emission(radius=True) calls limb_cuda could not do
        self._radius_xla_calls = 0

    def _crossing_layout(self, dtype):
        """Builds every phase's crossings (_crossing_rows) on the device.

        One phase at a time, each moved to the device as soon as it is
        built, so only one phase's host copy is ever alive.

        Returns:
          dict(idx=[nphase x (n_rows, width) int32], wts=[nphase x
          (n_rows, width) dtype], lon=None or, with Doppler, [nphase x
          (n_rows,) float32] crossing longitudes [deg]): lists of
          per-phase device arrays.
        """
        idx, wts = [], []
        lon = [] if self.doppler else None
        for q in range(len(self.phases)):
            i, w = self._crossing_rows(q)
            idx.append(jnp.asarray(i))
            wts.append(jnp.asarray(w.astype(dtype)))
            del i, w
            if self.doppler:
                lon.append(jnp.asarray(self._crossing_lon(q), jnp.float32))
        return dict(idx=idx, wts=wts, lon=lon)

    def _map_phases(self, xing, fn):
        """lax.map of fn(q, idx, wts, xlon) over the phases' layouts.

        Each phase picks its own layout with lax.switch (no stacked copy).
        Returns fn's outputs stacked over the phases.
        """
        nq = len(xing['idx'])
        lon = xing.get('lon')

        def pick(i):
            return (xing['idx'][i], xing['wts'][i],
                    None if lon is None else lon[i])

        if nq == 1:
            return jax.tree_util.tree_map(lambda x: x[None], fn(0, *pick(0)))
        branches = [functools.partial(pick, i) for i in range(nq)]

        def body(q):
            return fn(q, *lax.switch(q, branches))

        return lax.map(body, jnp.arange(nq))

    @property
    def arrs(self):
        """The large arrays the model computes with, as one pytree.

        Pass it to depth(..., arrs=) inside a jitted function so they are
        arguments, not compiled-in constants (spectra.TransmissionModel
        does).
        """
        return dict(xing=self._xing,
                    wgt=self.wgt,
                    opac=self._opac_arrs,
                    deck=self._deck_geometry)

    def _fold_static(self):
        """The folded layout's static mask in_a: (nf, nt + 1) float32."""
        _, first, _, _, _ = self._limb_fold()
        return first.astype(np.float32)

    def _ray_sums(self, dtau):
        """Sums each ray's crossings: (n_rows, n) -> (nlat, 2 ntau, n).

        Rows [east levels, west levels], rays from the top down.
        """
        return ray_sums(dtau, self._fold_static(), self.nlat,
                        self.precision)

    def _kappa_parts(self, pre, arrs, start, cpairs=None, gas=None):
        """The pairs' opacities for one wavelength batch.

        Args:
          gas: Look the gas up on the pairs. Default: unless kappa_blend is
            'state' (which looks it up on the crossings: _state_gas_dtau).

        Returns:
          (gas ln kappa (1, nlat * A, chunk), or None; with Doppler
          (1, nlat * A, chunk + 2 pad), unshifted, with the padding: each
          crossing cell reads it at its own shift (_cell_shifts); cloud
          extinction (nlat * A, chunk) [1/m] or None). In the model's
          dtype.
        """
        n, pad = self.chunk, self.pad
        if gas is None:
            gas = self.kappa_blend != 'state'
        lnk = None
        if gas:
            okw = dict(pre['kw'])
            if arrs.get('opac') is not None:
                okw['arrs'] = arrs['opac']
            # (nlat, A, n + 2 pad) ln kappa.
            lnk = self.opacity(pre['tav'], pre['pav'], start, n + 2 * pad,
                               **okw)
            rows = lnk.reshape(-1, n + 2 * pad)
            lnk = (rows if self.doppler else rows[:, pad:pad + n])[None]
            lnk = lnk.astype(self.dtype)
        klin = None
        if cpairs is not None:
            klin = self.cloud_kappa(cpairs, start).reshape(-1, n)
            klin = klin.astype(self.dtype)
        return lnk, klin

    def _state_gas_dtau(self, pre, arrs, start, idx, wts, q, xlon=None):
        """kappa_blend='state': one phase's gas optical depths (n_rows, n).

        Each crossing blends its cells' T and ln P (and, with Doppler, their
        line-of-sight shifts) with its bilinear weights, then looks the
        opacity up once there, as raystrike.py and the C code do along each
        sub-ray: dtau = w kappa(T_blend, P_blend).

        Args:
          pre: prepare(...).
          arrs: self.arrs, or the same pytree.
          start: First wavelength index of the batch.
          idx, wts: The phase's crossing layout (n_rows, width).
          q: Phase index (may be traced).
          xlon: With Doppler, the phase's crossing longitudes (n_rows,).
        """
        dt = self.dtype
        n, pad = self.chunk, self.pad
        wsum = wts.sum(-1)
        pos = wsum > 0
        what = jnp.where(pos[:, None],
                         wts / jnp.where(pos, wsum, 1.0)[:, None], 0.0)

        def blend(x):
            x = jnp.asarray(x).reshape(-1)
            out = sum(what[:, c] * x[idx[:, c]] for c in range(self.width))
            # Empty crossings (weight 0): any valid state.
            return jnp.where(pos, out, x[0])

        tav = jnp.asarray(pre['tav'], dt)
        lnp = jnp.log(
            jnp.maximum(jnp.asarray(pre['pav'], dt),
                        jnp.finfo(dt).tiny))
        tx, px = blend(tav), jnp.exp(blend(lnp))
        okw = {k: v for k, v in pre['kw'].items() if k != 'prep'}
        if okw:
            # Per-pair keywords have no value at a blended state.
            raise ValueError(
                "kappa_blend='state' looks the opacity up at each crossing's "
                'blended T and P, so the opacity provider takes no extra '
                f'keywords (got {sorted(okw)}); use kappa_blend=\'log\'')
        if arrs.get('opac') is not None:
            okw['arrs'] = arrs['opac']
        lnk = self.opacity(tx, px, start, n + 2 * pad, **okw)
        if self.doppler:
            # The crossing's velocity: its cells' winds blended, projected
            # at its own longitude.
            vel = (what * self._cell_velocities(pre, idx, xlon, q)).sum(-1)
            sx = jnp.log1p(vel / constants.C_M_S) / self.dlnlam
            i0 = jnp.floor(sx).astype(jnp.int32)
            lnk = doppler_rows(lnk, i0, sx - i0, pad, n)
        else:
            lnk = lnk[:, pad:pad + n]
        return wsum[:, None] * jnp.exp(lnk.astype(dt))

    def _cell_velocities(self, pre, idx, xlon, q):
        """Each crossing cell's line-of-sight velocity (n_rows, width) [m/s]
        at phase q (may be traced), projected at the crossing's longitude."""
        return _cell_los(pre['vs'], pre['vc'], idx, xlon,
                         jnp.asarray(self.phases)[q],
                         self.convention == 'obs')

    def _cell_shifts(self, pre, idx, xlon, q):
        """Each crossing cell's Doppler shift (i0, f), (n_rows, width)."""
        s = jnp.log1p(self._cell_velocities(pre, idx, xlon, q) /
                      constants.C_M_S) / self.dlnlam
        i0 = jnp.floor(s)
        return i0.astype(jnp.int32), (s - i0).astype(self.dtype)

    def _cell_rows(self, lk, idx, sh, c):
        """Cell c's gas ln kappa at each crossing (n_rows, n): lk's row, or
        with Doppler (sh = _cell_shifts) read at the cell's own shift."""
        if sh is None:
            return lk[idx[:, c]]
        return _shifted_cells(lk, idx[:, c], sh[0][:, c], sh[1][:, c],
                              self.pad, self.chunk)

    def _crossing_dtau(self, lk, klin, idx, wts, gas=None, sh=None):
        """Each crossing's optical depth (n_rows, n) for one phase.

        Args:
          lk: (nlat * A, n) gas ln kappa (unused if gas is given); with
            Doppler (nlat * A, n + 2 pad), read at sh.
          klin: None, or (nlat * A, n) cloud extinction.
          idx: (n_rows, width) cell indices.
          wts: (n_rows, width) cell weights (path weight x bilinear weight).
          gas: None, or the gas's (n_rows, n) optical depths already
            computed (kappa_blend='state': _state_gas_dtau).
          sh: With Doppler, _cell_shifts(...) of this phase.
        """
        return crossing_dtau(lambda c: self._cell_rows(lk, idx, sh, c), klin,
                             idx, wts, self.kappa_blend == 'log', gas)

    def _tau_batch(self, lnk, klin, arrs, pre=None, start=None):
        """Optical depths (nphase, nlat, 2 ntau, n) from the pairs' opacities.

        One phase's crossings at a time (lax.map over the phases, each
        picking its own layout with lax.switch: no stacked copy of the
        layouts), so only one phase's gathers are alive. kappa_blend='state'
        looks the gas up on the crossings (_state_gas_dtau: needs pre and
        start; lnk is then None).
        """
        state = self.kappa_blend == 'state'

        def one(q, idx, wts, xlon):
            gas = (self._state_gas_dtau(pre, arrs, start, idx, wts, q, xlon)
                   if state else None)
            lk = None if state else lnk[0]
            sh = (self._cell_shifts(pre, idx, xlon, q)
                  if self.doppler and not state else None)
            return self._ray_sums(
                self._crossing_dtau(lk, klin, idx, wts, gas, sh))

        return self._map_phases(arrs['xing'], one)

    def pairs(self, x):
        """Gathers a (nlat, nlon, ntau) field at the used pairs.

        Args:
          x: (nlat, nlon, ntau) field.

        Returns:
          (nlat, A) values at the used pairs.
        """
        return x[:, self.pm, self.pk]

    def _velocity_parts(self, u, v):
        """Each pair's velocity, split by how it projects on the line of
        sight: v_los = vs sin(a) + vc cos(a) at a crossing whose angle is a
        (los_velocity: a = longitude (+ phase)).

        Returns:
          (vs, vc), each (nlat * A,) [m/s]: vs = u + omega (r_planet + alt)
          cos(lat), vc = v sin(lat) (each term only if it is on).
        """
        if self.wind and (u is None or v is None):
            raise ValueError(
                'this Doppler model includes the wind (wind=True): pass the '
                'winds u and v [m/s], or build it with wind=False')
        lat = jnp.radians(jnp.asarray(self.lat))[:, None]
        vs = vc = jnp.zeros((self.nlat, self.npair))
        if self.wind:
            vs = vs + self.pairs(u)
            vc = vc + self.pairs(v) * jnp.sin(lat)
        if self.rotation:
            omega = 2.0 * np.pi / (self.p_rot * doppler_lib.SECONDS_PER_DAY)
            vs = vs + omega * (self.r_planet +
                               jnp.asarray(self.alt_shell[self.pk])[None]
                               ) * jnp.cos(lat)
        return vs.reshape(-1), vc.reshape(-1)

    def velocity_range(self, u, v, arrs=None):
        """(min, max) line-of-sight velocity [m/s] over every crossing cell
        the model uses, at every phase (the shifts the padding must hold)."""
        arrs = self.arrs if arrs is None else arrs
        vs, vc = self._velocity_parts(u, v)
        xing = arrs['xing']
        return _los_extremes(vs, vc, xing['idx'], xing['wts'], xing['lon'],
                             jnp.asarray(self.phases),
                             self.convention == 'obs')

    def velocities(self, u, v):
        """Computes the line-of-sight velocity at every used pair.

        A diagnostic (the shear check): each pair projected at its own
        column's longitude. The shifts themselves project each cell at the
        crossing's longitude (_cell_velocities; velocity_range).

        Args:
          u: (nlat, nlon, ntau) eastward wind [m/s].
          v: (nlat, nlon, ntau) northward wind [m/s].

        Returns:
          (nphase, nlat, A) line-of-sight velocities [m/s].
        """
        uc, vc = self.pairs(u), self.pairs(v)
        lon, alt, lat = self.lon[self.pm][None], self.alt_shell[
            self.pk][None], self.lat[:, None]
        # (Broadcast: with wind and rotation both off it is a scalar 0.)
        return jnp.stack([
            jnp.broadcast_to(
                los_velocity(uc, vc, lon, lat, alt, self.r_planet, self.p_rot,
                             ph, self.convention, self.wind, self.rotation),
                uc.shape) for ph in self.phases
        ])

    def prepare(self, T, P, u=None, v=None, arrs=None, **kw):
        """Computes everything about a call that doesn't depend on wavelength.

        This is computed once rather than once per batch: the pairs' T and
        P, the opacity table brackets (if the opacity supports it), and with
        Doppler each pair's velocity components (_velocity_parts: each
        crossing projects them at its own longitude, per batch) and the
        check that every crossing's shift fits the padding.

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure.
          u: (nlat, nlon, ntau) eastward wind [m/s] (Doppler only).
          v: (nlat, nlon, ntau) northward wind [m/s] (Doppler only).
          arrs: self.arrs, or the same pytree (the layout, for the
            Doppler shifts' range).
          **kw: Extra keywords for the opacity provider.

        Returns:
          A dict with 'tav', 'pav', 'kw', and with Doppler 'vs', 'vc'
          (_velocity_parts), 'v_range' (the lowest and highest line-of-sight
          speed [m/s]) and 'over'.

        Raises:
          ValueError: With Doppler, if the line-of-sight speeds exceed vmax
            (shifts beyond the padding would be silently clipped). This is
            checked for concrete (not traced) winds; for traced ones (inside
            jit or grad) the depths come out NaN instead (pre['over']).
        """
        # A pressure of 0 (e.g. a top level at P = 0) would give ln P = -inf
        # (NaN depths with the log blend, NaN gradients with the others):
        # it is read as P_FLOOR, where kappa ~ P is negligible.
        P = jnp.maximum(jnp.asarray(P), P_FLOOR)
        tav, pav = level_average(T, P, self.shell)
        # (nlat, A).
        tav, pav = self.pairs(tav), self.pairs(pav)
        pre = dict(tav=tav, pav=pav, kw=dict(kw))
        if hasattr(self.opacity, 'prepare') and not kw:
            pre['kw']['prep'] = self.opacity.prepare(tav, pav)
        if self.doppler:
            # Gas moving at v sees the opacity at lam (1 + v/c), i.e. on an
            # ln-uniform grid a shift of s = ln(1 + v/c) / dln(lam) pixels;
            # each crossing cell's v is its wind projected at the
            # crossing's longitude (_cell_velocities).
            arrs = self.arrs if arrs is None else arrs
            pre['vs'], pre['vc'] = self._velocity_parts(u, v)
            xing = arrs['xing']
            vlo, vhi = _los_extremes(pre['vs'], pre['vc'], xing['idx'],
                                     xing['wts'], xing['lon'],
                                     jnp.asarray(self.phases),
                                     self.convention == 'obs')
            self._check_vmax(vlo, vhi)
            pre['v_range'] = (vlo, vhi)
            # A shift the padding can't hold would be clipped silently:
            # flag it (the depths become NaN).
            lo = jnp.floor(jnp.log1p(vlo / constants.C_M_S) / self.dlnlam)
            hi = jnp.floor(jnp.log1p(vhi / constants.C_M_S) / self.dlnlam)
            pre['over'] = (lo < -self.pad) | (hi > self.pad - 1)
        return pre

    def _check_vmax(self, vlo, vhi):
        """Raises ValueError if the line-of-sight speeds [m/s] exceed vmax.
        Traced speeds (jit / grad) are not checked here: pre['over'] flags
        them instead."""
        try:
            v_los = float(max(abs(float(vlo)), abs(float(vhi))))
        except (jax.errors.TracerArrayConversionError,
                jax.errors.ConcretizationTypeError):
            return
        if v_los > self.vmax:
            raise ValueError(
                f'line-of-sight speeds reach {v_los:.0f} m/s, above '
                f'vmax={self.vmax:.0f} m/s; build the model with a larger '
                'vmax')

    @staticmethod
    def _nan_if_over(pre, d):
        """Returns d, or NaN everywhere if a Doppler shift overran vmax."""
        if 'over' not in pre:
            return d
        return jnp.where(pre['over'], jnp.nan, d)

    def tau(self,
            T,
            P,
            u=None,
            v=None,
            start=0,
            arrs=None,
            pre=None,
            cpairs=None,
            **kw):
        """Computes the optical depths for one wavelength batch.

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure.
          u: Eastward wind [m/s] (Doppler only).
          v: Northward wind [m/s] (Doppler only).
          start: First wavelength index of the batch.
          arrs: self.arrs, or the same pytree passed as a jit argument.
          pre: prepare(...), if already computed.
          cpairs: cloud_pairs(...), or None.
          **kw: Extra keywords for the opacity provider.

        Returns:
          (nphase, nlat, 2 ntau, chunk) optical depths, rows
          [east levels, west levels].
        """
        arrs = self.arrs if arrs is None else arrs
        pre = self.prepare(T, P, u, v, arrs, **kw) if pre is None else pre
        lnk, klin = self._kappa_parts(pre, arrs, start, cpairs)
        return self._tau_batch(lnk, klin, arrs, pre, start)

    def cloud_pairs(self, clouds):
        """Puts cloud extinction on the used pairs.

        The clouds are clouds.CloudArrays-style: extinction
        fields[c, cell] * ext[c, bins[c, cell], lambda]. With shell='c' /
        'mid' the fields are averaged over each shell's two levels (as
        level_average does for T), and each shell takes its level's row.

        Args:
          clouds: (fields (ncloud, nlat, nlon, ntau) [1/m], bins (same
            shape, int), ext (ncloud, nbin, nw)).

        Returns:
          (fields (ncloud, nlat, A), bins (ncloud, nlat, A), ext padded to
          the batches).
        """
        f, b, tab = clouds
        check_shell(self.shell)
        fields, bins = _cloud_fields_on_pairs(f, jnp.asarray(b), self.pm,
                                              self.pk, shell=self.shell,
                                              dtype=np.dtype(self.dtype))
        # The padded device table of the last call's table, kept while that
        # is the same frozen array (clouds.prepare returns the same tables
        # for the same clouds): the copy takes longer than a limb's
        # kernels.
        kept = self._cloud_table
        if kept is None or kept[0] is not tab:
            padded = jnp.pad(
                jnp.asarray(tab, self.dtype),
                ((0, 0), (0, 0),
                 (0, self.nchunk * self.chunk - np.shape(tab)[-1])))
            kept = (tab, padded)
            # (Read-only and its own data: a view could change in place.)
            if (isinstance(tab, np.ndarray) and not tab.flags.writeable and
                    tab.base is None):
                self._cloud_table = kept
        return fields, bins, kept[1]

    def cloud_kappa(self, cpairs, start):
        """Computes the cloud extinction for one wavelength batch.

        Args:
          cpairs: cloud_pairs(...).
          start: First wavelength index of the batch.

        Returns:
          (nlat, A, chunk) cloud extinction [1/m].
        """
        return _cloud_kappa(cpairs, start, self.chunk)

    def deck_top_altitude(self, P, p_top):
        """Returns each column's altitude of the highest opaque deck top.

        The deck top lies where P = p_top, found by interpolating ln P
        linearly in altitude between the levels (so it moves continuously
        with the atmosphere); a deck below the grid sits at the bottom
        (altitude 0), one above it at the top level.

        Args:
          P: (nlat, nlon, ntau) pressure, in the units of p_top.
          p_top: (ndeck,) deck-top pressures.

        Returns:
          (nlat, nlon) deck-top altitude [m] (the highest of the decks).
        """
        # A level at P = 0 (a model top) is read as P_FLOOR, as prepare().
        lnP = jnp.log(jnp.maximum(jnp.asarray(P, jnp.float64), P_FLOOR))
        z = jnp.asarray(self.alt)
        nt = self.ntau

        def one(lp):
            """The altitude of one deck top in every column."""
            # Levels above the deck top (P ascends with the level index).
            k = jnp.clip(jnp.sum(lnP < lp, axis=-1), 1, nt - 1)
            lo = jnp.take_along_axis(lnP, (k - 1)[..., None], -1)[..., 0]
            hi = jnp.take_along_axis(lnP, k[..., None], -1)[..., 0]
            span = hi - lo
            f = jnp.clip(
                jnp.where(span > 0, (lp - lo) / jnp.where(span > 0, span, 1.0),
                          1.0), 0.0, 1.0)
            return z[k - 1] + f * (z[k] - z[k - 1])

        tops = jnp.stack([one(lp) for lp in jnp.log(jnp.atleast_1d(p_top))])
        return tops.max(axis=0)

    def deck_weights(self, z_deck, arrs=None):
        """Computes the disc weights of an opaque deck's silhouette.

        The deck is a hard surface at altitude z_deck(lat, lon), interpolated
        between columns and latitude rows as the ray crossings interpolate
        kappa. A ray is blocked if it passes below that surface at any of
        its level crossings: G_j = max over its crossings k of
        (z_deck at the crossing - z_k) >= 0. Between its tangent point and
        the next level up, a ray rises only quadratically while a sloping
        deck changes linearly, so it can dip into the deck there: the
        tangent crossing adds that peak, (a s - s^2 / 2r) at
        s = min(a r, the half-chord to the next level), a being the deck's
        slope along the ray (its longitude slope / (r cos lat)). The
        silhouette height of each
        (phase, limb, latitude) band is where G crosses 0 between the
        topmost blocked ray and the one above it (linear in G; exact for a
        locally flat deck). Everything below it is opaque, so the depth
        gains, over the gas-only disc integral, the integral of the gas's
        transmission exp(-tau) from the bottom of the grid up to the
        silhouette: weights on exp(-tau) that change continuously as the
        deck moves within a level.

        Args:
          z_deck: (nlat, nlon) deck-top altitude [m] (deck_top_altitude).
          arrs: self.arrs, or the same pytree passed as a jit argument.

        Returns:
          (nphase, nlat, 2 ntau) weights (rows [east levels, west levels]),
          so that depth = core + sum occ wgt + sum exp(-tau) weights.

        Raises:
          ValueError: For shell 'c' or 'mid' (decks are extinction there).
        """
        arrs = self.arrs if arrs is None else arrs
        geo = arrs['deck']
        if geo is None:
            raise ValueError("hard deck surfaces need shell='linear', not "
                             f'{self.shell!r}; build the model with it')
        z = jnp.asarray(self.alt)
        nt = self.ntau
        # Ray j crosses level k only if k <= j.
        valid = jnp.arange(nt)[None, :] <= jnp.arange(nt)[:, None]
        s0, s1, g = geo['s0'], geo['s1'], geo['g']
        x = ((self.r_planet + z) / self.r_star)**2
        # Interval i (levels i and i - 1): half the r^2 width (per unit
        # azimuth, as limb_weights_levels).
        dA = 0.5 * (x[:-1] - x[1:])
        band = jnp.asarray(latitude_band_widths(self.lat) / np.pi)

        def at(m, mn, f):
            """z_deck at the crossings: lon bracket (m, mn, f), lat rows."""
            lo = (1.0 - f) * z_deck[s0, m] + f * z_deck[s0, mn]
            hi = (1.0 - f) * z_deck[s1, m] + f * z_deck[s1, mn]
            return (1.0 - g) * lo + g * hi

        r = self.r_planet + z
        # Half-chord from each tangent radius to the next level up (0 for
        # the top ray).
        s_next = jnp.sqrt(
            jnp.maximum(jnp.concatenate([r[:1], r[:-1]])**2 - r**2, 0.0))
        lon = jnp.asarray(self.lon)
        cos_lat = jnp.cos(jnp.radians(jnp.asarray(self.lat)))
        diag = jnp.arange(nt)

        def tangent_rise(center):
            """(nlat, ntau) peak of z_deck - altitude near each tangent."""
            m, mn, _ = lon_bracket(lon, jnp.asarray(center % 360.0))
            dlon = jnp.radians((lon[mn] - lon[m]) % 360.0)
            sl0, sl1, gl = (x[:, diag, diag] for x in (s0, s1, g))
            dz = ((1.0 - gl) * (z_deck[sl0, mn] - z_deck[sl0, m]) + gl *
                  (z_deck[sl1, mn] - z_deck[sl1, m]))
            # Deck slope per metre along the ray.
            # No slope where the column spacing is 0 (one longitude column)
            # or the row sits on a pole (cos lat ~ 0): a rise over a zero
            # spacing is 0 / 0, or noise blown up by the divide.
            den = dlon * r[None, :] * cos_lat[:, None]
            ok = (dlon > 0) & (cos_lat[:, None] > MIN_COS_LAT)
            a = jnp.where(ok, jnp.abs(dz) / jnp.where(ok, den, 1.0), 0.0)
            s = jnp.minimum(a * r[None, :], s_next[None, :])
            return a * s - s**2 / (2.0 * r[None, :])

        def limb(center):
            """(nlat, ntau) weights for one limb at one phase."""
            G = -jnp.inf
            for sgn in (1.0, -1.0):
                m, mn, f = lon_bracket(self.lon,
                                       (center + sgn * geo['phi']) % 360.0)
                gap = jnp.where(valid[None],
                                at(m, mn, f) - z[None, None, :], -jnp.inf)
                G = jnp.maximum(G, gap.max(axis=-1))
            # The tangent crossing (k = j) with its near-tangent rise.
            m, mn, f = lon_bracket(self.lon,
                                   (center + 0.0 * geo['phi']) % 360.0)
            tan_gap = at(m, mn, f)[:, diag, diag] - z[None, :]
            G = jnp.maximum(G, tan_gap + tangent_rise(center))
            blocked = G >= 0
            # Topmost blocked ray (nt if none is).
            jb = jnp.where(blocked.any(-1), jnp.argmax(blocked, axis=-1), nt)
            jbc = jnp.clip(jb, 0, nt - 1)
            above = jnp.clip(jb - 1, 0, nt - 1)
            g_b = jnp.take_along_axis(G, jbc[:, None], -1)[:, 0]
            g_a = jnp.take_along_axis(G, above[:, None], -1)[:, 0]
            t = jnp.where(jb > 0, g_b / jnp.maximum(g_b - g_a, 1e-300), 0.0)
            h = z[jbc] + jnp.clip(t, 0.0, 1.0) * (z[above] - z[jbc])
            # No blocked ray: the silhouette is the bottom of the grid.
            h = jnp.where(jb == nt, z[-1], h)
            xs = ((self.r_planet + h) / self.r_star)**2
            # Fraction of each interval below the silhouette, and the
            # integral of the linear interpolant of exp(-tau) over it.
            frac = jnp.clip(
                (xs[:, None] - x[None, 1:]) / (x[None, :-1] - x[None, 1:]), 0.0,
                1.0)
            c = jnp.zeros((self.nlat, nt))
            c = c.at[:, 1:].add(dA * frac * (1.0 - 0.5 * frac))
            c = c.at[:, :-1].add(dA * 0.5 * frac**2)
            return band[:, None] * c

        return jnp.stack([
            jnp.concatenate([limb(e), limb(w)], axis=-1)
            for e, w in (limb_centers(float(ph)) for ph in self.phases)
        ])

    def _disc(self, tau, arrs, deck_w=None):
        """Depth (fraction) from optical depths (..., 2 ntau, n).

        Opaque core + each ray's absorbed fraction 1 - exp(-tau) (written
        -expm1(-tau) to keep precision at small tau), east and west limb,
        summed with the disc weights; plus, with an opaque deck, its
        silhouette's weights on the transmission exp(-tau).
        """
        nt = self.ntau
        occ = -(jnp.expm1(-tau[..., :nt, :]) + jnp.expm1(-tau[..., nt:, :]))
        d = self.core + jnp.einsum('qljw,lj->qw', occ, arrs['wgt']).astype(
            jnp.float64)
        if deck_w is not None:
            d = d + jnp.einsum('qljw,qlj->qw',
                               jnp.exp(-tau.astype(jnp.float64)), deck_w)
        return d

    def _limb_depths(self, tau, arrs, deck_w=None):
        """Each limb's depth (fraction), (..., 2, n): [east, west].

        The depth the planet would have if that limb's rays went all the way
        round: the opaque core plus twice that limb's half of _disc's sum,
        so the two average to _disc's depth (to rounding).
        """
        nt = self.ntau
        wgt = arrs['wgt']
        out = []
        for rows in (slice(0, nt), slice(nt, 2 * nt)):
            occ = -jnp.expm1(-tau[..., rows, :])
            d = self.core + 2.0 * jnp.einsum('qljw,lj->qw', occ, wgt).astype(
                jnp.float64)
            if deck_w is not None:
                d = d + 2.0 * jnp.einsum(
                    'qljw,qlj->qw',
                    jnp.exp(-tau[..., rows, :].astype(jnp.float64)),
                    deck_w[..., rows])
            out.append(d)
        return jnp.stack(out, axis=-2)

    def _top_occultation(self, tau):
        """Largest optical depth of the top two rays, per wavelength (not
        the absorbed fraction, which saturates at 1: the warning keys on
        how thick the top is)."""
        nt = self.ntau
        top = jnp.concatenate([tau[..., :2, :], tau[..., nt:nt + 2, :]],
                              axis=-2)
        return top.max(axis=(0, 1, 2))

    def depth(self,
              T,
              P,
              u=None,
              v=None,
              clouds=None,
              arrs=None,
              deck=None,
              return_top=False,
              return_limbs=False,
              **kw):
        """Computes the transit depth.

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure.
          u: Eastward wind [m/s] (Doppler only).
          v: Northward wind [m/s] (Doppler only).
          clouds: None or (fields, bins, ext) as cloud_pairs takes.
          arrs: self.arrs, or the same pytree passed as an argument of a
            jitted function.
          deck: None, or (ndeck,) top pressures of opaque decks, in P's
            units: hard surfaces (deck_weights; shell='linear' only).
          return_top: Also return the largest optical depth of the top
            two rays at each wavelength (to check the grid reaches high
            enough).
          return_limbs: Also return each limb's depth (_limb_depths): the
            depth if that limb went all the way round.
          **kw: Extra keywords for the opacity provider.

        Returns:
          (nphase, nw) transit depth [ppm]; with return_top, also the (nw,)
          top-ray optical depths; with return_limbs, also the
          (nphase, 2, nw) [east, west] limb depths [ppm] (in that order).
        """
        arrs = self.arrs if arrs is None else arrs
        cp = None if clouds is None else self.cloud_pairs(clouds)
        pre = self.prepare(T, P, u, v, arrs, **kw)
        deck_w = None if deck is None else self.deck_weights(
            self.deck_top_altitude(P, deck), arrs)

        def one(start):
            """Computes the depth (and top-ray check) for one batch."""
            tau = self.tau(T, P, u, v, start, arrs=arrs, pre=pre, cpairs=cp)
            out = (self._disc(tau, arrs, deck_w), self._top_occultation(tau))
            if return_limbs:
                out = out + (self._limb_depths(tau, arrs, deck_w),)
            return out

        # Batches run one after another (lax.map), so only one batch's arrays
        # are alive at a time.
        starts = jnp.arange(self.nchunk) * self.chunk
        if self.nchunk > 1:
            res = lax.map(one, starts)
        else:
            res = tuple(x[None] for x in one(starts[0]))
        nq = len(self.phases)
        d = 1e6 * jnp.moveaxis(res[0], 0, 1).reshape(nq, -1)[:, :self.nw]
        d = self._nan_if_over(pre, d)
        out = [d]
        if return_top:
            out.append(res[1].reshape(-1)[:self.nw])
        if return_limbs:
            # (C, q, 2, n) -> (q, 2, nw).
            limbs = jnp.moveaxis(res[2], 0, 2).reshape(nq, 2, -1)[..., :self.nw]
            out.append(self._nan_if_over(pre, 1e6 * limbs))
        return out[0] if len(out) == 1 else tuple(out)

    def sky_transmittance(self,
                          T,
                          P,
                          u=None,
                          v=None,
                          clouds=None,
                          arrs=None,
                          deck=None):
        """Each ray's transmittance exp(-tau), for sky maps.

        With an opaque deck its silhouette is folded in: the fraction of a
        ray's annulus below the deck is opaque (transmittance scaled by
        1 - deck weight / disc weight), so depth = core + sum over rays of
        (1 - transmittance) x area still holds.

        Args:
          T, P, u, v, clouds, arrs, deck: As depth().

        Returns:
          (nphase, 2, nlat, ntau, nw) transmittances, limbs [east, west],
          rays from the top level down.
        """
        arrs = self.arrs if arrs is None else arrs
        cp = None if clouds is None else self.cloud_pairs(clouds)
        pre = self.prepare(T, P, u, v, arrs)
        deck_w = None if deck is None else self.deck_weights(
            self.deck_top_altitude(P, deck), arrs)
        nt, nq = self.ntau, len(self.phases)
        wgt = jnp.concatenate([arrs['wgt'], arrs['wgt']], axis=-1)

        def one(start):
            tau = self.tau(T, P, u, v, start, arrs=arrs, pre=pre, cpairs=cp)
            trans = jnp.exp(-tau.astype(jnp.float64))
            if deck_w is not None:
                frac = jnp.where(wgt > 0, deck_w / jnp.where(wgt > 0, wgt, 1.0),
                                 0.0)
                trans = trans * (1.0 - frac)[..., None]
            return trans

        starts = jnp.arange(self.nchunk) * self.chunk
        if self.nchunk > 1:
            t = lax.map(one, starts)
        else:
            t = one(starts[0])[None]
        # (C, q, l, 2 nt, n) -> (q, 2, l, nt, nw).
        t = jnp.moveaxis(t, 0, -2).reshape(nq, self.nlat, 2 * nt, -1)
        t = t[..., :self.nw].reshape(nq, self.nlat, 2, nt, self.nw)
        return self._nan_if_over(pre, jnp.moveaxis(t, 2, 1))

    def _crossing_sources(self):
        """Each level crossing's source latitude rows and their weights.

        Returns:
          A list of ((nlat, nj, nk) rows, weights): the two rows around the
          crossing latitude (latitude_drift), or the ray's own row.
        """
        _, phi, lat_cross = self._geometry
        if lat_cross is None:
            rows = np.broadcast_to(
                np.arange(self.nlat)[:, None, None], phi.shape)
            return [(rows, 1.0)]
        s0, s1, g = lat_bracket(self.lat, lat_cross)
        return [(s0, 1.0 - g), (s1, g)]

    def _crossing_rows(self, q):
        """One phase's ray crossings (crossing_rows), laid out for depth()
        and limb_emission.

        Args:
          q: Phase index.

        Returns:
          (idx, wts): (n_rows, width) flat (source row, pair) indices into
          the (nlat * npair) opacities (int32), and their weights (float64).
        """
        w, phi, _ = self._geometry
        nt = self.ntau
        lookup = np.full(self.nlon * nt, -1, np.int64)
        lookup[self.pm * nt + self.pk] = np.arange(self.npair)
        return crossing_rows(w, phi, self._crossing_sources(), self.lon,
                             limb_centers(float(self.phases[q])), lookup, nt,
                             self.npair)

    def _crossing_lon(self, q):
        """One phase's crossing longitudes [deg] (n_rows,), in
        _crossing_rows' row order: each limb centre +- phi (the observer
        side first on the east limb, as there)."""
        _, phi, _ = self._geometry
        nl, nt = self.nlat, self.ntau
        xl = np.zeros((nl, 2, 2, nt, nt))
        for limb, center in enumerate(limb_centers(float(self.phases[q]))):
            for side, sgn in enumerate((1.0, -1.0)):
                xl[:, limb, side] = center + sgn * phi
        _, _, j_of, k_of, _ = self._limb_fold()
        xl = xl[:, :, :, j_of, k_of].transpose(0, 1, 3, 2, 4)
        return xl.reshape(-1)

    def _limb_fold(self):
        """The folded-ray layout: limb_fold(ntau)."""
        return limb_fold(self.ntau)

    def _limb_geometry(self):
        """The limb rays' areas and fold masks (built once, cached).

        Returns:
          A dict: first (nf, nt + 1) bool, area2 (nlat, nf, 2) each row's
          two rays' areas / r_star^2, area (nlat, ntau) each ray's, deck
          (_limb_deck_geometry).
        """
        if self._limb_geo is not None:
            return self._limb_geo
        _, first, _, _, _ = self._limb_fold()
        area, _ = limb_weights_levels(self.alt, self.r_planet, self.r_star,
                                      self.lat)
        # Each row's two rays' areas: (nl, nf, 2) [ray r, ray nt - 1 - r].
        area2 = fold_ray_areas(area, self.ntau)
        self._limb_geo = dict(first=first,
                              area2=area2,
                              area=area,
                              deck=self._limb_deck_geometry())
        return self._limb_geo

    def _limb_deck_geometry(self):
        """Where each folded crossing lies along its ray, for opaque decks.

        Returns:
          (5, nf, nt + 1) float32, per crossing of ray j at level k: the
          level's height above the ray's tangent point alt_k - alt_j, the
          layer thickness above it alt_k-1 - alt_k, 2 r_planet + alt_k +
          alt_j, and the distances from the tangent point along the ray
          to level k and to level k - 1 (that one = level k's at k = 0).
          A deck at height alt_k + x lies sqrt((h + x) (c + x)) from the
          tangent point (_limb_kernel), without the cancellation of
          differences of squared radii in float32.
        """
        _, _, j_of, k_of, _ = self._limb_fold()
        alt = np.asarray(self.alt, float)
        nt = alt.size
        dz = np.empty(nt)
        dz[1:] = alt[:-1] - alt[1:]
        dz[0] = dz[1] if nt > 1 else 1.0
        h = np.maximum(alt[k_of] - alt[j_of], 0.0)
        c = 2.0 * self.r_planet + alt[k_of] + alt[j_of]
        s = np.sqrt(h * c)
        km1 = np.maximum(k_of - 1, 0)
        hp = np.maximum(alt[km1] - alt[j_of], 0.0)
        sp = np.where(k_of >= 1,
                      np.sqrt(hp * (2.0 * self.r_planet + alt[km1] +
                                    alt[j_of])), s)
        return np.stack([h, dz[k_of], c, s, sp]).astype(np.float32)

    # size-limit-ok: the limb sum in order; 53 lines are docstring
    def limb_emission(self,
                      T,
                      P,
                      u=None,
                      v=None,
                      clouds=None,
                      arrs=None,
                      return_rays=False,
                      max_memory_gb=None,
                      deck=None,
                      radius=False):
        """Integrates the thermal emission along every limb ray.

        For emission: the rays through the atmosphere above the bottom of
        the grid (impact parameters r_planet < b < r_top), which the disc's
        column solves don't cover. Each is a transmission ray at the same
        phase (same geometry: the observer at longitude 180 - phase), and
        emits along its chord: I = sum over its crossings of
        B(T) (1 - exp(-dtau)) exp(-tau between the crossing and the
        observer), the near side of the limb first, then the far side
        behind it. Pure absorption: clouds count as absorbers (their albedo
        and asymmetry are not used on the limb, so a scattering cloud
        emits there as a black absorber would), and an opaque deck is a
        very large optical depth on the crossings below its top, its height
        interpolated between the cells as T is (_limb_deck_depth). With
        Doppler the opacities are shifted as in depth(). The crossings are
        transmission rays': each level crossing carries dtau = w kappa,
        with the gas's kappa blended between its (2 columns) x (2 latitude
        rows) in ln kappa, a geometric mean, unless kappa_blend is 'linear'
        (the default, 'state', blends in ln kappa here too: between
        neighbouring columns the pressure at a fixed altitude varies
        exponentially, and a linear mean overweights the denser column) and
        the clouds' linearly; T is blended linearly. Computed in float32
        (Planck's nu^3 / c^2 factor in float64 first), ~1e-6 relative.

        The crossings are the model's own (the layout depth() uses). Every
        wavelength chunk and phase runs in one compiled program (limb_sweep:
        the module-level kernel _limb_kernel over the chunks, on the device),
        so only the sums come back.

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure.
          u: Eastward wind [m/s] (Doppler only).
          v: Northward wind [m/s] (Doppler only).
          clouds: None or (fields, bins, ext) as cloud_pairs takes.
          arrs: self.arrs, or the same pytree.
          return_rays: Also return every ray's intensity.
          max_memory_gb: Budget for the kernel's working arrays (a quarter
            of it; default the model's max_memory_gb).
          deck: None, or opaque deck-top pressures (in P's units), as for
            depth().
          radius: Also give the radius where the rays' chord optical depth
            reaches 2/3 (rt.emission.tau_radius of these crossings), from
            the CUDA kernels' own walk. The result is then (sums, (nphase,
            nw) float64 radius [m]), or None if the kernels cannot give it:
            they need kappa_blend 'log' (the blend of their walk) and room
            in the budget for the rays' depths (_chord_fits), besides what
            limb_cuda.ffi_supported lists. The caller then takes the sums
            without it. A deck bounds the radius from below as a hard
            surface (deck_radii), and its depth is not in the rays'.

        Returns:
          (nphase, nw) sum over the limb rays of I * (projected area) /
          r_star^2 [W m^-2 Hz^-1 sr^-1]: the limb's flux relative to a star
          of intensity 1 would be this / pi. With return_rays, a tuple
          (that, (nphase, 2 [east, west], nlat, ntau, nw) ray intensities
          [W m^-2 Hz^-1 sr^-1], (nlat, ntau) each ray's projected area /
          r_star^2 per limb).

        Raises:
          ValueError: Unless shell is 'linear'.
        """
        if self.shell != 'linear':
            raise ValueError("limb_emission needs shell='linear', not "
                             f'{self.shell!r}; build the model with it')
        arrs = self.arrs if arrs is None else arrs
        # limb_cuda.sums_ffi does the calls with Doppler shifts, a deck or
        # clouds: the same kernels as LimbKernel, through XLA custom calls.
        # (Not under a tracer: the kernels' cloud weights carry no
        # derivative, so a gradient in the cloud fields would be 0.)
        traced = (T, P, u, v, deck, *(clouds or ()))
        ffi = (self._has_table() and
               (self.doppler or deck is not None or clouds is not None or
                radius) and
               limb_cuda.ffi_supported(self, return_rays,
                                       arrs['opac']['tab']) and
               not any(isinstance(x, jax.core.Tracer) for x in traced))
        if radius and not (ffi and self.kappa_blend == 'log'):
            return None
        budget = self.max_memory_gb if max_memory_gb is None else max_memory_gb
        if radius and not self._chord_fits(budget):
            return None
        geo = self._limb_geometry()
        xing = arrs['xing']
        nq = len(xing['idx'])
        n_rows, width = xing['idx'][0].shape
        n = self.chunk
        nb, sub = limb_batches(n, n_rows, width, clouds is not None,
                               bool(self.doppler), budget)
        cp = None if clouds is None else self.cloud_pairs(clouds)
        shifts = [None] * nq
        if self.doppler and ffi:
            # One compiled program, as without Doppler below.
            if self._limb_moving_jit is None:
                self._limb_moving_jit = jax.jit(
                    functools.partial(_prepare_moving, m=weakref.proxy(self)))
            pre, shifts = self._limb_moving_jit(T, P, u, v, arrs)
            self._check_vmax(*pre['v_range'])
        elif self.doppler:
            pre = self.prepare(T, P, u, v, arrs)
            shifts = _crossing_shifts(self, pre, xing)
        else:
            # One compiled program instead of ~20 eager operations (~25 ms
            # per call on a GPU).
            if self._limb_prepare_jit is None:
                self._limb_prepare_jit = jax.jit(
                    functools.partial(_prepare_still, m=weakref.proxy(self)))
            pre = self._limb_prepare_jit(T, P)
        z_deck = deck_rel = None
        if deck is not None and ffi:
            # One compiled program, as the prepare above.
            if self._limb_deck_jit is None:
                self._limb_deck_jit = jax.jit(
                    functools.partial(_deck_depth, m=weakref.proxy(self)))
            z_deck, deck_rel = self._limb_deck_jit(P, deck)
        elif deck is not None:
            z_deck, deck_rel = _deck_depth(P, deck, self)
        # Each crossing's temperature is the same weighted mean of its
        # cells' (linear in T), computed in the kernel.
        tav = jnp.asarray(pre['tav'], jnp.float32).reshape(-1)
        first = jnp.asarray(geo['first'])
        area2 = [jnp.asarray(a) for a in self._limb_areas(P, deck, z_deck)]
        deck_geo = None if deck_rel is None else jnp.asarray(geo['deck'])
        pref_all, x0_all = limb_planck_factors(self.wl)
        phases = [(xing['idx'][q], xing['wts'][q].astype(jnp.float32),
                   area2[q], shifts[q]) for q in range(nq)]
        kern = (('nl', self.nlat), ('nt', self.ntau), ('n', n), ('nb', nb),
                ('sub', sub), ('return_rays', bool(return_rays)),
                ('log_blend', self.kappa_blend != 'linear'), ('pad', self.pad))
        shared = (tav, pref_all, x0_all, first, deck_rel, deck_geo, phases)
        # A jit per model (each new model traces the sweep afresh); for any
        # provider but a table it refers to the model through a weak proxy
        # (see __init__).
        table = self._table_backed(pre)
        if radius:
            floors = None if z_deck is None else self.deck_radii(z_deck)
            return self._limb_ffi_sums(arrs, pre, phases, deck_rel, deck_geo,
                                       pref_all, x0_all, cp, radius=True,
                                       floors=floors)
        if table and limb_cuda.supported(self, clouds, deck, return_rays,
                                         arrs['opac']['tab']):
            # The CUDA kernels (limb_cuda), one call per phase.
            try:
                return np.stack([
                    k.sums(arrs['opac']['tab'], pre['kw']['prep'],
                           pre['tav'], pref_all, x0_all, self.nw)
                    for k in self._limb_kernels(arrs, area2)
                ])
            except limb_cuda.Unsupported as err:
                self._limb_xla_calls += 1
                # Shown again at 10, 100, ... such calls.
                log_lib.warn_once(
                    _logger, '%s; the limb ran on the XLA path instead '
                    '(slower, same results to float32 rounding), %d calls '
                    'so far', err, self._limb_xla_calls,
                    key=('limb_cuda.Unsupported',
                         log_lib.magnitude(self._limb_xla_calls, 10.0)))
        if ffi:
            sums = self._limb_ffi_sums(arrs, pre, phases, deck_rel, deck_geo,
                                       pref_all, x0_all, cp)
            if sums is not None:
                return sums
        if table not in self._limb_sweep_jits:
            fn = (functools.partial(_limb_sweep_table) if table else
                  functools.partial(_limb_sweep_model, m=weakref.proxy(self)))
            self._limb_sweep_jits[table] = jax.jit(fn,
                                                   static_argnames=('nw',
                                                                    'kern'))
        sweep_jit = self._limb_sweep_jits[table]

        def sweep(starts, nw):
            if table:
                return sweep_jit(arrs['opac']['tab'],
                                 pre['kw']['prep'],
                                 cp,
                                 starts,
                                 shared,
                                 nw=nw,
                                 kern=kern)
            return sweep_jit(arrs, pre, cp, starts, shared, nw=nw, kern=kern)

        if not return_rays:
            return np.asarray(sweep(jnp.arange(self.nchunk) * n, self.nw),
                              float)
        # The rays (nlat x 2 x ntau floats per wavelength and phase) come
        # back one chunk at a time, so they never all sit on the device.
        totals, rays = [], []
        for start in range(0, self.nchunk * n, n):
            total, ray = sweep(jnp.asarray([start]), self.nw)
            totals.append(np.asarray(total, float))
            rays.append(np.asarray(ray))
        total = np.concatenate(totals, axis=1)[:, :self.nw]
        # (q, limb, l, j, nw), the limb_map order.
        return total, np.concatenate(rays, axis=-1)[..., :self.nw], geo['area']

    def _limb_ffi_sums(self, arrs, pre, phases, deck_rel, deck_geo, pref, x0,
                       cp=None, radius=False, floors=None):
        """limb_emission's sums by limb_cuda.sums_ffi, with Doppler shifts,
        an opaque deck's surface and the clouds' extinction.

        Args:
          arrs: The model's arrays, with a table-backed opacity.
          pre: prepare() of the call.
          phases: Per phase, (idx, wts, area2, shift [pixels] or None).
          deck_rel, deck_geo: None, or as _limb_kernel's.
          pref, x0: limb_planck_factors of the wavelengths.
          cp: None, or cloud_pairs of the call's clouds.
          radius: Also give the (nphase, nw) float64 radius where the
            rays' optical depth reaches 2/3 (limb_emission's radius).
          floors: With radius and a deck, deck_radii() of the deck's top.

        Returns:
          (nphase, nw) float64 limb sums (with radius, a tuple of them and
          the radius), or None if the kernels cannot do this call: the
          table rows it uses do not fit a block's shared memory, or the
          kernels' launcher cannot be built (counted and warned about; the
          XLA path then runs: the limb's, or with radius the radii's).
        """
        tab = arrs['opac']['tab']
        chord = None
        if radius:
            # The core bounds the radius from below, or the deck's top.
            core = jnp.asarray(self.r_planet, jnp.float64)
            chord = (jnp.asarray(self.r_planet + self.alt),
                     jnp.asarray(latitude_band_widths(self.lat)), core,
                     jnp.broadcast_to(core, (len(phases), self.nlat, 2))
                     if floors is None else jnp.asarray(floors))
        try:
            rows = limb_cuda.row_limit(tab, self.pad)
            if self._limb_ffi_jit is None:
                self._limb_ffi_jit = jax.jit(
                    functools.partial(_limb_ffi_phases,
                                      first=self._limb_geometry()['first']),
                    static_argnames=('nl', 'nt', 'pad', 'max_table_rows'))
            out = self._limb_ffi_jit(tab, pre['kw']['prep'], pre['tav'], pref,
                                     x0, phases, deck_rel, deck_geo, cp,
                                     chord, nl=self.nlat, nt=self.ntau,
                                     pad=self.pad, max_table_rows=rows)
            sums = np.asarray(out[0] if radius else out, float)
            if not np.any(np.all(np.isnan(sums), axis=1)):
                return (sums, np.asarray(out[1], float)) if radius else sums
            reason = (f'the crossings use more than the {rows} table rows a '
                      'block\'s shared memory holds (or every sum is NaN)')
        except (limb_cuda.Unsupported, _ffi.FFIError) as err:
            reason = str(err)
        if radius:
            # The caller asks for the sums again, without the radii.
            self._radius_xla_calls += 1
            log_lib.warn_once(
                _logger, '%s; the radii of optical depth 2/3 came from the '
                'XLA path instead (slower, same results to float32 '
                'rounding), %d calls so far', reason, self._radius_xla_calls,
                key=('limb_cuda.sums_ffi radius',
                     log_lib.magnitude(self._radius_xla_calls, 10.0)))
            return None
        self._limb_xla_calls += 1
        log_lib.warn_once(
            _logger, '%s; the limb ran on the XLA path instead (slower, '
            'same results to float32 rounding), %d calls so far', reason,
            self._limb_xla_calls,
            key=('limb_cuda.sums_ffi',
                 log_lib.magnitude(self._limb_xla_calls, 10.0)))
        return None

    def _chord_fits(self, budget):
        """Whether the radius walk's kept optical depths fit the budget.

        The chord kernels keep every ray's depth at every wavelength,
        float32, for one phase at a time (measured: a group of 12 phases
        peaks as one does). That takes the room the XLA pass would give
        its wavelength batch: the budget [GB] less the crossings' layout
        and the table. A walk that does not fit is counted and warned
        about, and the XLA pass gives the radii.
        """
        kept = 4 * 2 * self.nlat * self.ntau * self.nw / 1e9
        room = budget - (_FIXED_GB + self.xing_gb + self.table_gb)
        if kept <= room:
            return True
        self._radius_xla_calls += 1
        log_lib.warn_once(
            _logger, 'the radii of optical depth 2/3 came from the XLA path '
            '(slower, same results to float32 rounding): the limb kernels '
            'would keep %.2f GB of optical depths and max_memory_gb leaves '
            '%.2f GB, %d calls so far', kept, max(room, 0.0),
            self._radius_xla_calls,
            key=('limb radius over budget',
                 log_lib.magnitude(self._radius_xla_calls, 10.0)),
            tag='budget')
        return False

    def _limb_kernels(self, arrs, area2):
        """limb_cuda.LimbKernel per phase, for these crossing arrays: built
        on first use and again if the arrays are other objects; their
        device buffers are freed with the model."""
        xing, tab = arrs['xing'], arrs['opac']['tab']
        layout = (*xing['idx'], *xing['wts'])
        if self._limb_cuda is not None:
            built, kernels = self._limb_cuda
            if len(built) == len(layout) and all(
                    a is b for a, b in zip(built, layout)):
                return kernels
            limb_cuda.release(kernels)
            self._limb_cuda = None
        kernels = []
        try:
            for q in range(len(xing['idx'])):
                kernels.append(
                    limb_cuda.LimbKernel(np.asarray(xing['idx'][q]),
                                         np.asarray(xing['wts'][q]),
                                         self._limb_geometry()['first'],
                                         np.asarray(area2[q]), self.nlat,
                                         self.ntau,
                                         tab.shape[0] * tab.shape[1],
                                         next(iter(tab.devices()))))
        except Exception:
            limb_cuda.release(kernels)
            raise
        self._limb_cuda = (layout, kernels)
        weakref.finalize(self, limb_cuda.release, kernels)
        return kernels

    def deck_radii(self, z_deck):
        """The radius of an opaque deck's top at each phase's limb centres.

        Args:
          z_deck: (nlat, nlon) deck_top_altitude().

        Returns:
          (nphase, nlat, 2 [east, west limb]) radius [m].
        """
        z_deck = np.asarray(z_deck, float)
        out = np.zeros((len(self.phases), self.nlat, 2))
        for q, ph in enumerate(self.phases):
            for limb, centre in enumerate(limb_centers(ph)):
                c0, c1, f = lon_bracket(self.lon, centre)
                out[q, :, limb] = self.r_planet + (1 - f) * z_deck[:, c0] + (
                    f * z_deck[:, c1])
        return out

    def _limb_areas(self, P, deck, z_deck=None):
        """Each phase's limb-ray areas, split at an opaque deck.

        The rays' areas (_limb_geometry: the trapezoid rule in r^2, half
        of each annulus between two levels to each of its rays) assume the
        intensity varies smoothly with the impact parameter. An opaque deck
        makes it jump: rays below its top end on the surface, rays above
        pass over it. So the annulus between the last ray above the deck
        (level k - 1) and the first below (level k) is split where the deck
        is (its top at the limb centre, in r^2) instead of in halves: the
        fraction below goes to ray k, the rest to ray k - 1. Second order
        in the level spacing instead of first; the rays' own intensities
        and areas (return_rays) are not changed by it.

        Args:
          P: (nlat, nlon, ntau) pressure.
          deck: None, or opaque deck-top pressures (in P's units).
          z_deck: deck_top_altitude(P, deck), if already computed.

        Returns:
          A list of (nlat, 2 [east, west limb], nf, 2) float64 areas /
          r_star^2, one per phase (the same for both limbs without a deck,
          or if P is traced).
        """
        geo = self._limb_geometry()
        nq = len(self.phases)
        base = np.broadcast_to(geo['area2'][:, None], (self.nlat, 2) +
                               geo['area2'].shape[1:])
        if deck is None:
            return [base] * nq
        try:
            z_deck = np.asarray(
                self.deck_top_altitude(P, deck) if z_deck is None else z_deck,
                float)
        except jax.errors.TracerArrayConversionError:
            return [base] * nq
        alt = np.asarray(self.alt, float)
        nt = alt.size
        h2 = ((self.r_planet + alt) / self.r_star)**2
        # The annulus between levels k - 1 and k, per unit azimuth, times
        # each latitude row's azimuth width.
        band = latitude_band_widths(self.lat)[:, None] * 0.5 * (h2[:-1] -
                                                                h2[1:])
        r, _, _, _, _ = self._limb_fold()
        out = []
        for ph in self.phases:
            area = np.broadcast_to(geo['area'][:, None],
                                   (self.nlat, 2, nt)).copy()
            for limb, centre in enumerate(limb_centers(float(ph))):
                c0, c1, f = lon_bracket(self.lon, centre)
                zl = (1 - f) * z_deck[:, c0] + f * z_deck[:, c1]
                # The first level below the deck top, per row (none: the
                # deck at or below the bottom, or above the top).
                k = np.sum(alt[None, :] >= zl[:, None], axis=1)
                ok = (k >= 1) & (k <= nt - 1)
                kk = np.clip(k, 1, nt - 1)
                rows = np.arange(self.nlat)
                hd = ((self.r_planet + zl) / self.r_star)**2
                frac = np.clip((hd - h2[kk]) / (h2[kk - 1] - h2[kk]), 0.0, 1.0)
                shift = np.where(ok, band[rows, kk - 1] * (frac - 0.5), 0.0)
                area[rows, limb, kk] += shift
                area[rows, limb, kk - 1] -= shift
            a2 = np.stack([area[..., r], area[..., nt - 1 - r]], -1)
            a2[..., (nt - 1 - r) == r, 1] = 0.0
            out.append(a2)
        return out

    def _table_backed(self, pre):
        """Whether the opacity is a TableOpacity with nothing but its own
        brackets in pre['kw'] (then the module-level jits can look it up
        from the arrays alone)."""
        return self._has_table() and set(pre['kw']) == {'prep'}

    def _has_table(self):
        """Whether the opacity is a TableOpacity with its padded table in
        the model's arrays."""
        arrs_ok = self._opac_arrs is not None and 'tab' in self._opac_arrs
        return isinstance(self.opacity, TableOpacity) and arrs_ok

    def _limb_deck_depth(self, P, deck, z_deck=None):
        """How far each pair lies below the deck top, in layers.

        (z_deck(column) - z_level) / (the level's layer thickness): > 0
        below the column's deck top (deck_top_altitude). The kernel blends
        it between a crossing's cells as it blends T (so the deck's height,
        not its opacity, is interpolated: a neighbouring cell below the
        deck doesn't make the crossing opaque) and turns it into an
        optical depth (_limb_kernel). A deck below the grid adds nothing.

        Args:
          P: (nlat, nlon, ntau) pressure.
          deck: Opaque deck-top pressures (in P's units).
          z_deck: deck_top_altitude(P, deck), if already computed.

        Returns:
          (nlat * npair,) float32.
        """
        alt = np.asarray(self.alt, float)
        nt = alt.size
        dz = np.empty(nt)
        dz[1:] = alt[:-1] - alt[1:]
        dz[0] = dz[1] if nt > 1 else 1.0
        z_deck = jnp.asarray(
            self.deck_top_altitude(P, deck) if z_deck is None else z_deck)
        rel = (z_deck[:, self.pm] - alt[self.pk]) / dz[self.pk]
        return rel.astype(jnp.float32).reshape(-1)

    def pair_groups(self, by):
        """Groups the used pairs for leave-one-out contributions.

        Args:
          by: 'level' (the pair's level k), 'lat' (its latitude row) or
            'lon' (its longitude column).

        Returns:
          A tuple ((nlat, A) int32 group index of every used pair, the
          group count).

        Raises:
          ValueError: If by is not 'level', 'lat' or 'lon'.
        """
        if by == 'level':
            g = np.broadcast_to(self.pk, (self.nlat, self.npair))
            n = self.ntau
        elif by == 'lat':
            g = np.broadcast_to(
                np.arange(self.nlat)[:, None], (self.nlat, self.npair))
            n = self.nlat
        elif by == 'lon':
            g = np.broadcast_to(self.pm, (self.nlat, self.npair))
            n = self.nlon
        else:
            raise ValueError(f"by must be 'level', 'lat' or 'lon', not {by!r}")
        return jnp.asarray(g, jnp.int32), n

    def depth_leave_one_out(self,
                            T,
                            P,
                            u=None,
                            v=None,
                            groups=None,
                            n_groups=None,
                            clouds=None,
                            arrs=None,
                            deck=None):
        """Computes leave-one-out contributions to the transit depth.

        without[g] is the depth with group g's share of every crossing's
        optical depth removed, gas and clouds. A crossing blends up to 4
        cells (2 columns x 2 latitude rows), which may belong to different
        groups:

          - clouds (and the gas with kappa_blend='linear'): their dtau is a
            sum over the cells, w_c kappa_c, and group g's cells' terms are
            removed (the group's pairs made transparent);
          - the gas with kappa_blend='log' or 'state': its dtau is w
            exp(sum_c what_c ln kappa_c) (a geometric mean) or w kappa(the
            blended T, P), neither of which has per-cell terms; the
            group's share is its cells' bilinear weight, sum_{c in g}
            what_c, and that fraction of the crossing's gas dtau is
            removed.

        Either way the groups' removed optical depths add up to each
        crossing's whole dtau (by level, a crossing's cells are all on one
        level, so the whole crossing goes with it). Groups run
        one after another, so memory is one batch's, as in depth().

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure.
          u: Eastward wind [m/s] (Doppler only).
          v: Northward wind [m/s] (Doppler only).
          groups: (nlat, A) int group ids, as pair_groups(by) returns.
          n_groups: Number of groups.
          clouds: None or (fields, bins, ext) as cloud_pairs takes.
          arrs: self.arrs, or the same pytree passed as a jit argument.
          deck: None, or opaque deck-top pressures, as for depth(). The
            deck is a surface, not cells: it stays in every leave-one-out
            depth.

        Returns:
          A tuple (baseline (nphase, nw), without (n_groups, nphase, nw))
          of transit depths [ppm].
        """
        arrs = self.arrs if arrs is None else arrs
        n = self.chunk
        pre = self.prepare(T, P, u, v, arrs)
        cp = None if clouds is None else self.cloud_pairs(clouds)
        deck_w = None if deck is None else self.deck_weights(
            self.deck_top_altitude(P, deck), arrs)
        gid = jnp.asarray(groups).reshape(-1)
        xing = arrs['xing']
        nq = len(self.phases)
        log_blend = self.kappa_blend != 'linear'
        state = self.kappa_blend == 'state'

        def depth_of(tau, q):
            """Depth (n,) of one phase from its optical depths."""
            dw = None if deck_w is None else deck_w[q][None]
            return self._disc(tau[None], arrs, dw)[0]

        def phase(q, idx, wts, xlon, lk, klin, start):
            """Baseline (n,) and leave-one-out (G, n) depths of one phase."""
            gas = (self._state_gas_dtau(pre, arrs, start, idx, wts, q, xlon)
                   if state else None)
            sh = (self._cell_shifts(pre, idx, xlon, q)
                  if self.doppler and not state else None)
            dtau = self._crossing_dtau(lk, klin, idx, wts, gas, sh)
            tau = self._ray_sums(dtau)
            base = depth_of(tau, q)
            if log_blend:
                if gas is None:
                    gas = dtau if klin is None else self._crossing_dtau(
                        lk, None, idx, wts, sh=sh)
                wsum = wts.sum(-1)
                what = wts / jnp.where(wsum > 0, wsum, 1.0)[:, None]
            cell = gid[idx]

            def cells(get, g):
                """sum_c w_c get(c) over the crossing's cells in group g."""
                return sum(
                    jnp.where(cell[:, c] == g, wts[:, c], 0.0)[:, None] *
                    get(c) for c in range(self.width))

            def drop(g):
                """Depth with group g's share removed."""
                if log_blend:
                    share = jnp.where(cell == g, what, 0.0).sum(-1)
                    rem = gas * share[:, None]
                else:
                    rem = cells(
                        lambda c: jnp.exp(self._cell_rows(lk, idx, sh, c)), g)
                if klin is not None:
                    rem = rem + cells(lambda c: klin[idx[:, c]], g)
                return depth_of(tau - self._ray_sums(rem), q)

            return base, lax.map(drop, jnp.arange(n_groups))

        def one(start):
            """Baseline and leave-one-out depths for one wavelength batch."""
            lnk, klin = self._kappa_parts(pre, arrs, start, cp)
            xlon = xing.get('lon')
            res = [
                phase(q, xing['idx'][q], xing['wts'][q],
                      None if xlon is None else xlon[q],
                      None if lnk is None else lnk[0], klin, start)
                for q in range(nq)
            ]
            # (q, n), (G, q, n).
            return (jnp.stack([r[0] for r in res]),
                    jnp.stack([r[1] for r in res], axis=1))

        starts = jnp.arange(self.nchunk) * n
        # (C, q, n), (C, G, q, n).
        base, wo = lax.map(one, starts)
        base = jnp.moveaxis(base, 0, 1).reshape(nq, -1)[:, :self.nw]
        wo = jnp.moveaxis(wo, 0, 2).reshape(n_groups, nq, -1)[..., :self.nw]
        return (self._nan_if_over(pre,
                                  1e6 * base), self._nan_if_over(pre, 1e6 * wo))


def limb_bytes_per_wavelength(n_rows, width, linear=False, doppler=False):
    """The limb kernel's working memory per wavelength [bytes].

    The gathered opacities (n_rows x width float32, twice with clouds:
    linear, and the gas read at two pixels with Doppler) and ~10 (n_rows)
    float32 temporaries. An opaque deck adds only one (n_rows,) array, not
    counted.
    """
    return 4 * n_rows * (width * ((2 if linear else 1) +
                                  (1 if doppler else 0)) + 10)


@functools.partial(jax.jit, static_argnames=('n', 'pad'))
def _limb_kappa_table(tab, prep, cp, start, *, n, pad):
    """The limb's opacities for one wavelength batch, from a TableOpacity.

    As _limb_kappa (the pairs' Transit3D._kappa_parts, in float32), from the
    model's arrays alone: module-level, so it compiles once per shape and
    refers to no model.

    Args:
      tab: The model's padded table (arrs['opac']['tab']).
      prep: The pairs' brackets (TableOpacity.prepare).
      cp: None, or Transit3D.cloud_pairs(...).
      start: First wavelength index of the batch.
      n, pad: The model's chunk and Doppler padding (with Doppler the
        rows keep it, unshifted: the kernel reads each crossing cell at
        its own shift).
    """
    rows = _table_ln_kappa(tab, prep, start, n + 2 * pad)
    lnk = rows.reshape(-1, n + 2 * pad)[None]
    klin = None if cp is None else _cloud_kappa(cp, start, n).reshape(-1, n)
    return lnk.astype(jnp.float32), (None if klin is None else
                                     klin.astype(jnp.float32))


def _limb_kappa(arrs, pre, cp, start, m):
    """The limb's opacities for one wavelength batch of model m.

    For opacity providers other than TableOpacity (else _limb_kappa_table).
    m is a weak proxy (see Transit3D.__init__). Returns the pairs'
    Transit3D._kappa_parts in float32: (gas ln kappa (1, nlat * A, chunk
    (+ 2 pad with Doppler)), cloud extinction (nlat * A, chunk) or None).
    """
    # pylint: disable-next=protected-access
    lnk, klin = m._kappa_parts(pre, arrs, start, cp, gas=True)
    return lnk.astype(jnp.float32), (None if klin is None else
                                     klin.astype(jnp.float32))


def limb_sweep(kappa, starts, shared, nw, kern):
    """Every chunk's limb sums: _limb_kernel over the chunks, on the device.

    Traced inside _limb_sweep_table or _limb_sweep_model.

    Args:
      kappa: start -> (lnk, klin), one chunk's opacities (_limb_kappa_table
        or _limb_kappa).
      starts: (nchunk,) first wavelength index of each chunk.
      shared: (tav, pref_all, x0_all, first, deck_rel, deck_geo, phases):
        _limb_kernel's arguments, pref_all and x0_all for every wavelength,
        and per phase (idx, wts, area2, shift).
      nw: Number of wavelengths (the chunks pad past it).
      kern: _limb_kernel's static arguments, as (name, value) pairs.

    Returns:
      (nphase, nw) limb sums, and with return_rays (nphase, 2 [east, west],
      nlat, ntau, nw) ray intensities.
    """
    kern = dict(kern)
    n = kern['n']
    tav, pref_all, x0_all, first, deck_rel, deck_geo, phases = shared

    def one(start):
        lnk, klin = kappa(start)
        w = jnp.clip(start + jnp.arange(n), 0, nw - 1)

        def phase(layout):
            idx, wts, area2, shift = layout
            return _limb_kernel(lnk[0], klin, idx, wts, tav, pref_all[w],
                                x0_all[w], first, area2, deck_rel, deck_geo,
                                shift, **kern)

        if len(phases) == 1:
            return jax.tree_util.tree_map(lambda x: x[None], phase(phases[0]))
        # One phase at a time, each picking its own layout (no stacked
        # copy of the layouts, and one kernel in the program).
        branches = [functools.partial(lambda q: phases[q], q)
                    for q in range(len(phases))]
        return lax.map(lambda q: phase(lax.switch(q, branches)),
                       jnp.arange(len(phases)))

    # Reverse mode recomputes each chunk in the backward pass instead of
    # keeping every chunk's intermediates (the forward is unchanged).
    out = lax.map(jax.checkpoint(one), starts)
    if not kern['return_rays']:
        # (nchunk, q, n) -> (q, nw).
        return jnp.moveaxis(out, 0, 1).reshape(len(phases), -1)[:, :nw]
    total, rays = out
    total = jnp.moveaxis(total, 0, 1).reshape(len(phases), -1)[:, :nw]
    # (nchunk, q, n, l, limb, j) -> (q, limb, l, j, nw).
    rays = jnp.moveaxis(rays, 0, 1)
    rays = rays.reshape((len(phases), -1) + rays.shape[3:])[:, :nw]
    return total, jnp.transpose(rays, (0, 3, 2, 4, 1))


def _limb_sweep_table(tab, prep, cp, starts, shared, *, nw, kern):
    """limb_sweep with a TableOpacity's arrays (_limb_kappa_table); refers
    to no model (jitted per model, see limb_emission)."""
    n, pad = dict(kern)['n'], dict(kern)['pad']
    return limb_sweep(
        lambda start: _limb_kappa_table(tab, prep, cp, start, n=n, pad=pad),
        starts, shared, nw, kern)


def _limb_sweep_model(arrs, pre, cp, starts, shared, *, nw, kern, m):
    """limb_sweep for any other opacity provider (_limb_kappa); m is a weak
    proxy to the model (jitted per model, see limb_emission)."""
    return limb_sweep(lambda start: _limb_kappa(arrs, pre, cp, start, m),
                       starts, shared, nw, kern)


@functools.lru_cache(maxsize=8)
def _limb_row_order(nl, nf, p):
    """The crossing layout's rows in _limb_kernel's order.

    The layout's rows are (nl, limb, nf, side, p); the kernel's are (nf,
    near / far, p, nl, limb). The observer is at longitude 180 - phase: the
    east limb's (limb 0) near side is at its centre + phi (side 0), the west
    limb's at - phi (side 1), so the near side is side == limb.

    Returns:
        (nl * 2 * nf * 2 * p,) int32 indices into the layout's rows.
    """
    rows = np.arange(nl * 2 * nf * 2 * p).reshape(nl, 2, nf, 2, p)
    f, seen, k, ll, limb = np.indices((nf, 2, p, nl, 2))
    return rows[ll, limb, f, seen ^ limb, k].reshape(-1).astype(np.int32)


def _crossing_means(idx, wts, tav):
    """The crossings' total weights, normalized weights and temperatures.

    Args:
      idx: (n_rows, width) int32 crossing sources.
      wts: (n_rows, width) float32 weights [m].
      tav: (nlat * A,) float32 pair temperatures [K].

    Returns:
      (wsum, what, tseg): (n_rows,) the weights' sums [m], (n_rows, width)
      the weights over their sum (0 for a crossing without weight: the
      horizontal weights of the log-kappa, geometric, mean) and (n_rows,)
      the cells' mean temperature [K] (1 K without weight).
    """
    wsum = wts.sum(-1)
    pos = wsum > 0
    what = jnp.where(pos[:, None], wts / jnp.where(pos, wsum, 1.0)[:, None],
                     0.0)
    return wsum, what, jnp.where(pos, (tav[idx] * what).sum(-1), 1.0)


def _deck_on_crossings(deck_rel, deck_geo, idx, what, tseg, nl, nt):
    """An opaque deck's optical depth and surface temperature per crossing.

    Args:
      deck_rel: (nlat * A,) depth below the deck's top in layers
        (Transit3D._limb_deck_depth).
      deck_geo: None, or Transit3D._limb_deck_geometry(): each crossing's
        place along its ray.
      idx: (n_rows, width) crossing sources, in _limb_kernel's order (nf,
        near / far, p, nl, limb).
      what, tseg: _crossing_means of those rows.
      nl, nt: Latitudes and levels.

    Returns:
      (deck_tau, t_hit), each (n_rows,): DECK_TAU times the depth below the
      deck blended over the crossing's cells and clipped to [0, 1]; and,
      with deck_geo, the temperature [K] where a ray that meets the deck in
      this crossing meets it (interpolated linearly in distance along the
      ray between the crossing above and this one), the crossing's own
      where the deck is not (None without deck_geo).
    """
    nf, p = -(-nt // 2), nt + 1
    rho = jnp.clip((deck_rel[idx] * what).sum(-1), 0.0, 1.0)
    if deck_geo is None:
        return DECK_TAU * rho, None
    # (nf, side, p, l, limb): the deck's distance from the tangent point,
    # and the fraction of the way from the crossing above (level k - 1) to
    # this one (level k) it lies at.
    h, dz, c, s_k, s_up = deck_geo[:, :, None, :, None, None]
    rr = rho.reshape(nf, 2, p, nl, 2)
    x = rr * dz
    s_d = geometry.sqrt_pos((h + x) * (c + x))
    den = s_up - s_k
    frac = jnp.where(den > 0,
                     jnp.clip((s_up - s_d) / jnp.where(den > 0, den, 1.0),
                              0.0, 1.0), 1.0)
    t5 = tseg.reshape(nf, 2, p, nl, 2)
    t_up = jnp.concatenate([t5[:, :, :1], t5[:, :, :-1]], 2)
    t_hit = t_up + frac * (t5 - t_up)
    # Only where the deck is (else the crossing's own T).
    return DECK_TAU * rho, jnp.where(rr > 0, t_hit, t5).reshape(-1)


def limb_surface(deck_rel, deck_geo, idx, wts, tav, nl, nt):
    """An opaque deck as limb_cuda.sums_ffi's surface, in the layout's order.

    What _limb_kernel does with deck_rel and deck_geo: the deck's optical
    depth on every crossing, and for a near-side crossing below the deck
    the temperature of the surface its ray meets.

    Args:
      deck_rel: (nlat * A,) depth below the deck's top in layers
        (Transit3D._limb_deck_depth).
      deck_geo: Transit3D._limb_deck_geometry().
      idx: (n_rows, width) int32 crossing sources (crossing_rows).
      wts: (n_rows, width) float32 weights.
      tav: (nlat * A,) float32 pair temperatures [K].
      nl, nt: Latitudes and levels.

    Returns:
      (depth, temperature, covered), each (n_rows,): float32 optical depth,
      float32 surface temperature [K] and bool, True for the near-side
      crossings below the deck's top.
    """
    nf, p = -(-nt // 2), nt + 1
    order = _limb_row_order(nl, nf, p)
    idx, wts = idx[order], wts[order]
    _, what, tseg = _crossing_means(idx, wts, tav)
    deck_tau, t_hit = _deck_on_crossings(deck_rel, deck_geo, idx, what, tseg,
                                         nl, nt)
    near = np.zeros((nf, 2, p, nl, 2), bool)
    near[:, 0] = True
    covered = (deck_tau > 0) & near.reshape(-1)
    layout = np.argsort(order)
    return deck_tau[layout], t_hit[layout], covered[layout]


def _limb_ffi_phases(tab, prep, tav, pref, x0, phases, deck_rel, deck_geo,
                     cp=None, chord=None, *, first, nl, nt, pad,
                     max_table_rows):
    """Every phase's limb sums by limb_cuda.sums_ffi (one program).

    Args:
      tab: (nT, nP, nw_pad) log10 kappa table, padded by pad with shifts.
      prep: TableOpacity.prepare of the pairs.
      tav: (nlat, A) pair temperatures [K].
      pref, x0: limb_planck_factors of the nw wavelengths.
      phases: Per phase, (idx, wts, area2, shift): the crossings (float32
        weights), the rays' areas and, with Doppler, each crossing cell's
        shift [pixels] (else None).
      deck_rel, deck_geo: None, or as _limb_kernel's.
      cp: None, or Transit3D.cloud_pairs of the call's clouds: (fields
        (ncloud, nlat, A) [1/m], bins, ext (ncloud, nbin, >= nw)).
      chord: None, or (r_level (nt,) [m], band (nlat,) [rad], r_planet
        [m], floors (nphase, nlat, 2) [m]), to also return the radius where
        the rays' optical depth reaches 2/3 (sums_ffi's radius, taken as
        r_planet where no ray reaches it and bounded below by the floors).
      first: (nf, nt + 1) bool numpy array, which crossings are ray r's.
      nl, nt: Latitudes and levels.
      pad: The table's Doppler padding [pixels].
      max_table_rows: limb_cuda.row_limit of the table.

    Returns:
      (nphase, nw) float64 limb sums; a phase whose crossings use more than
      max_table_rows table rows is NaN at every wavelength. With chord, a
      tuple of the sums and the (nphase, nw) float64 radius [m].
    """
    clouds = None
    if cp is not None:
        fields, bins, ext = cp
        nbin = ext.shape[1]
        first_row = jnp.arange(ext.shape[0]).reshape((-1,) + (1,) *
                                                     (bins.ndim - 1)) * nbin
        clouds = (fields.astype(jnp.float32), first_row + bins,
                  ext.astype(jnp.float32).reshape(-1, ext.shape[2]))
    out = []
    for q, (idx, wts, area2, shift) in enumerate(phases):
        surface = None
        if deck_rel is not None:
            surface = limb_surface(deck_rel, deck_geo, idx, wts,
                                   tav.astype(jnp.float32).reshape(-1), nl,
                                   nt)
        if shift is not None:
            shift = (*doppler_lib.split_shift(shift), pad)
        out.append(
            limb_cuda.sums_ffi(tab, prep, tav, pref, x0, idx, wts, area2,
                               first, max_table_rows=max_table_rows,
                               shift=shift, surface=surface, clouds=clouds,
                               radius=None if chord is None else
                               (*chord[:3], chord[3][q])))
    if chord is None:
        return jnp.stack(out)
    return jnp.stack([o[0] for o in out]), jnp.stack([o[1] for o in out])


def _planck_ratio(pref, u):
    """pref / expm1(u), the Planck function, with 0 where expm1 overflows.

    Rows with no weight carry T = 1 K, where u = h nu / k T overflows: the
    value is 0 either way, but the forward-mode tangent of pref / inf is
    inf / inf = NaN, and a zero tangent times NaN stays NaN. Here the
    overflowing entries take no tangent. The value is unchanged bit for bit.
    """
    big = u > np.log(np.finfo(u.dtype).max)
    return jnp.where(big, 0.0, pref / jnp.expm1(jnp.where(big, 1.0, u)))


@functools.partial(jax.jit,
                   static_argnames=('nl', 'nt', 'n', 'nb', 'sub',
                                    'return_rays', 'log_blend', 'pad'))
# size-limit-ok: one jitted kernel, read top to bottom
def _limb_kernel(lnk,
                 klin,
                 idx,
                 wts,
                 tav,
                 pref,
                 x0,
                 first,
                 area2,
                 deck_rel,
                 deck_geo=None,
                 shift=None,
                 *,
                 nl,
                 nt,
                 n,
                 nb,
                 sub,
                 return_rays,
                 log_blend=True,
                 pad=0):
    """One phase's limb sums for one wavelength batch (Transit3D.limb_emission).

    Module-level, with only the grid's shape and the batching (the static
    arguments) fixed: it refers to no model, and its compiled code is shared
    by every model of that shape.

    Args:
      lnk: (nlat * A, n) gas ln kappa; with shift, (nlat * A, n + 2 pad)
        unshifted.
      klin: None, or (nlat * A, n) cloud extinction (blended linearly).
      idx: (n_rows, width) int32 crossing sources (crossing_rows).
      wts: (n_rows, width) float32 weights.
      tav: (nlat * A,) float32 pair temperatures [K].
      pref: (n,) Planck prefactors 2 h nu^3 / c^2.
      x0: (n,) h nu / k [K].
      first: (nf, nt + 1) bool, which crossings are ray r's.
      area2: (nlat, 2 [limb], nf, 2) float64 ray areas / r_star^2
        (Transit3D._limb_areas).
      deck_rel: None, or (nlat * A,) depth below an opaque deck's top in
        layers (Transit3D._limb_deck_depth): blended over the crossing's
        cells, clipped to [0, 1] and times DECK_TAU added to its optical
        depth, so a crossing below the deck by a tiny fraction of a layer
        is opaque and the deck moves continuously between levels. On the
        near side the surface the ray meets emits at the temperature
        where it meets it, between the crossing and the one above, not
        at the (deeper) crossing's: see deck_geo.
      deck_geo: With deck_rel, Transit3D._limb_deck_geometry(): each
        crossing's place along its ray. A near-side crossing below the
        deck emits B(T_hit), T_hit interpolated linearly in distance along
        the ray between the crossing above and this one, at the distance
        the deck lies at. Without it the deck sits at the first crossing
        below it, up to a level too deep: first order in the level spacing
        (+17% / +6% on one ray set at 30 / 90 levels). The
        far side, behind an opaque near side unless the deck rises faster
        than the ray, keeps the crossing's own T.
      shift: None, or with Doppler (n_rows, width) float32 each crossing
        cell's shift [pixels]: its wind projected at the crossing's
        longitude. lnk is read there (linear in ln kappa between pixels);
        a shift past the padding reads the pixels at the padding's edge.
      nl, nt, n, nb, sub: Latitudes, levels, wavelengths, and their
        batches (nb x sub >= n).
      return_rays: Also return the rays' intensities.
      log_blend: Blend the gas's kappa between a crossing's cells in ln
        kappa (Transit3D.kappa_blend 'log'), else linearly.
      pad: lnk's padding each side with shift.

    Returns:
      (n,) float64 limb sums, and with return_rays (n, nlat, 2, nt)
      float32 ray intensities.
    """
    f32 = jnp.float32
    nf = -(-nt // 2)
    p = nt + 1
    n_pad = nb * sub
    # The crossings are re-laid from the layout's (nl, limb, nf, side, p)
    # to (nf, near / far, p, nl, limb): each ray's crossings then come out
    # as contiguous (nf, p, ...) blocks for the products below, with no
    # copy per wavelength batch (_limb_row_order).
    order = _limb_row_order(nl, nf, p)
    idx, wts = idx[order], wts[order]
    if shift is not None:
        shift = shift[order]
    wsum, what, tseg = _crossing_means(idx, wts, tav)
    deck_tau = t_hit = None
    if deck_rel is not None:
        deck_tau, t_hit = _deck_on_crossings(deck_rel, deck_geo, idx, what,
                                             tseg, nl, nt)
    in_a = first.astype(f32)
    in_b = 1.0 - in_a
    # (nf, nt + 1, nt + 1) [p, q]: crossing q is on the same ray as p, and
    # before it / after it.
    same_b = first[:, :, None] == first[:, None, :]
    q_ = jnp.arange(p)
    same = same_b.astype(f32)
    earlier = (same_b & (q_[None, None, :] < q_[None, :, None])).astype(f32)
    later = (same_b & (q_[None, None, :] > q_[None, :, None])).astype(f32)
    r_idx = jnp.arange(nf)

    def batches(x, mode='constant'):
        # (..., n) -> (nb, ..., sub), padded to nb * sub.
        x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n_pad - n)], mode=mode)
        return jnp.moveaxis(x.reshape(x.shape[:-1] + (nb, sub)), -2, 0)

    # The Planck factors are padded with their last value: zeros there make
    # pref / expm1(x0) 0 / 0, whose gradient is NaN even though the padded
    # wavelengths are dropped.
    xs = dict(pref=batches(pref, 'edge'), x0=batches(x0, 'edge'))
    if shift is None:
        xs['lk'] = batches(lnk)
    else:
        xs['off'] = jnp.arange(nb) * sub
        # The last batch reads n_pad - n pixels past lnk's padding; without
        # them lax.dynamic_slice would clamp its start and move the batch's
        # real wavelengths. They only feed the padded wavelengths.
        lnk = jnp.pad(lnk, ((0, 0), (0, n_pad - n)), mode='edge')
        s0 = jnp.floor(shift)
        # A shift past the padding reads the padded edge, in every batch
        # (_row_slices only clips at lnk's ends, the first and last
        # batch's).
        i0 = jnp.clip(s0.astype(jnp.int32), -pad, pad - 1)
        fr = (shift - s0).astype(f32)[..., None]
    if klin is not None:
        xs['kl'] = batches(klin)

    def batch(x):
        pref_s, x0_s = x['pref'], x['x0']
        if shift is None:
            lkg = x['lk'][idx]
        else:
            # (n_rows, width, sub): each cell at its own shift, one
            # contiguous slice per cell.
            seg = _row_slices(lnk, idx, pad + i0 + x['off'],
                              sub + 1).reshape(idx.shape + (sub + 1,))
            lkg = seg[..., :-1] * (1 - fr) + seg[..., 1:] * fr
        # (n_rows, sub): the gas's geometric mean over the crossing's
        # cells, times the total weight (its path length).
        if log_blend:
            mix = jnp.einsum('rw,rwn->rn', what, lkg)
            dtau = wsum[:, None] * jnp.exp(mix)
        else:
            dtau = jnp.einsum('rw,rwn->rn', wts, jnp.exp(lkg))
        if klin is not None:
            dtau = dtau + jnp.einsum('rw,rwn->rn', wts, x['kl'][idx])
        if deck_tau is not None:
            dtau = dtau + deck_tau[:, None]
        # (Every term of the sums below is >= 0; the clip only keeps
        # 0 x inf out of the products.)
        dtau = jnp.minimum(dtau, 1e30)
        b = _planck_ratio(pref_s[None, :],
                          x0_s[None, :] / jnp.maximum(tseg, 1.0)[:, None])
        # (nf, near / far, p, nl x limb x sub).
        dtau = dtau.reshape(nf, 2, p, -1)
        b = b.reshape(nf, 2, p, -1)
        dn, df, bn, bf = dtau[:, 0], dtau[:, 1], b[:, 0], b[:, 1]
        if t_hit is not None:
            # The near side's surface at the deck (see deck_geo).
            bh = _planck_ratio(
                pref_s[None, :],
                x0_s[None, :] / jnp.maximum(t_hit, 1.0)[:, None])
            bn = bh.reshape(nf, 2, p, -1)[:, 0]

        # Sums over each ray's own crossings, as small matrix products:
        # BLAS makes these faster than cumsums along a middle axis, or a
        # blocked O(sqrt(nt)) product, up to at least 120 levels (measured
        # on CPU). Not differences of running sums: in float32 those lose
        # everything next to a huge chord tau; every term here is >= 0.
        def over(mat, x):
            return jnp.einsum('fpq,fqm->fpm',
                              mat,
                              x,
                              precision=lax.Precision.HIGHEST)

        # Near side, from the top down to the tangent point (tau in front:
        # earlier crossings of the same ray); far side from the tangent
        # point back up, behind the whole near side (later crossings).
        tau_n = over(same, dn)
        before_n = over(earlier, dn)
        before_f = over(later, df)
        em = (bn * -jnp.expm1(-dn) * jnp.exp(-before_n) +
              bf * -jnp.expm1(-df) * jnp.exp(-(tau_n + before_f)))
        # Each ray's sum: ray r's crossings, then ray nt - 1 - r's.
        ia = jnp.einsum('fp,fpm->fm', in_a, em).reshape(nf, nl, 2, -1)
        ib = jnp.einsum('fp,fpm->fm', in_b, em).reshape(nf, nl, 2, -1)
        # (nf, l, limb, sub) each -> (sub,).
        total = (jnp.einsum('flkn,lkf->n', ia.astype(jnp.float64),
                            area2[..., 0]) +
                 jnp.einsum('flkn,lkf->n', ib.astype(jnp.float64),
                            area2[..., 1]))
        if not return_rays:
            return total
        ia, ib = jnp.moveaxis(ia, 0, 2), jnp.moveaxis(ib, 0, 2)
        # Unfold to (sub, l, limb, ray j): ray r, then ray nt - 1 - r
        # (written first: the middle ray of an odd nt pairs with itself,
        # and its second copy is zero).
        rays = jnp.zeros((nl, 2, nt, ia.shape[-1]), f32)
        rays = rays.at[:, :, nt - 1 - r_idx].set(ib)
        rays = rays.at[:, :, r_idx].set(ia)
        return total, jnp.moveaxis(rays, -1, 0)

    out = lax.map(batch, xs)
    if not return_rays:
        return out.reshape(n_pad)[:n]
    total, rays = out
    return total.reshape(n_pad)[:n], rays.reshape((n_pad,) +
                                                  rays.shape[2:])[:n]

