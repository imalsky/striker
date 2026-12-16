# size-limit-ok: one backend (2643 lines upstream). Its model cache and GPU
# dispatch could be split off, but are kept whole: the rest would still be
# about 2900 lines.
"""Emission: the planet's thermal emission and reflected starlight in 3D.

  emission(atm, opacity, r_star, t_star, ...)
      an EmissionSpectrum at one orbital phase
  phase_curve(atm, opacity, r_star, t_star, phases=...)
      a PhaseCurve
  emission_contribution(...)
      a leave-one-out Contribution

More in docs/method_emission.rst.
"""
import collections
import concurrent.futures
import contextlib
import contextvars
import copy
import dataclasses
import functools
import hashlib
import inspect
import itertools
import os
import threading
import time
import types
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import tqdm

from striker.atmosphere import clouds as clouds_lib
from striker.utils import checks
from striker.utils import constants
from striker.rt import _ffi
from striker.rt import column_cuda
from striker.rt import column_kernel
from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import geometry
from striker.rt import scatter_cuda
from striker.utils import log
from striker.opacity import lookup as opacity_lookup
from striker import results
from striker.rt import transmission
from striker.rt import two_stream

_logger = log.get_logger(__name__)

BLOCK = 64  # wavelengths per 'block' / 'phases' kernel call
# Star-planet separations below this [m] get a warning (unit hint).
PLAUSIBLE_ORBITAL_DISTANCE = 1e9
# Stellar effective temperatures [K] outside which t_star warns.
PLAUSIBLE_T_STAR = (1000.0, 1e5)
# Star-planet separation [m] standing for no star: the incident flux
# (r_star / separation)^2 is then 0 to rounding.
NO_STAR_ORBITAL_DISTANCE = 1e30
# What usually makes an emission spectrum non-finite, for the error message.
_LIKELY_CAUSES = (
    'check t_star [K], the units of r_star, r_planet (or meta["r_bottom"]), '
    'the altitudes z and orbital_distance [m], the phase [deg], and with '
    'doppler the winds [m/s] and rotation period [days]')


@dataclasses.dataclass(frozen=True)
class Options:
    """The static (compile-time) choices of the emission kernels.

    Attributes:
        batch_size: Wavelengths solved together inside a call
            (jax.lax.map's batch_size).
        ln_uniform: The opacity grid is ln-uniform: Doppler lookups find
            their bracket by arithmetic.
        full_solve: Run the tridiagonal solves even without scattering (as
            the C code does).
        reflected: Solve for reflected starlight (needs orbital_distance).
        g0_weighting: How clouds' asymmetry parameters combine:
            'scattering' or 'extinction'.
        delta_eddington: Delta-Eddington scaling in the two-stream solve.
    """
    batch_size: int = 1
    ln_uniform: bool = False
    full_solve: bool = False
    reflected: bool = True
    g0_weighting: str = 'scattering'
    delta_eddington: bool = True


@dataclasses.dataclass(eq=False)
class Setup:
    """Everything prepared before the per-wavelength solves.

    The arrays hold the visible columns only, except P_full and weight. The
    visible set is padded to a fixed size (visible_size) by repeating its
    last column, so that the compiled kernels see the same shapes at every
    phase; the padding's results are discarded.

    Attributes:
        r_planet: Radius of z = 0 [m].
        rotation_period_days: Rotation period [days], or None.
        radius: Top of the atmosphere (the top level) [m].
        P_full: (nlat, nlon, ntau) pressure on all columns [Pa].
        weight: (nlat, nlon) disc weights, 0 off the visible hemisphere.
        solid: The disc-weight normalization (flux.projected_area_weights).
        vis: The visible longitude columns (indices), padded (see above).
        nvis: The number of real visible columns: vis[:nvis].
        nlon: Number of longitudes in the full grid.
        phase: Orbital phase [deg].
        incident_frac: (nlat, len(vis)) the factor the starlight is scaled by.
        mu_0: (nlat, len(vis)) cosine of the star's zenith angle per
            column
            (<= 0: no starlight).
        r_emit: (nw,) the radius the disc-averaged flux is spread over for
            Fp/Fs [m] (see emission's emitting_radius). With limb sums it
            carries only the reflected light, and without reflected light
            it is not computed (the top of the grid stands in).
        limb: (nw,) the limb rays' emission (fast_transit.Transit3D.
            limb_emission: sum of I x area / r_star^2), or None: then the
            thermal flux too is spread over r_emit.
        edge: (lo, hi) table wavelengths at each end whose Doppler-shifted
            lookups could fall off the table (the largest possible speed
            divided by the pixel width); emission() trims them. (0, 0)
            without Doppler.
        t_star: Stellar temperature [K].
        r_star: Stellar radius [m].
        orb_sep: Star-planet separation [m] (1e30 without a star).
        wl: (nw,) the opacity table's wavelengths [m].
        tab: The opacity table: T nodes, log10 P nodes, wavelengths,
            log10 kappa.
        T: (nlat, len(vis), ntau) temperature [K], in dtype (the
            opacity
            lookup's).
        T_solve: The same temperatures in the solve's precision.
        P: (nlat, len(vis), ntau) pressure [Pa].
        dl: Path lengths through each cell toward the observer [m].
        v_los: (nlat, len(vis), ntau) line-of-sight velocity [m/s], or
            None.
        clouds: The cloud arrays on the visible columns, or None.
        dtype: Precision of the opacity lookup.
        opts: The kernels' static Options.
        limb_rays: With return_columns and limb sums: ((2, nlat, ntau, nw)
            every limb ray's intensity [W m^-2 Hz^-1 sr^-1], (nlat, ntau)
            their areas [m^2]); else None.
        ray: The _RaySampler that sampled T, P and the clouds.
        early: An EmissionModel's _Early, or None.
        pending: None, or what setup() left to finish(): with an
            EmissionModel's early start the limb still runs while the
            columns are solved, and r_emit, limb and limb_rays are None
            until then.
    """
    r_planet: float
    rotation_period_days: float
    radius: float
    P_full: np.ndarray
    weight: np.ndarray
    solid: float
    vis: np.ndarray
    nvis: int
    nlon: int
    phase: float
    incident_frac: np.ndarray
    mu_0: np.ndarray
    r_emit: np.ndarray
    limb: np.ndarray
    edge: tuple
    t_star: float
    r_star: float
    orb_sep: float
    wl: np.ndarray
    tab: list
    T: jnp.ndarray
    T_solve: jnp.ndarray
    P: jnp.ndarray
    dl: jnp.ndarray
    v_los: jnp.ndarray
    clouds: clouds_lib.CloudArrays
    dtype: type
    opts: Options
    limb_rays: tuple = None
    ray: object = None
    early: object = None
    pending: object = None

    def finish(self):
        """Fills r_emit, limb and limb_rays if setup() left them pending,
        and raises what the limb raised."""
        pending, self.pending = self.pending, None
        if pending is not None:
            self.r_emit, self.limb, self.limb_rays = pending()


# The optical depth of a scale height above the grid's top from which
# emission warns that the top is not transparent.
_THICK_TOP_TAU = 0.1
# How Fp/Fs scales the disc-averaged flux (emission's emitting_radius).
EMITTING_RADII = ('limb', 'tau=2/3', 'transit', 'top')
# The limb optical depth that defines the 'tau=2/3' emitting radius.
TAU_EMIT = 2.0 / 3.0


def incident_frac_grid(incident_frac, nlat, nlon):
    """Returns incident_frac as a float64 (nlat, nlon) array.

    Raises:
        ValueError: If it does not broadcast to (nlat, nlon).
    """
    a = np.asarray(incident_frac, float)
    try:
        return np.broadcast_to(a, (nlat, nlon)).copy()
    except ValueError as err:
        raise ValueError(f'incident_frac must be a number or broadcast to '
                         f'the (nlat, nlon) = {(nlat, nlon)} grid, not shape '
                         f'{a.shape}') from err


def stellar_mu(lat, lon, phase, stellar_angle):
    """Returns the cosine of the star's zenith angle, (nlat, nlon).

    'local': each column's own, cos(lat) cos(lon) (longitude 0 is the
    substellar point); <= 0 on the nightside. 'phase': the C code's single
    value for the whole disc, cos(180 deg - phase).
    """
    lat, lon = np.radians(np.asarray(lat,
                                     float)), np.radians(np.asarray(lon, float))
    if stellar_angle == 'phase':
        return np.full((lat.size, lon.size),
                       np.cos(np.radians(180.0 - float(phase))))
    return np.cos(lat)[:, None] * np.cos(lon)[None, :]


# The limb model's memory budget when emission() is given none [GB].
LIMB_MEMORY_GB = 2.0


def _limb_doppler(opacity, doppler_kw):
    """The limb model's Doppler keywords: {} unless they can be used.

    The limb rays are shifted only on a grid the transmission backend
    accepts as ln-uniform (fast_transit.LN_UNIFORM_TOLERANCE); otherwise
    they are left unshifted, with a warning.
    """
    if doppler_kw is None:
        return {}
    dev = fast_transit.ln_uniform_deviation(opacity.lambdas)
    if dev <= fast_transit.LN_UNIFORM_TOLERANCE:
        return dict(doppler=True, **doppler_kw)
    log.warn_once(
        _logger, 'the limb rays are not Doppler-shifted: their opacity grid '
        'deviates from ln-uniform by %.2g pixels (more than %g; see '
        'opacity.OpacityTable.to_ln_uniform)',
        dev,
        fast_transit.LN_UNIFORM_TOLERANCE,
        key='limb doppler ln-uniform')
    return {}


def _phase_groups(atmosphere,
                  phases,
                  budget,
                  dtype,
                  nw,
                  limb,
                  doppler=False):
    """Splits phases into consecutive groups whose models fit the budget.

    Estimated before anything is built: each group's crossing layout
    (exact; it serves both the optical depths and the limb rays), building
    one phase's layout and a batch of wavelengths (on at most every
    column's pairs), within budget, with a quarter of it left for the limb
    kernel (if limb). doppler: the layout then also holds each crossing's
    longitude.

    Returns:
        A list of index arrays.
    """
    lat, lon = np.asarray(atmosphere.lat, float), np.asarray(atmosphere.lon,
                                                             float)
    z = np.asarray(atmosphere.z, float)
    nl, nt = lat.size, z.size
    itemsize = np.dtype(dtype).itemsize
    rows, width = fast_transit.crossing_layout_shape(nl, nt)
    # pylint: disable-next=protected-access
    per_phase = fast_transit._layout_bytes(rows, width, itemsize,
                                           doppler) / 1e9
    # pylint: disable-next=protected-access
    fixed = fast_transit._FIXED_GB + fast_transit._BUILD_COPIES * per_phase
    room = 0.75 * budget if limb else budget

    def need(size):
        # A modest wavelength batch, on at most every pair.
        batch = fast_transit.batch_bytes_per_wavelength(
            nl, lon.size * nt, rows, width, size, False, itemsize) * min(
                nw, 16) / 1e9
        return fixed + per_phase * size + batch

    groups, start = [], 0
    n = phases.size
    while start < n:
        end = start + 1
        while end < n and need(end + 1 - start) <= room:
            end += 1
        groups.append(np.arange(start, end))
        start = end
    return groups


def _emitting_geometry(atmosphere,
                       opacity,
                       r_star,
                       r_planet,
                       phases,
                       clouds=None,
                       method='limb',
                       max_memory_gb=None,
                       doppler_kw=None,
                       dtype=np.float32,
                       need_radii=True,
                       return_rays=False,
                       table_key=None):
    """Returns the radius Fp/Fs spreads the disc-averaged flux over.

    The phases are split up front into groups whose transmission models fit
    max_memory_gb (_phase_groups), each compiled once.

    The columns are solved for rays through the planet's disc below the
    bottom of the grid (b < r_planet); the atmosphere above it, seen edge-on
    at the limb, also emits, out to where it turns transparent. Methods:

      'limb' (emission's default): the limb rays' own emission is
        integrated along their chords (the returned limb sums; see
        fast_transit.Transit3D.limb_emission); the radii are 'tau=2/3''s,
        for the reflected light (computed only if need_radii: without
        reflected light they don't enter Fp/Fs). An opaque (hard-surface)
        deck is a very large extinction below its top on the limb rays.
      'tau=2/3': around the limb seen at this phase (longitudes
        90 - phase and 270 - phase, where the transmission backend's rays
        run), the radius at which the chord optical depth reaches 2/3, per
        latitude and limb (log-interpolated between levels; the bottom of
        the grid if no ray reaches it), averaged as r^2 around the limb.
      'transit': the radius of the planet's silhouette, R^2 = r_planet^2 +
        2 int (1 - exp(-tau)) r dr (the transit-depth integral at this
        phase): exact for an isothermal atmosphere.
      'top': the top of the grid, r_planet + max(z) (independent of
        wavelength; too bright when the grid extends far above where the
        atmosphere turns transparent).

    The optical depths are those of the transmission backend's rays (gas
    and clouds; Doppler-shifted as the limb's with 'limb', unshifted with
    the others; the gas blended as _limb_kappa_blend says), in emission's
    dtype (float32 by default: the radius moves by ~1e-7 relative). For
    'limb' and 'tau=2/3' the CUDA limb kernels give the radii from the walk
    that gives the limb sums (Transit3D.limb_emission(radius=True)), where
    they can. Otherwise the radius costs about a transmission spectrum per
    phase: in a phase curve at high vertical resolution it can dominate
    (emitting_radius='top' or an array of radii avoids it).

    Args:
        atmosphere: The atmosphere.
        opacity: The opacity.OpacityTable.
        r_star: Stellar radius [m].
        r_planet: Radius of z = 0 [m].
        phases: Orbital phases [deg].
        clouds: Clouds, as for emission().
        method: 'limb', 'tau=2/3', 'transit' or 'top'.
        max_memory_gb: Memory budget for each group's transmission model
            and the limb kernel (default LIMB_MEMORY_GB).
        doppler_kw: For 'limb': None, or dict(rotation_period_days=, wind=,
            rotation=) to Doppler-shift the limb rays' opacities (needs an
            ln-uniform wavelength grid; otherwise unshifted, with a
            warning).
        dtype: Precision of the transmission model's opacities (emission's
            dtype).
        need_radii: For 'limb': whether the 'tau=2/3' radii are needed (for
            reflected light). If not, the returned radii are the top of the
            grid, as placeholders.
        return_rays: For 'limb': also return every limb ray's intensity.
        table_key: _table_fingerprint(opacity), if already computed.

    Returns:
        A tuple ((nphase, nw) radii [m], (nphase, nw) limb sums or None),
        and with return_rays a third item: per phase, (2, nlat, ntau, nw)
        ray intensities and (nlat, ntau) ray areas [m^2], or None (no limb
        rays).

    Raises:
        ValueError: If a single phase's model does not fit max_memory_gb.
    """
    phases = np.atleast_1d(np.asarray(phases, float))
    nw = np.asarray(opacity.lambdas).size
    z = np.asarray(atmosphere.z, float)
    budget = LIMB_MEMORY_GB if max_memory_gb is None else float(max_memory_gb)
    top = np.full((phases.size, nw), r_planet + z.max())
    if method == 'top':
        return (top, None) + (([None] * phases.size,) if return_rays else ())
    limb = method == 'limb'
    tkw = _limb_doppler(opacity, doppler_kw) if limb else {}
    if method != 'transit':
        # One model gives the limb sums and the radii. Its blend is the
        # radii's: the sums blend ln kappa under 'state' and 'log' alike.
        tkw = dict(tkw, kappa_blend=_limb_kappa_blend('tau=2/3'))
    radii_too = need_radii or not limb
    # This call's models: kept together in the cache (_cached_model).
    cache_kw = dict(call=next(_MODEL_CALLS),
                    table=table_key if table_key is not None else
                    _table_fingerprint(opacity))
    groups = _phase_groups(atmosphere,
                           phases,
                           budget,
                           dtype,
                           nw,
                           limb,
                           doppler=bool(tkw.get('doppler')))
    out = []
    todo = list(groups)
    while todo:
        group = todo.pop(0)
        try:
            out.append((group,
                        _geometry_group(atmosphere, opacity, r_star, r_planet,
                                        phases[group], clouds, method, budget,
                                        tkw, dtype, radii_too, return_rays,
                                        cache_kw)))
        except ValueError as err:
            if group.size == 1 or 'crossing layout' not in str(err):
                if 'max_memory_gb' in str(err):
                    raise ValueError(
                        f'emitting_radius={method!r}: {err} (pass '
                        'max_memory_gb= to emission() or phase_curve(), or '
                        "use emitting_radius='top')") from err
                raise
            # (The estimate missed: halve the group.)
            half = group.size // 2
            todo[:0] = [group[:half], group[half:]]
    out.sort(key=lambda x: x[0][0])
    radii = np.concatenate([o[1][0] for o in out])
    limbs = None if any(o[1][1] is None for o in out) else np.concatenate(
        [o[1][1] for o in out])
    if limb and not need_radii and limbs is not None:
        radii = top
    if not return_rays:
        return radii, limbs
    return radii, limbs, [r for o in out for r in o[1][2]]


# Emission's internal transmission models are reused between calls with the
# same grid, opacity, phases and options (a retrieval or a grid of models
# calls emission() many times on one grid): the model's construction, its
# crossing layout and its compiled kernels are kept. The models of the last
# MODEL_CACHE_SIZE calls are kept (all of a call's phase groups together,
# so a repeated phase curve split into several groups reuses every one);
# 0 turns the cache off. Each holds a padded copy of the opacity table and
# its phases' crossing layouts; together they are kept within
# MODEL_CACHE_MAX_GB and the call's max_memory_gb (as estimated; a call's
# groups beyond that are not cached), except that a call's first model is
# always kept. (Building a model is ~15% of the 'limb' stage's time; the
# rest is the limb rays themselves.) See clear_model_cache().
MODEL_CACHE_SIZE = 1
MODEL_CACHE_MAX_GB = 1.0
_MODEL_CACHE = collections.OrderedDict()
# key -> (call number, estimated GB), beside _MODEL_CACHE.
_MODEL_INFO = {}
_MODEL_CALLS = itertools.count(1)
_MODEL_CACHE_LOCK = threading.Lock()


def clear_model_cache():
    """Drops everything emission() keeps between calls.

    That is the transmission models, the device copies of the opacity
    table (the padded one too), the table fingerprint memo, the last grid's
    geometry and its disc weights, the last winds' line-of-sight speeds,
    the scalars read from those, the last star flux and the cloud tables
    (clouds.clear_cache).
    """
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
        _MODEL_INFO.clear()
        _TABLE_CACHE.clear()
        _FINGERPRINT_MEMO.clear()
        _GRID_CACHE.clear()
        _STAR_CACHE.clear()
        _PADDED_CACHE.clear()
        _V_LOS_CACHE.clear()
        _DEVICE_SCALARS.clear()
        _DISC_CACHE.clear()
        _CLOUD_TABLES.clear()
        clouds_lib.clear_cache()


# The column solve's device copy of the opacity table, kept between calls
# under the table's contents (_table_fingerprint) and dtype: copying a
# production table (~170 MB) to the GPU took ~0.14 s per emission() call.
# The last call's copy is kept, if MODEL_CACHE_SIZE > 0. It is made from a
# private snapshot of the table, whose own fingerprint is its key: an edit
# of the table during the copy cannot end up under the old key.
_TABLE_CACHE = {}


def _device_table(opacity, dtype, table):
    """The opacity table's arrays on the device, as Setup.tab (cached).

    Args:
        opacity: The opacity.OpacityTable.
        dtype: The arrays' dtype.
        table: _table_fingerprint(opacity).
    """
    key = (table, np.dtype(dtype).str)
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            hit = _TABLE_CACHE.get(key)
        if hit is not None:
            return hit
    snap = types.SimpleNamespace(**{
        name: np.array(getattr(opacity, name), copy=True)
        for name in _TABLE_ARRAYS
    })
    # (jnp.array copies: on a CPU jnp.asarray may share the snapshot's
    # memory, which is harmless, but never the caller's.)
    tab = [
        jnp.array(x, dtype)
        for x in (snap.temperatures, np.log10(snap.pressures), snap.lambdas,
                  snap.log10_kappa)
    ]
    # As in _cached_model: not cached if the table changed before
    # the snapshot.
    if MODEL_CACHE_SIZE > 0 and _table_fingerprint(snap) == table:
        with _MODEL_CACHE_LOCK:
            _TABLE_CACHE.clear()
            _TABLE_CACHE[key] = tab
    return tab


def _model_gb(atmosphere, opacity, phases, tkw, dtype):
    """Estimated memory a cached model holds [GB]: its phases' crossing
    layouts and its copy of the opacity table (wider with Doppler)."""
    nl, nt = np.size(atmosphere.lat), np.size(atmosphere.z)
    rows, width = fast_transit.crossing_layout_shape(nl, nt)
    itemsize = np.dtype(dtype).itemsize
    # pylint: disable-next=protected-access
    layout = np.size(phases) * fast_transit._layout_bytes(
        rows, width, itemsize, bool(tkw.get('doppler')))
    table = np.size(opacity.log10_kappa) * itemsize * (
        1.5 if tkw.get('doppler') else 1.0)
    return (layout + table) / 1e9


# Silencing the internal model's messages (log.quiet: per thread / asyncio
# task, and it never changes the log level, so other threads' messages and
# the user's set_level are untouched). Its memory-budget warnings, tagged
# 'budget', are emission's own and still show.


def _quiet():
    """Hides striker's messages below ERROR, budget warnings aside."""
    return log.quiet('ERROR', keep=('budget',))


# The opacity table's arrays a cached model copies (see _table_fingerprint).
_TABLE_ARRAYS = ('temperatures', 'pressures', 'lambdas', 'log10_kappa')


# The last table fingerprinted while the model cache is on: a private copy
# of its arrays and their fingerprint. A table equal to it byte for byte
# gets that fingerprint without hashing: comparing a production table
# (~170 MB) took ~7 ms on eight threads, hashing it ~55 ms.
_FINGERPRINT_MEMO = {}


def _table_fingerprint(opacity):
    """A hash of the opacity table's contents, for the model cache's key.

    The cached models hold their own (padded) copy of the table, so the key
    must change when the table does, including an in-place edit
    (opac.log10_kappa[...] += 1) of the same object: the full arrays are
    hashed (SHA-256), not the object's identity. A large array is hashed
    in parts on several threads (_parallel_digest). The last table's
    arrays are kept (_FINGERPRINT_MEMO): an exact byte compare with them
    stands in for the hash, and a table that differs is hashed afresh.
    """
    arrays = [np.asarray(getattr(opacity, name)) for name in _TABLE_ARRAYS]
    memo_ok = MODEL_CACHE_SIZE > 0 and all(
        a.flags.c_contiguous and not a.dtype.hasobject for a in arrays)
    if memo_ok:
        with _MODEL_CACHE_LOCK:
            memo = _FINGERPRINT_MEMO.get('last')
        if memo is not None and _same_bytes(arrays, memo[0]):
            return memo[1]
        # Hash a private copy, so the memo's arrays are exactly what was
        # hashed even if the table is edited meanwhile.
        arrays = [a.copy() for a in arrays]
    h = hashlib.sha256()
    for name, a in zip(_TABLE_ARRAYS, arrays):
        h.update(f'{name}{a.shape}{a.dtype.str}'.encode())
        h.update(_parallel_digest(a))
    digest = h.hexdigest()
    if memo_ok:
        with _MODEL_CACHE_LOCK:
            _FINGERPRINT_MEMO['last'] = (arrays, digest)
    return digest


def _same_bytes(arrays, kept):
    """Whether C-contiguous arrays equal the kept ones byte for byte (shape
    and dtype too), large ones compared in parts on a thread pool."""
    if any(a.shape != b.shape or a.dtype != b.dtype
           for a, b in zip(arrays, kept)):
        return False
    pairs = []
    for a, b in zip(arrays, kept):
        if a.size == 0:
            continue
        # Bytes as unsigned integers: NaN and -0.0 compare by their bits,
        # as the hash sees them.
        word = np.dtype(f'u{a.itemsize}') if a.itemsize in (1, 2, 4,
                                                            8) else np.uint8
        a, b = a.reshape(-1).view(word), b.reshape(-1).view(word)
        n = max(1, -(-a.nbytes // PARALLEL_HASH_BYTES))
        bounds = np.linspace(0, a.size, n + 1).astype(int)
        pairs += [(a[i:j], b[i:j]) for i, j in zip(bounds[:-1], bounds[1:])]
    if len(pairs) <= 1:
        return all(np.array_equal(a, b) for a, b in pairs)
    with concurrent.futures.ThreadPoolExecutor(_cores()) as pool:
        return all(pool.map(lambda ab: np.array_equal(*ab), pairs))


def _cores():
    """The number of cores this process may run on."""
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except AttributeError:  # (not on macOS)
        return os.cpu_count() or 1


# Arrays above this many bytes are hashed in parts of about this size, on
# several threads. Fixed, so a table's key does not depend on the machine.
PARALLEL_HASH_BYTES = 1 << 23


def _parallel_digest(a):
    """SHA-256 digest of array a's bytes, in parts on a thread pool.

    hashlib releases the GIL, so the parts hash at once. On one core a
    production table (~170 MB) took 0.2-0.5 s per emission() call; SHA-256
    is ~2x faster than BLAKE2b where the CPU has SHA instructions (0.13 s
    against 0.23 s on one core, 22 ms against 41 ms on eight). The parts
    are slices of the leading axis; the result is the digest of their
    digests (a hash tree of one level), so it still changes with any byte
    of the array.
    """
    if a.ndim == 0 or a.nbytes <= PARALLEL_HASH_BYTES:
        h = hashlib.sha256()
        _hash_array(h, a)
        return h.digest()
    cores = _cores()
    nparts = min(a.shape[0], -(-a.nbytes // PARALLEL_HASH_BYTES))
    bounds = np.linspace(0, a.shape[0], nparts + 1).astype(int)
    parts = [a[i:j] for i, j in zip(bounds[:-1], bounds[1:])]

    def digest(part):
        h = hashlib.sha256()
        _hash_array(h, part)
        return h.digest()

    with concurrent.futures.ThreadPoolExecutor(cores) as pool:
        digests = list(pool.map(digest, parts))
    h = hashlib.sha256()
    h.update(f'{len(parts)}'.encode())
    for d in digests:
        h.update(d)
    return h.digest()


def _hash_array(h, a, block_bytes=1 << 25):
    """Feeds array a's bytes (C order) to hash h without copying it whole.

    A C-contiguous array is hashed in place; a strided one (e.g. a table
    subset with a stride) one block of its leading axis at a time, so at
    most ~block_bytes are copied at once.
    """
    if a.ndim == 0 or a.flags.c_contiguous:
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
        return
    if a[0].nbytes > block_bytes:
        for row in a:
            _hash_array(h, row, block_bytes)
        return
    step = max(1, block_bytes // max(a[0].nbytes, 1))
    for i in range(0, a.shape[0], step):
        h.update(memoryview(np.ascontiguousarray(a[i:i + step])).cast('B'))


# With the transmission backend's default blend ('state'), the 'tau=2/3' radii
# (emitting_radius='tau=2/3', and the reflected light's with 'limb') blend the
# gas as the limb sums do, in ln kappa ('log'): the radius is where the limb
# rays' own optical depth reaches 2/3, as in retrieval.Emission3D. True keeps
# 'state' for them, the opacity looked up at each crossing's own T and P: the
# radius then differs by up to 1e-4 and Fp/Fs with starlight by up to 2e-6
# (HAT-P-32b), and the limb kernels cannot give it. Read at each call.
RADII_STATE_BLEND = False


def _limb_kappa_blend(method):
    """The gas-opacity blend of the limb rays' optical depths (meta's
    kappa_blend), or None if the emitting radius uses none."""
    if not isinstance(method, str):
        return None
    blend = fast_transit.DEFAULT_KAPPA_BLEND
    if method == 'transit':
        return blend
    if method not in ('limb', 'tau=2/3'):
        return None
    if blend == 'state' and (method == 'limb' or not RADII_STATE_BLEND):
        # The limb kernel blends ln kappa under 'state' (see kappa_blend in
        # docs/method_transmission.rst): one lookup per pair serves every
        # ray. The radii follow it (RADII_STATE_BLEND).
        return 'log'
    return blend


def _blend_meta(method, reflected):
    """meta's kappa_blend entries: kappa_blend (the limb sums' blend with
    'limb', else the radii's), and with 'limb' plus reflected light also
    radii_kappa_blend (the blend of the 'tau=2/3' radii the reflected light
    is spread over: the limb sums' unless RADII_STATE_BLEND)."""
    out = dict(kappa_blend=_limb_kappa_blend(method))
    if reflected and isinstance(method, str) and method == 'limb':
        out['radii_kappa_blend'] = _limb_kappa_blend('tau=2/3')
    return out


def _model_key(atmosphere,
               opacity,
               r_star,
               r_planet,
               phases,
               budget,
               tkw,
               dtype,
               table=None):
    """What an internal transmission model depends on (see _cached_model):
    the grid, the opacity table's contents (_table_fingerprint), the
    phases and options."""
    h = hashlib.sha1()
    arrays = [atmosphere.lat, atmosphere.lon, atmosphere.z]
    if tkw.get('doppler'):
        # (The model's vmax comes from the winds.)
        arrays += [
            getattr(atmosphere, 'vel_ew', np.zeros(1)),
            getattr(atmosphere, 'vel_ns', np.zeros(1))
        ]
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, float))
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    if table is None:
        table = _table_fingerprint(opacity)
    return (h.hexdigest(), table, float(r_star),
            float(r_planet),
            tuple(float(p) for p in np.ravel(phases)), float(budget),
            repr(sorted(tkw.items())), np.dtype(dtype).str,
            fast_transit.DEFAULT_KAPPA_BLEND)


def _cached_model(atmosphere,
                  opacity,
                  r_star,
                  r_planet,
                  phases,
                  budget,
                  tkw,
                  dtype,
                  call=None,
                  table=None):
    """The internal TransmissionModel for one group of phases (cached).

    Args:
        call: The calling _emitting_geometry's number (each call's models
            are kept together; see MODEL_CACHE_SIZE); default a new one.
        table: _table_fingerprint(opacity), if already computed.
    """
    if call is None:
        call = next(_MODEL_CALLS)
    key = _model_key(atmosphere, opacity, r_star, r_planet, phases, budget,
                     tkw, dtype, table)
    with _MODEL_CACHE_LOCK:
        # (The key holds the opacity table's contents, so another table
        # object with the same contents shares the model.)
        hit = _MODEL_CACHE.get(key)
        if hit is not None:
            _MODEL_CACHE.move_to_end(key)
            _MODEL_INFO[key] = (call, _MODEL_INFO[key][1])
            return hit[1]
    with _quiet():
        model = transmission.TransmissionModel(
            atmosphere,
            opacity,
            r_star,
            r_planet=r_planet,
            phase=phases,
            dtype=dtype,
            max_memory_gb=budget,
            **tkw)
    # If the table changed while the model was built (another thread, or a
    # callback), the model may hold either version: don't cache it under
    # the key's.
    if MODEL_CACHE_SIZE > 0 and _table_fingerprint(opacity) != key[1]:
        return model
    if MODEL_CACHE_SIZE > 0:
        gb = _model_gb(atmosphere, opacity, phases, tkw, dtype)
        with _MODEL_CACHE_LOCK:
            # Drop the models of calls before the last MODEL_CACHE_SIZE,
            # then the oldest other calls' while over the cap; if this
            # call's own models fill it, this one isn't kept (unless it is
            # the call's first).
            cap = min(MODEL_CACHE_MAX_GB, float(budget))
            calls = sorted({c for c, _ in _MODEL_INFO.values()} | {call})
            keep = set(calls[-MODEL_CACHE_SIZE:]) | {call}
            for k in [k for k, (c, _) in _MODEL_INFO.items() if c not in keep]:
                del _MODEL_CACHE[k], _MODEL_INFO[k]
            for k in list(_MODEL_CACHE):
                if sum(g for _, g in _MODEL_INFO.values()) + gb <= cap:
                    break
                if _MODEL_INFO[k][0] != call:
                    del _MODEL_CACHE[k], _MODEL_INFO[k]
            if sum(g for _, g in _MODEL_INFO.values()) + gb <= cap or not any(
                    c == call for c, _ in _MODEL_INFO.values()):
                _MODEL_CACHE[key] = (weakref.ref(opacity), model)
                _MODEL_INFO[key] = (call, gb)
    return model


def _geometry_group(atmosphere,
                    opacity,
                    r_star,
                    r_planet,
                    phases,
                    clouds,
                    method,
                    budget,
                    tkw,
                    dtype,
                    radii_too,
                    return_rays,
                    cache_kw=None):
    """_emitting_geometry for one group of phases: (radii, limbs, rays)."""
    nw = np.asarray(opacity.lambdas).size
    model = _cached_model(atmosphere, opacity, r_star, r_planet, phases,
                          budget, tkw, dtype, **(cache_kw or {}))
    # pylint: disable-next=protected-access
    args, cloud_args, info = model._inputs(atmosphere, clouds)
    no_rays = [None] * phases.size
    m = model.model
    winds = (args[2], args[3]) if m.doppler else ()
    if radii_too and method != 'transit' and not return_rays:
        # The limb kernels' walk gives the 'tau=2/3' radii with the sums.
        both = m.limb_emission(args[0], args[1], *winds, clouds=cloud_args,
                               arrs=m.arrs, max_memory_gb=budget,
                               deck=info.get('deck'), radius=True)
        if both is not None:
            return (both[1], both[0] if method == 'limb' else None, no_rays)
    if radii_too:
        radii = _radii_of_model(model, atmosphere, clouds, method, r_planet,
                                r_star, nw, args, cloud_args, info)
    else:
        radii = np.full((phases.size, nw), np.nan)
    if method != 'limb':
        return radii, None, no_rays
    # An opaque deck is a very large extinction below its top on the limb
    # rays (Transit3D._limb_deck_kappa).
    res = m.limb_emission(args[0],
                          args[1],
                          *winds,
                          clouds=cloud_args,
                          arrs=m.arrs,
                          return_rays=return_rays,
                          max_memory_gb=budget,
                          deck=info.get('deck'))
    if not return_rays:
        return radii, np.asarray(res, float), no_rays
    total, rays, area = res
    return radii, np.asarray(total, float), [
        (rays[q], area * r_star**2) for q in range(phases.size)
    ]


def _radii_of_model(model, atmosphere, clouds, method, r_planet, r_star, nw,
                    args, cloud_args, info):
    """The (nphase, nw) radii of one TransmissionModel ('transit' or
    'tau=2/3', also for 'limb')."""
    if method == 'transit':
        depth = np.asarray(
            model(atmosphere, clouds=clouds,
                  check_opacity_range=False).depth_ppm, float)
        return r_star * np.sqrt(1e-6 * depth.reshape(-1, nw))
    m = model.model
    T, P = args[0], args[1]
    cpairs = None if cloud_args is None else m.cloud_pairs(cloud_args)
    # An opaque deck (a hard surface, not extinction) bounds the radius from
    # below: its top at the limb centres, (q, l, limb).
    r_deck = r_planet
    if info.get('deck') is not None:
        z_deck = np.asarray(m.deck_top_altitude(P, info['deck']))
        r_deck = np.zeros((len(m.phases), m.nlat, 2))
        for q, ph in enumerate(m.phases):
            for limb, centre in enumerate(fast_transit.limb_centers(ph)):
                c0, c1, f = fast_transit.lon_bracket(m.lon, centre)
                r_deck[q, :, limb] = r_planet + (1 - f) * z_deck[:, c0] + (
                    f * z_deck[:, c1])
        r_deck = r_deck[..., None]
    winds = (args[2], args[3]) if m.doppler else (None, None)
    # Compiled once per model (kept on it; it refers to the Transit3D only
    # through a weak proxy, so it makes no reference cycle).
    f = getattr(model, '_radius_jit', None)
    if f is None:
        f = jax.jit(
            functools.partial(_chunk_radius,
                              m=weakref.proxy(m),
                              r_planet=float(r_planet),
                              band=fast_transit.latitude_band_widths(m.lat)))
        model._radius_jit = f  # pylint: disable=protected-access
    out = [
        np.asarray(f(m.arrs, T, P, *winds, cpairs, r_deck, start))
        for start in range(0, m.nchunk * m.chunk, m.chunk)
    ]
    return np.concatenate(out, axis=-1)[:, :nw]


def _chunk_radius(arrs, T, P, u, v, cpairs, r_deck, start, m, r_planet, band):
    """The 'tau=2/3' radii (q, n) for one wavelength batch of model m."""
    pre = m.prepare(T, P, u, v, arrs=arrs)
    tau = m.tau(T, P, start=start, arrs=arrs, pre=pre, cpairs=cpairs)
    return tau_radius(tau.reshape(tau.shape[:2] + (2, m.ntau) + tau.shape[-1:]),
                      r_planet + jnp.asarray(m.alt), r_planet, band, r_deck)


def tau_radius(tau, r_level, r_planet, band, r_deck):
    """The radius where a limb ray's chord optical depth reaches 2/3.

    Per latitude and limb, log-interpolated in tau between the levels'
    rays, then averaged as r^2 around the limb.

    Args:
        tau: (nphase, nlat, 2, ntau, n) chord optical depth of each limb's
            rays, from the top down.
        r_level: (ntau,) radius of each level [m], top first.
        r_planet: Radius of z = 0 [m].
        band: (nlat,) the limb arc each latitude stands for [rad].
        r_deck: Radius below which the opaque deck (or the core) bounds the
            result [m]: a scalar or (nphase, nlat, 2, 1).

    Returns:
        (nphase, n) radius [m].
    """
    nt = tau.shape[3]
    # The first ray at or above 2/3, and the one above it.
    k = jnp.sum(tau < TAU_EMIT, axis=3)
    k1 = jnp.clip(k, 1, nt - 1)
    t0 = jnp.take_along_axis(tau, (k1 - 1)[:, :, :, None], axis=3)[:, :, :, 0]
    t1 = jnp.take_along_axis(tau, k1[:, :, :, None], axis=3)[:, :, :, 0]
    r0, r1 = r_level[k1 - 1], r_level[k1]
    # Log-linear in tau between the two rays (linear where tau0 = 0).
    lt0 = jnp.log(jnp.where(t0 > 0, t0, 1.0))
    lt1 = jnp.log(jnp.where(t1 > 0, t1, 1.0))
    f = jnp.where(t0 > 0, (np.log(TAU_EMIT) - lt0) /
                  jnp.where(lt1 > lt0, lt1 - lt0, 1.0),
                  TAU_EMIT / jnp.where(t1 > 0, t1, 1.0))
    r = r0 + jnp.clip(f, 0.0, 1.0) * (r1 - r0)
    # No ray reaches 2/3: the opaque core below the grid (or the deck).
    r = jnp.maximum(jnp.where(k >= nt, r_planet, r), r_deck)
    return jnp.sqrt(jnp.einsum('qlkn,l->qn', r**2, band) / (2.0 * jnp.pi))


class _RaySampler:
    """Samples fields where each visible column's ray crosses each level.

    The ray toward the observer from a column's base (r_planet, lat, lon)
    runs parallel to the line of sight, so at level j (radius r_j) it is at
    latitude asin(r_planet sin(lat) / r_j) and has moved in longitude toward
    the sub-observer point: flux.disk_viewing_angles(r_j, ...), the C code's
    theta_lat_solid / phi_lon_solid. Fields are interpolated bilinearly in
    (latitude, longitude) on each level (pressure in log), as the C code
    does with lint2D.

    Attributes:
        theta: (nlat, ncol, ntau) the ray's latitude at each level [rad].
        phi: (nlat, ncol, ntau) its viewing longitude angle (the C code's
            phi_lon_solid) [rad].
    """

    def __init__(self, lat, lon, cols, r_levels, r_planet, phase, slant=True):
        """Brackets every (column, level) sample on the grid.

        Args:
            lat: (nlat,) latitudes [deg].
            lon: (nlon,) longitudes [deg].
            cols: Indices of the columns to sample (the visible ones).
            r_levels: (ntau,) level radii [m].
            r_planet: Radius of the columns' base [m].
            phase: Orbital phase [deg].
            slant: False samples each column's own vertical profile (the
                ray's angles still give the Doppler projection at its base).
        """
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        radius = np.asarray(r_levels, float)[None,
                                             None, :] if slant else (np.full(
                                                 (1, 1, np.size(r_levels)),
                                                 float(r_planet)))
        theta, phi = flux.disk_viewing_angles(radius, r_planet, lat[:, None,
                                                                    None],
                                              lon[cols][None, :, None], phase)
        shape = (lat.size, np.size(cols), np.size(r_levels))
        self.theta = np.broadcast_to(np.asarray(theta), shape)
        self.phi = np.broadcast_to(np.asarray(phi), shape)
        lat_q = np.degrees(self.theta)
        lon_q = (np.degrees(self.phi) - phase) % 360.0
        self.i0, self.i1, self.g = fast_transit.lat_bracket(lat, lat_q)
        m0, m1, f = fast_transit.lon_bracket(lon, lon_q)
        self.m0, self.m1, self.f = (np.asarray(x) for x in (m0, m1, f))
        self.k = np.broadcast_to(np.arange(self.theta.shape[-1]),
                                 self.theta.shape)
        if not slant:
            # Each column's own cells, exactly.
            shape = self.theta.shape
            self.i0 = self.i1 = np.broadcast_to(
                np.arange(lat.size)[:, None, None], shape)
            self.m0 = self.m1 = np.broadcast_to(
                np.asarray(cols)[None, :, None], shape)
            self.g, self.f = np.zeros(shape), np.zeros(shape)
        # The four corners as flat indices into a C-ordered field (one take
        # each is several times faster than indexing by three arrays).
        self._grid = (lat.size, lon.size, self.k.shape[-1])
        self._corners = [
            np.ravel_multi_index((i, m, self.k), self._grid)
            for i, m in ((self.i0, self.m0), (self.i0, self.m1),
                         (self.i1, self.m0), (self.i1, self.m1))
        ]
        self._f1, self._g1 = 1 - self.f, 1 - self.g

    def __call__(self, field, log_space=False):
        """(nlat, nlon, ntau) field -> (nlat, ncol, ntau) samples."""
        x = np.log(field) if log_space else np.asarray(field, float)
        if x.shape != self._grid:
            raise ValueError(f'a field to sample must be {self._grid}, not '
                             f'{x.shape}')
        flat = x.reshape(-1)
        c00, c01, c10, c11 = (flat.take(i) for i in self._corners)
        lo = self._f1 * c00 + self.f * c01
        hi = self._f1 * c10 + self.f * c11
        out = self._g1 * lo + self.g * hi
        return np.exp(out) if log_space else out

    def nearest(self, field):
        """The nearest grid cell's value (for integer fields)."""
        i = np.where(self.g > 0.5, self.i1, self.i0)
        m = np.where(self.f > 0.5, self.m1, self.m0)
        return np.asarray(field)[i, m, self.k]

    def clouds(self, ca):
        """A clouds.CloudArrays on the full grid, sampled likewise.

        Bilinear sampling lifts a sharp cloud base or deck top: a sampled
        cell is cloudy if any of its four neighbouring columns is. setup()
        therefore re-evaluates clouds given as functions of (T, P) on the
        sampled cells (_clouds_on_rays); only array clouds keep these
        samples.
        """
        if ca is None:
            return None

        def each(a, fn):
            return np.stack([fn(x) for x in a])

        return dataclasses.replace(ca,
                                   fields=each(ca.fields, self),
                                   bins=each(ca.bins, self.nearest),
                                   albedo_scale=each(ca.albedo_scale, self),
                                   asymmetry_scale=each(ca.asymmetry_scale,
                                                        self))


def cell_widths(z):
    """Each level's layer thickness for the emission columns [m].

    Layer j is centred on level j and reaches halfway to its neighbours, the
    top and bottom layers ending at the top level and at z = 0: the cells
    two_stream's interface temperatures (midpoints) assume. (The C code's
    shells, ds[j] = z[j-1] - z[j] with ds[0] = ds[1], add a slab above the
    top and are first order on non-uniform grids.)

    Args:
        z: (ntau,) level altitudes [m], descending, z[-1] = 0 (NumPy, or
            JAX for levels that change from call to call).

    Returns:
        (ntau,) thicknesses, summing to z[0]: NumPy for a host z, JAX for a
        JAX one (the same arithmetic).
    """
    xp = jnp if isinstance(z, jax.Array) else np
    z = xp.asarray(z, float)
    if z.size == 1:
        return xp.zeros(1)
    edges = xp.concatenate([z[:1], 0.5 * (z[1:] + z[:-1]), z[-1:]])
    return edges[:-1] - edges[1:]


def _warn_thick_top(T, P, z, cols, tab):
    """Warns if the atmosphere above the grid's top would not be transparent.

    The columns stop at the top level; above it a real atmosphere continues
    for roughly a scale height H more of optical depth kappa(top) H, which
    is missing (emission then sees too little of the top). Checked on up to
    256 of the visible columns' top cells, at every wavelength, in the
    table's precision.

    Args:
        T: (nlat, nlon, ntau) temperature [K].
        P: (nlat, nlon, ntau) pressure [Pa].
        z: (ntau,) level altitudes [m].
        cols: Visible column indices.
        tab: The opacity table on the device (Setup.tab).
    """
    if z.size < 2:
        return
    t0 = np.asarray(T)[:, cols, 0].reshape(-1)
    p0 = np.asarray(P)[:, cols, 0].reshape(-1)
    p1 = np.asarray(P)[:, cols, 1].reshape(-1)
    pick = np.linspace(0, t0.size - 1, min(t0.size, 256)).astype(int)
    t0, p0, p1 = t0[pick], p0[pick], p1[pick]
    # Scale height at the top, from the top layer.
    h = (z[0] - z[1]) / np.log(np.maximum(p1 / p0, 1.0 + 1e-12))
    # (One copy to the device: each waits for the kernels running there.)
    cells = jnp.asarray(np.stack([t0, np.log10(p0), np.log10(h)]),
                        tab[3].dtype)
    log_tau = np.asarray(
        _top_log10_optical_depth(cells, tab[0], tab[1], tab[3]), float)
    thick = log_tau > np.log10(_THICK_TOP_TAU)
    if thick.any():
        worst = 10.0**float(log_tau.max())
        log.warn_once(_logger,
                      'emission: above the grid\'s top the atmosphere would '
                      'still have optical depth up to %.2g (more than %g at '
                      '%d of %d wavelengths), which the columns leave out: '
                      'those wavelengths see too little of the top. Extend '
                      'it upward: atm.extend_top(scale_heights).',
                      worst,
                      _THICK_TOP_TAU,
                      int(thick.sum()),
                      log_tau.size,
                      key=('emission thick top', log.magnitude(worst),
                           log.magnitude(int(thick.sum()), 4.0)))


@jax.jit
def _top_log10_optical_depth(cells, temps, lp_nodes, table):
    """log10 of the largest kappa(top) H over the sampled top cells, per
    wavelength.

    On the device: the table is there already, and in NumPy this took
    ~0.2 s per emission() call. In the table's precision and in log10,
    which float32 holds at any size: in float64 it took 2 to 5 ms of every
    call on a card with slow float64.

    Args:
        cells: (3, ncell) the top cells' temperature [K], log10 pressure
            and log10 scale height [m].
        temps, lp_nodes: The table's temperatures [K] and log10 pressures.
        table: (nT, nP, nw) log10 kappa.

    Returns:
        (nw,) log10 optical depth.
    """
    t0, log_p0, log_h = cells

    def bracket(nodes, x):
        i = jnp.clip(jnp.searchsorted(nodes, x) - 1, 0, nodes.size - 2)
        f = jnp.clip((x - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)
        return i, f[:, None]

    i, f = bracket(temps, t0)
    k, g = bracket(lp_nodes, log_p0)
    # Below the table's lowest pressure kappa falls with P, as in the
    # lookups themselves.
    shift = opacity_lookup.low_pressure_log10_shift(lp_nodes, log_p0)
    lk = ((1 - f) * ((1 - g) * table[i, k] + g * table[i, k + 1]) + f *
          ((1 - g) * table[i + 1, k] + g * table[i + 1, k + 1]))
    return (lk + (shift + log_h)[:, None]).max(axis=0)


def _doppler_edge(opacity, u, v, r_top, rotation_period_days, doppler, wind,
                  rotation):
    """Returns (lo, hi): the table pixels at each end Doppler can't fill.

    A lookup shifted by up to v_max (the fastest wind plus the equatorial
    rotation speed at the top: a bound known before the run, the same for
    every phase) can fall off the table within -ln(1 - v_max / c) of either
    end, where the table has no data (the blue shift's, the larger of the
    two, as fast_transit.doppler_pad).
    """
    if not doppler:
        return (0, 0)
    v_max = 0.0
    if wind:
        v_max += float(np.sqrt(np.asarray(u)**2 + np.asarray(v)**2).max())
    if rotation:
        v_max += 2 * np.pi * r_top / (rotation_period_days *
                                      doppler_lib.SECONDS_PER_DAY)
    shift = -np.log1p(-v_max / constants.C)
    lnw = np.log(np.asarray(opacity.lambdas, float))
    if lnw.size < 2 or shift == 0:
        return (0, 0)
    return (int(np.ceil(shift / (lnw[1] - lnw[0]))),
            int(np.ceil(shift / (lnw[-1] - lnw[-2]))))


@dataclasses.dataclass(frozen=True, eq=False)
class _EmittingGeometry:
    """One phase's emitting geometry, computed beforehand by phase_curve for
    all its phases at once. A class of its own, so that a tuple a user passes
    as emitting_radius is read as radii, as a list is.

    Attributes:
        radii: (nw,) emitting radius [m].
        limb: (nw,) limb sums, or None.
        rays: The limb rays, or None.
    """
    radii: np.ndarray
    limb: object = None
    rays: object = None


def _r_emit(atmosphere,
            opacity,
            r_star,
            r_planet,
            phase,
            clouds,
            emitting_radius,
            doppler_kw,
            dtype,
            max_memory_gb=None,
            need_radii=True,
            return_rays=False,
            table_key=None):
    """Returns setup()'s ((nw,) emitting radius, (nw,) limb sums or None,
    the limb rays or None).

    table_key: _table_fingerprint(opacity), if already computed.

    emitting_radius may also be an _EmittingGeometry computed beforehand
    (phase_curve does, for all phases at once).

    Raises:
        ValueError: If emitting_radius is an array that is not (nw,) finite
            positive radii.
    """
    nw = np.asarray(opacity.lambdas).size
    if isinstance(emitting_radius, str):
        res = _emitting_geometry(atmosphere,
                                 opacity,
                                 r_star,
                                 r_planet, [phase],
                                 clouds,
                                 emitting_radius,
                                 max_memory_gb=max_memory_gb,
                                 doppler_kw=doppler_kw,
                                 dtype=dtype,
                                 need_radii=need_radii,
                                 return_rays=return_rays,
                                 table_key=table_key)
        radii, limb = res[0], res[1]
        return (radii[0], None if limb is None else limb[0],
                res[2][0] if return_rays else None)
    if isinstance(emitting_radius, _EmittingGeometry):
        return (emitting_radius.radii, emitting_radius.limb,
                emitting_radius.rays)
    r = np.asarray(emitting_radius, float)
    if r.shape != (nw,):
        raise ValueError(f'emitting_radius as radii must have shape ({nw},): '
                         f'one radius [m] per wavelength, not {r.shape}')
    _check_radii(r)
    return r.copy(), None, None


def _check_radii(radii):
    """Raises ValueError unless every emitting radius is finite and > 0."""
    if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError('emitting_radius as radii must be finite and '
                         f'positive [m], not {radii.min()} ... {radii.max()}')


# Pointwise test tolerance: the same elementwise arithmetic on reordered
# cells can differ in the last bits (vector against scalar loops).
_POINTWISE_RTOL = 1e-12
# Seed of the fixed shuffle of the cells in _pointwise, so a refusal is
# reproducible.
_POINTWISE_SEED = 0


def _pointwise(name, what, evaluate, T_cells, P_cells):
    """evaluate(T_cells, P_cells), refused unless it is pointwise.

    A function that fills by grid index (out[:, 12:] = ...) gives the
    sampled cells' shape but puts its values on the wrong cells, and one
    that uses statistics of its cells (T.mean(), T.max()) changes with the
    columns a phase sees. Both are caught by evaluating it again on each
    column alone, and on all the cells in a shuffled order (for statistics
    or indices along latitude or the ray).
    """
    out = evaluate(T_cells, P_cells)
    for j in range(T_cells.shape[1]):
        one = evaluate(T_cells[:, j:j + 1], P_cells[:, j:j + 1])
        if not np.allclose(one, out[:, j:j + 1], rtol=_POINTWISE_RTOL,
                           atol=0.0):
            raise ValueError(f'{name}: the {what} function is not '
                             f'pointwise: column {j} alone gives other '
                             'values')
    order = np.random.default_rng(_POINTWISE_SEED).permutation(T_cells.size)
    shape = np.shape(T_cells)
    shuffled = np.asarray(
        evaluate(
            np.reshape(T_cells, -1)[order].reshape(shape),
            np.reshape(P_cells, -1)[order].reshape(shape)), float)
    unshuffled = np.empty(T_cells.size)
    unshuffled[order] = shuffled.reshape(-1)
    if not np.allclose(unshuffled.reshape(shape), out, rtol=_POINTWISE_RTOL,
                       atol=0.0):
        raise ValueError(f'{name}: the {what} function is not pointwise: '
                         'the cells in another order give other values')
    return out


def _clouds_on_rays(clouds, sampled, T_cells, P_cells):
    """Evaluates clouds given as functions of (T, P) on the ray's cells.

    _RaySampler.clouds interpolates every cloud bilinearly, which lifts an
    opaque deck by up to a level, and the lift jumps with phase. A field
    that is a function of (T, P) (gray_deck, power_law_haze, any user
    function) is instead evaluated on the sampled T and P the gas uses, so
    a deck top sits exactly where the sampled pressure crosses it. Clouds
    given as arrays (BinnedCloud, a Cloud with an array field or spatial
    factor) can only be interpolated and keep the bilinear samples.

    Args:
        clouds: The clouds given to clouds_lib.prepare.
        sampled: Their CloudArrays, sampled by _RaySampler.clouds; its
            spatial arrays are replaced in place.
        T_cells: (nlat, ncol, ntau) sampled temperature [K], float64.
        P_cells: (nlat, ncol, ntau) sampled pressure [Pa], float64.

    Returns:
        sampled.

    Raises:
        ValueError: If a function's result is not one value per sampled
            cell, or a field is negative or not finite.
        RuntimeError: If sampled's rows are not the clouds prepare() keeps.
    """
    # The clouds prepare() kept, in the order of sampled's rows: it drops a
    # BinnedCloud without table rows.
    kept = [
        c for c in clouds_lib.as_list(clouds)
        if not (isinstance(c, clouds_lib.BinnedCloud) and
                np.shape(c.ext)[0] == 0)
    ]
    if len(kept) != len(sampled.names):
        raise RuntimeError(f'{len(kept)} clouds kept, but prepare() made '
                           f'{len(sampled.names)} rows: {sampled.names}')
    for row, c in enumerate(kept):
        if not isinstance(c, clouds_lib.Cloud):
            continue
        try:
            if callable(c.field):
                sampled.fields[row] = _pointwise(
                    c.name, 'field', lambda T, P, c=c: clouds_lib.check_field(
                        c.name, c.field(T, P), T.shape), T_cells, P_cells)
            for which, scale in (('albedo', sampled.albedo_scale),
                                 ('asymmetry', sampled.asymmetry_scale)):
                if callable(getattr(c, f'{which}_field')):
                    scale[row] = _pointwise(
                        c.name, f'{which}_field',
                        lambda T, P, c=c, w=which: c.spatial_on(w, T, P),
                        T_cells, P_cells)
        except ValueError as err:
            raise ValueError(
                f'{err}. With slant_sampling=True a cloud function gets the '
                f'cells where the rays cross the levels, shape '
                f'{T_cells.shape}, not the grid: make it pointwise in (T, P), '
                'or give the field as an array') from err
    return sampled


# Scalars read from device arrays that are the same objects from call to call
# (the grid's path lengths, the cached winds' speeds), by name: (array,
# value). A read from the device waits for the kernels running there, which
# an EmissionModel has started by then.
_DEVICE_SCALARS = {}


def _device_scalar(name, array, reduce):
    """float(reduce(array)), kept for the last array of that name. Only a
    JAX array is kept: a host array can change in place."""
    if not isinstance(array, jax.Array):
        return float(reduce(array))
    with _MODEL_CACHE_LOCK:
        hit = _DEVICE_SCALARS.get(name)
    if hit is not None and hit[0] is array:
        return hit[1]
    value = float(reduce(array))
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _DEVICE_SCALARS[name] = (array, value)
    return value


# The last call's line-of-sight speeds (_line_of_sight), kept with copies of
# the winds they came from: a fit of the temperature does not change the
# winds, and sampling and projecting them took ~40 ms per call.
_V_LOS_CACHE = {}


def _line_of_sight(ray, u, v, z, r_planet, rotation_period_days, wind,
                   rotation):
    """The line-of-sight speed of every cell on the rays (cached for the
    last winds).

    The ray's own angles at each level (the C code's theta_lat_solid /
    phi_lon_solid at that level's radius) project the winds and rotation
    there. (Using the top-of-atmosphere angles at every level made rotation
    r_planet / R_top too slow.)

    Args:
        ray: The grid's _RaySampler (_grid_geometry: the same object for
            the same grid and phase).
        u, v: (nlat, nlon, ntau) eastward and northward winds [m/s].
        z: (ntau,) level altitudes [m].
        r_planet: Radius of z = 0 [m].
        rotation_period_days: Rotation period [days], or None.
        wind, rotation: Whether the winds and the rotation count.

    Returns:
        (nlat, ncol, ntau) speeds [m/s] on the device, positive toward the
        observer.

    Raises:
        ValueError: If a speed is 0.01 c or more, or not finite.
    """
    key = (float(r_planet), rotation_period_days, bool(wind), bool(rotation))
    inputs = (u, v, z)
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            hit = _V_LOS_CACHE.get('last')
        if (hit is not None and hit[0] is ray and hit[1] == key and
                _same_bytes(inputs, hit[2])):
            return hit[3]
        inputs = tuple(np.array(x, copy=True) for x in inputs)
    sampled_u = ray(u)
    v_los = jnp.asarray(
        doppler_lib.line_of_sight_velocity(sampled_u,
                                           ray(v),
                                           np.degrees(ray.phi),
                                           np.degrees(ray.theta),
                                           np.broadcast_to(
                                               z, sampled_u.shape),
                                           r_planet,
                                           rotation_period_days,
                                           wind=wind,
                                           rotation=rotation))
    doppler_lib.check_line_of_sight_speed(jnp.abs(v_los).max())
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _V_LOS_CACHE['last'] = (ray, key, inputs, v_los)
    return v_los


# size-limit-ok: argument checks, then the solve's inputs, in order
def setup(atmosphere,
          opacity,
          r_star,
          t_star,
          phase=180.0,
          r_planet=None,
          orbital_distance=None,
          doppler=False,
          rotation_period_days=None,
          wind=True,
          rotation=True,
          incident_frac=1.0,
          wavelength_batch=None,
          max_memory_gb=None,
          dtype=np.float32,
          clouds=None,
          asymmetry_weighting='scattering',
          delta_eddington=True,
          full_solve=False,
          tab=None,
          table_key=None,
          stellar_angle='local',
          emitting_radius='limb',
          slant_sampling=True,
          return_columns=False,
          verbose=True,
          early=None):
    """Prepares the Setup for emission().

    The arguments are emission()'s; see there. tab: the device copy of the
    opacity table from an earlier Setup for the same opacity and dtype
    (its .tab), to share it instead of making another copy. table_key:
    with tab, _table_fingerprint(opacity), so the table is not compared
    again (EmissionModel's snapshot). return_columns:
    also compute every limb ray's intensity (Setup.limb_rays). early: an
    EmissionModel's _Early.

    Returns:
        A Setup.

    Raises:
        ValueError: If r_planet can't be determined, Doppler with rotation
            has no rotation period, asymmetry_weighting is unknown, phase is
            not a single number, wavelength_batch is not a positive integer,
            the atmosphere has P <= 0 cells, an argument is impossible
            (see _check_spectrum_inputs; with doppler, line-of-sight speeds
            of 0.01 c or more), or with slant_sampling a cloud function
            does not give one value per sampled cell (_clouds_on_rays).
        RuntimeError: If JAX's float64 support is off.
    """
    # (A list, [] for none: passed on, None would mean the atmosphere's.)
    clouds = transmission.resolve_clouds(atmosphere, clouds)
    atmosphere.validate()
    r_star = _as_number('r_star', r_star)
    t_star = _as_number('t_star', t_star)
    r_planet = _as_number('r_planet', r_planet, allow_none=True)
    orbital_distance = _as_number('orbital_distance',
                                  orbital_distance,
                                  allow_none=True)
    max_memory_gb = _check_memory(max_memory_gb)
    dtype = _check_dtype(dtype)
    # The scattering solve stays float64: in float32 it lost 2-5% on some
    # toy columns (albedo near 0.75, where the growing term cancels, or
    # thin layers at albedo 0.99).
    solve_dtype = np.float64 if clouds else dtype
    meta_in = getattr(atmosphere, 'meta', {})
    if r_planet is None:
        r_planet = meta_in.get('r_bottom')
        if r_planet is None:
            raise ValueError(
                'r_planet not given and the atmosphere has no meta["r_bottom"]')
    # (From the GCM rotation rate meta['omega'] [rad/s] if not given.)
    rotation_period_days = doppler_lib.resolve_rotation_period(
        rotation_period_days, meta_in, doppler and rotation)
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            'the emission solve needs float64: jax_enable_x64 was turned off '
            'after importing striker')
    _check_scalar_phase(phase)
    phase = float(phase)
    if wavelength_batch is not None:
        checks.check_positive_int('wavelength_batch', wavelength_batch)
    if asymmetry_weighting not in ('scattering', 'extinction'):
        raise ValueError(
            "asymmetry_weighting must be 'scattering' or 'extinction', "
            f'not {asymmetry_weighting!r}')
    if stellar_angle not in ('local', 'phase'):
        raise ValueError("stellar_angle must be 'local' or 'phase', not "
                         f'{stellar_angle!r}')
    if isinstance(emitting_radius,
                  str) and emitting_radius not in EMITTING_RADII:
        raise ValueError(f'emitting_radius must be one of {EMITTING_RADII} or '
                         f'an array of radii [m], not {emitting_radius!r}')

    z = np.asarray(atmosphere.z, float)
    lat, lon = np.asarray(atmosphere.lat,
                          float), np.asarray(atmosphere.lon, float)
    P, T = np.asarray(atmosphere.pressure,
                      float), np.asarray(atmosphere.temperature, float)
    u = np.asarray(getattr(atmosphere, 'vel_ew', np.zeros_like(P)), float)
    v = np.asarray(getattr(atmosphere, 'vel_ns', np.zeros_like(P)), float)
    if np.any(P <= 0):
        raise ValueError('atmosphere has P <= 0 cells (minimum '
                         f'{P.min():g} Pa); pressures must be positive')
    radius = r_planet + cell_widths(z).sum()
    incident_frac = incident_frac_grid(incident_frac, lat.size, lon.size)
    _check_spectrum_inputs(r_star, t_star, r_planet, radius, phase,
                           orbital_distance, incident_frac)
    opacity.check_covers(T,
                         P,
                         mask=getattr(atmosphere, 'native_mask', None),
                         verbose=verbose)

    grid = _grid_geometry(z, lat, lon, P, r_planet, phase, slant_sampling,
                          dtype)
    weight, solid, vis, nvis = grid.weight, grid.solid, grid.vis, grid.nvis
    if tab is None:
        table_key = _table_fingerprint(opacity)
        tab = _device_table(opacity, dtype, table_key)
    ray = grid.ray
    T_cells = ray(T) if early is None else early.sample(ray, T)
    v_los = None
    if doppler:
        v_los = _line_of_sight(ray, u, v, z, r_planet, rotation_period_days,
                               wind, rotation)
    # An ln-uniform opacity grid lets the Doppler-shifted lookups find their
    # wavelength bracket arithmetically.
    lnw = np.log(np.asarray(opacity.lambdas, float))
    dlnw = (lnw[-1] - lnw[0]) / max(lnw.size - 1, 1)
    ln_uniform = lnw.size > 2 and np.abs(
        lnw - lnw[0] - dlnw * np.arange(lnw.size)).max() < 0.25 * dlnw
    if wavelength_batch is None:
        if jax.default_backend() == 'cpu':
            # The solve is memory-bound on a CPU: batching is slower.
            wavelength_batch = 1
        else:
            # Arrays per visible cell per wavelength (XLA temporaries,
            # measured on CPU in float64): ~6 for the pure-absorption path, ~28 for the
            # full thermal solve, ~54 with the reflected system stacked on.
            full = full_solve or bool(clouds)
            if full and orbital_distance is not None:
                n_arrays = 54
            elif full:
                n_arrays = 28
            else:
                n_arrays = 6
            per_wl = n_arrays * T_cells.size * np.dtype(solve_dtype).itemsize
            budget = 8.0 if max_memory_gb is None else max_memory_gb
            wavelength_batch = int(max(1, min(64, budget * 1e9 // per_wl)))
    cloud_arrays = clouds_lib.prepare(clouds, T, P, opacity.wavelength_um)
    if orbital_distance is not None and cloud_arrays is None:
        log.warn_once(
            _logger,
            'orbital_distance is set but the atmosphere has no clouds: the '
            'reflected light is exactly 0 (the gas does not scatter; '
            'Rayleigh scattering is counted as absorption)')
    cloud_cells = ray.clouds(cloud_arrays)
    if slant_sampling and cloud_cells is not None:
        # (Slant off keeps the grid evaluation: P_sampled is exp(log P),
        # not bitwise P.)
        cloud_cells = _clouds_on_rays(clouds, cloud_cells, T_cells,
                                      grid.P_sampled)
    limb_arguments = (opacity, r_star, r_planet, phase, clouds,
                      emitting_radius,
                      dict(rotation_period_days=rotation_period_days,
                           wind=wind,
                           rotation=rotation) if doppler else None, dtype)
    limb_keywords = dict(max_memory_gb=max_memory_gb,
                         need_radii=orbital_distance is not None,
                         return_rays=return_columns,
                         table_key=table_key)
    if early is None:
        _warn_thick_top(T, P, z, vis[:nvis], tab)
        pending = None
        r_emit, limb, limb_rays = _r_emit(atmosphere, *limb_arguments,
                                          **limb_keywords)
    else:
        # Both wait for the kernels the model has started on the device (a
        # copy to the device waits for them, as the limb's result does):
        # left to Setup.finish(), so that the host's part of the columns'
        # solve runs meanwhile.
        limb_result = early.r_emit(atmosphere, *limb_arguments,
                                   **limb_keywords)

        def pending():
            _warn_thick_top(T, P, z, vis[:nvis], tab)
            return limb_result()

        r_emit = limb = limb_rays = None
    return Setup(
        r_planet=r_planet,
        rotation_period_days=rotation_period_days,
        radius=radius,
        P_full=P,
        weight=weight,
        solid=solid,
        vis=vis,
        nvis=nvis,
        nlon=lon.size,
        phase=phase,
        incident_frac=incident_frac[:, vis],
        mu_0=stellar_mu(lat, lon[vis], phase, stellar_angle),
        r_emit=r_emit,
        limb=limb,
        edge=_doppler_edge(opacity, u, v, r_planet + z.max(),
                           rotation_period_days, doppler, wind, rotation),
        t_star=t_star,
        r_star=r_star,
        # No star: no reflected light.
        orb_sep=float(orbital_distance)
        if orbital_distance is not None else NO_STAR_ORBITAL_DISTANCE,
        wl=np.asarray(opacity.lambdas, float),
        tab=tab,
        T=(jnp.asarray if early is None else early.on_device)(T_cells, dtype),
        T_solve=(jnp.asarray if early is None else early.on_device)(
            T_cells, solve_dtype),
        P=grid.P_cells,
        dl=grid.dl,
        v_los=v_los,
        clouds=cloud_cells,
        dtype=dtype,
        limb_rays=limb_rays,
        ray=ray,
        early=early,
        pending=pending,
        opts=Options(batch_size=int(wavelength_batch),
                     ln_uniform=bool(ln_uniform),
                     full_solve=bool(full_solve),
                     reflected=orbital_distance is not None,
                     g0_weighting=asymmetry_weighting,
                     delta_eddington=bool(delta_eddington)))


# The last call's geometry (_grid_geometry), kept with copies of what it was
# computed from: in a retrieval only T changes between calls, and this part
# took ~45 ms per call.
_GRID_CACHE = {}


def _grid_geometry(z, lat, lon, P, r_planet, phase, slant_sampling, dtype):
    """setup()'s part that does not depend on T (cached for the last grid).

    Args:
        z: (ntau,) level altitudes [m].
        lat, lon: The grid's latitudes and longitudes [deg].
        P: (nlat, nlon, ntau) pressure [Pa].
        r_planet: Radius of z = 0 [m].
        phase: Orbital phase [deg].
        slant_sampling: As setup's.
        dtype: Precision of the opacity lookup (Setup.dtype).

    Returns:
        A namespace: the disc's weight and solid, its padded visible
        columns vis and their number nvis, the _RaySampler ray, the
        sampled pressures P_sampled [Pa] (float64, for the clouds), and on
        the device the visible columns' pressures P_cells [Pa] and path
        lengths dl [m], (nlat, len(vis), ntau).
    """
    key = (float(r_planet), float(phase), bool(slant_sampling),
           np.dtype(dtype).str)
    inputs = (z, lat, lon, P)
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            hit = _GRID_CACHE.get('last')
        if hit is not None and hit[0] == key and _same_bytes(inputs, hit[1]):
            return hit[2]
        inputs = tuple(np.array(x, copy=True) for x in inputs)
    z, lat, lon, P = inputs
    ds = cell_widths(z)
    # (nlat, nlon, ntau)
    dl = geometry.emission_path_length(ds, r_planet, lat[:, None], lon[None, :],
                                       phase)
    weight, solid = flux.projected_area_weights(lat, lon, phase)
    vis, nvis = padded_visible(weight)
    # Each visible column's cells, where its ray crosses each level.
    ray = _RaySampler(lat, lon, vis, r_planet + z, r_planet, phase,
                      slant_sampling)
    p_sampled = ray(P, log_space=True)
    out = types.SimpleNamespace(
        weight=weight,
        solid=solid,
        vis=vis,
        nvis=nvis,
        ray=ray,
        # (Floored: a column cooled far below the table can reach 1e-43 Pa,
        # which underflows float32. Below the table's lowest pressure the
        # lookups scale kappa in proportion to P, so the floor only matters
        # where kappa is ~1e-25 of its value at the table's edge.)
        P_sampled=p_sampled,
        P_cells=jnp.asarray(np.maximum(p_sampled, fast_transit.P_FLOOR),
                            dtype),
        dl=jnp.asarray(np.asarray(dl)[:, vis], dtype))
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _GRID_CACHE['last'] = (key, inputs, out)
    return out


def visible_size(nlon):
    """The fixed size the visible-column set is padded to.

    ceil(nlon / 2) + 1: the most columns a hemisphere (both edges
    included) can hold on a uniform grid.

    Args:
        nlon: Number of longitudes in the grid.

    Returns:
        The padded size, at most nlon.
    """
    return min(nlon, -(-nlon // 2) + 1)


def padded_visible(weight):
    """The visible columns, padded to visible_size by repeating the last.

    Args:
        weight: (nlat, nlon) disc weights.

    Returns:
        (vis, nvis): the padded column indices and the number of real ones.

    Raises:
        ValueError: If no column is visible.
    """
    weight = np.asarray(weight)
    vis = np.flatnonzero(weight.any(axis=0))
    if vis.size == 0:
        raise ValueError('no longitude column is visible at this phase')
    size = max(visible_size(weight.shape[1]), vis.size)
    return np.concatenate([vis, np.repeat(vis[-1:], size - vis.size)]), vis.size


def _as_number(name, value, allow_none=False):
    """Returns value as a float, or raises ValueError unless it is a single
    real number (or None, if allowed)."""
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, str)) or np.ndim(value) != 0 or np.iscomplexobj(
            value):
        raise ValueError(f'{name} must be a single number, not {value!r}')
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{name} must be a single number, not '
                         f'{value!r}') from err


def _check_memory(max_memory_gb):
    """Raises ValueError unless max_memory_gb is None or finite and > 0."""
    if max_memory_gb is None:
        return None
    gb = _as_number('max_memory_gb', max_memory_gb)
    if not np.isfinite(gb) or gb <= 0:
        raise ValueError('max_memory_gb must be a finite, positive number of '
                         f'GB, not {max_memory_gb!r}')
    return gb


def _check_dtype(dtype):
    """Returns dtype as float32 or float64, or raises ValueError."""
    try:
        dt = np.dtype(dtype)
    except TypeError as err:
        raise ValueError(f'dtype must be np.float32 or np.float64, not '
                         f'{dtype!r}') from err
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f'dtype must be np.float32 or np.float64, not {dt}')
    return dt.type


def _check_keywords(where, kw, exclude=()):
    """Raises TypeError naming where for keywords emission() doesn't take."""
    allowed = set(inspect.signature(emission).parameters) - {
        'atmosphere', 'opacity', 'r_star', 't_star'
    } - set(exclude)
    bad = sorted(set(kw) - allowed)
    if bad:
        raise TypeError(f'{where}() got unexpected keyword argument(s) '
                        f'{", ".join(map(repr, bad))} (it takes emission()\'s '
                        f'keywords: {", ".join(sorted(allowed))})')


def _check_phase(phase):
    """Checks an emission phase [deg] (a single number).

    Warns (once) about phases that look like a fraction of the orbit or
    radians.

    Raises:
        ValueError: If phase is not finite.
    """
    if not np.isfinite(phase):
        raise ValueError(f'phase must be finite [deg], not {phase!r}')
    if 0 < phase <= 1 or abs(phase - np.pi) < 1e-3:
        log.warn_once(
            _logger, 'phase=%g: emission phases are in degrees (180 = '
            'secondary eclipse, 0 = transit); is it a fraction of the orbit '
            'or in radians?', phase)


def _check_spectrum_inputs(r_star, t_star, r_planet, radius, phase,
                           orbital_distance, incident_frac):
    """Checks the arguments of an emission calculation.

    Impossible values raise; suspicious ones (likely unit mistakes) are
    logged as warnings, once each.

    Args:
        r_star: Stellar radius [m].
        t_star: Stellar temperature [K].
        r_planet: Radius of z = 0 [m].
        radius: Radius of the top of the atmosphere [m].
        phase: Orbital phase [deg].
        orbital_distance: Star-planet separation [m], or None.
        incident_frac: The incident-flux factor, (nlat, nlon).

    Raises:
        ValueError: If r_star, r_planet or t_star is not a finite positive
            number, the planet is not smaller than the star, the phase is
            not finite, orbital_distance is not finite or not larger than
            r_star, or incident_frac is not in [0, 1].
    """
    flux.check_star_and_planet(r_star, r_planet, radius)
    if not np.isfinite(t_star) or t_star <= 0:
        raise ValueError(f't_star must be a finite, positive temperature [K], '
                         f'not {t_star!r}')
    if t_star < 100.0:
        raise ValueError(f't_star={t_star!r} K is not a star\'s temperature: '
                         'is it in kK? (t_star is in kelvin)')
    if not PLAUSIBLE_T_STAR[0] <= t_star <= PLAUSIBLE_T_STAR[1]:
        log.warn_once(_logger,
                      't_star=%g K is outside %g-%g K: is it in kelvin?',
                      t_star, *PLAUSIBLE_T_STAR)
    _check_phase(phase)
    check_irradiation(r_star, orbital_distance, incident_frac)


def check_irradiation(r_star, orbital_distance, incident_frac):
    """Checks the arguments that set the starlight on the planet.

    Args:
        r_star: Stellar radius [m].
        orbital_distance: Star-planet separation [m], or None.
        incident_frac: The incident-flux factor, an array.

    Raises:
        ValueError: If orbital_distance is not finite or not larger than
            r_star, or incident_frac is not in [0, 1].
    """
    if orbital_distance is not None:
        if not np.isfinite(orbital_distance) or orbital_distance <= r_star:
            raise ValueError(
                f'orbital_distance={orbital_distance!r} m is not larger than '
                f'r_star={r_star:.4g} m: is it in metres? (1 AU = '
                '1.496e11 m)')
        if orbital_distance < PLAUSIBLE_ORBITAL_DISTANCE:
            log.warn_once(
                _logger, 'orbital_distance=%g m is below %g m; is it in '
                'metres? (1 AU = 1.496e11 m)', orbital_distance,
                PLAUSIBLE_ORBITAL_DISTANCE)
    if not np.all((incident_frac >= 0) & (incident_frac <= 1)):
        bad = incident_frac[~((incident_frac >= 0) & (incident_frac <= 1))]
        raise ValueError(f'incident_frac must be in [0, 1] (a fraction, not '
                         f'a percentage), not {bad.flat[0]!r}')


def _check_output(where, *arrays):
    """Raises if any of an emission result's arrays is not finite.

    Args:
        where: The function's name, for the message.
        *arrays: The result's arrays (fp_fs_ppm, fluxes, deltas, ...).

    Raises:
        ValueError: If any value is NaN or inf.
    """
    for x in arrays:
        bad = ~np.isfinite(np.asarray(x))
        if bad.any():
            raise ValueError(f'{where}: {bad.sum()} of {bad.size} values are '
                             f'not finite (NaN or inf): {_LIKELY_CAUSES}')


def _check_scalar_phase(phase):
    """Raises ValueError unless phase is a single number."""
    if np.ndim(phase) != 0:
        raise ValueError(
            f'phase must be a single number [deg], not an array of shape '
            f'{np.shape(phase)}; use phase_curve(..., phases=...) for several')


# ---------------------------------------------------------------- kernels
def _pair_lookup(temperature, pressure, opacity_temperatures,
                 opacity_pressures_log10):
    """Finds each cell's (T, P) bracket in the opacity table.

    Returns:
        (m, q, wt, wp, shift): the T and log P bracket indices, the
        interpolation weights, and the log10 kappa shift below the table's
        lowest pressure (opacity.lookup.low_pressure_log10_shift: kappa
        falls in proportion to P there), each with a trailing axis.
    """
    log_p = jnp.log10(pressure)
    m = opacity_lookup.bracket(opacity_temperatures, temperature)
    q = opacity_lookup.bracket(opacity_pressures_log10, log_p)
    wt = opacity_lookup.interp_weight(opacity_temperatures[m],
                                      opacity_temperatures[m + 1],
                                      temperature)[..., None]
    wp = opacity_lookup.interp_weight(opacity_pressures_log10[q],
                                      opacity_pressures_log10[q + 1],
                                      log_p)[..., None]
    shift = opacity_lookup.low_pressure_log10_shift(opacity_pressures_log10,
                                                    log_p)[..., None]
    return m, q, wt, wp, shift


_jit_pair_lookup = jax.jit(_pair_lookup)


def _block_kappa(start, n, br, opacity_log10_table):
    """Opacity at the table's wavelength nodes start..start+n-1.

    Each cell's four (T, P) corner rows are read once for the whole block.
    Identical to lookup_kappa at the nodes (P first, then T).

    Returns:
        kappa, shape (n, ...cells..., ntau).
    """
    m, q, wt, wp, shift = br
    # (nT, nP, n)
    seg = jax.lax.dynamic_slice_in_dim(opacity_log10_table, start, n, axis=2)
    c0 = seg[m, q] * (1 - wp) + seg[m, q + 1] * wp
    c1 = seg[m + 1, q] * (1 - wp) + seg[m + 1, q + 1] * wp
    return jnp.moveaxis(10.0**(c0 * (1 - wt) + c1 * wt + shift), -1, 0)


def scattering_solve(k_gas, cloud_sums, dl, temperature_solve, wl, phase,
                     incident_frac, mu_0, star, opts):
    """Solves columns of gas plus clouds with the full two-stream.

    Every cell's extinction is gas + clouds, and its single-scattering
    albedo and asymmetry are::

        w0 = sum_c kappa_c albedo_c / kappa_total
             (the gas absorbs; capped at two_stream.W0_MAX = 1 - 1e-6,
             where the two-stream formulas are singular)
        g0 = sum_c kappa_c albedo_c g_c / sum_c kappa_c albedo_c
             (opts.g0_weighting == 'scattering')
          or sum_c kappa_c g_c / kappa_total
             ('extinction': the C code's convention)

    Args:
        k_gas: (...cells...) gas extinction [1/m], in the solve's precision.
        cloud_sums: (k_ext, k_sca, g_sum), each (...cells...) [1/m]: the
            clouds' summed extinction, scattering and asymmetry-weighted
            scattering (clouds_lib.cell_optics).
        dl: Path length through each cell toward the observer [m].
        temperature_solve: (...cells...) temperatures [K] in the solve's
            precision.
        wl: Wavelength [m].
        phase: Orbital phase [deg].
        incident_frac: Factor the starlight is scaled by, per column.
        mu_0: Cosine of the star's zenith angle, per column.
        star: (stellar temperature [K], stellar radius [m], star-planet
            separation [m]).
        opts: The static Options (g0_weighting, reflected, delta_eddington).

    Returns:
        (thermal, reflected) intensity, each (...columns...).
    """
    k_ext, k_sca, g_sum = cloud_sums
    k_tot = k_gas + k_ext
    w0 = jnp.minimum(k_sca / jnp.where(k_tot > 0, k_tot, 1.0),
                    two_stream.W0_MAX)
    weight = k_sca if opts.g0_weighting == 'scattering' else k_tot
    g0 = g_sum / jnp.where(weight > 0, weight, 1.0)
    return two_stream.two_stream((k_tot * dl).astype(temperature_solve.dtype),
                                 w0,
                                 g0,
                                 temperature_solve,
                                 wl,
                                 phase,
                                 incident_frac,
                                 star[0],
                                 star[1],
                                 star[2],
                                 reflected=opts.reflected,
                                 mu_0=mu_0,
                                 delta_eddington=opts.delta_eddington)


@functools.partial(jax.jit, static_argnames=('opts',))
def _point_kernel(wls, temperature, temperature_solve, pressure, dl, tab, phase,
                  incident_frac, mu_0, stellar_temperature, r_star, orb_sep,
                  v_los, clouds, opts):
    """Solves one wavelength at a time, looking up opacity per cell.

    The opacity is looked up at each cell's own (Doppler-shifted)
    wavelength. With clouds, every cell's extinction is gas + clouds
    (scattering_solve).

    Args:
        temperature: The cells' temperatures for the opacity lookup.
        temperature_solve: The same in the solve's precision.
        clouds: None, or (fields, bins, albedo_scale, asymmetry_scale) on
            the cells plus per-wavelength tables (ext, albedo, asymmetry),
            each (nw, ncloud, nbin) -- mapped over with wls.

    Returns:
        (thermal, reflected) intensity, each (nw, ...cells...).
    """
    solve_dtype = temperature_solve.dtype
    otab = tab

    def gas_kappa(wl):
        shifted = wl if v_los is None else doppler_lib.doppler_shift_wavelength(
            wl, v_los)
        return opacity_lookup.lookup_kappa(*otab, temperature, pressure,
                                           shifted, opts.ln_uniform)

    if clouds is None:

        def step(wl):
            dtau = (gas_kappa(wl) * dl).astype(solve_dtype)
            if opts.full_solve:
                return two_stream.two_stream(dtau,
                                             0.0,
                                             0.0,
                                             temperature_solve,
                                             wl,
                                             phase,
                                             incident_frac,
                                             stellar_temperature,
                                             r_star,
                                             orb_sep,
                                             reflected=opts.reflected,
                                             mu_0=mu_0)
            th = two_stream.thermal_pure_absorption(dtau, temperature_solve,
                                                    constants.C / wl)
            return th, jnp.zeros_like(th)

        return jax.lax.map(step, wls, batch_size=opts.batch_size)

    (fields, bins, a_scale, g_scale), (ext_t, alb_t, g_t) = clouds

    def step(x):  # pylint: disable=function-redefined
        wl, ext, alb, g = x
        sums = clouds_lib.cell_optics(fields, bins, a_scale, g_scale, ext, alb,
                                      g, opts.g0_weighting)
        return scattering_solve(
            gas_kappa(wl).astype(solve_dtype), sums, dl, temperature_solve, wl,
            phase, incident_frac, mu_0, (stellar_temperature, r_star, orb_sep),
            opts)

    return jax.lax.map(step, (wls, ext_t, alb_t, g_t),
                       batch_size=opts.batch_size)


@functools.partial(jax.jit, static_argnames=('n', 'batch_size'))
def _block_kernel(start,
                  n,
                  temperature,
                  temperature_solve,
                  pressure,
                  dl,
                  tab,
                  batch_size=1):
    """Thermal intensity at the table's wavelengths start..start+n-1.

    No clouds, no Doppler. temperature is for the opacity lookup,
    temperature_solve, in the solve's precision, for the solve.

    Returns:
        Thermal intensity, (n, ...cells...).
    """
    br = _pair_lookup(temperature, pressure, tab[0], tab[1])
    return _block_intensity(start, n, br, temperature_solve, dl, tab,
                            batch_size)


def _block_intensity(start, n, br, temperature_solve, dl, tab, batch_size):
    """_block_kernel given the cells' (T, P) brackets (_pair_lookup)."""
    opacity_lambdas, opacity_log10_table = tab[2], tab[3]
    dtau = (_block_kappa(start, n, br, opacity_log10_table) * dl).astype(
        temperature_solve.dtype)
    wls = jax.lax.dynamic_slice_in_dim(opacity_lambdas, start, n)
    return thermal_intensity(dtau, wls, temperature_solve, batch_size)


def thermal_intensity(dtau, wls, temperature_solve, batch_size):
    """Thermal intensity of columns without scattering, per wavelength.

    Args:
        dtau: (n, ...cells..., ntau) layer optical depths in the solve's
            precision (top first), at the n wavelengths.
        wls: (n,) the wavelengths [m].
        temperature_solve: (...cells..., ntau) layer temperatures [K], in
            the solve's precision.
        batch_size: Wavelengths solved together (jax.lax.map's batch_size).

    Returns:
        Thermal intensity [W m^-2 Hz^-1 sr^-1], (n, ...cells...).
    """

    def per_wavelength(x):
        return two_stream.thermal_pure_absorption(x[0], temperature_solve,
                                                  constants.C / x[1])

    return jax.lax.map(per_wavelength, (dtau, wls), batch_size=batch_size)


@functools.partial(jax.jit, static_argnames=('n', 'batch_size'))
def _block_fluxes(starts, temperature, temperature_solve, pressure, dl, tab,
                  disc, n, batch_size=1):
    """Disc-summed thermal flux of every block, in one compiled program.

    As _block_kernel for each start, then visible_flux, on the device: only
    the fluxes come back. The (T, P) brackets are found once for all
    blocks.

    Args:
        starts: (nblock,) first wavelength index of each block.
        disc: _visible_disc(st).

    Returns:
        (nblock, n) thermal flux.
    """
    br = _pair_lookup(temperature, pressure, tab[0], tab[1])

    def one(start):
        return visible_flux(
            _block_intensity(start, n, br, temperature_solve, dl, tab,
                             batch_size), *disc)

    return jax.lax.map(one, starts)


@jax.jit
def _kernel_fluxes(temperature, temperature_solve, pressure, dl, tab, disc):
    """_block_fluxes over every wavelength with the GPU kernel
    (column_kernel): (nw,) thermal flux."""
    br = _pair_lookup(temperature, pressure, tab[0], tab[1])
    return visible_flux(
        column_kernel.intensities(br, dl, temperature_solve, tab), *disc)


# Calls whose columns column_cuda could not do (column_kernel did them),
# reported at 1, 10, 100, ...
_FALLBACKS = collections.Counter()


def _start_columns(temperature, temperature_solve, pressure, dl, tab, disc):
    """column_cuda.start of _kernel_fluxes' arguments."""
    return column_cuda.start(
        _jit_pair_lookup(temperature, pressure, tab[0], tab[1]), dl,
        temperature_solve, tab, *disc)


# Largest deviation from an ln-uniform grid [pixels] the kernel columns take
# with Doppler shifts. They shift by the grid's mean step, and the 'point'
# kernel by the wavelengths themselves: a grid 8e-3 pixel off moved a test
# disc's flux by 7e-5, so this keeps the difference near 1e-7, under the
# float32 rounding. (OpacityTable.to_ln_uniform grids are within 1e-11.)
KERNEL_LN_UNIFORM = 1e-5
# The kernel columns' Doppler padding is rounded up to a multiple of this
# [pixels], so that a change of winds seldom compiles a new program and
# pads a new table.
_KERNEL_PAD_STEP = 4
# The last padded table of _padded_table: (the table, its padding, the
# padded copy).
_PADDED_CACHE = {}


def _padded_table(table, pad):
    """The log10 kappa table with pad more pixels on each side, repeating
    its edge (as fast_transit.TableOpacity.pad), on the device. The last
    one is kept (see clear_model_cache), if MODEL_CACHE_SIZE > 0."""
    with _MODEL_CACHE_LOCK:
        hit = _PADDED_CACHE.get('last')
    if hit is not None and hit[0] is table and hit[1] == pad:
        return hit[2]
    padded = jnp.pad(table, ((0, 0), (0, 0), (pad, pad)), mode='edge')
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _PADDED_CACHE['last'] = (table, pad, padded)
    return padded


# What the last call's cloud tables hold, and their device copies for the
# scattering kernels (a documented cache): clouds.prepare returns the same
# tables for the same clouds, and reading 2e7 table values takes longer than
# the solve.
_CLOUD_TABLES = {}


def _same_tables(last, source):
    """Whether a cache entry is of these tables: the same arrays, which
    cannot have changed in place (clouds.prepare's are frozen)."""
    return last is not None and all(
        a is b and (clouds_lib.frozen(a) or not isinstance(a, np.ndarray))
        for a, b in zip(last[0], source))


def _table_facts(clouds):
    """Whether each cloud's albedo table has a positive value, and whether
    every extinction table is gray: ([ncloud] bool, bool)."""
    source = (clouds.ext, clouds.albedo)
    last = _CLOUD_TABLES.get('facts')
    if not _same_tables(last, source):
        ext = np.asarray(clouds.ext)
        bright = [bool(np.any(np.asarray(a) > 0)) for a in clouds.albedo]
        last = (source, (bright, not np.any(ext != ext[..., :1])))
        _CLOUD_TABLES['facts'] = last
    return last[1]


def _scatter_tables(clouds):
    """scatter_cuda.cloud_tables of a CloudArrays' tables, on the device."""
    source = (clouds.ext, clouds.albedo, clouds.asymmetry)
    last = _CLOUD_TABLES.get('device')
    if not _same_tables(last, source):
        last = (source, scatter_cuda.cloud_tables(*source))
        _CLOUD_TABLES['device'] = last
    return last[1]


def _gray_absorbers(clouds, dl):
    """Sums the clouds' extinction per cell, if they are gray absorbers.

    Args:
        clouds: A Setup's CloudArrays.
        dl: The cells' path lengths [m] (read from the device only for
            gray absorbers).

    Returns:
        (nlat, ncol, ntau) float32 kappa [1/m], or None if a cloud scatters
        or its extinction changes with wavelength (such clouds need the
        scattering solve), or float32 cannot hold the kappa or the kappa
        times the longest path (inf x a path length of 0 would be NaN in
        the kernels).
    """
    ext = np.asarray(clouds.ext)
    bright, gray = _table_facts(clouds)
    scatters = [
        b and np.any(np.asarray(scale) > 0)
        for b, scale in zip(bright, clouds.albedo_scale)
    ]
    if any(scatters) or not gray:
        return None
    cloud = np.arange(ext.shape[0]).reshape(-1, 1, 1, 1)
    kappa = (np.asarray(clouds.fields) *
             ext[cloud, np.asarray(clouds.bins), 0]).sum(0)
    longest = max(_device_scalar('longest path', dl, jnp.max), 1.0)
    if not kappa.max() * longest < np.finfo(np.float32).max:
        return None
    return kappa.astype(np.float32)


@functools.partial(jax.jit,
                   static_argnames=('dlnlam', 'pad', 'max_table_rows'))
def _ffi_fluxes(temperature, pressure, dl, tab, disc, gray, v_los, dlnlam, *,
                pad, max_table_rows):
    """The disc's thermal flux at every wavelength by column_cuda.flux_ffi.

    Args:
        temperature: (nlat, ncol, ntau) float32 cell temperatures [K].
        pressure: The cells' pressures [Pa].
        dl: The cells' path lengths toward the observer [m].
        tab: The opacity table (Setup.tab); with v_los its log10 kappa is
            padded by pad pixels on each side (_padded_table).
        disc: _visible_disc(st).
        gray: None, or the cells' gray kappa [1/m] (_gray_absorbers).
        v_los: None, or the cells' line-of-sight speeds [m/s].
        dlnlam: The wavelength grid's ln-uniform step, a float (read with
            v_los).
        pad: The table's padding [pixels], 0 without v_los.
        max_table_rows: column_cuda.row_limit of the table.

    Returns:
        (nw,) float64 thermal flux [W m^-2 Hz^-1]; NaN at every wavelength
        if the cells use more than max_table_rows table rows.
    """
    shift = None
    if v_los is not None:
        # Each cell reads the table at its own shift, linearly in wavelength
        # between two pixels, as lookup_kappa does at the shifted wavelength.
        pixel, fraction = doppler_lib.split_shift(
            doppler_lib.pixel_shift(v_los, dlnlam))
        shift = (pixel, doppler_lib.wavelength_weight(fraction, dlnlam), pad)
    return column_cuda.flux_ffi(
        _pair_lookup(temperature, pressure, tab[0], tab[1]), dl, temperature,
        tab, *disc, max_table_rows=max_table_rows, gray=gray, shift=shift)


@dataclasses.dataclass(frozen=True, eq=False)
class _KernelLaunch:
    """_ffi_fluxes' arguments after the temperature: a new temperature
    leaves them unchanged, so an EmissionModel starts its next call's
    columns with them (_Early).

    Attributes:
        pressure, dl, tab, disc, gray, v_los: As _ffi_fluxes takes them
            (gray on the host, as _gray_absorbers returns it).
        dlnlam, pad, rows: Its dlnlam, pad and max_table_rows.
    """
    pressure: jnp.ndarray
    dl: jnp.ndarray
    tab: list
    disc: tuple
    gray: np.ndarray
    v_los: jnp.ndarray
    dlnlam: float
    pad: int
    rows: int

    def start(self, temperature):
        """Launches the columns at (nlat, ncol, ntau) float32 temperatures
        [K]: _ffi_fluxes' result, not waited for."""
        return _ffi_fluxes(temperature, self.pressure, self.dl, self.tab,
                           self.disc, self.gray, self.v_los, self.dlnlam,
                           pad=self.pad, max_table_rows=self.rows)

    def same_gas(self, other):
        """Whether other reads the same table at the same shifts (the
        cached objects: _padded_table, _line_of_sight)."""
        return (self.tab[3] is other.tab[3] and self.v_los is other.v_los and
                (self.dlnlam, self.pad, self.rows) == (other.dlnlam,
                                                       other.pad, other.rows))

    @property
    def has_clouds(self):
        """Whether the launch has clouds, which a temperature can change."""
        return self.gray is not None

    def same_clouds(self, other):
        """Whether other has the same gray kappa, bit for bit."""
        if self.gray is None or other.gray is None:
            return self.gray is other.gray
        return self.gray.tobytes() == other.gray.tobytes()


class _Launched:
    """Device arrays not waited for, as a column_cuda.Pending: result()
    waits for them and returns them on the host (an array, or a tuple of
    arrays and Nones)."""

    def __init__(self, arrays):
        self._arrays = arrays

    def result(self):
        if isinstance(self._arrays, tuple):
            return tuple(None if a is None else np.asarray(a)
                         for a in self._arrays)
        return np.asarray(self._arrays)


def _kernel_table(st):
    """The opacity table the column kernels read for a Setup.

    Returns:
        (tab, pad, dlnlam): st.tab, 0 and 0.0 without Doppler shifts; with
        them the table padded by pad pixels on each side (_padded_table)
        and the grid's ln-uniform step. None, with a warning, if the grid is
        more than KERNEL_LN_UNIFORM from ln-uniform with Doppler shifts.
    """
    if st.v_los is None:
        return st.tab, 0, 0.0
    deviation = fast_transit.ln_uniform_deviation(st.wl)
    if deviation > KERNEL_LN_UNIFORM:
        log.warn_once(
            _logger,
            'the wavelength grid is %.2g pixels from ln-uniform, over the %g '
            'the Doppler column kernels take: the columns run on the slower '
            '\'point\' kernel (OpacityTable.to_ln_uniform gives an exact '
            'grid)',
            deviation,
            KERNEL_LN_UNIFORM,
            key='column_cuda.flux_ffi ln-uniform')
        return None
    dlnlam = float(np.log(st.wl[-1] / st.wl[0]) / (st.wl.size - 1))
    fastest = _device_scalar('fastest wind', st.v_los,
                             lambda v: jnp.abs(v).max())
    pad = fast_transit.doppler_pad(fastest, dlnlam)
    pad = -(-pad // _KERNEL_PAD_STEP) * _KERNEL_PAD_STEP
    return [*st.tab[:3], _padded_table(st.tab[3], pad)], pad, dlnlam


def _kernel_columns(st, dl):
    """Solves the disc's columns with the CUDA kernels' gray and Doppler
    features: columns with Doppler shifts, or with clouds that are gray
    absorbers (an opaque deck with albedo 0).

    Without scattering the column solve is thermal_pure_absorption, which
    is what the kernels compute in float32 (the 'point' kernel solves such
    clouds in float64 with the two-stream formulas: the same intensity to
    rounding, and no reflected light).

    Args:
        st: A Setup with v_los or clouds.
        dl: The cells' path lengths [m].

    Returns:
        (nw,) thermal flux, or None if the kernels cannot do these columns
        (then the 'point' kernel does): the full solve was asked for, a
        cloud scatters, is not gray or is beyond float32, the table is not
        float32 on a GPU; or, warned about, the grid is more than
        KERNEL_LN_UNIFORM from ln-uniform with Doppler; or, counted in
        _FALLBACKS and warned about, the table rows do not fit a block's
        shared memory or the kernels' launcher cannot be built (rt/_ffi).
    """
    if st.opts.full_solve or not column_cuda.supported(st.T, st.tab[3]):
        return None
    gray = None
    if st.clouds is not None:
        gray = _gray_absorbers(st.clouds, dl)
        if gray is None:
            return None
    shifted = _kernel_table(st)
    if shifted is None:
        return None
    tab, pad, dlnlam = shifted
    try:
        rows = column_cuda.row_limit(tab[3], pad)
        launch = _KernelLaunch(st.P, dl, tab, _visible_disc(st), gray,
                               st.v_los, dlnlam, pad, rows)
        started = None if st.early is None else st.early.columns(
            st, dl, launch)
        if started is None:
            started = _Launched(launch.start(st.T))
        thermal = started.result()
        if not np.all(np.isnan(thermal)):
            return thermal
        reason = (f'the columns use more than the {rows} table rows a '
                  f'block\'s shared memory holds with {pad} pixels of Doppler '
                  'padding (or every flux is NaN)')
    except (column_cuda.Unsupported, _ffi.FFIError) as err:
        reason = str(err)
    _FALLBACKS['column_cuda.flux_ffi'] += 1
    n_calls = _FALLBACKS['column_cuda.flux_ffi']
    log.warn_once(_logger,
                  '%s; the columns ran on a slower path instead, %d calls '
                  'so far',
                  reason,
                  n_calls,
                  key=('column_cuda.flux_ffi', log.magnitude(n_calls, 10.0)))
    return None


@functools.partial(jax.jit,
                   static_argnames=('dlnlam', 'pad', 'max_table_rows', 'nbin',
                                    'opts'))
def _scatter_fluxes(temperature, pressure, dl, tab, disc, clouds, optics,
                    starlight, v_los, dlnlam, *, pad, max_table_rows, nbin,
                    opts):
    """The disc's thermal and reflected light at every wavelength by
    scatter_cuda.flux_ffi.

    Args:
        temperature, pressure, dl, tab, disc, v_los, dlnlam, pad,
            max_table_rows: As _ffi_fluxes takes them.
        clouds: (fields, bins, albedo_scale, asymmetry_scale) of the
            Setup's CloudArrays.
        optics, nbin: Its scatter_cuda.CloudTables.
        starlight: None, or the columns' (mu_0, incident_frac).
        opts: The static Options (g0_weighting, delta_eddington).

    Returns:
        scatter_cuda.flux_ffi's (thermal, reflected over B_star (r_star /
        orb_sep)^2 or None).
    """
    shift = None
    if v_los is not None:
        pixel, fraction = doppler_lib.split_shift(
            doppler_lib.pixel_shift(v_los, dlnlam))
        shift = (pixel, doppler_lib.wavelength_weight(fraction, dlnlam), pad)
    return scatter_cuda.flux_ffi(
        _pair_lookup(temperature, pressure, tab[0], tab[1]), dl, temperature,
        tab, *disc, clouds, scatter_cuda.CloudTables(optics, nbin),
        max_table_rows=max_table_rows, shift=shift, starlight=starlight,
        delta_eddington=opts.delta_eddington, g0_weighting=opts.g0_weighting)


@dataclasses.dataclass(frozen=True, eq=False)
class _ScatterLaunch:
    """_scatter_fluxes' arguments after the temperature, as _KernelLaunch.

    Attributes:
        pressure, dl, tab, disc, optics, nbin, starlight, v_los, dlnlam,
            pad, rows, opts: As _scatter_fluxes takes them (rows is its
            max_table_rows).
        cells: The CloudArrays' (fields, bins, albedo_scale,
            asymmetry_scale), on the host.
    """
    pressure: jnp.ndarray
    dl: jnp.ndarray
    tab: list
    disc: tuple
    cells: tuple
    optics: jnp.ndarray
    nbin: int
    starlight: tuple
    v_los: jnp.ndarray
    dlnlam: float
    pad: int
    rows: int
    opts: Options
    has_clouds = True

    @functools.cached_property
    def clouds(self):
        """cells on the device, copied at the first start: a launch that
        is only compared with the started one copies nothing."""
        return tuple(jnp.asarray(x) for x in self.cells)

    def start(self, temperature):
        """Launches the columns at (nlat, ncol, ntau) float32 temperatures
        [K]: _scatter_fluxes' result, not waited for."""
        return _scatter_fluxes(temperature,
                               self.pressure,
                               self.dl,
                               self.tab,
                               self.disc,
                               self.clouds,
                               self.optics,
                               self.starlight,
                               self.v_los,
                               self.dlnlam,
                               pad=self.pad,
                               max_table_rows=self.rows,
                               nbin=self.nbin,
                               opts=self.opts)

    def same_gas(self, other):
        """Whether other reads the same tables at the same shifts under
        the same star (the cached objects), with the same options."""
        if (self.starlight is None) != (other.starlight is None):
            return False
        star = self.starlight is None or all(
            np.array_equal(a, b)
            for a, b in zip(self.starlight, other.starlight))
        return (star and self.tab[3] is other.tab[3] and
                self.v_los is other.v_los and self.optics is other.optics and
                (self.dlnlam, self.pad, self.rows, self.nbin,
                 self.opts) == (other.dlnlam, other.pad, other.rows,
                                other.nbin, other.opts))

    def same_clouds(self, other):
        """Whether other's clouds on the cells are bitwise the same."""
        return _same_bytes(self.cells, other.cells)


def _scatter_columns(st, dl):
    """Solves the disc's columns with clouds that scatter, or whose
    extinction changes with wavelength, with the float32 CUDA kernels
    (scatter_cuda): two_stream's equations as one sweep up each column.

    Args:
        st: A Setup with clouds.
        dl: The cells' path lengths [m].

    Returns:
        ((nw,) thermal flux, (nw,) reflected flux), or None if the kernels
        cannot do these columns (then the 'point' kernel does, in float64):
        the full solve was asked for, a cloud's extinction is beyond
        float32, the table is not float32 on a GPU; or, warned about, the
        grid is not ln-uniform with Doppler (_kernel_table); or, counted in
        _FALLBACKS and warned about, the table rows do not fit a block's
        shared memory or the kernels' launcher cannot be built (rt/_ffi).
    """
    ca = st.clouds
    if (ca is None or st.opts.full_solve or
            not column_cuda.supported(st.T, st.tab[3])):
        return None
    # (inf x a path length of 0 would be NaN in the kernels.)
    longest = max(_device_scalar('longest path', dl, jnp.max), 1.0)
    if not (np.max(ca.fields) * ca.ext_peak * longest < np.finfo(
            np.float32).max):
        return None
    shifted = _kernel_table(st)
    if shifted is None:
        return None
    tab, pad, dlnlam = shifted
    try:
        rows = scatter_cuda.row_limit(tab[3], pad)
        tables = _scatter_tables(ca)
        starlight = None
        if st.opts.reflected:
            starlight = (jnp.asarray(st.mu_0), jnp.asarray(st.incident_frac))
        cells = tuple(
            np.asarray(x)
            for x in (ca.fields, ca.bins, ca.albedo_scale, ca.asymmetry_scale))
        launch = _ScatterLaunch(st.P, dl, tab, _visible_disc(st), cells,
                                tables.optics, tables.nbin, starlight,
                                st.v_los, dlnlam, pad, rows, st.opts)
        started = None if st.early is None else st.early.columns(
            st, dl, launch)
        if started is None:
            started = _Launched(launch.start(st.T))
        thermal, star = started.result()
        if not np.all(np.isnan(thermal)):
            if star is None:
                return thermal, np.zeros(st.wl.size)
            # The incident flux factor two_stream forms: B_star (r_star /
            # orb_sep)^2, in float64.
            b_star = np.asarray(
                two_stream.planck_nu(constants.C / np.asarray(st.wl, float),
                                     jnp.asarray(st.t_star, jnp.float64)))
            return thermal, star * b_star * (st.r_star / st.orb_sep)**2
        reason = (f'the columns use more than the {rows} table rows a '
                  f'block\'s shared memory holds with {pad} pixels of Doppler '
                  'padding (or every flux is NaN)')
    except (column_cuda.Unsupported, _ffi.FFIError) as err:
        reason = str(err)
    _FALLBACKS['scatter_cuda.flux_ffi'] += 1
    n_calls = _FALLBACKS['scatter_cuda.flux_ffi']
    log.warn_once(_logger,
                  '%s; the cloudy columns ran on the slower float64 path '
                  'instead, %d calls so far',
                  reason,
                  n_calls,
                  key=('scatter_cuda.flux_ffi', log.magnitude(n_calls, 10.0)))
    return None


def _same_arguments(a, b):
    """Whether two _r_emit arguments are the same: the same objects, equal
    strings or numbers, or lists, tuples and dicts of those."""
    if isinstance(a, dict):
        return (type(b) is dict and a.keys() == b.keys() and
                all(_same_arguments(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return (type(a) is type(b) and len(a) == len(b) and
                all(map(_same_arguments, a, b)))
    if a is b:
        return True
    plain = (str, bool, int, float, types.NoneType)
    return isinstance(a, plain) and type(a) is type(b) and a == b


class _Early:
    """An EmissionModel call's GPU work, started before its setup.

    The GPU then runs while the host validates and prepares the rest. Both
    parts reuse what the last call's setup used:

    - the limb: _r_emit with the last call's arguments, on a thread (it
      mostly waits for the GPU). setup takes the result only if it would
      call _r_emit with the same atmosphere and arguments (_same_arguments),
      and leaves the wait for it to the end of the call (Setup.finish): the
      host's part of the columns' solve runs while the limb's kernels do.
    - the columns: the new T sampled with the last call's ray sampler,
      launched with its T-independent arrays. _solve takes the launch only
      if its Setup has those same arrays (the same objects: the grid cache
      returns them) and bitwise the same sampled T. Columns with Doppler
      shifts or clouds (_kernel_columns, _scatter_columns) start the same
      way, and are taken only if the winds' speeds are the cached ones and
      the clouds' arrays on the cells are bitwise the last call's. Once a
      new temperature has changed those, such columns no longer start
      early.

    A temperature that is not finite and positive starts nothing: setup
    then refuses it. Work that is not taken is waited for and dropped (with
    any error of the limb's: setup then runs _r_emit itself). No Setup is
    kept: a Setup refers to its _Early, and the cycle would hold the
    device arrays of a dropped model until a full garbage collection.
    """

    def __init__(self):
        # The last call's Setup arrays the columns use (see columns()).
        self._last = None
        # Its _r_emit arguments after the atmosphere: (positional, keyword).
        self._limb_arguments = None
        self._limb = None  # (atmosphere, arguments, Future)
        # (column_cuda.Pending or _Launched, the temperatures on the device
        # it was started with)
        self._columns = None
        # Whether a temperature changed the clouds' arrays.
        self._clouds_follow_temperature = False
        # (ray sampler, temperature, its samples, {dtype: samples on the
        # device}) of the last start, for setup (sample(), on_device()).
        self._sampled = None

    def start(self, atmosphere):
        """Starts the limb and the columns of atmosphere, a copy of the
        last call's with a new temperature (nlat, nlon, nz) [K]."""
        self._drop()
        temperature = atmosphere.temperature
        if not np.all(np.isfinite(temperature) & (temperature > 0)):
            return
        if self._limb_arguments is not None:
            arguments, keywords = self._limb_arguments
            future = concurrent.futures.Future()
            # (The caller's log settings are context variables.)
            context = contextvars.copy_context()

            def run():
                try:
                    future.set_result(
                        context.run(_r_emit, atmosphere, *arguments,
                                    **keywords))
                except BaseException as err:  # pylint: disable=broad-except
                    future.set_exception(err)

            threading.Thread(target=run, daemon=True).start()
            self._limb = (atmosphere, self._limb_arguments, future)
        if self._last is None:
            return
        last = self._last
        cells = last['ray'](temperature)
        t_solve = jnp.asarray(cells, last['t_solve_dtype'])
        t_lookup = t_solve
        if np.dtype(last['dtype']) != np.dtype(last['t_solve_dtype']):
            t_lookup = jnp.asarray(cells, last['dtype'])
        self._sampled = (last['ray'], temperature, cells, {
            np.dtype(last['t_solve_dtype']): t_solve,
            np.dtype(last['dtype']): t_lookup
        })
        launch = last['launch']
        try:
            if launch is None:
                started = (_start_columns(t_lookup, t_solve, last['P'],
                                          last['dl'], last['tab'],
                                          last['disc']), t_solve)
            elif not (launch.has_clouds and self._clouds_follow_temperature):
                started = (_Launched(launch.start(t_lookup)), t_lookup)
            else:
                return
        except (column_cuda.Unsupported, _ffi.FFIError):
            return  # _solve launches again, falls back and counts it
        self._columns = started

    def sample(self, ray, temperature):
        """ray(temperature): start()'s samples if it sampled that."""
        s = self._sampled
        if s is not None and s[0] is ray and s[1] is temperature:
            return s[2]
        return ray(temperature)

    def on_device(self, cells, dtype):
        """jnp.asarray(cells, dtype): start()'s copy if cells are its
        samples."""
        s = self._sampled
        if s is not None and s[2] is cells and np.dtype(dtype) in s[3]:
            return s[3][np.dtype(dtype)]
        return jnp.asarray(cells, dtype)

    def r_emit(self, atmosphere, *arguments, **keywords):
        """A function that returns _r_emit(atmosphere, *arguments,
        **keywords): it waits for the started one if it is that."""
        # (The started one stays here for _drop: a call that fails before
        # it waits for the function's result leaves it running.)
        started = self._limb
        self._limb_arguments = (arguments, keywords)
        if started is not None:
            same = (started[0] is atmosphere and _same_arguments(
                started[1], self._limb_arguments))
            if same:
                return started[2].result
            concurrent.futures.wait([started[2]])
        result = _r_emit(atmosphere, *arguments, **keywords)
        return lambda: result

    def columns(self, st, dl, launch=None):
        """The started columns if they are st's with path lengths dl, else
        None; keeps st's arrays for the next start.

        Args:
            st: The call's Setup.
            dl: The cells' path lengths [m].
            launch: None for clear columns (column_cuda.start), or
                _kernel_columns' _KernelLaunch or _scatter_columns'
                _ScatterLaunch of st.

        Returns:
            None, or what was started: a column_cuda.Pending, or with
            launch a _Launched.
        """
        started, last = self._columns, self._last
        self._columns = None
        if (started is None and launch is not None and launch.has_clouds and
                self._clouds_follow_temperature):
            # start() starts no such columns: nothing to take or to keep.
            return None
        objects = ('P', 'dl', 'tab', 'weight', 'vis', 'ray')
        values = ('nvis', 'solid', 'dtype')
        # (The same object first: solid is a device scalar, and comparing
        # it by value waits for the kernels running on the device.)
        same = (last is not None and
                all(getattr(st, k) is last[k] for k in objects) and
                all(
                    getattr(st, k) is last[k] or getattr(st, k) == last[k]
                    for k in values) and
                st.T_solve.dtype == last['t_solve_dtype'])
        if same and launch is None:
            same = last['launch'] is None
        elif same:
            same = (type(last['launch']) is type(launch) and
                    launch.same_gas(last['launch']))
            if same and not launch.same_clouds(last['launch']):
                # (Clouds that follow the temperature would start columns
                # at every call that no call could take.)
                same = False
                self._clouds_follow_temperature = True
        if not same:
            self._last = {k: getattr(st, k) for k in objects + values}
            self._last.update(t_solve_dtype=st.T_solve.dtype,
                              disc=_visible_disc(st),
                              launch=launch)
        if started is None:
            return None
        temperature = st.T_solve if launch is None else st.T
        if (not same or dl is not st.dl or
            (started[1] is not temperature and
             not bool(jnp.array_equal(started[1], temperature)))):
            started[0].result()  # the kernels read its inputs till done
            return None
        return started[0]

    def _drop(self):
        """Waits for and drops the last call's limb, and its columns if
        they were not taken (a call that failed after start())."""
        limb, columns = self._limb, self._columns
        self._limb = self._columns = self._sampled = None
        if limb is not None:
            concurrent.futures.wait([limb[2]])
        if columns is not None:
            columns[0].result()


# The last grid's _visible_disc, with the weights and columns it is of: its
# copies to the device wait for the kernels running there.
_DISC_CACHE = {}


def _visible_disc(st):
    """The disc-sum arguments of visible_flux for a Setup's columns: each
    visible column's (nlat, ncol) weights, whether it is a real column (not
    padding), and the sum of the weights (cached for the last grid's)."""
    with _MODEL_CACHE_LOCK:
        hit = _DISC_CACHE.get('last')
    if (hit is not None and hit[0] is st.weight and hit[1] is st.vis and
            hit[2] == (st.nvis, st.solid)):
        return hit[3]
    real = np.arange(len(st.vis)) < st.nvis
    disc = (jnp.asarray(np.asarray(st.weight)[:, st.vis]), jnp.asarray(real),
            st.solid)
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _DISC_CACHE['last'] = (st.weight, st.vis, (st.nvis, st.solid),
                                   disc)
    return disc


@jax.jit
def visible_flux(intensity, weight, real, solid):
    """flux.disc_flux of the visible columns' intensities.

    Every disc sum of a flux on the XLA paths goes through here (emission's
    blocks, the shared phase curve's, _disc_sums), so they agree to the
    bit; column_cuda sums in its own fixed order.

    Args:
        intensity: (n, nlat, ncol) intensities of the visible columns.
        weight, real, solid: _visible_disc(st).

    Returns:
        (n,) float64 flux.
    """
    # (The padding columns repeat a real one: dropped, as the scatter onto
    # the full grid dropped them, NaN or not.)
    intensity = jnp.where(real, intensity.astype(jnp.float64), 0.0)
    return flux.disc_flux(intensity, jnp.where(real, weight, 0.0), solid)


@functools.partial(jax.jit, static_argnames=('n', 'batch_size'))
def _phases_kernel(start,
                   n,
                   temperature,
                   temperature_solve,
                   pressure,
                   dl_q,
                   cols_q,
                   tab,
                   batch_size=1):
    """Thermal intensity for several phases at once.

    The opacity and the interface Planck functions, which don't depend on
    phase, are computed once for every column; then each phase's visible
    columns are solved.

    Args:
        temperature: (nlat, nlon, ntau) temperatures for the opacity lookup.
        temperature_solve: The same in the solve's precision.
        dl_q: (nphase, nlat, V, ntau) each phase's path lengths.
        cols_q: (nphase, V) each phase's visible columns.

    Returns:
        Thermal intensity, (n, nphase, nlat, V).
    """
    (opacity_temperatures, opacity_pressures_log10, opacity_lambdas,
     opacity_log10_table) = tab
    br = _pair_lookup(temperature, pressure, opacity_temperatures,
                      opacity_pressures_log10)
    # (n, nlat, nlon, ntau)
    kappa = _block_kappa(start, n, br, opacity_log10_table)
    wls = jax.lax.dynamic_slice_in_dim(opacity_lambdas, start, n)
    t_iface = two_stream.interface_temperatures(temperature_solve)

    def per_wavelength(x):
        kap, wl = x
        nu = constants.C / wl
        b0 = two_stream.planck_nu(nu, t_iface)

        def per_phase(y):
            dl, cols = y
            dtau = (kap[:, cols] * dl).astype(temperature_solve.dtype)
            return two_stream.thermal_pure_absorption(dtau,
                                                      temperature_solve[:,
                                                                        cols],
                                                      nu,
                                                      b0=b0[:, cols])

        return jax.lax.map(per_phase, (dl_q, cols_q))

    return jax.lax.map(per_wavelength, (kappa, wls), batch_size=batch_size)


# ---------------------------------------------------- driving the kernels
def choose_kernel(st, idx):
    """Chooses the kernel for solve (see docs/gpu.rst).

    Args:
        st: A Setup.
        idx: Indices of the wavelengths to solve.

    Returns:
        'block' or 'point'.
    """
    whole_table = np.array_equal(idx, np.arange(st.wl.size))
    if (st.clouds is None and st.v_los is None and not st.opts.full_solve and
            whole_table):
        return 'block'
    return 'point'


def _cloud_args(c, sl):
    """The cloud arguments of _point_kernel for the wavelengths sl."""
    return ((jnp.asarray(c.fields, jnp.float64), jnp.asarray(c.bins),
             jnp.asarray(c.albedo_scale), jnp.asarray(c.asymmetry_scale)),
            tuple(
                jnp.asarray(np.moveaxis(t[:, :, sl], -1, 0))
                for t in (c.ext, c.albedo, c.asymmetry)))


def _disc_sums(st, intensity, by):
    """Disc sums of one chunk of visible-column intensities.

    Args:
        st: A Setup.
        intensity: (n, nlat, ncol >= len(st.vis)) intensities; the padding
            columns (past st.nvis) are dropped.
        by: None, 'lat', 'lon' or 'column'.

    Returns:
        (total, groups): the (n,) flux and, with by, each latitude row's or
        longitude column's share of it, (n, nlat) or (n, nlon) (None
        without by; the shares sum to total, to rounding); with 'column',
        every column's intensity, (n, nlat, nlon), 0 behind the limb.
    """
    # (A shared phase curve pads every phase to its widest phase's ncol.)
    total = np.asarray(
        visible_flux(intensity[..., :len(st.vis)], *_visible_disc(st)))
    if by is None:
        return total, None
    full = np.zeros(intensity.shape[:-1] + (st.nlon,), intensity.dtype)
    full[..., st.vis[:st.nvis]] = intensity[..., :st.nvis]
    if by == 'column':
        return total, full
    weighted = full * np.asarray(st.weight) * (np.pi / st.solid)
    return total, weighted.sum(axis=-1 if by == 'lat' else -2)


# size-limit-ok: complexity 17: one dispatch over the solve kernels
def _solve(st, idx, dl=None, batch=500, progress=None, by=None):
    """solve(), optionally also returning each group's share of the flux.

    Args:
        st: A Setup.
        idx: Indices into st.wl of the wavelengths to solve.
        dl: Path lengths (see solve).
        batch: Wavelengths per compiled call ('point' kernel).
        progress: A tqdm bar to update, or None.
        by: None, or 'lat' / 'lon' for the per-group shares.

    Returns:
        (thermal, reflected, thermal_groups, reflected_groups): the
        (len(idx),) fluxes, and with by the (ngroup, len(idx)) shares of
        each (None without by).
    """
    checks.check_positive_int('batch', batch)
    dl = st.dl if dl is None else dl
    idx = np.asarray(idx)
    nw = st.wl.size
    # Reflected light only comes from the full solve with a star.
    want_reflected = st.opts.reflected and (st.clouds is not None or
                                            st.opts.full_solve)
    out = {'th': [], 'rf': [], 'gth': [], 'grf': []}

    def add(th, rf, n):
        total, groups = _disc_sums(st, th, by)
        out['th'].append(total)
        out['gth'].append(groups)
        if want_reflected:
            total, groups = _disc_sums(st, rf, by)
        else:
            total = np.zeros(n)
            groups = None if groups is None else np.zeros_like(groups)
        out['rf'].append(total)
        out['grf'].append(groups)
        if progress is not None:
            progress.update(n)

    kernel = choose_kernel(st, idx)
    if (kernel == 'point' and by is None and
            np.array_equal(idx, np.arange(nw))):
        thermal = _kernel_columns(st, dl)
        if thermal is not None:
            if progress is not None:
                progress.update(nw)
            return thermal, np.zeros(nw), None, None
        fluxes = _scatter_columns(st, dl)
        if fluxes is not None:
            if progress is not None:
                progress.update(nw)
            return fluxes[0], fluxes[1], None, None
    if kernel == 'block':
        n = min(BLOCK, nw)
        # Fixed-size blocks: the last one ends at the table's end.
        starts = np.arange(0, nw, n)
        s0s = np.minimum(starts, nw - n)
        thermal = None
        if by is None and column_cuda.supported(st.T_solve, st.tab[3]):
            pending = None if st.early is None else st.early.columns(st, dl)
            try:
                if pending is None:
                    pending = _start_columns(st.T, st.T_solve, st.P, dl,
                                             st.tab, _visible_disc(st))
                thermal = pending.result()
            except column_cuda.Unsupported as err:
                _FALLBACKS['column_cuda'] += 1
                n_calls = _FALLBACKS['column_cuda']
                log.warn_once(_logger,
                              '%s; the columns ran on a slower path instead '
                              '(same results to float32 rounding), '
                              '%d calls so far',
                              err,
                              n_calls,
                              key=('column_cuda.Unsupported',
                                   log.magnitude(n_calls, 10.0)))
        if thermal is None and by is None and column_kernel.supported(
                st.T_solve, st.tab[3]):
            thermal = np.asarray(
                _kernel_fluxes(st.T, st.T_solve, st.P, dl, st.tab,
                               _visible_disc(st)))
        if thermal is not None:
            if progress is not None:
                progress.update(nw)
            return thermal, np.zeros(nw), None, None
        if by is None:
            fluxes = np.asarray(
                _block_fluxes(jnp.asarray(s0s),
                              st.T,
                              st.T_solve,
                              st.P,
                              dl,
                              st.tab,
                              _visible_disc(st),
                              n=n,
                              batch_size=st.opts.batch_size))
            thermal = np.concatenate(
                [f[start - s0:] for f, start, s0 in zip(fluxes, starts, s0s)])
            if progress is not None:
                progress.update(nw)
            return thermal, np.zeros(nw), None, None
        for start, s0 in zip(starts, s0s):
            th = np.asarray(
                _block_kernel(s0,
                              n,
                              st.T,
                              st.T_solve,
                              st.P,
                              dl,
                              st.tab,
                              batch_size=st.opts.batch_size))[start - s0:]
            add(th, None, th.shape[0])
    else:
        # Every call gets the same number of wavelengths (one compile): the
        # last chunk is padded by repeating its last wavelength, and the
        # padding's results are dropped.
        size = min(batch, idx.size)
        for start in range(0, idx.size, size):
            sl = idx[start:start + size]
            n = sl.size
            sl = np.concatenate([sl, np.repeat(sl[-1:], size - n)])
            clouds = None if st.clouds is None else _cloud_args(st.clouds, sl)
            th, rf = _point_kernel(jnp.asarray(st.wl[sl],
                                               st.dtype), st.T, st.T_solve,
                                   st.P, dl, st.tab, st.phase, st.incident_frac,
                                   st.mu_0, st.t_star, st.r_star, st.orb_sep,
                                   st.v_los, clouds, st.opts)
            add(np.asarray(th)[:n], np.asarray(rf)[:n], n)
    thermal = np.concatenate(out['th'])
    reflected = np.concatenate(out['rf'])
    if by is None:
        return thermal, reflected, None, None
    if by == 'column':
        # (n, nlat, nlon) each.
        return (thermal, reflected, np.concatenate(out['gth']),
                np.concatenate(out['grf']))
    return (thermal, reflected, np.concatenate(out['gth']).T,
            np.concatenate(out['grf']).T)


def solve(st, idx, dl=None, batch=500, progress=None):
    """Disc-integrated (thermal, reflected) planet flux.

    The disc sum is done per chunk of wavelengths, so only the (len(idx),)
    fluxes are kept, never every column's intensity at every wavelength.

    Args:
        st: A Setup.
        idx: Indices into st.wl of the wavelengths to solve.
        dl: Path lengths: st.dl (the default), or a modified copy. dtau is
            proportional to dl, so zeroing dl in some cells removes their
            dtau -- gas and clouds.
        batch: Wavelengths per compiled call ('point' kernel).
        progress: A tqdm bar to update, or None.

    Returns:
        (thermal, reflected) flux, each (len(idx),).
    """
    return _solve(st, idx, dl, batch, progress)[:2]


def _on(wl, st, values):
    """values, given on st.wl, at wl (a subset of st.wl)."""
    # (At its own nodes np.interp returns the finite values bit for bit, in
    # ~0.3 ms per call at 30000 wavelengths, after the last kernel.)
    if wl is st.wl:
        return np.asarray(values, float)
    return np.interp(wl, st.wl, values)


def _fp_fs_ppm(thermal, reflected, st, wl, include_limb=True):
    """Planet / star flux ratio [ppm].

    The disc-averaged flux is spread over pi st.r_emit^2 (at wl, a subset
    of st.wl).
    """
    f_star = star_flux(wl, st.t_star)
    r_emit = _on(wl, st, st.r_emit)
    if st.limb is None:
        return 1e6 * (thermal + reflected) / f_star * (r_emit / st.r_star)**2
    if not include_limb:
        # The disc's columns only (contribution shares of the disc).
        return 1e6 * (thermal * (st.r_planet / st.r_star)**2 + reflected *
                      (r_emit / st.r_star)**2) / f_star
    # The disc's columns (below r_planet) plus the limb rays' own emission;
    # reflected light spread over r_emit.
    limb = _on(wl, st, st.limb)
    return 1e6 * (thermal * (st.r_planet / st.r_star)**2 + limb + reflected *
                  (r_emit / st.r_star)**2) / f_star


# The last star's flux (star_flux), with copies of its wavelengths and
# temperature: ~10 ms of device work per call otherwise.
_STAR_CACHE = {}


def star_flux(wl, t_star):
    """pi B_nu(t_star) at wavelengths wl [m] (cached for the last ones).

    Returns:
        (nw,) [W m^-2 Hz^-1], read-only.
    """
    wl = np.asarray(wl)
    hit = None
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            hit = _STAR_CACHE.get('last')
    if hit is not None and hit[0] == t_star and _same_bytes([wl], [hit[1]]):
        return hit[2]
    f_star = np.pi * np.asarray(two_stream.planck_nu(constants.C / wl, t_star))
    f_star.setflags(write=False)
    if MODEL_CACHE_SIZE > 0:
        with _MODEL_CACHE_LOCK:
            _STAR_CACHE['last'] = (t_star, wl.copy(), f_star)
    return f_star


# ---------------------------------------------------------- user-facing
# size-limit-ok: 151 of its lines are the docstring of an entry point
def emission(atmosphere,
             opacity,
             r_star,
             t_star,
             phase=180.0,
             r_planet=None,
             orbital_distance=None,
             doppler=False,
             rotation_period_days=None,
             wind=True,
             rotation=True,
             incident_frac=1.0,
             batch=500,
             wavelength_batch=None,
             max_memory_gb=None,
             dtype=np.float32,
             full_solve=False,
             clouds=None,
             asymmetry_weighting='scattering',
             delta_eddington=True,
             verbose=True,
             stellar_angle='local',
             emitting_radius='limb',
             slant_sampling=True,
             return_columns=False):
    """Thermal emission (+ reflected light) of a 3D atmosphere at one phase.

    fp_fs_ppm is the planet / star flux ratio: the disc's columns (below
    the bottom of the grid) plus the limb above it (see emitting_radius),
    over pi B(T_star) pi R_star^2. It is the whole planet's flux at every
    phase (an eclipse hiding it is not modelled), in the planet's rest
    frame: with doppler, only the winds and rotation shift the opacities
    (line-of-sight velocity positive toward the observer, a blueshift); the
    orbital and systemic velocities are left to you.

    Args:
        atmosphere: A gcm.Atmosphere.
        opacity: An opacity.OpacityTable.
        r_star: Stellar radius [m].
        t_star: Stellar effective temperature [K] (a blackbody star; also
            the irradiation for reflected light).
        phase: Orbital phase [deg]; 180 (default) = secondary eclipse,
            dayside facing the observer. The visible hemisphere is
            90 - phase <= lon <= 270 - phase (wrapped), as in the C code.
        r_planet: Radius of z = 0 [m]. Defaults to
            atmosphere.meta['r_bottom'].
        orbital_distance: Star-planet separation [m], for reflected light.
            Without it the reflected light is not computed (zeros), which
            skips half of the full solve's work; thermal emission does not
            depend on it. Only clouds scatter: a clear atmosphere reflects
            nothing even with orbital_distance (the gas has no scattering
            albedo; Rayleigh scattering is counted as absorption in the
            opacity table), so its reflected_flux is exactly 0, and a
            warning says so.
        doppler: Shift each column's opacity by its line-of-sight velocity.
        rotation_period_days: Rotation period for the Doppler shift [days];
            defaults to one from the atmosphere's meta['omega'].
        wind: Include the winds in the Doppler shift.
        rotation: Include the rotation in the Doppler shift.
        incident_frac: A factor the starlight is scaled by, in [0, 1]: a
            number, or an (nlat, nlon) array. Default 1: the full stellar
            flux, each column lit at its own angle (stellar_angle). The C
            code read a value per column from its input file.
        batch: Wavelengths per compiled call (memory / progress
            granularity).
        wavelength_batch: Wavelengths solved together inside a call:
            default 1 on a CPU, up to 64 on a GPU within max_memory_gb.
        max_memory_gb: Memory budget for wavelength_batch on a GPU (default
            8). Only the visible columns are solved (about half the grid:
            48 x 49 x 60 cells at phase 180 on a 48 x 96 x 60 grid), and
            each wavelength in flight needs about 6 arrays of that size
            for the pure-absorption path (~7 MB in float64, half that in
            float32), 28 float64 arrays for the full
            thermal solve (clouds or full_solve; ~32 MB) and 54 with the
            reflected system stacked on it (clouds and orbital_distance;
            ~61 MB) -- XLA temporaries measured on a CPU; a GPU's can
            differ. phase_curve's shared kernel also holds every column's
            opacity for a block of 64 wavelengths, and every column's
            interface Planck functions per wavelength in flight. It is also
            the budget of the transmission model behind emitting_radius
            ('limb', 'tau=2/3', 'transit'; default 2 GB there): raise it if
            that model reports needing more (e.g. many levels in float64).
        dtype: Precision of the opacity lookup, and of the solve without
            clouds (default float32; ~1e-6 relative, measured on a GCM
            grid). float64 is the reference. With clouds the solve is
            always float64.
        full_solve: Run the tridiagonal solves even without scattering, as
            the C code does (the result is the same to rounding; for
            like-for-like benchmarks).
        clouds: None (default): the atmosphere's own clouds
            (atmosphere.clouds: gcm.read_rm attaches the GCM's only with
            clouds=True; atmospheres are cloud-free otherwise). [] or
            False: none. Or a clouds.Cloud / clouds.BinnedCloud or a list,
            used instead. Their extinction adds to the gas's in each cell,
            and the mixture's single-scattering albedo and asymmetry go to
            the full two-stream solve. Not Doppler-shifted.
        asymmetry_weighting: How clouds' asymmetry parameters combine:
            'scattering' (default; each cloud weighted by its scattering
            coefficient) or 'extinction' (by extinction over the total, gas
            included, as the C code -- which dilutes g wherever the gas
            absorbs).
        delta_eddington: Delta-Eddington scaling (Joseph, Wiscombe &
            Weinman 1976) in the two-stream solve (default True): the
            forward-scattering peak of cloud particles (f = g^2 of the
            scattered light) counts as unscattered, so forward-scattering
            clouds are more transparent, and their reflected light can't go
            negative. False: unscaled, as the C code. No effect without
            clouds or with isotropic scatterers (g = 0).
        verbose: Show a progress bar.
        stellar_angle: The star's zenith angle in the reflected-light
            boundary condition: 'local' (default) each column's own,
            cos(lat) cos(lon), so nightside columns get no starlight and
            reflected light fades smoothly toward quadrature; 'phase' the C
            code's single angle for the whole disc, cos(180 deg - phase),
            which leaves no reflected light at all from quadrature (90 deg)
            to transit.
        emitting_radius: How the atmosphere above the bottom of the grid
            (outside the disc whose columns are solved) is counted. 'limb'
            (default): every limb ray (the transmission rays at this phase)
            emits along its chord, integrated through the atmosphere. Pure
            absorption: clouds on the limb count only by their extinction
            (their albedo and asymmetry are not used there, so a scattering
            cloud emits on the limb as a black absorber would; this matters
            most near transit, where the limb can be most of Fp/Fs at short
            wavelengths), an opaque deck is a very large extinction below
            its top, the gas's opacity is blended between cells in log
            kappa, and reflected light is spread over the 'tau=2/3' radius.
            The transmission model behind it is kept between calls with the
            same grid, phases and opacity table contents (MODEL_CACHE_SIZE,
            MODEL_CACHE_MAX_GB, clear_model_cache). Otherwise the
            disc-averaged flux is spread over pi R_emit(lambda)^2:
            'tau=2/3' where the limb's chord optical depth reaches 2/3;
            'transit' the planet's silhouette at this phase (exact for an
            isothermal atmosphere); 'top' the top of the grid (too bright
            when the grid extends far above where the atmosphere turns
            transparent); or (nw,) finite, positive radii [m] as an array,
            list or tuple. emitting_radius_m reports the radius the thermal
            flux is effectively spread over.
        slant_sampling: True (default): each column's cells are taken where
            its line of sight actually crosses each level (latitude and
            longitude drift toward the sub-observer point with height;
            fields interpolated bilinearly there, as the C code does).
            Clouds given as functions of (T, P) are evaluated on the
            sampled T and P instead, so a deck top stays at its pressure;
            clouds given as arrays (BinnedCloud, e.g. the GCM's) are
            interpolated, which can lift a sharp cloud base or deck top by
            up to a level. False: each column's own vertical profile
            (cheaper phase curves, whose opacities can then be shared
            between phases; biased by a few % in extended 3D atmospheres).
        return_columns: Also return what the disc is made of, for eclipse
            mapping or your own disc integrals: every column's thermal and
            reflected intensity (column_thermal / column_reflected,
            (nw, nlat, nlon), 0 behind the limb) and projected area
            (column_area_m2), and with emitting_radius='limb' every limb
            ray's intensity (limb_intensity, (2 [evening, morning], nlat,
            ntau, nw)) and area (limb_area_m2, (nlat, ntau) per limb), so
            that F_p d^2 = sum(I_col A_col) + sum(I_limb A_limb) (+
            reflected light over the 'tau=2/3' radius). With any other
            emitting_radius there are no limb rays and the disc is scaled
            to that radius: F_p d^2 = (r_emit / r_planet)^2 sum(I_col
            A_col). Holds nw x nlat x nlon values: for modest wavelength
            counts.

    Returns:
        An EmissionSpectrum.

    Raises:
        ValueError: For impossible arguments: r_star, r_planet or t_star
            not finite and positive, a planet not smaller than the star, a
            non-finite phase, orbital_distance not larger than r_star,
            incident_frac outside [0, 1], a rotation period (or
            meta['omega']) not finite and positive, or with doppler
            line-of-sight speeds of 0.01 c or more; or if the spectrum is
            not finite. Suspicious but possible values (likely unit
            mistakes) are logged as warnings instead. Also as setup().
    """
    return _emission(
        atmosphere, opacity, r_star, t_star,
        dict(phase=phase,
             r_planet=r_planet,
             orbital_distance=orbital_distance,
             doppler=doppler,
             rotation_period_days=rotation_period_days,
             wind=wind,
             rotation=rotation,
             incident_frac=incident_frac,
             batch=batch,
             wavelength_batch=wavelength_batch,
             max_memory_gb=max_memory_gb,
             dtype=dtype,
             full_solve=full_solve,
             clouds=clouds,
             asymmetry_weighting=asymmetry_weighting,
             delta_eddington=delta_eddington,
             verbose=verbose,
             stellar_angle=stellar_angle,
             emitting_radius=emitting_radius,
             slant_sampling=slant_sampling,
             return_columns=return_columns))


def _emission(atmosphere,
              opacity,
              r_star,
              t_star,
              kw,
              tab=None,
              table_key=None,
              early=None):
    """emission() with all of its keywords in kw; tab and table_key as
    setup()'s; early an EmissionModel's _Early."""
    t0 = time.time()
    checks.check_positive_int('batch', kw['batch'])
    st = setup(atmosphere,
               opacity,
               r_star,
               t_star,
               tab=tab,
               table_key=table_key,
               early=early,
               **{k: v for k, v in kw.items() if k != 'batch'})
    try:
        columns = None
        if kw['return_columns']:
            st.finish()
            columns = st.limb_rays if st.limb_rays is not None else False
        return _spectrum(st,
                         opacity,
                         kw['batch'],
                         kw['verbose'],
                         t0,
                         columns=columns,
                         **{
                             k: kw[k]
                             for k in ('doppler', 'wind', 'rotation',
                                       'emitting_radius', 'stellar_angle',
                                       'orbital_distance')
                         })
    except Exception:
        # A solve that failed leaves the limb pending: wait for it. The
        # limb's error, if it has one, comes first, as when setup() raised
        # it before the solve.
        st.finish()
        raise
    except BaseException:
        # An interrupt is passed on as it is, once the limb has ended.
        with contextlib.suppress(Exception):
            st.finish()
        raise


class EmissionModel:
    """emission() on a fixed grid, table and keywords, called with a new
    temperature field each time.

    For retrievals and sweeps that change only the temperature::

        model = spectra.EmissionModel(atm, opac, r_star=R_STAR,
                                      t_star=T_STAR)
        spec = model(T)  # an EmissionSpectrum, as spectra.emission returns

    The atmosphere (all but its temperature), the opacity table and the
    keywords are copied when the model is built, so later changes to the
    objects passed in do not reach it. A call returns exactly what
    emission() returns for those copies with the temperature replaced
    (dataclasses.replace), and runs the same checks of the temperature.
    It skips only the comparison of the table with emission()'s cached
    copy, which the snapshot makes unnecessary (~15 ms per call for the
    31,783-wavelength production table). From the second call on, the limb
    and column kernels start before the checks, so the GPU works while the
    host checks (_Early). Calls on one model run one at a time.

    Args:
        atmosphere: The gcm.Atmosphere that fixes the grid, pressures,
            winds, clouds and meta.
        opacity: An opacity.OpacityTable.
        r_star: Stellar radius [m].
        t_star: Stellar effective temperature [K].
        **options: emission()'s other keywords, the same for every call.

    Raises:
        TypeError: For a keyword emission() does not take.
        ValueError: If dtype is not float32 or float64.
    """

    def __init__(self, atmosphere, opacity, r_star, t_star, **options):
        _check_keywords('EmissionModel', options)
        bound = inspect.signature(emission).bind(atmosphere, opacity, r_star,
                                                 t_star, **options)
        bound.apply_defaults()
        kw = {
            k: v
            for k, v in bound.arguments.items()
            if k not in ('atmosphere', 'opacity', 'r_star', 't_star')
        }
        self._kw = copy.deepcopy(kw)
        self._atmosphere = copy.deepcopy(atmosphere)
        self._opacity = copy.deepcopy(opacity)
        self._r_star, self._t_star = r_star, t_star
        self._table_key = _table_fingerprint(self._opacity)
        self._tab = _device_table(self._opacity, _check_dtype(kw['dtype']),
                                  self._table_key)
        self.grid_shape = np.shape(self._atmosphere.temperature)
        self._early = _Early()
        self._lock = threading.Lock()

    def __call__(self, temperature):
        """The spectrum at this temperature field.

        Args:
            temperature: (nlat, nlon, nz) temperature [K] on the model's
                grid.

        Returns:
            An EmissionSpectrum.

        Raises:
            ValueError: If temperature is not on the model's grid, and as
                emission().
        """
        T = np.array(temperature, dtype=float)
        if T.shape != self.grid_shape:
            raise ValueError(f'temperature has shape {T.shape}; the model\'s '
                             f'grid is {self.grid_shape}')
        atm = dataclasses.replace(self._atmosphere, temperature=T)
        with self._lock:
            self._early.start(atm)
            return _emission(atm,
                             self._opacity,
                             self._r_star,
                             self._t_star,
                             self._kw,
                             tab=self._tab,
                             table_key=self._table_key,
                             early=self._early)


def _equivalent_radius(thermal, st, wl):
    """The radius Fp/Fs effectively spreads the thermal flux over [m].

    st.r_emit without limb sums; with them, sqrt(r_planet^2 + limb r_star^2
    / thermal): the disc plus the limb's own emission.
    """
    r_emit = _on(wl, st, st.r_emit)
    if st.limb is None:
        return r_emit
    limb = _on(wl, st, st.limb)
    t = np.where(thermal > 0, thermal, np.inf)
    return np.sqrt(st.r_planet**2 + limb * st.r_star**2 / t)


def _spectrum(st, opacity, batch, verbose, t0, columns=None, **meta_kw):
    """Solves a Setup at every wavelength: emission()'s EmissionSpectrum.

    meta_kw: the run's options recorded in meta (doppler, wind, rotation,
    emitting_radius, stellar_angle, orbital_distance). columns: None, or
    the limb rays (Setup.limb_rays, or False for none) to return every
    column's and limb ray's intensity too.
    """
    wl = st.wl
    with tqdm.tqdm(total=wl.size,
                   desc=f'emission, phase {st.phase:g}',
                   unit='wavelength',
                   disable=not verbose) as bar:
        c_th = c_rf = None
        if columns is None:
            f_th, f_rf = solve(st,
                               np.arange(wl.size),
                               batch=batch,
                               progress=bar)
        else:
            f_th, f_rf, c_th, c_rf = _solve(st,
                                            np.arange(wl.size),
                                            None,
                                            batch,
                                            bar,
                                            by='column')
    radius = meta_kw.pop('emitting_radius')
    # Doppler: drop the end pixels whose shifted lookups could leave the
    # table (they would be extrapolated, silently).
    lo, hi = st.edge
    if lo + hi >= wl.size:
        raise ValueError(
            f'with Doppler shifts the outer {lo} + {hi} wavelengths at the '
            f'ends of the opacity table are unreliable, but it has only '
            f'{wl.size}: use a wider table')
    keep = slice(lo, wl.size - hi)
    if lo or hi:
        # DEBUG: it would repeat on every call (the counts are in meta).
        _logger.debug(
            'doppler: dropped %d + %d wavelengths at the ends of the opacity '
            'table, which the largest possible shift would read beyond', lo,
            hi)
    meta = dict(mode='emission',
                phase=float(st.phase),
                rotation_period_days=st.rotation_period_days,
                r_planet=float(st.r_planet),
                r_top=float(st.radius),
                emitting_radius=radius if isinstance(radius, str) else 'given',
                r_star=float(st.r_star),
                t_star=float(st.t_star),
                n_wavelength=int(wl.size),
                grid=list(st.P_full.shape),
                opacity=copy.deepcopy(opacity.meta),
                wavelength_batch=st.opts.batch_size,
                clouds=[] if st.clouds is None else st.clouds.names,
                n_visible_columns=int(
                    np.count_nonzero(np.asarray(st.weight).sum(0))),
                delta_eddington=st.opts.delta_eddington,
                doppler_edge_pixels_trimmed=[lo, hi],
                **_blend_meta(radius,
                              meta_kw.get('orbital_distance') is not None),
                **meta_kw)
    # (Last: with an EmissionModel's early start this waits for the limb,
    # and the host work above ran meanwhile.)
    st.finish()
    fp_fs = _fp_fs_ppm(f_th, f_rf, st, wl)
    _check_output('emission', fp_fs, f_th, f_rf)
    meta['seconds'] = time.time() - t0
    extra = {}
    if columns is not None:
        extra = dict(column_thermal=c_th[keep],
                     column_reflected=c_rf[keep],
                     column_area_m2=np.asarray(st.weight) *
                     (np.pi / float(st.solid)) * st.r_planet**2)
        if columns:
            rays, area = columns
            extra.update(limb_intensity=rays[..., keep], limb_area_m2=area)
    return results.EmissionSpectrum(opacity.wavelength_um[keep].copy(),
                                    fp_fs[keep],
                                    f_th[keep],
                                    f_rf[keep],
                                    meta,
                                    emitting_radius_m=_equivalent_radius(
                                        f_th, st, wl)[keep].copy(),
                                    **extra)


# size-limit-ok: argument checks, the radii, then the phases, in order
def phase_curve(atmosphere,
                opacity,
                r_star,
                t_star,
                phases=None,
                verbose=True,
                **emission_kw):
    """Emission spectra around the orbit: emission() at each phase.

    With slant_sampling=False and without clouds, Doppler shifts or
    full_solve, the opacities and Planck functions (which then don't depend
    on phase) are computed once and shared by all phases (~1.4x faster);
    otherwise each phase is solved on its own (the compiled solver and one
    copy of the opacity table are reused). Assumes an edge-on orbit, and
    does not model the eclipse itself: the planet's flux is reported at
    every phase, including those where the star hides it.

    The default emitting_radius='limb' integrates every limb ray at every
    phase, which costs several times the disc's columns at low spectral
    resolution (its cost grows as the number of levels squared or faster);
    for quick looks, emitting_radius='top' (too bright where the grid
    extends far above the photosphere) or 'transit' is much cheaper. A
    phase curve of 24 or more phases, or on 100 or more levels, with 'limb'
    logs that hint.

    The emitting radius (the limb rays, with 'limb') is computed for every
    phase first, before the progress bar starts, which then counts only the
    disc solves. meta['seconds'] is the whole call's wall time, and
    meta['emitting_radius_seconds'] the first stage's.

    Args:
        atmosphere: A gcm.Atmosphere.
        opacity: An opacity.OpacityTable.
        r_star: Stellar radius [m].
        t_star: Stellar effective temperature [K].
        phases: Orbital phases [deg] (0 = transit, nightside facing the
            observer; 180 = secondary eclipse). Default every 15 deg, 0 to
            345.
        verbose: Show a progress bar.
        **emission_kw: emission()'s keywords. With return_columns=True,
            each phase's columns and limb rays as emission() returns them.

    Returns:
        A PhaseCurve; with return_columns=True, a tuple (PhaseCurve, list of
        one EmissionSpectrum per phase, each with its column_* and limb_*
        arrays).

    Raises:
        TypeError: If phase= is given (use phases=).
        ValueError: If phases is empty or not one-dimensional, emitting_radius
            is a string not in EMITTING_RADII or radii that are not finite
            and positive or do not broadcast to (nphase, nw); as emission(),
            at any phase.
    """
    if 'phase' in emission_kw:
        raise TypeError('phase_curve takes phases=[...] (a list of phases), '
                        'not phase=')
    _check_keywords('phase_curve', emission_kw)
    checks.check_positive_int('batch', emission_kw.get('batch', 500))
    r_star = _as_number('r_star', r_star)
    t_star = _as_number('t_star', t_star)
    _check_memory(emission_kw.get('max_memory_gb'))
    if 'dtype' in emission_kw:
        emission_kw['dtype'] = _check_dtype(emission_kw['dtype'])
    return_columns = bool(emission_kw.pop('return_columns', False))
    # None: the atmosphere's own clouds (transmission.resolve_clouds).
    emission_kw['clouds'] = transmission.resolve_clouds(
        atmosphere, emission_kw.get('clouds'))
    t0 = time.time()
    try:
        phases = np.arange(0.0, 360.0,
                           15.0) if phases is None else np.asarray(
                               phases, float)
    except (TypeError, ValueError) as err:
        raise ValueError('phases must be a list of numbers [deg], not '
                         f'{phases!r}') from err
    if phases.ndim > 1 or phases.size == 0:
        raise ValueError('phases must be a non-empty 1-D list of phases '
                         f'[deg], not shape {phases.shape}')
    if not np.all(np.isfinite(phases)):
        raise ValueError(f'phases must be finite [deg], not {phases!r}')
    phases = np.atleast_1d(phases)
    # The emitting radius for every phase at once: one transmission model
    # and one compile, not one per phase.
    radius = emission_kw.pop('emitting_radius', 'limb')
    if isinstance(radius, str) and radius not in EMITTING_RADII:
        raise ValueError(f'emitting_radius must be one of {EMITTING_RADII} or '
                         f'an array of radii [m], not {radius!r}')
    nz = np.size(atmosphere.z)
    if (verbose and isinstance(radius, str) and radius == 'limb' and
            (phases.size >= 24 or nz >= 100)):
        _logger.info(
            "phase_curve: emitting_radius='limb' integrates every limb ray "
            'at each of %d phases on %d levels, which dominates the cost; '
            "emitting_radius='top' or 'transit' is much faster for a quick "
            'look', phases.size, nz)
    method = radius if isinstance(radius, str) else 'given'
    if isinstance(radius, str):
        r_planet = emission_kw.get('r_planet')
        if r_planet is None:
            r_planet = getattr(atmosphere, 'meta', {}).get('r_bottom')
        if r_planet is None:
            raise ValueError('r_planet not given and the atmosphere has no '
                             'meta["r_bottom"]')
        doppler_kw = None
        if emission_kw.get('doppler'):
            doppler_kw = dict(
                rotation_period_days=doppler_lib.resolve_rotation_period(
                    emission_kw.get('rotation_period_days'),
                    getattr(atmosphere, 'meta', {}),
                    emission_kw.get('rotation', True)),
                wind=emission_kw.get('wind', True),
                rotation=emission_kw.get('rotation', True))
        t_geometry = time.time()
        res = _emitting_geometry(
            atmosphere,
            opacity,
            r_star,
            r_planet,
            phases,
            emission_kw.get('clouds'),
            radius,
            max_memory_gb=emission_kw.get('max_memory_gb'),
            doppler_kw=doppler_kw,
            dtype=emission_kw.get('dtype', np.float32),
            need_radii=emission_kw.get('orbital_distance') is not None,
            return_rays=return_columns)
        radii, limbs = res[0], res[1]
        rays = res[2] if return_columns else [None] * phases.size
        geometry_seconds = time.time() - t_geometry
        if verbose and method != 'top':
            _logger.info(
                'phase_curve: emitting_radius=%r for %d phases took %.1f s; '
                'now the disc', method, phases.size, geometry_seconds)
    else:
        shape = (phases.size, np.size(opacity.lambdas))
        try:
            radii = np.broadcast_to(np.asarray(radius, float), shape)
        except ValueError as err:
            raise ValueError(
                'emitting_radius as radii must broadcast to (nphase, nw) = '
                f'{shape} [m] (a number, (nw,) or (nphase, nw)), not shape '
                f'{np.shape(radius)}') from err
        _check_radii(radii)
        limbs, rays = None, [None] * phases.size
        geometry_seconds = 0.0
    # Per phase: the radii, limb sums and limb rays, as setup() takes them.
    per_phase = [
        _EmittingGeometry(r, None if limbs is None else limbs[k], rays[k])
        for k, r in enumerate(radii)
    ]
    if not (emission_kw.get('doppler') or emission_kw.get('full_solve') or
            emission_kw.get('clouds') or return_columns or
            emission_kw.get('slant_sampling', True)):
        pc = _phase_curve_shared(atmosphere, opacity, r_star, t_star, phases,
                                 per_phase, method, verbose, t0,
                                 **emission_kw)
        pc.meta['emitting_radius_seconds'] = geometry_seconds
        return pc
    batch = emission_kw.pop('batch', 500)
    meta_kw = dict(doppler=emission_kw.get('doppler', False),
                   wind=emission_kw.get('wind', True),
                   rotation=emission_kw.get('rotation', True),
                   stellar_angle=emission_kw.get('stellar_angle', 'local'),
                   orbital_distance=emission_kw.get('orbital_distance'))
    out, tab = [], None
    with tqdm.tqdm(phases,
                   desc='phase curve',
                   unit='phase',
                   disable=not verbose) as bar:
        for ph, r in zip(bar, per_phase):
            t_ph = time.time()
            # One device copy of the opacity table for every phase.
            st = setup(atmosphere,
                       opacity,
                       r_star,
                       t_star,
                       float(ph),
                       tab=tab,
                       emitting_radius=r,
                       verbose=verbose and tab is None,
                       **emission_kw)
            tab = st.tab
            columns = None
            if return_columns:
                columns = r.rays if r.rays is not None else False
            out.append(
                _spectrum(st,
                          opacity,
                          batch,
                          False,
                          t_ph,
                          columns=columns,
                          emitting_radius=method,
                          **meta_kw))
            del st
    meta = {
        k: copy.deepcopy(v)
        for k, v in out[0].meta.items()
        if k not in ('phase', 'seconds', 'n_visible_columns')
    }
    meta.update(mode='phase_curve',
                seconds=time.time() - t0,
                emitting_radius_seconds=geometry_seconds,
                per_phase=[
                    dict(seconds=e.meta['seconds'],
                         n_visible_columns=e.meta['n_visible_columns'])
                    for e in out
                ])
    pc = results.PhaseCurve(phases,
                            out[0].wavelength_um.copy(),
                            np.stack([e.fp_fs_ppm for e in out]),
                            np.stack([e.thermal_flux for e in out]),
                            np.stack([e.reflected_flux for e in out]),
                            meta,
                            emitting_radius_m=np.stack(
                                [e.emitting_radius_m for e in out]))
    if return_columns:
        return pc, out
    return pc


# Phases per call of the 'phases' kernel in phase_curve: each phase's setup
# and path lengths are held only while its group runs.
PHASE_GROUP = 24


def _phase_curve_shared(atmosphere,
                        opacity,
                        r_star,
                        t_star,
                        phases,
                        radii,
                        method,
                        verbose,
                        t0,
                        batch=500,
                        **kw):
    """phase_curve with the 'phases' kernel.

    Gives emission()'s numbers at each phase (to float32 rounding where
    emission() runs column_cuda, ~3e-7 relative). The phases go
    through the kernel in groups of PHASE_GROUP (the last padded by
    repeating its final phase, so every group shares one compile); memory
    does not grow with the number of phases. batch is accepted only so that
    it is not passed on to setup(); the 'phases' kernel always handles BLOCK
    wavelengths per call (it is still validated).
    """
    checks.check_positive_int('batch', batch)
    # One device copy of the opacity table, shared by every phase.
    st0 = setup(atmosphere,
                opacity,
                r_star,
                t_star,
                float(phases[0]),
                emitting_radius=radii[0],
                verbose=verbose,
                **kw)
    eq_radius = np.empty((phases.size, st0.wl.size))
    T_solve = np.asarray(atmosphere.temperature, float)
    T = jnp.asarray(T_solve, st0.dtype)
    T_solve = jnp.asarray(T_solve, st0.T_solve.dtype)
    P = jnp.asarray(np.asarray(atmosphere.pressure, float), st0.dtype)
    nw = st0.wl.size
    n = min(BLOCK, nw)
    nq = phases.size
    group = min(PHASE_GROUP, nq)
    thermal = np.empty((nq, nw))
    fp_fs = np.empty((nq, nw))
    n_visible = []
    with tqdm.tqdm(total=nw * nq,
                   desc=f'phase curve, {nq} phases',
                   unit='wavelength',
                   disable=not verbose) as bar:
        for g0 in range(0, nq, group):
            idx = np.minimum(np.arange(g0, g0 + group), nq - 1)
            sts = [
                st0 if k == 0 else setup(atmosphere,
                                         opacity,
                                         r_star,
                                         t_star,
                                         float(phases[k]),
                                         tab=st0.tab,
                                         emitting_radius=radii[k],
                                         verbose=False,
                                         **kw) for k in idx
            ]

            V = max([visible_size(st0.nlon)] + [st.vis.size for st in sts])

            def pad(a, k):
                return np.concatenate([a, np.repeat(a[-1:], k)])

            cols = jnp.asarray(
                np.stack([pad(st.vis, V - st.vis.size) for st in sts]))
            dl_q = jnp.stack([
                jnp.concatenate(
                    [st.dl,
                     jnp.repeat(st.dl[:, -1:], V - st.vis.size, axis=1)],
                    axis=1) for st in sts
            ])
            f_th = [[] for _ in sts]
            for start in range(0, nw, n):
                s0 = min(start, nw - n)
                # (n', group, nlat, V)
                th = np.asarray(
                    _phases_kernel(s0,
                                   n,
                                   T,
                                   T_solve,
                                   P,
                                   dl_q,
                                   cols,
                                   st0.tab,
                                   batch_size=st0.opts.batch_size))[start - s0:]
                for k, st in enumerate(sts):
                    f_th[k].append(_disc_sums(st, th[:, k], None)[0])
                bar.update(th.shape[0] * min(group, nq - g0))
            for k, st in enumerate(sts[:min(group, nq - g0)]):
                thermal[g0 + k] = np.concatenate(f_th[k])
                fp_fs[g0 + k] = _fp_fs_ppm(thermal[g0 + k], np.zeros(nw), st,
                                           st.wl)
                eq_radius[g0 + k] = _equivalent_radius(thermal[g0 + k], st,
                                                       st.wl)
                n_visible.append(
                    int(np.count_nonzero(np.asarray(st.weight).sum(0))))
            del sts, cols, dl_q
    reflected = np.zeros_like(thermal)
    _check_output('phase_curve', fp_fs, thermal)
    meta = dict(mode='phase_curve',
                doppler=False,
                wind=kw.get('wind', True),
                rotation=kw.get('rotation', True),
                rotation_period_days=st0.rotation_period_days,
                r_planet=float(st0.r_planet),
                r_top=float(st0.radius),
                emitting_radius=method,
                **_blend_meta(method,
                              kw.get('orbital_distance') is not None),
                stellar_angle=kw.get('stellar_angle', 'local'),
                delta_eddington=bool(kw.get('delta_eddington', True)),
                r_star=float(r_star),
                t_star=float(t_star),
                orbital_distance=kw.get('orbital_distance'),
                n_wavelength=int(nw),
                grid=list(np.shape(atmosphere.pressure)),
                opacity=copy.deepcopy(opacity.meta),
                wavelength_batch=st0.opts.batch_size,
                seconds=time.time() - t0,
                shared_lookup=True,
                per_phase=[dict(n_visible_columns=v) for v in n_visible])
    return results.PhaseCurve(phases,
                              opacity.wavelength_um.copy(),
                              fp_fs,
                              thermal,
                              reflected,
                              meta,
                              emitting_radius_m=eq_radius)


def emission_contribution(atmosphere,
                          opacity,
                          r_star,
                          t_star,
                          phase=180.0,
                          by='level',
                          wavelength_stride=10,
                          batch=500,
                          verbose=True,
                          **kw):
    """Leave-one-out emission contribution function.

    delta[g] is the baseline planet / star flux ratio minus the ratio
    without group g. What "without" means depends on the groups:

      by='lat', 'lon'
          The group's columns are left out of the disc sum. Each column is
          its own plane-parallel solve, so this is exactly that group's
          share of the disc-integrated flux: delta >= 0, and the deltas sum
          to the baseline (to rounding). One solve, whatever the number of
          groups. Columns off the visible hemisphere have delta 0.
      by='level'
          The level is made transparent: its dtau (gas and clouds) is set to
          0 in every column, every other cell unchanged, and the solve is
          rerun (so this costs ntau + 1 emission spectra; wavelength_stride
          keeps it manageable). A transparent layer emits nothing, and when
          it is the bottom one the boundary below it emits B(T) of the
          bottom layer, without the diffusion-approximation gradient term
          (whose dB/dtau is meaningless across a layer of no optical
          depth). delta has either sign (removing a cold layer above a hot
          one brightens the planet), and the deltas need not sum to the
          baseline. Only the disc's columns are perturbed: with
          emitting_radius='limb', the limb rays' emission (meta['limb_ppm'];
          up to tens of % of Fp/Fs on extended atmospheres near transit) is
          the same in the baseline and every perturbed run, so a level's
          share of the limb is not attributed to it.

    In both cases the limb rays' own emission is meta['limb_ppm'] (None
    without limb sums).

    Args:
        atmosphere: A gcm.Atmosphere.
        opacity: An opacity.OpacityTable.
        r_star: Stellar radius [m].
        t_star: Stellar effective temperature [K].
        phase: Orbital phase [deg].
        by: The groups: 'level', 'lat' or 'lon'.
        wavelength_stride: Use every n-th wavelength of the opacity grid
            (default 10).
        batch: Wavelengths per compiled call.
        verbose: Show a progress bar.
        **kw: emission()'s keywords (orbital_distance, clouds, doppler, ...).

    Returns:
        A Contribution; delta [ppm of Fp/Fs] is (G, nw).

    Raises:
        ValueError: If by is not 'level', 'lat' or 'lon',
            wavelength_stride or batch is not a positive integer, an
            argument is impossible or the result is not finite (as
            emission()).
    """
    if by not in ('level', 'lat', 'lon'):
        raise ValueError(f"by must be 'level', 'lat' or 'lon', not {by!r}")
    checks.check_positive_int('wavelength_stride', wavelength_stride)
    checks.check_positive_int('batch', batch)
    _check_keywords('emission_contribution', kw, exclude=('return_columns',))
    t0 = time.time()
    st = setup(atmosphere, opacity, r_star, t_star, phase, verbose=verbose,
               **kw)
    idx = np.arange(0, st.wl.size, wavelength_stride)
    # Doppler: leave out the table's unreliable end pixels (see emission).
    lo, hi = st.edge
    idx = idx[(idx >= lo) & (idx < st.wl.size - hi)]
    if idx.size == 0:
        raise ValueError(
            f'no wavelength is left: every {wavelength_stride}-th of the '
            f'{st.wl.size} wavelengths lies in the outer {lo} + {hi} that '
            'Doppler shifts make unreliable; use a smaller '
            'wavelength_stride or a wider opacity table')
    wl = st.wl[idx]
    nlat, nlon, ntau = st.P_full.shape
    if by == 'level':
        coord = np.asarray(atmosphere.z, float)
        vis = np.asarray(st.weight) > 0
        pres = np.array(
            [np.median(st.P_full[..., k][vis]) for k in range(ntau)]) / 1e5
        base = _fp_fs_ppm(*solve(st, idx, None, batch), st, wl)
        delta = np.empty((ntau, idx.size))
        with tqdm.tqdm(range(ntau),
                       desc='emission contribution, by level',
                       disable=not verbose) as bar:
            for k in bar:
                th, rf = solve(st, idx, st.dl.at[..., k].set(0.0), batch)
                delta[k] = base - _fp_fs_ppm(th, rf, st, wl)
    else:
        n = nlat if by == 'lat' else nlon
        coord = np.asarray(atmosphere.lat if by == 'lat' else atmosphere.lon,
                           float)
        pres = np.full(n, np.nan)
        with tqdm.tqdm(total=idx.size,
                       desc=f'emission contribution, by {by}',
                       unit='wavelength',
                       disable=not verbose) as bar:
            th, rf, gth, grf = _solve(st, idx, None, batch, bar, by=by)
        base = _fp_fs_ppm(th, rf, st, wl)
        # The groups' shares of the disc; the limb rays' emission (with
        # emitting_radius='limb') is not split into groups: it is
        # meta['limb_ppm'], and the deltas sum to the baseline minus it.
        delta = _fp_fs_ppm(gth, grf, st, wl, include_limb=False)
    _check_output('emission_contribution', base, delta)
    meta = dict(
        mode='emission',
        by=by,
        quantity='Fp/Fs [ppm]',
        phase=float(phase),
        doppler=kw.get('doppler', False),
        r_planet=float(st.r_planet),
        r_top=float(st.radius),
        r_star=float(r_star),
        t_star=float(t_star),
        wavelength_stride=int(wavelength_stride),
        grid=list(st.P_full.shape),
        opacity=copy.deepcopy(opacity.meta),
        clouds=[] if st.clouds is None else st.clouds.names,
        limb_ppm=None if st.limb is None else
        (1e6 * np.interp(wl, st.wl, st.limb) /
         (np.pi * np.asarray(two_stream.planck_nu(constants.C / wl, st.t_star)))
        ).tolist(),
        seconds=time.time() - t0)
    return results.Contribution(opacity.wavelength_um[idx].copy(), coord, pres,
                                delta, base, meta)
