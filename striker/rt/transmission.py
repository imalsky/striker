"""Transmission: the transit depth of a 3D atmosphere.

The depth is computed through the ray-strike geometry of the Kempton /
Rauscher C code (RAYSTRIKE == 1). The entry points::

  transmission(atm, opacity, r_star, ...): a Spectrum (one call: geometry
    built and compiled each time).
  TransmissionModel(atm, opacity, r_star, ...): the same, built once and
    called many times (sweeps, retrievals).
  transmission_contribution(...): a leave-one-out Contribution.

Two backends trace the same rays:

  'fast': fast_transit.Transit3D. Opacities once per (column, level); each
    ray crossing blends the cells around it (kappa_blend: by default the
    cells' T and ln P, with kappa looked up once per crossing; or kappa
    itself, in ln kappa or linearly); any number of phases in one call;
    clouds and Doppler shifts.
  'raystrike': raystrike.py. T and P interpolated, and the opacity looked
    up, at every ray crossing; faithful to the C code, including its
    reading of each ray's tangent latitude row along the whole path (the
    fast backend follows the ray's true latitude by default:
    latitude_drift) and its Doppler velocities (tangent latitude, and the
    phase-0 projection u sin(lon): biased away from phase 0; see
    raystrike.py).

With doppler, both backends drop the outer pixels of the opacity window,
where shifts up to their speed bound would read beyond the table
(meta['doppler_edge_pixels_trimmed']).

Not modelled: limb darkening and the planet's orbital (and the systemic)
velocity in the Doppler shifts. The depths are for the planet fully on the
stellar disc; for ingress and egress, TransmissionModel.limb_map gives
every ray's transmittance and position on the sky to integrate over the
part of the planet in front of the star.

Both take shell='linear' (default; second order in the level spacing), 'c'
(the C code's first-order shells: each shell gets the state of the layer
below it) or 'mid' (the C shells given the state of the layer they
contain).
"""
import copy
import dataclasses
import inspect
import math
import numbers
import time

import jax
import jax.numpy as jnp
import numpy as np

from striker.atmosphere import clouds as clouds_lib
from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import geometry
from striker.utils import constants
from striker.utils import log as log_lib
from striker.rt import raystrike
from striker import results

_logger = log_lib.get_logger(__name__)

# Transit depths above this [ppm] would block more than the whole star.
_MAX_DEPTH_PPM = 1e6
# What usually makes a transit depth impossible, for the error messages.
_LIKELY_CAUSES = (
    'check the units of r_star, r_planet (or meta["r_bottom"]) and the '
    'altitudes z [m], that the phase is finite [deg], and with doppler the '
    'winds [m/s] and rotation period [days] (and that the speeds stay below '
    'the model\'s vmax); very cold columns (pressures below ~1e-38 Pa in '
    'float32) or cloud extinction beyond float32 can also do it (try '
    'dtype=np.float64)')


def transmission(atmosphere,
                 opacity,
                 r_star,
                 r_planet=None,
                 phase=0.0,
                 backend='fast',
                 doppler=False,
                 rotation_period_days=None,
                 wind=True,
                 rotation=True,
                 lon_step=None,
                 shell='linear',
                 convention='obs',
                 chunk=None,
                 max_memory_gb=2.0,
                 vmax=None,
                 dtype=np.float32,
                 check_opacity_range=True,
                 verbose=True,
                 clouds=None,
                 latitude_drift=True,
                 kappa_blend=None):
    """Computes the transit depth of a 3D atmosphere.

    Args:
      atmosphere: gcm.Atmosphere (or anything with lat, lon, z,
        pressure [Pa], temperature [K], vel_ew, vel_ns on
        (nlat, nlon, ntau), altitudes descending to 0).
      opacity: opacity.OpacityTable (from .dat files or PCA tables).
      r_star: Stellar radius [m].
      r_planet: Radius of the bottom level (z = 0) [m]; default
        atmosphere.meta['r_bottom'] (set by gcm.read_rm from the GCM's own
        radius).
      phase: Orbital phase [deg] (0 = mid-transit; the limb centres sit at
        90 - phase and 270 - phase). The fast backend also takes an array
        of phases and returns depth_ppm of shape (nphase, nw).
      backend: 'fast' or 'raystrike' (the C code's scheme; with doppler it
        projects velocities as the C code does, u sin(lon), which is right
        only at phase 0: away from it the line shapes are biased, ~285 ppm
        in line cores at phase 30, and it warns. Use 'fast' with
        convention='obs' for an eccentric orbit or any phase away from
        mid-transit).
      doppler: Shift each opacity lookup by the local line-of-sight
        velocity (winds and / or rotation). Needs an ln-uniform wavelength
        grid with the fast backend (OpacityTable.to_ln_uniform).
      rotation_period_days: Rotation period for the rotation term (default:
        from atmosphere.meta['omega'] if present).
      wind: Include the wind term when doppler=True.
      rotation: Include the rotation term when doppler=True.
      lon_step: Fast backend only: resample the GCM columns to this
        longitude spacing [deg] first (T linear, P in log, winds linear).
        The fast backend interpolates kappa in longitude, so columns
        coarser than ~5 deg cost accuracy; GCM grids of 2.5-4 deg are fine
        as they are. The new columns are cell centres on the GCM's own
        longitude range (e.g. 0..360). A step coarser than the GCM's
        spacing samples rather than averages it (with a warning).
      shell: 'linear' (default, second order in the level spacing), 'c'
        (the C code's first-order shells, which put the depth too high by
        roughly 1.5 level spacings' worth of radius) or 'mid' (the C shells
        with each shell's state taken from the levels that bound it: about
        0.5 level spacings too high, still first order). With the C shells,
        even a transparent atmosphere sits above the bare core, (r_bottom /
        R*)^2, by ~z_top dz / R*^2 (+9 ppm for 120 levels on a 16,000 km
        grid): each ray stands for the annulus above it, as in the C code.
        Opaque decks stay extinction with 'c' and 'mid' (as in the C
        code).
      convention: Fast backend only: 'obs' (velocities projected on the
        line of sight at the given phase) or 'c' (raystrike.py / the C
        code: projected with sin(lon), exact only at phase 0; with doppler
        away from it, it warns).
      chunk: Fast backend: wavelengths per batch. chunk=None (default)
        sizes the batch so that it and the crossing layout fit in
        max_memory_gb.
      max_memory_gb: Memory budget [GB]. Fast backend: the crossing layout
        (kept for the model's lifetime: ~11 MB per phase at 48 x 96 x 60
        in float32, growing as nlat x ntau^2 and independent of the
        longitude grid) plus one wavelength batch; raises if the layout
        alone exceeds it (use fewer phases per call or fewer levels).
        Raystrike backend: one
        wavelength batch (the (nw, nlat, ntau) optical depths of a batch
        and its opacity tables).
      vmax: Fast backend with doppler: largest abs(line-of-sight velocity)
        [m/s] the wavelength padding allows for. Default: from the
        atmosphere (max wind speed + equatorial rotation speed at the
        top level; with convention='c', at the outer edge of the top shell
        for shells 'c' and 'mid'; +10%); checked exactly before
        the run, so too small a value raises instead of clipping the shifts.
        It also sets how many edge pixels are dropped
        (meta['doppler_edge_pixels_trimmed']): give several atmospheres the
        same vmax to get spectra on the same wavelengths.
      dtype: Fast backend: precision of the opacities, the optical-depth
        products and the disc sum over rays (default float32: ~1.6x faster
        on a CPU, 2-3x on a GPU, for ~0.01 ppm, growing with the number of
        rays; the summed depth is then
        promoted to float64 and the opaque core added). np.float64 for a
        reference run.
      check_opacity_range: Check that the atmosphere lies inside the
        opacity table.
      verbose: Log a one-line timing summary (at INFO).
      clouds: Fast backend only. None (default): the atmosphere's own
        clouds (atmosphere.clouds: gcm.read_rm attaches the GCM's only with
        clouds=True; atmospheres are cloud-free otherwise). [] or False:
        none. Or a clouds.Cloud or a list of them (clouds.gray_deck,
        clouds.power_law_haze, or any separable field x spectrum; see
        clouds.py), used instead of the atmosphere's. Added to the gas extinction, not
        Doppler-shifted. An opaque gray deck (gray_deck with the default
        kappa) is a hard surface instead, with shell='linear': its top is
        found in each column (between levels, continuously) and everything
        below its silhouette is opaque, so its depth follows the deck's
        height rather than stepping by levels or jumping to the highest
        neighbouring column. With lon_step, cloud functions of (T, P) are
        evaluated on the resampled columns.
      latitude_drift: Fast backend only. True (default): each ray takes its
        opacities from the latitude it actually crosses, which drifts
        toward the equator away from its tangent point. False: from its
        tangent latitude all the way, as the raystrike backend and the C
        code do (see fast_transit.Transit3D).
      kappa_blend: Fast backend only (backend='raystrike' ignores it,
        with a warning). How a ray crossing blends the gas's opacity
        between the (2 columns x 2 latitude rows) around it; None means
        fast_transit.DEFAULT_KAPPA_BLEND. 'log': a geometric mean of the
        cells' opacities, which follows the exponential change of pressure
        between columns at a fixed altitude, but is biased low where the
        opacity drops steeply (or to 0) between neighbouring cells, e.g.
        across a condensation front. 'linear': the backend's former scheme,
        biased high on coarse longitude grids. 'state': blends T and ln P
        and looks the opacity up there, as the C code's ray strike does
        (see fast_transit.Transit3D). Clouds are always blended linearly.

    Returns:
      A results.Spectrum (depth in ppm, no limb darkening).

    Raises:
      ValueError: For an unknown backend, a missing r_planet or rotation
        period, P <= 0 cells, lat or lon not strictly ascending, lon_step
        with backend='raystrike'; for impossible arguments (r_star,
        r_planet or the rotation period not finite and positive, a
        non-finite phase, a planet not smaller than the star, or with
        doppler line-of-sight speeds of 0.01 c or more); or if the result
        is impossible (non-finite, or a depth above 1e6 ppm). Suspicious
        but possible values (radii, phases, rotation, speeds that suggest
        a unit mistake) are logged as warnings instead.
      NotImplementedError: For clouds with backend='raystrike'.
      RuntimeError: If JAX's float64 support is off.
    """
    _require_x64()
    atmosphere.validate()
    t0 = time.time()
    if backend not in ('fast', 'raystrike'):
        raise ValueError(
            f"backend must be 'fast' or 'raystrike', not {backend!r}")
    _check_options(phase, r_star, shell, convention, chunk, max_memory_gb,
                   lon_step, dtype, kappa_blend)
    _warn_c_convention(backend, convention, doppler, phase)

    # ---- defaults that come from the atmosphere itself
    meta_in = getattr(atmosphere, 'meta', {})
    if r_planet is None:
        r_planet = meta_in.get('r_bottom')
        if r_planet is None:
            raise ValueError(
                'r_planet not given and the atmosphere has no meta["r_bottom"]')
    # (From the GCM rotation rate meta['omega'] [rad/s] if not given.)
    rotation_period_days = doppler_lib.resolve_rotation_period(
        rotation_period_days, meta_in, doppler and rotation)

    # ---- the atmosphere as plain float64 arrays
    z = np.asarray(atmosphere.z, float)
    lat, lon = np.asarray(atmosphere.lat,
                          float), np.asarray(atmosphere.lon, float)
    P, T = np.asarray(atmosphere.pressure,
                      float), np.asarray(atmosphere.temperature, float)
    u = np.asarray(getattr(atmosphere, 'vel_ew', np.zeros_like(P)), float)
    v = np.asarray(getattr(atmosphere, 'vel_ns', np.zeros_like(P)), float)
    geometry.check_lat_lon(lat, lon)
    if np.any(P <= 0):
        raise ValueError('atmosphere has P <= 0 cells')
    phases = np.atleast_1d(np.asarray(phase, float))
    _check_spectrum_inputs(r_star, r_planet, z, phases, shell)
    if doppler:
        doppler_lib.check_line_of_sight_speed(
            _speed_bound(u, v,
                         _speed_radius(r_planet, z, shell, backend,
                                       convention), rotation_period_days,
                         wind, rotation))
    if check_opacity_range:
        opacity.check_covers(T,
                             P,
                             mask=getattr(atmosphere, 'native_mask', None),
                             verbose=verbose)

    cloud_list = resolve_clouds(atmosphere, clouds)
    if cloud_list and backend != 'fast':
        raise NotImplementedError(
            "clouds are implemented for backend='fast' only")
    meta = dict(clouds=[c.name for c in cloud_list],
                backend=backend,
                phase=phases.tolist(),
                doppler=doppler,
                wind=wind,
                rotation=rotation,
                rotation_period_days=rotation_period_days,
                r_planet=float(r_planet),
                r_star=float(r_star),
                n_wavelength=int(opacity.lambdas.size),
                grid=list(P.shape),
                opacity=copy.deepcopy(opacity.meta))

    # ---- the backends return depth [ppm] of shape (nphase, nw)
    common = dict(lat=lat,
                  lon=lon,
                  z=z,
                  T=T,
                  P=P,
                  u=u,
                  v=v,
                  opacity=opacity,
                  r_planet=r_planet,
                  r_star=r_star,
                  phases=phases,
                  doppler=doppler,
                  wind=wind,
                  rotation=rotation,
                  rotation_period_days=rotation_period_days,
                  meta=meta)
    if backend == 'fast':
        depth, limbs = _fast(**common,
                             lon_step=lon_step,
                             shell=shell,
                             convention=convention,
                             chunk=chunk,
                             max_memory_gb=max_memory_gb,
                             vmax=vmax,
                             dtype=dtype,
                             clouds=cloud_list,
                             latitude_drift=latitude_drift,
                             kappa_blend=kappa_blend)
    else:
        if lon_step is not None:
            raise ValueError("lon_step applies to backend='fast' only")
        if kappa_blend is not None:
            log_lib.warn_once(
                _logger, "kappa_blend=%r is ignored by backend='raystrike', "
                'which averages T and P along each level pair (as the C '
                'code does) instead of blending opacities', kappa_blend)
        depth, limbs = _raystrike(**common,
                                  shell=shell,
                                  max_memory_gb=max_memory_gb)
    _check_depth(depth)
    evening, morning = limbs[:, 0], limbs[:, 1]
    # A scalar phase gives a 1-D spectrum.
    if np.ndim(phase) == 0:
        depth, evening, morning = depth[0], evening[0], morning[0]
    wavelength = opacity.wavelength_um.copy()
    if doppler:
        # The fast backend's bound (vmax, with its margin), else the
        # atmosphere's.
        v_trim = meta.get(
            'vmax',
            _speed_bound(u, v,
                         _speed_radius(r_planet, z, shell, backend,
                                       convention), rotation_period_days,
                         wind, rotation))
        wavelength, (depth, evening,
                     morning) = _apply_doppler_trim(wavelength,
                                                    [depth, evening, morning],
                                                    v_trim, meta)

    meta['seconds'] = time.time() - t0
    # (A result's meta is its own: nothing in it is shared with the model,
    # the opacity table or another result.)
    meta = copy.deepcopy(meta)
    if verbose:
        _logger.info(
            'transmission (%s backend): %d wavelengths x %d phase(s), grid '
            '%s, doppler=%s: %.1f s', backend, opacity.lambdas.size,
            phases.size, tuple(meta['grid']), doppler, meta['seconds'])
    return results.Spectrum(wavelength,
                            depth,
                            meta,
                            depth_evening_ppm=evening,
                            depth_morning_ppm=morning)


def _doppler_trim(wavelength_um, v_max):
    """Returns which wavelengths survive the Doppler edge trim.

    A pixel is kept only if every shift up to v_max keeps its lookup inside
    the opacity table: lambda (1 - v/c) >= the first wavelength and
    lambda (1 + v/c) <= the last. Nearer the edges the backends would read
    beyond the table (each fills it differently), so those pixels are
    dropped.

    Args:
      wavelength_um: (nw,) the table's wavelengths [um], ascending.
      v_max: The largest line-of-sight speed allowed for [m/s].

    Returns:
      (keep, (n_low, n_high)): a (nw,) bool mask, and the number of pixels
      dropped at each end.

    Raises:
      ValueError: If no pixel is left.
    """
    wl = np.asarray(wavelength_um, float)
    if wl.size < 2:
        raise ValueError(
            'doppler needs an opacity table with several wavelengths (a '
            'shift moves the lookup between them); this one has only '
            f'{wl.size} ({", ".join(f"{x:.6g}" for x in wl)} um)')
    beta = float(v_max) / constants.C
    keep = (wl * (1.0 - beta) >= wl[0]) & (wl * (1.0 + beta) <= wl[-1])
    if not keep.any():
        raise ValueError(
            f'the wavelength range {wl[0]:.6g}-{wl[-1]:.6g} um is narrower '
            f'than the Doppler shifts (up to {v_max:.0f} m/s): no pixel is '
            'free of the table edges; use a wider opacity window')
    idx = np.flatnonzero(keep)
    return keep, (int(idx[0]), int(wl.size - 1 - idx[-1]))


def _apply_doppler_trim(wavelength_um, arrays, v_max, meta):
    """Trims the Doppler edge pixels from a result's wavelength axis.

    Args:
      wavelength_um: (nw,) wavelengths [um].
      arrays: Arrays with wavelength on their last axis.
      v_max: The largest line-of-sight speed allowed for [m/s].
      meta: The result's metadata, updated in place
        (doppler_edge_pixels_trimmed = [n_low, n_high]).

    Returns:
      (wavelengths, arrays), trimmed.
    """
    keep, (lo, hi) = _doppler_trim(wavelength_um, v_max)
    meta['doppler_edge_pixels_trimmed'] = [lo, hi]
    # DEBUG: it would repeat on every call (the counts are in meta).
    _logger.debug(
        'doppler: dropped %d + %d wavelengths at the ends of the opacity '
        'table, which shifts of up to %.0f m/s would read beyond', lo, hi,
        v_max)
    return (np.asarray(wavelength_um)[keep],
            [None if a is None else np.asarray(a)[..., keep] for a in arrays])


def _require_x64():
    """Raises unless JAX's float64 support is on (striker turns it on).

    Raises:
      RuntimeError: If jax_enable_x64 is off.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            'transmission needs float64 (for the geometry and the depth sum, '
            'whatever dtype): jax_enable_x64 was turned off after importing '
            'striker')


# Line-of-sight speed jumps between adjacent levels [pixels] above which
# the opacity becomes a mixture of two shifted profiles (W3, red team
# round 6), and the share of crossed cells that must exceed it to warn.
_SHEAR_PIXELS = 3.0
_SHEAR_FRACTION = 0.05


def _warn_shear(vel, model):
    """Warns (once) if the line-of-sight velocity jumps between levels.

    Each level's opacity is shifted by its own velocity and the opacity
    (not the velocity) is interpolated between levels, so a jump of more
    than a few pixels across a layer smears a line into two shifted copies.

    Args:
      vel: (nphase, nlat, npair) line-of-sight velocities [m/s] at the
        model's used (column, level) pairs (ordered by column, then level).
      model: The fast_transit.Transit3D.
    """
    pixel = constants.C_M_S * model.dlnlam
    same = (np.diff(model.pm) == 0) & (np.diff(model.pk) == 1)
    if not same.any():
        return
    jump = np.abs(np.diff(vel, axis=-1))[..., same] / pixel
    frac = float(np.mean(jump > _SHEAR_PIXELS))
    if frac > _SHEAR_FRACTION:
        log_lib.warn_once(
            _logger, 'the line-of-sight velocity jumps by more than %.0f '
            'pixels between adjacent levels in %.0f%% of the crossed cells '
            '(up to %.0f pixels, %.2f km/s): each level is shifted by its '
            'own velocity and the opacity is interpolated between levels, so '
            'an unresolved shear smears a line into a mixture of shifted '
            'copies. More levels resolve it.',
            _SHEAR_PIXELS,
            100 * frac,
            float(jump.max()),
            float(jump.max()) * pixel / 1e3,
            key=('shear', log_lib.magnitude(frac, 2.0)))


# Away from mid-transit by more than this [deg], the C convention's
# velocity projection (sin(lon) rather than sin(lon + phase)) biases line
# shapes (red-team PH-3: ~285 ppm in line cores at phase 30).
_C_CONVENTION_PHASE_DEG = 1.0


def _warn_c_convention(backend, convention, doppler, phases):
    """Warns (once) when Doppler uses the C code's velocity projection
    away from phase 0 (raystrike, or the fast backend's convention='c')."""
    if not doppler or (backend == 'fast' and convention != 'c'):
        return
    ph = np.mod(np.atleast_1d(np.asarray(phases, float)), 360.0)
    off = np.minimum(ph, 360.0 - ph)
    if off.max() <= _C_CONVENTION_PHASE_DEG:
        return
    which = ("backend='raystrike'" if backend == 'raystrike' else
             "convention='c'")
    log_lib.warn_once(
        _logger, '%s with doppler projects the velocities as the C code '
        'does, u sin(lon), which is right only at phase 0; at phase %.3g the '
        'line shapes are biased (hundreds of ppm in line cores at phase 30 '
        'for km/s winds). Use the fast backend with convention=\'obs\' '
        '(the default) for phases away from mid-transit (e.g. an eccentric '
        'orbit).',
        which,
        float(np.atleast_1d(phases)[np.argmax(off)]),
        key=('c convention doppler', which))


def _check_phases(phases):
    """Checks transmission phases [deg].

    Warns (once) about phases that look like a fraction of the orbit or
    radians: a single phase of exactly 0.25, 0.5, 0.75, pi/2 or pi, or
    several phases all in (0, 1]. Small phases in degrees are normal (a
    transit spans a few degrees either side of 0), so a scan through the
    transit, which includes 0 or negative phases, does not warn.

    Args:
      phases: (nphase,) orbital phases.

    Raises:
      ValueError: If a phase is not finite.
    """
    if not np.all(np.isfinite(phases)):
        raise ValueError(f'phase must be finite [deg], not {phases.tolist()}')
    unique = np.unique(phases)
    if unique.size == 1:
        suspicious = any(
            abs(unique[0] - x) < 1e-6
            for x in (0.25, 0.5, 0.75, np.pi / 2, np.pi))
    else:
        suspicious = bool(np.all((unique > 0) & (unique <= 1)))
    if suspicious:
        log_lib.warn_once(
            _logger, 'phase=%s: transmission phases are in degrees (0 = '
            'mid-transit; a transit spans phase = 360 (t - t0) / P_orbit); '
            'is it a fraction of the orbit or in radians?',
            np.array2string(unique, precision=4, threshold=6))


def _check_options(phase=0.0,
                   r_star=1.0,
                   shell='linear',
                   convention='obs',
                   chunk=None,
                   max_memory_gb=2.0,
                   lon_step=None,
                   dtype=np.float32,
                   kappa_blend=None):
    """Checks a transmission call's options before any work is done.

    Args:
      phase: A number or a non-empty 1-D sequence of phases [deg].
      r_star: Stellar radius [m]: a single number.
      shell: 'linear', 'c' or 'mid' (exactly).
      convention: 'obs' or 'c' (exactly).
      chunk: None or a positive integer.
      max_memory_gb: A finite positive number.
      lon_step: None or a spacing in (0, 180] deg.
      dtype: float32 or float64.
      kappa_blend: None or one of fast_transit.KAPPA_BLENDS.

    Raises:
      ValueError: For any other value.
    """
    fast_transit.kappa_blend_of(kappa_blend)
    try:
        ph = np.asarray(phase)
    except (TypeError, ValueError):
        ph = None
    # float() would take '10' and True as 10.0 and 1.0.
    if ph is None or ph.dtype.kind not in 'iuf':
        raise ValueError(f'phase must be a number or a 1-D sequence of '
                         f'numbers [deg], not {phase!r}')
    if ph.ndim > 1 or ph.size == 0:
        raise ValueError('phase must be a number or a non-empty 1-D sequence '
                         f'[deg], not an array of shape {ph.shape}')
    if np.ndim(r_star) != 0:
        raise ValueError('r_star must be a single number [m], not an array '
                         f'of shape {np.shape(r_star)}')
    fast_transit.check_shell(shell)
    fast_transit.check_convention(convention)
    if chunk is not None and (isinstance(chunk, bool) or
                              not isinstance(chunk, numbers.Integral) or
                              chunk < 1):
        raise ValueError(
            f'chunk must be None or a positive integer, not {chunk!r}')
    if (isinstance(max_memory_gb, bool) or
            not isinstance(max_memory_gb, numbers.Real) or
            not math.isfinite(max_memory_gb) or max_memory_gb <= 0):
        raise ValueError('max_memory_gb must be a finite positive number, '
                         f'not {max_memory_gb!r}')
    if lon_step is not None and (isinstance(lon_step, bool) or
                                 not isinstance(lon_step, numbers.Real) or
                                 not 0 < lon_step <= 180):
        raise ValueError('lon_step must be None or a spacing in (0, 180] '
                         f'deg, not {lon_step!r}')
    try:
        dt = np.dtype(dtype)
    except TypeError:
        dt = None
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(
            f'dtype must be float32 or float64, not {dtype!r} (float16 '
            'cannot hold the opacities, path lengths or depths)')


def _check_spectrum_inputs(r_star, r_planet, z, phases, shell):
    """Checks the arguments of a transmission calculation.

    Args:
      r_star: Stellar radius [m].
      r_planet: Radius of z = 0 [m].
      z: (ntau,) level altitudes [m].
      phases: (nphase,) orbital phases [deg].
      shell: 'linear', 'c' or 'mid'. The disc weights of 'c' and 'mid'
        reach the outer radius of the top shell, r_planet + sum(ds), which
        is above the top level (limb_weights, flux.limb_angles).

    Raises:
      ValueError: As flux.check_star_and_planet and _check_phases.
    """
    flux.check_star_and_planet(r_star, r_planet,
                               _top_radius(r_planet, z, shell))
    _check_phases(phases)


def _top_radius(r_planet, z, shell):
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
        return r_planet + fast_transit.ds_from_alt(z).sum()
    return r_planet + np.max(z)


def _speed_radius(r_planet, z, shell, backend, convention):
    """The radius [m] at which the rotation speed bounds abs(v_los).

    _top_radius in the C velocity convention (raystrike, or the fast
    backend's convention='c'); the top level in the observer convention,
    where the speed is omega times the impact parameter.
    """
    if backend == 'raystrike' or convention == 'c':
        return _top_radius(r_planet, z, shell)
    return r_planet + np.max(z)


def resolve_clouds(atmosphere, clouds):
    """The clouds a spectrum uses.

    Atmospheres are cloud-free unless asked otherwise: gcm.read_rm attaches
    the GCM's condensate clouds (atmosphere.clouds) only with clouds=True
    (or 'auto'). clouds=None (the spectra functions' default) uses the
    atmosphere's own clouds, if it has any; clouds=[] or False turns them
    off; anything else (a Cloud / BinnedCloud or a list) replaces them.

    Returns:
      A list of clouds (possibly empty).
    """
    if clouds is None:
        clouds = getattr(atmosphere, 'clouds', None)
    elif clouds is False:
        clouds = None
    return clouds_lib.as_list(clouds)


def _speed_bound(u, v, r_top, rotation_period_days, wind, rotation):
    """An upper bound on abs(line-of-sight velocity) [m/s].

    The fastest wind plus the equatorial rotation speed at the top (each
    only if its term is on).

    Args:
      u: East-west wind [m/s] (any shape).
      v: North-south wind [m/s].
      r_top: Radius at which the rotation speed bounds abs(v_los) [m]
        (_speed_radius).
      rotation_period_days: Rotation period [days] (used with rotation).
      wind: Whether the wind term is on.
      rotation: Whether the rotation term is on.

    Returns:
      The bound [m/s].
    """
    v_rot = (2 * np.pi * r_top /
             (rotation_period_days *
              doppler_lib.SECONDS_PER_DAY) if rotation else 0.0)
    v_wind = np.sqrt(u**2 + v**2).max() if wind else 0.0
    return v_wind + v_rot


def _check_depth(depth, delta=None):
    """Raises if a transit depth (or contribution) is impossible.

    Args:
      depth: Transit depths [ppm].
      delta: Leave-one-out contributions [ppm], or None.

    Raises:
      ValueError: If any value is not finite, or a depth exceeds 1e6 ppm.
    """
    for name, x in (('transit depths', depth), ('contributions', delta)):
        if x is None:
            continue
        bad = ~np.isfinite(np.asarray(x))
        if bad.any():
            raise ValueError(f'{bad.sum()} of {bad.size} {name} are not '
                             f'finite (NaN or inf): {_LIKELY_CAUSES}')
    biggest = float(np.max(depth))
    if biggest > _MAX_DEPTH_PPM:
        raise ValueError(f'a transit depth of {biggest:.3g} ppm blocks more '
                         f'than the whole star: {_LIKELY_CAUSES}')


# The chord optical depth across one level above which a gray deck is a
# hard surface.
_DECK_TAU = 30.0


def deck_min_kappa(z, r_planet):
    """The smallest gray-deck kappa [1/m] the fast backend makes a surface.

    A gray deck is a hard surface (see TransmissionModel._inputs) once a
    half-chord across one level below its top, of length about
    sqrt(2 r dz), has optical depth >~ 30 (_DECK_TAU).
    """
    z = np.asarray(z, float)
    dz = float(np.min(-np.diff(z))) if z.size > 1 else float(z.max())
    return min(clouds_lib.OPAQUE_KAPPA,
               _DECK_TAU / np.sqrt(2.0 * r_planet * max(dz, 1e-30)))

# Absorbed fraction of the top rays above which the grid is too low.
_THICK_TOP = 0.1


def _warn_thick_top(top_tau):
    """Warns if the top rays absorb, i.e. the atmosphere needs extending.

    Keyed (warn_once) on the order of magnitude of the top rays' optical
    depth as well as the number of wavelengths, so a much thicker top warns
    again (the absorbed fraction saturates at 100%, the optical depth
    doesn't).

    Args:
      top_tau: (nw,) largest optical depth of the top two rays at each
        wavelength.
    """
    top_tau = np.asarray(top_tau, float)
    frac = -np.expm1(-top_tau)
    n = int(np.sum(frac > _THICK_TOP))
    if n:
        worst = float(top_tau.max())
        log_lib.warn_once(_logger,
                          'the atmosphere is optically thick near its top at '
                          '%d of %d wavelengths (the top rays absorb up to '
                          '%.0f%%, optical depth up to %.3g): depths there '
                          'come out low, missing the absorption above the '
                          'grid (strong line cores, typically; hundreds of '
                          'ppm on the tutorial GCM). Extend it upward: '
                          'atm.extend_top(scale_heights) (or read_rm(..., '
                          'extend_top=5)). (Shown again only if many more '
                          'wavelengths are affected, or the top is much '
                          'thicker.)',
                          n,
                          top_tau.size,
                          100 * float(frac.max()),
                          worst,
                          key=('thick top', log_lib.magnitude(n, 4.0),
                               log_lib.magnitude(worst, 10.0)))


def _check_cloud_range(ca, dtype):
    """Raises if a cloud's extinction can't be held in dtype.

    Args:
      ca: clouds.CloudArrays.
      dtype: The model's precision.

    Raises:
      ValueError: If extinction x efficiency reaches dtype's largest value
        / 1e6 (path lengths reach ~1e6 m), which would give inf * 0 = NaN.
    """
    biggest = float(np.max(ca.fields)) * float(np.max(np.abs(ca.ext)))
    limit = float(np.finfo(dtype).max) / 1e6
    if not biggest < limit:
        raise ValueError(
            f'cloud extinction up to {biggest:.3g} 1/m overflows '
            f'{np.dtype(dtype).name} (optical depths reach ~1e6 x that); '
            f'clouds.OPAQUE_KAPPA = {clouds_lib.OPAQUE_KAPPA:g} 1/m is '
            'already opaque, or use dtype=np.float64')


def _fast(lat,
          lon,
          z,
          T,
          P,
          u,
          v,
          opacity,
          r_planet,
          r_star,
          phases,
          doppler,
          wind,
          rotation,
          rotation_period_days,
          meta,
          lon_step,
          shell,
          convention,
          chunk,
          max_memory_gb,
          vmax,
          dtype,
          clouds=(),
          latitude_drift=True,
          kappa_blend=None):
    """Runs TransmissionModel on the atmosphere once.

    Updates meta in place.

    Returns:
      (depth [ppm], shape (nphase, nw); limb depths [ppm], (nphase, 2, nw)
      [evening, morning]).
    """
    grid = _Grid(lat, lon, z, T, P, u, v)
    model = TransmissionModel(grid,
                              opacity,
                              r_star,
                              r_planet=r_planet,
                              phase=phases,
                              doppler=doppler,
                              rotation_period_days=rotation_period_days,
                              wind=wind,
                              rotation=rotation,
                              lon_step=lon_step,
                              shell=shell,
                              convention=convention,
                              chunk=chunk,
                              max_memory_gb=max_memory_gb,
                              vmax=vmax,
                              dtype=dtype,
                              latitude_drift=latitude_drift,
                              kappa_blend=kappa_blend)
    depth, info = model._depth(grid, clouds)
    limbs = info.pop('limbs')
    meta.update(model.meta, **info)
    meta['grid'] = list(model.grid_shape)
    return depth, limbs


@dataclasses.dataclass(eq=False)
class _Grid:
    """The atmosphere fields TransmissionModel reads, as plain arrays.

    Attributes:
      lat: Latitudes [deg].
      lon: Longitudes [deg].
      z: Level altitudes [m].
      temperature: (nlat, nlon, ntau) temperature [K].
      pressure: (nlat, nlon, ntau) pressure [Pa].
      vel_ew: (nlat, nlon, ntau) east-west wind [m/s].
      vel_ns: (nlat, nlon, ntau) north-south wind [m/s].
    """
    lat: np.ndarray
    lon: np.ndarray
    z: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    vel_ew: np.ndarray
    vel_ns: np.ndarray

    def validate(self):
        """Returns self: transmission() validated the atmosphere already."""
        return self


@dataclasses.dataclass(eq=False)
class LimbMap:
    """Every ray's transmittance on the sky (TransmissionModel.limb_map).

    For light curves through ingress and egress, where the star sees one
    limb before the other: the planet as an opaque disc of core_radius_m
    plus annular sectors, one per ray (latitude row x level x limb), each of
    area area_m2 at radius radius_m and position angle position_angle_rad,
    transmitting the fraction transmittance of the starlight behind it. At
    mid-transit, depth = (pi core_radius^2 + sum over rays of
    (1 - transmittance) x area) / (pi r_star^2) (depth_ppm()).

    The sky frame: x along the planet's orbital motion, y toward the
    orbit's normal (the planet's north pole; edge-on orbit), position angles
    from +x toward +y. The morning (west) limb faces +x and leads at
    ingress: its row at latitude lat is at angle lat; the evening (east)
    limb trails, at pi - lat.

    Attributes:
        wavelength_um: (nw,) wavelengths [um].
        phase_deg: (nphase,) orbital phases [deg].
        transmittance: (nphase, 2, nlat, ntau, nw) exp(-tau) of each ray,
            limbs [evening (east), morning (west)], rays from the top level
            down (an opaque deck's silhouette folded in).
        radius_m: (ntau,) each ray's (tangent) radius [m].
        area_m2: (nlat, ntau) each ray's share of the sky [m^2], per limb
            (its latitude band x its annulus, trapezoid in r^2).
        position_angle_rad: (2, nlat) each limb row's position angle.
        core_radius_m: Radius of the opaque disc below the rays [m].
        r_star: Stellar radius [m].
        meta: Run metadata.
    """
    wavelength_um: np.ndarray
    phase_deg: np.ndarray
    transmittance: np.ndarray
    radius_m: np.ndarray
    area_m2: np.ndarray
    position_angle_rad: np.ndarray
    core_radius_m: float
    r_star: float
    meta: dict = dataclasses.field(default_factory=dict)

    def depth_ppm(self):
        """The (nphase, nw) transit depth [ppm] the map implies."""
        occ = 1.0 - self.transmittance
        blocked = np.pi * self.core_radius_m**2 + np.einsum(
            'qklj...,lj->q...', occ, self.area_m2)
        return 1e6 * blocked / (np.pi * self.r_star**2)


def _fine_columns(lon, lon_step):
    """The model's columns for lon_step, on the GCM's own longitude range.

    fast_transit.fine_lon's cell-centred grid (starting from -180), moved
    onto the branch [lon[0], lon[0] + 360) of the GCM grid lon and sorted,
    so results by longitude come out in the GCM's own convention (e.g.
    0..360). Warns if lon_step is coarser than the GCM's own spacing: the
    resampled columns then sample the GCM's columns (interpolating between
    them) instead of averaging them, so a feature narrower than lon_step
    can be missed or partly missed.
    """
    fine = fast_transit.fine_lon(lon_step)
    lon = np.asarray(lon, float)
    out = np.sort(lon[0] + (fine - lon[0]) % 360.0)
    native = np.diff(np.append(lon, lon[0] + 360.0)).max()
    if 360.0 / out.size > 1.01 * native:
        log_lib.warn_once(
            _logger, 'lon_step=%g deg is coarser than the GCM grid (%.4g deg '
            'apart): the resampled columns interpolate between GCM columns '
            'rather than averaging them, so features narrower than lon_step '
            '(e.g. a one-column cloud) can be missed', lon_step, native)
    return out


class TransmissionModel:
    """The fast backend, set up once and called many times.

    The ray crossings are laid out and the depth function compiled at
    construction, and each call with a new atmosphere on the same grid
    reuses both (spectra.transmission rebuilds them every time). For
    retrievals, parameter sweeps, or anything else that calls the model in
    a loop. The model is tied to its atmosphere's grid (lat, lon and the
    altitude levels z) and raises an error for an atmosphere on another
    grid; with_temperature changes z, so it needs a new model::

        model = spectra.TransmissionModel(atm, opac, r_star=R_STAR,
                                          phase=0.0)
        # Spectrum, as spectra.transmission returns.
        spec = model(atm)
        spec_deck = model(atm, clouds=[clouds.gray_deck(1e-2)])
        # Plain arrays (jax-traceable: jit / grad / vmap it).
        depth = model.depth_ppm(T, P)

    The first argument fixes the grid: lat, lon, the altitude levels z, and
    the planet radius. The atmospheres passed to calls must share them (T,
    P, winds and clouds can change); a different lat, lon or z raises. The
    keywords are spectra.transmission's. vmax (with doppler) is fixed here,
    from the first atmosphere unless given, and checked on every call.

    Attributes:
      lat_in: Latitudes of the input grid [deg].
      lon_in: Longitudes of the input grid [deg].
      z: Level altitudes [m].
      lon_step: Resampling longitude spacing [deg], or None.
      lon: The model's longitude columns [deg] (lon_in, or the resampled
        grid).
      phases: Orbital phases [deg].
      scalar_phase: Whether phase was given as a scalar.
      opacity: The opacity.OpacityTable.
      dtype: Precision of the opacities and the optical-depth products.
      doppler: Whether lookups are Doppler-shifted.
      vmax: Largest allowed abs(line-of-sight velocity) [m/s] (doppler only).
      model: The underlying fast_transit.Transit3D.
      grid_shape: (nlat, nlon, ntau) of the model's columns.
      meta: Run metadata copied into each result.
    """

    def __init__(self,
                 atmosphere,
                 opacity,
                 r_star,
                 r_planet=None,
                 phase=0.0,
                 doppler=False,
                 rotation_period_days=None,
                 wind=True,
                 rotation=True,
                 lon_step=None,
                 shell='linear',
                 convention='obs',
                 chunk=None,
                 max_memory_gb=2.0,
                 vmax=None,
                 dtype=np.float32,
                 bands=None,
                 latitude_drift=True,
                 path_matrix=None,
                 kappa_blend=None):
        """Lays out the ray crossings and compiles the depth function.

        Args are as for transmission(), fast backend: the model is always
        the fast backend, so transmission()'s backend argument doesn't
        exist here, and its per-call arguments go to the calls instead
        (clouds and check_opacity_range to __call__, contribution and
        limb_map; there is no verbose: the model logs no INFO lines).
        bands and path_matrix are ignored (options of the backend's former
        path matrix, accepted so old calls keep working).

        Raises:
          ValueError: If r_planet or the rotation period is missing, or
            for impossible arguments (as transmission()).
          RuntimeError: If JAX's float64 support is off.
        """
        _require_x64()
        atmosphere.validate()
        _check_options(phase, r_star, shell, convention, chunk, max_memory_gb,
                       lon_step, dtype, kappa_blend)
        _warn_c_convention('fast', convention, doppler, phase)
        meta_in = getattr(atmosphere, 'meta', {})
        # A radius taken from the atmosphere's meta: _fields refuses a later
        # atmosphere that says otherwise. An explicit r_planet ignores meta.
        self._meta_r_bottom = (meta_in.get('r_bottom')
                               if r_planet is None else None)
        if r_planet is None:
            r_planet = meta_in.get('r_bottom')
            if r_planet is None:
                raise ValueError('r_planet not given and the atmosphere has no '
                                 'meta["r_bottom"]')
        rotation_period_days = doppler_lib.resolve_rotation_period(
            rotation_period_days, meta_in, doppler and rotation)
        z = np.asarray(atmosphere.z, float)
        lat, lon = np.asarray(atmosphere.lat,
                              float), np.asarray(atmosphere.lon, float)
        geometry.check_lat_lon(lat, lon)
        _check_spectrum_inputs(r_star, r_planet, z,
                               np.atleast_1d(np.asarray(phase, float)), shell)
        self.lat_in, self.lon_in, self.z = lat, lon, z
        self.lon_step = lon_step
        self.lon = lon if lon_step is None else _fine_columns(lon, lon_step)
        self.phases = np.atleast_1d(np.asarray(phase, float))
        self.scalar_phase = np.ndim(phase) == 0
        self.opacity, self.dtype, self.doppler = opacity, dtype, doppler
        if doppler:
            # An upper bound on abs(v_los): fastest wind + equatorial
            # rotation speed at the largest ray radius.
            u, v = (np.asarray(getattr(atmosphere, k, 0.0), float)
                    for k in ('vel_ew', 'vel_ns'))
            bound = _speed_bound(
                u, v, _speed_radius(r_planet, z, shell, 'fast', convention),
                rotation_period_days, wind, rotation)
            doppler_lib.check_line_of_sight_speed(bound)
            if vmax is None:
                # With a margin. It sets how far beyond each wavelength
                # batch the opacity is read, so a tight bound saves work at
                # high R. (No motion at all: no margin, so no edge pixels
                # are dropped, as with raystrike.)
                vmax = 1.1 * bound + 100.0 if bound > 0 else 0.0
        self.vmax = vmax

        tab = fast_transit.TableOpacity(opacity.log10_kappa,
                                        opacity.temperatures,
                                        opacity.pressures_log10,
                                        dtype=dtype)
        self.model = fast_transit.Transit3D(
            lat,
            self.lon,
            z,
            r_planet,
            r_star,
            self.phases,
            opacity.wavelength_um,
            tab,
            chunk=chunk,
            max_memory_gb=max_memory_gb,
            doppler=doppler,
            p_rot=rotation_period_days,
            convention=convention,
            wind=wind,
            rotation=rotation,
            dtype=dtype,
            shell=shell,
            latitude_drift=latitude_drift,
            kappa_blend=kappa_blend,
            **({} if vmax is None else dict(vmax=vmax)))
        self.grid_shape = (lat.size, self.lon.size, z.size)
        self.deck_min_kappa = deck_min_kappa(z, r_planet)
        self.meta = dict(backend='fast',
                         phase=self.phases.tolist(),
                         doppler=doppler,
                         wind=wind,
                         rotation=rotation,
                         rotation_period_days=rotation_period_days,
                         r_planet=float(r_planet),
                         r_star=float(r_star),
                         n_wavelength=int(opacity.lambdas.size),
                         opacity=copy.deepcopy(opacity.meta),
                         shell=shell,
                         convention=convention,
                         lon_step=lon_step,
                         n_pairs=int(self.model.npair),
                         chunk=int(self.model.chunk),
                         kappa_blend=self.model.kappa_blend,
                         latitude_drift=bool(latitude_drift))
        if doppler:
            self.meta['vmax'] = float(vmax)

        m = self.model

        def f(arrs, T, P, u, v, clouds, deck=None):
            """The depth, the top-ray check and the limbs' depths, for jit."""
            return m.depth(T,
                           P,
                           *((u, v) if doppler else ()),
                           clouds=clouds,
                           arrs=arrs,
                           deck=deck,
                           return_top=True,
                           return_limbs=True)

        self._jit = jax.jit(f)
        self._loo = {}
        self._map_jit = None

    def _fields(self, atmosphere):
        """Returns the atmosphere's T, P, u, v as float arrays.

        Raises:
          ValueError: If the atmosphere's grid (shape, or its lat, lon or z
            values) or its meta['r_bottom'] is not the model's, or it has
            P <= 0 cells.
        """
        T, P = (np.asarray(getattr(atmosphere, k), float)
                for k in ('temperature', 'pressure'))
        if T.shape != (self.lat_in.size, self.lon_in.size, self.z.size):
            raise ValueError(
                f"atmosphere grid {T.shape} is not the model's "
                f'{(self.lat_in.size, self.lon_in.size, self.z.size)}')
        # Same shape is not enough: the crossings were laid out for these
        # coordinates.
        for name, mine in (('lat', self.lat_in), ('lon', self.lon_in),
                           ('z', self.z)):
            theirs = getattr(atmosphere, name, None)
            if theirs is not None and not np.array_equal(
                    np.asarray(theirs, float), mine):
                raise ValueError(
                    f"the atmosphere's {name} grid differs from the model's "
                    '(same shape, different values); build a new '
                    'TransmissionModel for it')
        r_bottom = getattr(atmosphere, 'meta', {}).get('r_bottom')
        if self._meta_r_bottom is not None and r_bottom != self._meta_r_bottom:
            raise ValueError(
                f"the atmosphere's meta['r_bottom'] = {r_bottom!r} m differs "
                f"from the {self._meta_r_bottom!r} m the model was built "
                'with, and the model keeps its radius; build a new '
                'TransmissionModel for it')
        u = np.asarray(getattr(atmosphere, 'vel_ew', np.zeros_like(P)), float)
        v = np.asarray(getattr(atmosphere, 'vel_ns', np.zeros_like(P)), float)
        if np.any(P <= 0):
            raise ValueError('atmosphere has P <= 0 cells')
        return T, P, u, v

    def _resample(self, x, log=False):
        """Resamples x onto the model's columns if lon_step is set."""
        return x if self.lon_step is None else np.asarray(
            fast_transit.resample_lon(x, self.lon_in, self.lon, log=log))

    def _depth(self, atmosphere, clouds=()):
        """Returns the (nphase, nw) depth [ppm] and a dict of per-call info.

        info['limbs'] holds the (nphase, 2, nw) [evening (east), morning
        (west)] limb depths [ppm]. Warns (once) if the top of the grid is
        optically thick.
        """
        args, cloud_args, info = self._inputs(atmosphere, clouds)
        depth, top, limbs = self._jit(self.model.arrs, *args, cloud_args,
                                      info.pop('deck'))
        _warn_thick_top(np.asarray(top))
        info['limbs'] = np.asarray(limbs)
        return np.asarray(depth), info

    def _on_columns(self, cloud_list, T, P):
        """Puts the clouds on the model's columns.

        With lon_step, clouds whose field is a function of (T, P) are
        evaluated on the resampled columns (interpolating a deck's 0 / opaque
        field would smear its edge); array fields are interpolated linearly
        in longitude, as T is (so a column halfway between two GCM columns
        takes half of each, with no bias toward either); BinnedCloud fields
        and table rows (bin indices cannot be interpolated) are taken from
        the nearest GCM column, ties going to the one further east.

        Args:
          cloud_list: Clouds (clouds.as_list).
          T: (nlat, nlon, ntau) temperature on the GCM's columns [K].
          P: (nlat, nlon, ntau) pressure on the GCM's columns [Pa].

        Returns:
          The clouds, each with an array field on the model's columns.
        """
        if self.lon_step is None:
            return cloud_list
        T_r, P_r = self._resample(T), self._resample(P, log=True)
        # The nearest GCM column (for BinnedCloud), from lon_bracket's
        # weight: w >= 0.5 picks the column to the east.
        m, mn, w = (np.asarray(a) for a in fast_transit.lon_bracket(
            self.lon_in,
            self.lon % 360.0))
        near = np.where(w >= 0.5, mn, m)
        out = []
        for c in cloud_list:
            if isinstance(c, clouds_lib.BinnedCloud):
                out.append(
                    dataclasses.replace(c,
                                        field=np.asarray(c.field)[:, near],
                                        bin=np.asarray(c.bin)[:, near]))
            elif callable(c.field):
                out.append(dataclasses.replace(c, field=c.field_on(T_r, P_r)))
            else:
                field = clouds_lib.check_field(c.name, c.field, np.shape(T))
                out.append(
                    dataclasses.replace(c,
                                        field=np.asarray(
                                            fast_transit.resample_lon(
                                                field, self.lon_in,
                                                self.lon))))
        return out

    def _inputs(self, atmosphere, clouds=()):
        """Builds the jitted function's arguments for an atmosphere.

        Opaque gray decks (kappa >= self.deck_min_kappa: a chord across one
        level below the top has optical depth >~ 30) become hard surfaces
        (their top pressures, passed separately: info['deck']) with
        shell='linear'; other clouds are extinction. (A deck as extinction
        is biased high wherever it is optically thick within a level: any
        weight on an opaque neighbour makes a crossing opaque.)

        Returns:
          ([T, P, u, v] on the model's columns, the clouds' (fields, bins,
          ext) or None, info).

        Raises:
          ValueError: If doppler is on and the line-of-sight speeds exceed
            vmax or 0.01 c, or are not finite; or if a cloud's extinction
            overflows the model's dtype.
        """
        T, P, u, v = self._fields(atmosphere)
        clouds = resolve_clouds(atmosphere, clouds)
        cloud_list = list(clouds)
        tops = []
        if self.model.shell == 'linear':
            tops = [
                clouds_lib.opaque_deck_top_pa(c, self.deck_min_kappa)
                for c in cloud_list
            ]
            cloud_list = [c for c, t in zip(cloud_list, tops) if t is None]
            tops = [t for t in tops if t is not None]
        names = [c.name for c in clouds]
        cloud_list = self._on_columns(cloud_list, T, P)
        T, P, u, v = self._resample(T), self._resample(
            P, log=True), self._resample(u), self._resample(v)
        ca = clouds_lib.prepare(cloud_list, T, P, self.opacity.wavelength_um)
        cloud_args = None
        if ca is not None:
            _check_cloud_range(ca, self.dtype)
            cloud_args = (ca.fields, ca.bins, ca.ext)
        dt = self.dtype
        # Cold columns' isothermal extensions reach pressures float32 can't
        # hold (below ~1e-38 Pa): floor them first. Below the opacity
        # table's lowest pressure kappa falls as P, so at the floor (>= 3
        # dex below it) such cells add nothing measurable either way.
        floor = min(
            float(np.finfo(dt).tiny) * 1e6,
            float(self.opacity.pressures[0]) * 1e-3)
        args = [jnp.asarray(x, dt) for x in (T, np.maximum(P, floor), u, v)]
        info = dict(clouds=names, deck=jnp.asarray(tops, dt) if tops else None)
        if self.doppler:
            # Check the bound exactly: a shift beyond the padding would
            # silently be clipped.
            # (Each crossing cell's wind projected at the crossing's own
            # longitude: Transit3D.velocity_range.)
            vlo, vhi = self.model.velocity_range(args[2], args[3])
            v_los = max(abs(float(vlo)), abs(float(vhi)))
            _warn_shear(np.asarray(self.model.velocities(args[2], args[3])),
                        self.model)
            # (No warning: this atmosphere's winds were bounded at
            # construction, or exceed vmax below.)
            doppler_lib.check_line_of_sight_speed(v_los, warn=False)
            if v_los > self.vmax:
                raise ValueError(
                    f'line-of-sight speeds reach {v_los:.0f} m/s, above '
                    f'vmax={self.vmax:.0f} m/s')
            info['v_los_max'] = v_los
        return args, cloud_args, info

    def contribution(self, atmosphere, by='level', clouds=None):
        """Computes a leave-one-out contribution function.

        As in petitRADTRANS: the transit depth is recomputed with each
        level, latitude row or longitude column made transparent in turn,
        gas and clouds, through the full 3D ray geometry. A ray crossing
        blends cells that can belong to two groups (two columns, two
        latitude rows); each group loses its share of the crossing's
        optical depth (fast_transit.Transit3D.depth_leave_one_out), so the
        groups' removed optical depths add up to the whole. This costs one
        extra pass over the crossings per group per wavelength batch (no
        new geometry; kappa is computed once), so ~ntau times a depth()
        call for by='level'.

        The deltas add up to the depth only where the atmosphere is
        optically thin. Where it is thick, a removed group stays hidden
        behind its still-opaque neighbours, so its delta is small and the
        deltas sum to much less than the depth (5-45% of it for a thick
        3 x 3 x 5-cell cloud); the peaks still mark where the opacity is,
        but Contribution.normalized rescales the shortfall away. With
        lon_step, by='lon' groups the model's resampled columns (on the
        GCM's own longitude range).

        The deltas are differences of nearly equal depths: on a float32
        model (the default dtype) they carry ~0.01-0.2 ppm of rounding, so
        build the model with dtype=np.float64 for small contributions
        (spectra.transmission_contribution does).

        Args:
          atmosphere: An atmosphere on the model's grid.
          by: 'level', 'lat' or 'lon'.
          clouds: Clouds, as for transmission().

        Returns:
          A results.Contribution; delta[g] = depth - depth without group g
          [ppm] (>= 0: removing opacity only lowers the depth).

        Raises:
          ValueError: If by is unknown, or the result is impossible (as
            transmission()).
        """
        atmosphere.validate()
        groups, n_groups = self.model.pair_groups(by)
        if by not in self._loo:
            m, doppler = self.model, self.doppler

            def f(arrs, T, P, u, v, clouds, groups, deck=None):
                """Leave-one-out depths as a function of arrays, for jit."""
                return m.depth_leave_one_out(T,
                                             P,
                                             *((u, v) if doppler else ()),
                                             groups=groups,
                                             n_groups=n_groups,
                                             clouds=clouds,
                                             arrs=arrs,
                                             deck=deck)

            self._loo[by] = jax.jit(f)
        t0 = time.time()
        args, cloud_args, info = self._inputs(atmosphere, clouds)
        deck = info.pop('deck')
        base, wo = (np.asarray(x) for x in self._loo[by](
            self.model.arrs, *args, cloud_args, groups, deck))
        # (G, nphase, nw).
        delta = base[None] - wo
        _check_depth(base, delta)
        if self.scalar_phase:
            base, delta = base[0], delta[:, 0]
        m = self.model
        P = np.asarray(args[1])
        if by == 'level':
            coord = self.z
            # Representative pressure of each level: the median over the
            # columns the rays cross there.
            pres = np.array([
                np.median(P[:, m.pm[m.pk == k],
                            k]) if np.any(m.pk == k) else np.median(P[..., k])
                for k in range(m.ntau)
            ]) / 1e5
        else:
            coord = self.lat_in if by == 'lat' else self.lon
            pres = np.full(coord.size, np.nan)
        meta = copy.deepcopy(dict(self.meta,
                    **info,
                    by=by,
                    quantity='transit depth [ppm]',
                    grid=list(self.grid_shape),
                    seconds=time.time() - t0))
        wavelength = self.opacity.wavelength_um.copy()
        if self.doppler:
            wavelength, (delta,
                         base) = _apply_doppler_trim(wavelength, [delta, base],
                                                     self.vmax, meta)
        return results.Contribution(wavelength, np.asarray(coord, float), pres,
                                    delta, base, meta)

    def depth_ppm(self, T, P, u=None, v=None, clouds=None):
        """Computes the depth from plain arrays, with no checks.

        The arrays are on the model's own columns (after any lon_step
        resampling), with no checks or conversions, so this is
        jax-traceable.

        Args:
          T: (nlat, nlon, ntau) temperature [K].
          P: (nlat, nlon, ntau) pressure [Pa].
          u: East-west wind [m/s] (doppler only).
          v: North-south wind [m/s] (doppler only).
          clouds: None, or (fields, bins, ext) on the model's columns
            (clouds.prepare(...).fields, .bins, .ext).

        Returns:
          (nphase, nw) depth [ppm]. With doppler, all NaN if a
          line-of-sight speed exceeds the model's vmax by more than the
          padding's margin of a few pixels (fast_transit.DOPPLER_PAD_MARGIN;
          the shift would otherwise be clipped silently; a speed between
          vmax and that is not flagged): build the model with a vmax that
          bounds every wind and rotation rate you will pass. Unlike
          __call__, nothing is trimmed: with doppler the outer pixels (where
          shifts up to vmax read beyond the opacity table; see
          _doppler_trim) are unreliable. Clouds here are
          all extinction (an opaque deck is not made a hard surface, as
          __call__ does).
        """
        return self._jit(self.model.arrs, T, P, u, v, clouds)[0]

    def limb_map(self, atmosphere, clouds=None):
        """Returns every ray's transmittance on the sky, as a LimbMap.

        For ingress / egress light curves (see LimbMap for the sky frame:
        the morning limb leads at ingress). The rays are the ones the depth
        is computed from: LimbMap.depth_ppm() reproduces this model's depth
        (to rounding). With doppler, the edge pixels are trimmed as in
        __call__.

        Args:
          atmosphere: An atmosphere on the model's grid.
          clouds: Clouds, as for transmission().

        Returns:
          A LimbMap.
        """
        atmosphere.validate()
        args, cloud_args, info = self._inputs(atmosphere, clouds)
        m, doppler = self.model, self.doppler
        if self._map_jit is None:

            def g(arrs, T, P, u, v, clouds, deck=None):
                return m.sky_transmittance(T,
                                           P,
                                           *((u, v) if doppler else ()),
                                           clouds=clouds,
                                           arrs=arrs,
                                           deck=deck)

            self._map_jit = jax.jit(g)
        trans = np.asarray(
            self._map_jit(m.arrs, *args, cloud_args, info.pop('deck')))
        lat = np.radians(np.asarray(m.lat, float))
        meta = copy.deepcopy(
            dict(self.meta, **info, grid=list(self.grid_shape)))
        wavelength = self.opacity.wavelength_um.copy()
        if self.doppler:
            wavelength, (trans,) = _apply_doppler_trim(wavelength, [trans],
                                                       self.vmax, meta)
        return LimbMap(wavelength_um=wavelength,
                       phase_deg=self.phases.copy(),
                       transmittance=trans,
                       radius_m=m.r_planet + np.asarray(m.alt, float),
                       area_m2=np.asarray(m.wgt, float) * np.pi * m.r_star**2,
                       position_angle_rad=np.stack([np.pi - lat, lat]),
                       core_radius_m=float(np.sqrt(m.core) * m.r_star),
                       r_star=float(m.r_star),
                       meta=meta)

    def __call__(self, atmosphere, clouds=None, check_opacity_range=True):
        """Computes the spectrum of an atmosphere on the model's grid.

        Args:
          atmosphere: An atmosphere on the model's grid.
          clouds: Clouds, as for transmission().
          check_opacity_range: Check that the atmosphere lies inside the
            opacity table.

        Returns:
          A results.Spectrum; depth (nw,) for a scalar phase, else
          (nphase, nw).

        Raises:
          ValueError: If the atmosphere is not on the model's grid, or the
            result is impossible (as transmission()).
        """
        atmosphere.validate()
        t0 = time.time()
        if check_opacity_range:
            # (Called many times, e.g. in a retrieval: warnings only.)
            self.opacity.check_covers(np.asarray(atmosphere.temperature),
                                      np.asarray(atmosphere.pressure),
                                      mask=getattr(atmosphere, 'native_mask',
                                                   None),
                                      verbose=False)
        depth, info = self._depth(atmosphere, clouds)
        _check_depth(depth)
        limbs = info.pop('limbs')
        evening, morning = limbs[:, 0], limbs[:, 1]
        if self.scalar_phase:
            depth, evening, morning = depth[0], evening[0], morning[0]
        meta = copy.deepcopy(
            dict(self.meta,
                 **info,
                 grid=list(self.grid_shape),
                 seconds=time.time() - t0))
        wavelength = self.opacity.wavelength_um.copy()
        if self.doppler:
            wavelength, (depth, evening, morning) = _apply_doppler_trim(
                wavelength, [depth, evening, morning], self.vmax, meta)
        return results.Spectrum(wavelength,
                                depth,
                                meta,
                                depth_evening_ppm=evening,
                                depth_morning_ppm=morning)


def _raystrike(lat, lon, z, T, P, u, v, opacity, r_planet, r_star, phases,
               doppler, wind, rotation, rotation_period_days, meta, shell,
               max_memory_gb):
    """Runs raystrike.py on the atmosphere.

    The depth is taken batch by batch (raystrike.raystrike_tau_batches), so
    the full (nw, nlat, ntau) optical depths are never held at once.
    Updates meta in place.

    Returns:
      (depth [ppm], shape (1, nw); limb depths [ppm], (1, 2, nw) [evening,
      morning]: each limb's rays used for both halves of the disc).

    Raises:
      ValueError: If more than one phase is given.
    """
    if phases.size != 1:
        raise ValueError("backend='raystrike' takes one phase per call")
    east, west = fast_transit.limb_centers(float(phases[0]))
    ds = fast_transit.ds_from_alt(z)
    meta.update(shell=shell, convention='c')
    # The tangent radii raystrike used.
    r_levels = r_planet + ds.sum() - np.cumsum(ds)
    depth = np.empty(opacity.lambdas.size)
    limbs = np.empty((2, opacity.lambdas.size))
    # Largest absorbed fraction of the top two rays (the thick-top check).
    top = np.empty(opacity.lambdas.size)
    for sl, tau_e, tau_w in raystrike.raystrike_tau_batches(
            P,
            T,
            u,
            v,
            lat,
            lon,
            r_planet,
            ds,
            opacity.lambdas,
            opacity,
            opacity.log10_kappa,
            east,
            west,
            p_rot=rotation_period_days,
            doppler=doppler,
            wind=wind,
            rotation=rotation,
            shell=shell,
            max_memory_gb=max_memory_gb):
        top[sl] = np.maximum(
            np.asarray(tau_e)[..., :2].max(axis=(1, 2)),
            np.asarray(tau_w)[..., :2].max(axis=(1, 2)))

        def disc(te, tw, sl=sl):
            """Depth [ppm] with these east and west optical depths."""
            if shell == 'linear':
                return 1e6 * np.asarray(
                    flux.transmission_depth_levels(jnp.asarray(te),
                                                   jnp.asarray(tw), r_levels,
                                                   r_star, lat))
            # flux.transmission_spectrum returns percent; its stellar
            # intensity cancels in the depth (t_star is a placeholder).
            return 1e4 * np.asarray(
                flux.transmission_spectrum(jnp.asarray(te), jnp.asarray(tw), ds,
                                           r_planet, r_star, 5000.0, lat,
                                           jnp.asarray(opacity.lambdas[sl])))

        depth[sl] = disc(tau_e, tau_w)
        # Each limb all the way round.
        limbs[0, sl] = disc(tau_e, tau_e)
        limbs[1, sl] = disc(tau_w, tau_w)
    _warn_thick_top(top)
    return depth[None], limbs[None]


def transmission_contribution(atmosphere,
                              opacity,
                              r_star,
                              by='level',
                              clouds=None,
                              dtype=np.float64,
                              verbose=True,
                              check_opacity_range=True,
                              backend='fast',
                              **kw):
    """Computes a leave-one-out transmission contribution in one call.

    Wraps TransmissionModel.contribution. Runs in float64 by default: the
    contributions are differences of nearly equal depths, and float32
    rounding (~0.01-0.2 ppm) would swamp the small ones.

    Args:
      atmosphere: The atmosphere.
      opacity: opacity.OpacityTable.
      r_star: Stellar radius [m].
      by: 'level', 'lat' or 'lon'.
      clouds: Clouds, as for transmission().
      dtype: Model precision.
      verbose: Log a one-line timing summary (at INFO), as transmission().
      check_opacity_range: Warn about cells outside the opacity table, as
        transmission().
      backend: Only 'fast' (the raystrike backend has no contributions).
      **kw: spectra.transmission's other fast-backend keywords (phase,
        doppler, lon_step, shell, ...).

    Returns:
      A results.Contribution.

    Raises:
      ValueError: If backend is not 'fast'; as TransmissionModel and its
        contribution method.
    """
    if backend != 'fast':
        raise ValueError("transmission_contribution has only backend='fast' "
                         f'(not {backend!r})')
    known = set(inspect.signature(TransmissionModel.__init__).parameters)
    unknown = sorted(set(kw) - known)
    if unknown:
        raise TypeError(
            f'transmission_contribution() got unexpected keyword argument(s) '
            f'{", ".join(map(repr, unknown))} (it takes by, clouds, dtype, '
            'verbose, check_opacity_range, backend and the fast-backend '
            "keywords of transmission(): phase, doppler, lon_step, shell, ...)")
    t0 = time.time()
    if check_opacity_range:
        opacity.check_covers(np.asarray(atmosphere.temperature, float),
                             np.asarray(atmosphere.pressure, float),
                             mask=getattr(atmosphere, 'native_mask', None),
                             verbose=verbose)
    kw['dtype'] = dtype
    out = TransmissionModel(atmosphere, opacity, r_star,
                            **kw).contribution(atmosphere,
                                               by=by,
                                               clouds=clouds)
    if verbose:
        _logger.info('transmission contribution (by %s): %d wavelengths: %.1f '
                     's', by, opacity.lambdas.size, time.time() - t0)
    return out
