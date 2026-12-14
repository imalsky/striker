# size-limit-ok: the maintainer's module (926 lines upstream), kept whole.
"""What the spectra functions return, and saving / loading them (HDF5).

The result classes::

  Spectrum           transit depth (spectra.transmission)
  EmissionSpectrum   planet / star flux, thermal and reflected
                     (spectra.emission)
  PhaseCurve         emission spectra at a set of phases (spectra.phase_curve)
  Contribution       a leave-one-out contribution function
                     (transmission_contribution, emission_contribution)

Each has .save(path); load(path) reads any of them back.
"""
import copy
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import pickle
import stat
import uuid

import h5py
import numpy as np

from striker.utils import constants
from striker.utils import log
from striker.utils import paths
from striker.utils import spectral

_logger = log.get_logger(__name__)

FORMAT_VERSION = 1


def _copy_meta(meta):
    """A deep copy of a result's metadata, so results share nothing mutable.

    Values that can't be deep-copied (rare: e.g. an open file handle) are
    kept as they are.
    """
    if meta is None:
        return {}
    try:
        return copy.deepcopy(meta)
    except Exception:  # pylint: disable=broad-except
        out = {}
        for k, v in dict(meta).items():
            try:
                out[k] = copy.deepcopy(v)
            except Exception:  # pylint: disable=broad-except
                out[k] = v
        return out


class _Saveable:
    """Mixin giving the result classes a .save method.

    Each result keeps its own deep copy of the meta dict it was given, so
    editing one result's meta (or the model's, or the opacity table's) never
    changes another's.
    """

    def __post_init__(self):
        if self.meta is not None and not isinstance(self.meta, dict):
            raise ValueError(f'{type(self).__name__}.meta must be a dict, not '
                             f'a {type(self.meta).__name__}')
        self.meta = _copy_meta(self.meta)
        errors = []
        for field in dataclasses.fields(self):
            if field.name == 'meta':
                continue
            value = getattr(self, field.name)
            if value is None:
                if _required(field):
                    errors.append(f'{field.name} is required (got None)')
                continue
            if not hasattr(value, 'dtype'):
                # Lists and tuples become arrays (an in-place edit of a list
                # field could not reach views of it).
                value = np.asarray(value)
                setattr(self, field.name, value)
            if np.dtype(value.dtype).kind not in 'biuf':
                errors.append(f'{field.name} holds {value.dtype} values; '
                              'result fields must be real numbers')
        if errors:
            raise ValueError(f'invalid {type(self).__name__}: ' +
                             '; '.join(errors))
        errors = self._shape_errors()
        if errors:
            raise ValueError(f'inconsistent {type(self).__name__}: ' +
                             '; '.join(errors))

    def _shape_errors(self):
        """Returns a list of shape inconsistencies (empty if none)."""
        return []

    def save(self, path, overwrite=False):
        """Writes the result to an HDF5 file.

        Read it back with striker.spectra.load(path).

        Args:
            path: Output file path.
            overwrite: Replace an existing file at path.

        Returns:
            The path, as a pathlib.Path.
        """
        return save(self, path, overwrite=overwrite)


@dataclasses.dataclass(eq=False)
class Spectrum(_Saveable):
    """A transit-depth spectrum (spectra.transmission).

    The two limbs separately: the evening (east) limb is at longitude
    90 - phase, the morning (west) limb at 270 - phase; the morning limb
    leads at ingress. Each limb's depth is the depth the planet would have
    if that limb went all the way round (catwoman's semicircle convention:
    sqrt(depth) is that limb's effective radius over R_star), so
    depth_ppm = (depth_evening_ppm + depth_morning_ppm) / 2 (to rounding).

    Attributes:
        wavelength_um: (nw,) wavelengths [um].
        depth_ppm: (nw,) or (nphase, nw) transit depth [ppm].
        meta: Run metadata.
        depth_evening_ppm: The evening (east) limb's depth [ppm], shaped as
            depth_ppm, or None (results saved before it existed).
        depth_morning_ppm: The morning (west) limb's depth [ppm], likewise.
    """
    wavelength_um: np.ndarray
    depth_ppm: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)
    depth_evening_ppm: np.ndarray = None
    depth_morning_ppm: np.ndarray = None

    @property
    def depth(self):
        """The transit depth as a fraction."""
        return self.depth_ppm * 1e-6

    def _shape_errors(self):
        nw = np.size(self.wavelength_um)
        errors = _last_axis_errors(
            self, nw, ('depth_ppm', 'depth_evening_ppm', 'depth_morning_ppm'))
        if np.ndim(self.depth_ppm) not in (1, 2):
            errors.append(f'depth_ppm has shape {np.shape(self.depth_ppm)}; '
                          'it must be (nw,) or (nphase, nw)')
        for name in ('depth_evening_ppm', 'depth_morning_ppm'):
            a = getattr(self, name)
            if a is not None and np.shape(a) != np.shape(self.depth_ppm):
                errors.append(f'{name} has shape {np.shape(a)}; it must be '
                              f'shaped as depth_ppm, {np.shape(self.depth_ppm)}')
        phase = self.meta.get('phase')
        if phase is not None and np.ndim(self.depth_ppm) == 2:
            rows = np.shape(self.depth_ppm)[0]
            if np.size(phase) != rows:
                errors.append(f"meta['phase'] has {np.size(phase)} entries; "
                              f'depth_ppm has {rows} rows (one per phase)')
        return errors

    @property
    def phase_deg(self):
        """The orbital phase(s) [deg] (meta['phase']) as an array, or None.

        One entry per row of a (nphase, nw) depth_ppm.
        """
        phase = self.meta.get('phase')
        return None if phase is None else np.atleast_1d(
            np.asarray(phase, float))


@dataclasses.dataclass(eq=False)
class EmissionSpectrum(_Saveable):
    """An emission spectrum at one orbital phase (spectra.emission).

    Attributes:
        wavelength_um: (nw,) wavelengths [um].
        fp_fs_ppm: (nw,) planet / star flux ratio [ppm], thermal + reflected.
        thermal_flux: (nw,) the planet's thermal flux at its surface
            [W m^-2 Hz^-1].
        reflected_flux: (nw,) reflected starlight, same units.
        meta: Run metadata.
        emitting_radius_m: (nw,) the radius the disc-averaged flux is
            spread over in fp_fs_ppm [m] (spectra.emission's
            emitting_radius), or None (results saved before it existed).
        column_thermal: With emission(return_columns=True): (nw, nlat,
            nlon) each column's thermal intensity [W m^-2 Hz^-1 sr^-1], 0
            behind the limb; otherwise None.
        column_reflected: The same for reflected light.
        column_area_m2: (nlat, nlon) each column's projected area on the
            sky [m^2] (they sum to pi r_planet^2).
        limb_intensity: (2 [evening, morning], nlat, ntau, nw) each limb
            ray's intensity [W m^-2 Hz^-1 sr^-1], with
            emitting_radius='limb'. float32, as the limb integral is
            computed (and saved) in float32.
        limb_area_m2: (nlat, ntau) each limb ray's projected area [m^2]
            (per limb).
    """
    wavelength_um: np.ndarray
    fp_fs_ppm: np.ndarray
    thermal_flux: np.ndarray
    reflected_flux: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)
    emitting_radius_m: np.ndarray = None
    column_thermal: np.ndarray = None
    column_reflected: np.ndarray = None
    column_area_m2: np.ndarray = None
    limb_intensity: np.ndarray = None
    limb_area_m2: np.ndarray = None

    def _shape_errors(self):
        nw = np.size(self.wavelength_um)
        errors = _last_axis_errors(
            self, nw, ('fp_fs_ppm', 'thermal_flux', 'reflected_flux',
                       'emitting_radius_m', 'limb_intensity'))
        for name in ('column_thermal', 'column_reflected'):
            a = getattr(self, name)
            if a is not None and (np.ndim(a) != 3 or np.shape(a)[0] != nw):
                errors.append(f'{name} has shape {np.shape(a)}; it must be '
                              f'(nw, nlat, nlon), with nw = {nw}')
        ct, cr = self.column_thermal, self.column_reflected
        if ct is not None and cr is not None and np.shape(ct) != np.shape(cr):
            errors.append(f'column_reflected has shape {np.shape(cr)}; '
                          f'column_thermal has {np.shape(ct)}')
        cols = ct if ct is not None else cr
        area = self.column_area_m2
        if area is not None and cols is not None and (np.shape(area) !=
                                                      np.shape(cols)[1:]):
            errors.append(f'column_area_m2 has shape {np.shape(area)}; it '
                          f'must be (nlat, nlon) = {np.shape(cols)[1:]}')
        li, la = self.limb_intensity, self.limb_area_m2
        if li is not None and (np.ndim(li) != 4 or np.shape(li)[0] != 2):
            errors.append(f'limb_intensity has shape {np.shape(li)}; it must be '
                          '(2 [evening, morning], nlat, ntau, nw)')
        elif li is not None and la is not None and (np.shape(la) !=
                                                    np.shape(li)[1:3]):
            errors.append(f'limb_area_m2 has shape {np.shape(la)}; it must '
                          f'be (nlat, ntau) = {np.shape(li)[1:3]}')
        return errors


@dataclasses.dataclass(eq=False)
class PhaseCurve(_Saveable):
    """Emission spectra at a set of orbital phases (spectra.phase_curve).

    pc.spectra gives one EmissionSpectrum per computed phase, and
    pc.band(lo_um, hi_um[, throughput]) the (nphase,) band-integrated
    planet / star flux ratio [ppm].

    Attributes:
        phase_deg: (nphase,) orbital phase [deg]; 180 = secondary eclipse
            (dayside).
        wavelength_um: (nw,) wavelengths [um].
        fp_fs_ppm: (nphase, nw) planet / star flux ratio [ppm].
        thermal_flux: (nphase, nw) thermal flux [W m^-2 Hz^-1] at the planet.
        reflected_flux: (nphase, nw) reflected starlight, same units.
        meta: Run metadata.
        emitting_radius_m: (nphase, nw) the emitting radius [m] at each
            phase, or None.
    """
    phase_deg: np.ndarray
    wavelength_um: np.ndarray
    fp_fs_ppm: np.ndarray
    thermal_flux: np.ndarray
    reflected_flux: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)
    emitting_radius_m: np.ndarray = None

    def _shape_errors(self):
        nphase = np.size(self.phase_deg)
        nw = np.size(self.wavelength_um)
        errors = []
        if np.ndim(self.phase_deg) != 1:
            errors.append(f'phase_deg has shape {np.shape(self.phase_deg)}; '
                          'it must be 1-D (one entry per phase)')
        elif not np.all(np.isfinite(self.phase_deg)):
            errors.append('phase_deg holds non-finite values')
        if np.ndim(self.wavelength_um) != 1:
            errors.append(f'wavelength_um has shape '
                          f'{np.shape(self.wavelength_um)}; it must be 1-D')
        elif not np.all(np.isfinite(self.wavelength_um)):
            errors.append('wavelength_um holds non-finite values')
        for name in ('fp_fs_ppm', 'thermal_flux', 'reflected_flux',
                     'emitting_radius_m'):
            a = getattr(self, name)
            if a is not None and np.shape(a) != (nphase, nw):
                errors.append(f'{name} has shape {np.shape(a)}; it must be '
                              f'(nphase, nw) = ({nphase}, {nw})')
        per = self.meta.get('per_phase')
        if per is not None and (not isinstance(per, (list, tuple)) or
                                len(per) != nphase):
            n = len(per) if isinstance(per, (list, tuple)) else type(per)
            errors.append(f"meta['per_phase'] has {n} entries; it must be "
                          f'a list of {nphase} dicts (one per phase)')
        elif per is not None and not all(
                isinstance(x, dict) or x is None for x in per):
            errors.append("meta['per_phase'] must hold dicts (one per phase)")
        return errors

    @property
    def spectra(self):
        """One EmissionSpectrum per computed phase.

        A read-only numpy object array aligned with phase_deg (index it, or
        mask it: pc.spectra[pc.phase_deg >= 180]). It holds exactly the
        phases that were computed; there is no lookup by phase value, so
        nothing is interpolated behind your back. fp_fs_ppm, thermal_flux and
        reflected_flux hold the same numbers as (nphase, nw) arrays. It is
        built on first access and kept until one of the attributes is
        replaced, phase_deg or meta is edited (in place or not); then it is
        rebuilt. Its spectra's arrays
        are read-only views of this phase curve's (an in-place edit of
        pc.fp_fs_ppm shows in them; copy one to change it on its own).
        """
        # The cache holds the attributes themselves (compared with `is`, so a
        # freed id reused by a new array can't match), a copy of phase_deg
        # (the one field the spectra don't view) and a hash of meta's
        # contents (repr abbreviates large arrays). The hash costs about 1 ms
        # per MB of arrays in meta (spectra.phase_curve's own meta is small).
        # copy.deepcopy and pickle drop the cache (__getstate__): a copy's
        # arrays are new, so its cached spectra could not view them.
        refs = tuple(getattr(self, f.name) for f in dataclasses.fields(self))
        meta_hash = _content_hash(self.meta)
        phases = np.asarray(self.phase_deg).tobytes()
        cached = self.__dict__.get('_spectra')
        if (cached is None or meta_hash is None or
                cached[2] != meta_hash or cached[1] != phases or
                any(a is not b for a, b in zip(cached[0], refs))):
            cached = (refs, phases, meta_hash, self._build_spectra())
            self.__dict__['_spectra'] = cached
        return cached[3]

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('_spectra', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _build_spectra(self):
        """Builds the spectra property's array."""
        per = self.meta.get('per_phase') or [{}] * len(self.phase_deg)
        shared = {k: v for k, v in self.meta.items() if k != 'per_phase'}
        out = np.empty(len(self.phase_deg), dtype=object)

        def view(a):
            if a is None:
                return None
            v = np.asarray(a).view()
            v.flags.writeable = False
            return v

        for i, (phase, extra) in enumerate(zip(self.phase_deg, per)):
            # EmissionSpectrum deep-copies it: no phase shares meta objects
            # with another, or with this phase curve.
            meta = dict(shared)
            meta.update(extra or {}, phase=float(phase))
            out[i] = EmissionSpectrum(
                view(self.wavelength_um),
                view(self.fp_fs_ppm[i]),
                view(self.thermal_flux[i]),
                view(self.reflected_flux[i]),
                meta,
                emitting_radius_m=None if self.emitting_radius_m is None else
                view(self.emitting_radius_m[i]))
        out.flags.writeable = False
        return out

    def band(self, lo_um, hi_um, throughput=None, t_star=None):
        """Band-integrated planet / star flux ratio at each phase.

        Integrates over lo_um <= lambda <= hi_um, weighted as a photon counter
        sees it: by the stellar photon rate per unit ln lambda (F_nu,star)
        times the throughput. The integral is the trapezoid rule on the
        wavelengths inside the band (from the first to the last of them),
        so a band only a few samples wide is coarse; it warns when those
        cover less than BAND_COVERAGE of [lo_um, hi_um] (an edge outside the
        grid, or between widely spaced samples).

        Args:
            lo_um: Lower band edge [um].
            hi_um: Upper band edge [um].
            throughput: A function of wavelength [um], or an array on
                wavelength_um (same length). Defaults to 1. Must be finite,
                >= 0, and not all zero inside the band.
            t_star: Stellar effective temperature [K] for the weighting;
                default meta['t_star'] (spectra.phase_curve sets it).

        Returns:
            (nphase,) band-integrated planet / star flux ratio [ppm].

        Raises:
            ValueError: If fewer than 2 wavelengths fall in the band, there
                is no stellar temperature or it isn't a finite number > 0,
                the wavelengths aren't ascending, or the throughput is the
                wrong length, negative, non-finite, or zero over the band.
        """
        if t_star is None:
            t_star = self.meta.get('t_star')
        if t_star is None:
            raise ValueError('band needs the stellar temperature: pass '
                             't_star=... [K] (meta has no t_star)')
        # (A string such as '4650' is taken: meta can hold one.)
        if isinstance(t_star, (bool, np.bool_)):
            raise ValueError(f't_star must be a temperature [K], not '
                             f'{t_star!r}')
        try:
            t_star = float(t_star)
        except (TypeError, ValueError) as err:
            raise ValueError(f't_star must be a temperature [K], not '
                             f'{t_star!r}') from err
        if not np.isfinite(t_star) or t_star <= 0:
            raise ValueError(f't_star must be a finite temperature > 0 K, '
                             f'not {t_star!r}')
        wl = np.asarray(self.wavelength_um, float)
        if wl.ndim != 1 or not np.all(np.isfinite(wl)) or np.any(
                wl <= 0) or np.any(np.diff(wl) <= 0):
            raise ValueError('wavelength_um must be a finite, positive, '
                             'strictly ascending 1-D grid for band()')
        sel = (wl >= lo_um) & (wl <= hi_um)
        if sel.sum() < 2:
            raise ValueError(
                f'fewer than 2 wavelengths in [{lo_um}, {hi_um}] um')
        covered = (wl[sel][-1] - wl[sel][0]) / (hi_um - lo_um)
        if covered < BAND_COVERAGE:
            log.warn_once(
                _logger,
                'band [%g, %g] um: the wavelengths cover only %.0f%% of it '
                '(%g-%g um; the grid spans %g-%g um), and the integral runs '
                'from the first to the last wavelength inside the band',
                lo_um, hi_um, 100 * covered, wl[sel][0], wl[sel][-1], wl[0],
                wl[-1],
                key=('band coverage', float(lo_um), float(hi_um), wl.size))
        f_star = np.asarray(
            spectral.planck_nu(constants.C / (wl * 1e-6), t_star))
        if throughput is None:
            thr = np.ones_like(wl)
        else:
            thr = np.asarray(
                throughput(wl) if callable(throughput) else throughput,
                float)
            if callable(throughput) and thr.ndim == 0:
                thr = np.full_like(wl, float(thr))
            if thr.shape != wl.shape:
                raise ValueError(
                    f'throughput has shape {thr.shape}; it must match '
                    f'wavelength_um, {wl.shape}')
        wl_s, thr_s = wl[sel], thr[sel]
        if not np.all(np.isfinite(thr_s)) or np.any(thr_s < 0):
            raise ValueError('throughput must be finite and >= 0 in the band')
        # Trapezoid weights on the wavelengths inside the band.
        dx = np.diff(wl_s)
        trap = np.zeros_like(wl_s)
        trap[:-1] += 0.5 * dx
        trap[1:] += 0.5 * dx
        # Photons: integral of F_nu / (h nu) dnu = integral of
        # F_nu dlambda / lambda (up to constants).
        w = f_star[sel] * thr_s * trap / wl_s
        if not np.any(f_star[sel] > 0):
            raise ValueError(
                f'the stellar weighting is zero in [{lo_um}, {hi_um}] um at '
                f't_star = {t_star:g} K (is t_star in K?)')
        if not w.sum() > 0:
            raise ValueError(
                f'the throughput is zero everywhere in [{lo_um}, {hi_um}] um')
        return (self.fp_fs_ppm[:, sel] * w).sum(-1) / w.sum()


@dataclasses.dataclass(eq=False)
class Contribution(_Saveable):
    """A leave-one-out contribution function.

    How much the spectrum changes when one level, latitude row or longitude
    column (meta['by']) is removed, at each wavelength
    (transmission_contribution, emission_contribution). The petitRADTRANS
    approach, through the full 3D geometry. The normalized property gives
    abs(delta) / sum over groups, per wavelength: each wavelength's column sums
    to 1.

    Attributes:
        wavelength_um: (nw,) wavelengths [um].
        coordinate: (G,) the groups: level altitude z [m] (by='level'),
            latitude or longitude [deg].
        pressure_bar: (G,) for by='level', the median pressure on the level
            over the columns that matter (those the limb rays cross, or the
            visible ones in emission); NaN otherwise.
        delta: (G, nw) (or (G, nphase, nw)) baseline - spectrum without the
            group, signed, in the spectrum's units.
        baseline: The spectrum with every group included.
        meta: Run metadata.
    """
    wavelength_um: np.ndarray
    coordinate: np.ndarray
    pressure_bar: np.ndarray
    delta: np.ndarray
    baseline: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)

    def _shape_errors(self):
        nw = np.size(self.wavelength_um)
        ng = np.size(self.coordinate)
        errors = _last_axis_errors(self, nw, ('delta', 'baseline'))
        if np.ndim(self.delta) < 1 or np.shape(self.delta)[0] != ng:
            errors.append(f'delta has shape {np.shape(self.delta)}; its first '
                          f'axis must be the {ng} groups (coordinate)')
        if np.size(self.pressure_bar) != ng:
            errors.append(f'pressure_bar has {np.size(self.pressure_bar)} '
                          f'entries; coordinate has {ng}')
        if (self.delta is not None and self.baseline is not None and
                np.ndim(self.delta) >= 1 and
                not _broadcasts(np.shape(self.baseline),
                                np.shape(self.delta)[1:])):
            errors.append(f'baseline has shape {np.shape(self.baseline)}; it '
                          'must match delta\'s shape without the groups, '
                          f'{np.shape(self.delta)[1:]}')
        return errors

    @property
    def by(self):
        """What the groups are: 'level', 'lat' or 'lon'."""
        return self.meta.get('by')

    @property
    def normalized(self):
        """abs(delta) / sum over groups; each wavelength's column sums to 1.

        NaN entries of delta stay NaN and are left out of the sum, so they
        don't blank their whole column. A column that is all zero (nothing
        contributes there) is all zero; in a column with infinite entries,
        they share 1 equally. Computed in float64.
        """
        a = np.abs(np.asarray(self.delta, np.float64))
        inf = np.isinf(a)
        n_inf = inf.sum(axis=0, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            total = np.nansum(np.where(inf, 0.0, a), axis=0, keepdims=True)
            out = np.where(total > 0, a / np.where(total > 0, total, 1.0),
                           np.where(np.isnan(a), np.nan, 0.0))
            out = np.where(n_inf > 0,
                           np.where(np.isnan(a), np.nan,
                                    inf / np.maximum(n_inf, 1)), out)
        return out


def _last_axis_errors(result, nw, names):
    """Shape errors for fields whose last axis must be the wavelengths
    (and for wavelength_um itself, which must be 1-D)."""
    errors = []
    wl = getattr(result, 'wavelength_um', None)
    if wl is not None and np.ndim(wl) != 1:
        errors.append(f'wavelength_um has shape {np.shape(wl)}; it must be '
                      '1-D (nw,)')
    elif wl is not None and not np.all(np.isfinite(wl)):
        errors.append('wavelength_um holds non-finite values')
    for name in names:
        a = getattr(result, name)
        if a is not None and (np.ndim(a) < 1 or np.shape(a)[-1] != nw):
            errors.append(f'{name} has shape {np.shape(a)}; its last axis '
                          f'must be the {nw} wavelengths')
    return errors


def _broadcasts(shape, to):
    """Whether an array of shape broadcasts to shape to (unchanged)."""
    try:
        return np.broadcast_shapes(shape, to) == tuple(to)
    except ValueError:
        return False


def _required(field):
    """Whether a dataclass field has no default."""
    return (field.default is dataclasses.MISSING and
            field.default_factory is dataclasses.MISSING)


def _content_hash(meta):
    """A hash of meta's contents, or None if it holds something that can't
    be hashed (then PhaseCurve.spectra rebuilds on every access).

    Arrays are hashed from their bytes (no pickling); other values by type
    and repr, or pickled.
    """
    h = hashlib.blake2b(digest_size=16)
    try:
        _hash_into(h, meta, 0)
    except Exception:  # pylint: disable=broad-except
        return None
    return h.digest()


def _hash_into(h, x, depth):
    """Feeds x into the hash h (see _content_hash)."""
    if depth > 100:
        raise ValueError('meta nested too deep')
    if isinstance(x, dict):
        h.update(b'{%d' % len(x))
        for k, v in x.items():
            _hash_into(h, k, depth + 1)
            _hash_into(h, v, depth + 1)
    elif isinstance(x, (list, tuple)):
        h.update(b'[%d' % len(x))
        for v in x:
            _hash_into(h, v, depth + 1)
    elif isinstance(x, np.ndarray) and x.dtype.kind in 'biufcmM':
        h.update(f'a{x.dtype.str}{x.shape}'.encode())
        h.update(memoryview(np.ascontiguousarray(x)).cast('B'))
    elif x is None or isinstance(x, (bool, int, float, complex, str, bytes,
                                     np.generic)):
        h.update(f'{type(x).__name__}:{x!r}'.encode())
    else:
        h.update(pickle.dumps(x, protocol=4))


def _json_default(x):
    """Converts what json can't take to plain Python.

    numpy and JAX scalars and arrays become Python scalars and lists, paths
    become portable_path's strings; anything else becomes its str().
    """
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, os.PathLike):
        return paths.portable_path(x)
    if isinstance(x, np.ndarray) or hasattr(x, '__array__'):
        a = np.asarray(x)
        return a.item() if a.ndim == 0 else a.tolist()
    return str(x)


HDF5_SUFFIXES = ('.h5', '.hdf5', '.he5', '.hdf')
# load refuses a dataset larger than this [bytes] (a small compressed file
# can expand to many GB).
LOAD_MAX_BYTES = 2 * 1024**3
# PhaseCurve.band warns when its wavelengths cover less than this fraction
# of the band.
BAND_COVERAGE = 0.9
# A file name's longest length in bytes on common file systems.
_NAME_MAX = 255


def save(result, path, overwrite=False):
    """Writes any of the result classes above to an HDF5 file.

    Absolute paths in the metadata are stored as utils.paths.portable_path
    gives them (relative to the working directory, or just the file name).
    The file is written to a temporary name next to path and renamed into
    place when complete, so a failed save leaves no partial file (and an
    existing file is replaced only by a complete one). If path is a symbolic
    link, the file it points to is replaced (the link is kept); an existing
    file's permission bits are kept, but as the file is a new one, other
    hard links to the old file keep the old contents; '~' is expanded. A
    read-only existing file is not replaced (PermissionError), even with
    overwrite=True. With overwrite=False the file is put in place only if
    nothing is there at that moment, so two saves racing for one path can't
    both succeed.

    The metadata is stored as JSON, so it comes back as JSON gives it: dict
    keys become strings, tuples and sets become lists, numpy / JAX values
    become numbers or lists, and anything else JSON can't hold (bytes,
    complex numbers, objects) becomes its str(). NaN and infinities are
    written as Python's json writes them (NaN, Infinity), which load reads
    back but strict JSON readers (jq, JavaScript) reject.

    Args:
        result: A Spectrum, EmissionSpectrum, PhaseCurve or Contribution.
        path: Output file path.
        overwrite: Replace an existing file at path.

    Returns:
        The path, as a pathlib.Path.

    Raises:
        FileExistsError: If path exists and overwrite is False.
        PermissionError: If path is an existing read-only file.
        TypeError: If the metadata can't be written as JSON, or a field is
            not numeric (nothing is written then).
        ValueError: If the fields' shapes are inconsistent (e.g. a spectrum
            whose length differs from wavelength_um's; nothing is written).
    """
    path = pathlib.Path(path).expanduser()
    if path.exists() and not overwrite:
        raise FileExistsError(
            f'{path} exists (pass overwrite=True to replace it)')
    if path.suffix.lower() not in HDF5_SUFFIXES:
        _logger.warning(
            '%s: results are saved as HDF5 whatever the file name; a .h5 '
            'suffix would say so', path)
    # Encode everything that can fail before touching the disk.
    try:
        meta = json.dumps(paths.portable_meta(result.meta),
                          default=_json_default)
    except (TypeError, ValueError) as err:
        raise TypeError(f'cannot save the metadata as JSON: {err}') from err
    data = {}
    for field in dataclasses.fields(result):
        value = getattr(result, field.name)
        # None: an optional field that is not set.
        if field.name != 'meta' and value is not None:
            a = np.asarray(value)
            if a.dtype.kind not in 'biuf':
                raise TypeError(
                    f'{field.name} is an array of {a.dtype} values; result '
                    'fields must be numbers (nothing was written)')
            data[field.name] = a
    errors = result._shape_errors()  # pylint: disable=protected-access
    if errors:
        raise ValueError(f'cannot save this {type(result).__name__}: ' +
                         '; '.join(errors) + ' (nothing was written)')
    # Replace the file a symbolic link points to, not the link itself.
    target = path.resolve() if path.is_symlink() else path
    if target.exists() and not target.is_dir() and not os.access(
            target, os.W_OK):
        raise PermissionError(f'{target} is read-only; make it writable (or '
                              'remove it) to replace it')
    # A unique name in the same directory (so the rename is atomic), created
    # by h5py with the usual permissions; the name is cut so that it fits
    # the file system's name limit.
    tmp = target.with_name(f'.{_cut_name(target.name)}.'
                           f'{uuid.uuid4().hex[:12]}.tmp')
    try:
        with h5py.File(tmp, 'w') as f:
            f.attrs['class'] = type(result).__name__
            f.attrs['format_version'] = FORMAT_VERSION
            f.attrs['written'] = datetime.datetime.now().isoformat(
                timespec='seconds')
            f.attrs['meta'] = meta
            for name, a in data.items():
                f.create_dataset(
                    name,
                    data=a,
                    **(dict(compression='gzip') if a.size > 1 else {}))
        if overwrite:
            if target.exists():
                os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
            os.replace(tmp, target)
        else:
            _place_new(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def _cut_name(name):
    """name shortened (in bytes) so '.' + it + '.<12 hex>.tmp' fits."""
    room = _NAME_MAX - 18
    while len(name.encode('utf-8', 'surrogateescape')) > room:
        name = name[:-1]
    return name


def _place_new(tmp, target):
    """Moves tmp to target only if nothing is at target (atomically).

    A hard link fails if target exists; where hard links aren't supported,
    target is claimed with an exclusive create first.

    Raises:
        FileExistsError: If target exists.
    """
    try:
        os.link(tmp, target)
    except FileExistsError as err:
        raise FileExistsError(
            f'{target} exists (pass overwrite=True to replace it)') from err
    except OSError:
        # No hard links here (e.g. FAT, some network file systems).
        try:
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as err:
            raise FileExistsError(
                f'{target} exists (pass overwrite=True to replace it)'
            ) from err
        os.close(fd)
        os.replace(tmp, target)
        return
    os.remove(tmp)


def load(path):
    """Reads back a result written by .save(path).

    Datasets the result class does not have (written by a newer version)
    are skipped with a warning. Only plain datasets in the file itself are
    read: links to other files, external or virtual datasets, groups, and
    datasets larger than LOAD_MAX_BYTES are refused, so a crafted file
    can't pull in other data on this machine.

    Args:
        path: An HDF5 file written by save.

    Returns:
        A Spectrum, EmissionSpectrum, PhaseCurve or Contribution.

    Raises:
        FileNotFoundError: If there is no file at path.
        ValueError: If the file is not HDF5 or not a striker result, was
            written by a newer format version, lacks a field the class
            needs, holds something else where a field or the metadata
            should be (including a non-numeric field, or attributes of the
            wrong type), or holds a field that is a link, external, virtual
            or larger than LOAD_MAX_BYTES.
    """
    classes = {
        c.__name__: c
        for c in (Spectrum, EmissionSpectrum, PhaseCurve, Contribution)
    }
    path = pathlib.Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'no such file: {path}')
    try:
        handle = h5py.File(path, 'r')
    except OSError as err:
        raise ValueError(f'{path}: not an HDF5 file, so not a striker result '
                         f'({err})') from err
    with handle as f:
        version = _version_attr(path, f.attrs.get('format_version', 0))
        if version > FORMAT_VERSION:
            raise ValueError(
                f'{path} was written in result format version {version}; '
                f'this striker reads up to version {FORMAT_VERSION} '
                '(update striker)')
        name = _text_attr(path, 'class', f.attrs.get('class'))
        if name not in classes:
            raise ValueError(f'{path}: not a striker result (class '
                             f'{name!r}; known: {sorted(classes)})')
        cls = classes[name]
        fields = {fl.name for fl in dataclasses.fields(cls)}
        extra = sorted(set(f.keys()) - fields)
        if extra:
            _logger.warning(
                '%s: skipping datasets %s, which %s does not have (written '
                'by a newer striker?)', path, extra, name)
        kw = {}
        for k in f.keys():
            if k not in fields:
                continue
            kw[k] = _read_field(path, f, k)
        raw = _text_attr(path, 'meta', f.attrs.get('meta', '{}'))
        try:
            meta = json.loads(raw)
        except (TypeError, ValueError, RecursionError) as err:
            raise ValueError(f'{path}: its metadata is not valid JSON (or '
                             'is nested too deep)') from err
        if not isinstance(meta, dict):
            raise ValueError(f'{path}: its metadata is a '
                             f'{type(meta).__name__}, not a dict')
        kw['meta'] = meta
    # Optional fields (those with a default) may be absent.
    required = {fl.name for fl in dataclasses.fields(cls) if _required(fl)}
    missing = required - set(kw)
    if missing:
        raise ValueError(f'{path}: no {sorted(missing)} for {cls.__name__}')
    try:
        return cls(**kw)
    except (TypeError, RecursionError) as err:
        raise ValueError(f'{path}: not a valid {cls.__name__} ({err})') from err
    except ValueError as err:
        raise ValueError(f'{path}: {err}') from err


def _version_attr(path, value):
    """The format_version attribute as an int >= 0 (ValueError if not)."""
    if isinstance(value, (bytes, str)) or np.ndim(value) != 0:
        raise ValueError(f'{path}: format_version is {value!r}, not an '
                         'integer; not a striker result')
    try:
        number = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{path}: format_version is {value!r}, not an '
                         'integer; not a striker result') from err
    if not np.isfinite(number) or number < 0 or number != int(number):
        raise ValueError(f'{path}: format_version is {value!r}, not an '
                         'integer >= 0; not a striker result')
    return int(number)


def _text_attr(path, name, value):
    """A scalar string attribute as str (ValueError if it isn't one)."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, bytes):
        try:
            value = value.decode()
        except UnicodeDecodeError as err:
            raise ValueError(f'{path}: its {name!r} attribute is not text; '
                             'not a striker result') from err
    if value is not None and not isinstance(value, str):
        raise ValueError(f'{path}: its {name!r} attribute is a '
                         f'{type(value).__name__}, not text; not a striker '
                         'result')
    return value


def _read_field(path, f, name):
    """Reads one field's dataset, refusing anything but a plain, numeric,
    reasonably sized dataset stored in the file itself."""
    link = f.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        raise ValueError(f'{path}: {name!r} is a {type(link).__name__} (a '
                         'link to other data), not a dataset stored in the '
                         'file; refusing to follow it')
    ds = f[name]
    if not isinstance(ds, h5py.Dataset):
        raise ValueError(f'{path}: {name!r} is an HDF5 group, not a '
                         'dataset; not a striker result')
    if ds.is_virtual or ds.external:
        raise ValueError(f'{path}: {name!r} is a virtual or external '
                         'dataset (its data live in other files); refusing '
                         'to read it')
    if ds.dtype.kind not in 'biuf':
        raise ValueError(f'{path}: {name!r} holds {ds.dtype} values; '
                         'result fields are real numbers')
    nbytes = ds.size * ds.dtype.itemsize
    if nbytes > LOAD_MAX_BYTES:
        raise ValueError(f'{path}: {name!r} would take {nbytes / 1e9:.1f} GB '
                         f'in memory (more than LOAD_MAX_BYTES = '
                         f'{LOAD_MAX_BYTES / 1e9:.1f} GB); refusing to load it')
    return ds[()]
