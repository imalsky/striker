"""Clouds and hazes for transmission and emission spectra.

These are what the spectra functions take as their `clouds=` argument.

More in docs/inputs.rst.
"""
import dataclasses
import hashlib
from typing import Callable, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np

from striker.utils import checks
from striker.utils import constants
from striker.utils import log

_logger = log.get_logger(__name__)

PA_PER_BAR = constants.PA_PER_BAR
# gray_deck tops [bar] this deep or deeper get a unit warning (Pa given?).
_MAX_PLAUSIBLE_DECK_BAR = 1e3
# Opaque but finite (an inf would give 0 * inf = nan in the path-matrix
# product): even a 1 m path gives tau = 1e6.
OPAQUE_KAPPA = 1e6
# Haze cross sections above this [m^2] get a warning (given in cm^2?). For
# scale: H2's Rayleigh cross section at 1 um is ~8e-33 m^2 (8e-29 cm^2).
PLAUSIBLE_CROSS_SECTION = 1e-20
# Slack on the range of the BinnedCloud albedo and asymmetry tables: the Mie
# tables of the RM GCM hold albedos up to 1 + 6e-13 (rounding in their
# computation), which are valid input.
_TABLE_RANGE_SLACK = 1e-9
# Documented caches, for a model called again and again with the same clouds:
# a BinnedCloud's tables on a wavelength grid, by the contents of both
# (_INTERPOLATED, the last ones that fit _INTERPOLATED_BYTES), and the
# last sets of tables prepare() stacked (_STACKED). Interpolating and
# stacking a Mie table of 195 bins on 3e4 wavelengths takes 0.2 s. The cached
# arrays are read-only.
_INTERPOLATED = {}
# Room [bytes] for the 13 species of the RM GCM at that size (1.8 GB): a
# call whose clouds do not all fit interpolates them every time.
_INTERPOLATED_BYTES = 2 << 30
_STACKED = {}
# Sets of stacked tables kept. One emission call prepares two when it has an
# opaque deck, which is a cloud in the disc's columns and a hard surface, not
# a cloud, on the limb rays: with one set kept each replaced the other, and
# every call stacked both again (0.4 s on a production grid).
_STACKED_SETS = 2
# A table this small [bytes] is compared by its contents, with a copy kept
# of the last call's; a larger one is the last call's only if it is the same
# frozen array (a cached one).
_SMALL_TABLE_BYTES = 1 << 20


def frozen(a):
    """Whether a numpy array's values cannot change in place: it is
    read-only and owns its data (a read-only view can change through its
    base). Such an array is the same data for as long as it is the same
    object."""
    return (isinstance(a, np.ndarray) and not a.flags.writeable and
            a.base is None)


def clear_cache():
    """Empties this module's caches of interpolated and stacked tables."""
    _INTERPOLATED.clear()
    _STACKED.clear()


def _check_nonnegative(name, what, values):
    """Raises ValueError unless every value is finite and >= 0."""
    v = np.asarray(values, float)
    if not np.all(np.isfinite(v) & (v >= 0)):
        raise ValueError(f'{name}: {what} must be finite and >= 0, got min '
                         f'{np.min(v)}, max {np.max(v)}')


# eq=False: identity equality (numpy fields make value == ambiguous), and
# hashable, so clouds can be dict keys and `cloud in list` works.
@dataclasses.dataclass(eq=False)
class Cloud:
    """A cloud whose extinction is separable in position and wavelength.

    Each cell's extinction is field[cell] * spectrum(lambda).

    Attributes:
        field: (nlat, nlon, ntau) extinction [1/m], or a pointwise function
            (T, P) -> extinction with T's shape. emission() with
            slant_sampling calls it on the ray-sampled cells,
            (nlat, ncol, ntau), not on the grid; an array is interpolated
            there instead.
        spectrum: Function wavelength_um -> (nw,) spectral shape; None means
            gray.
        name: Label used in messages.
        albedo: Single-scattering albedo (emission), or a function
            wavelength_um -> it.
        asymmetry: Asymmetry parameter g (emission), or a function
            wavelength_um -> it.
        albedo_field: Optional spatial factor on the albedo: an (nlat, nlon,
            ntau) array, or a pointwise function (T, P) -> that factor with
            T's shape (called on the ray-sampled cells, as field); None
            means 1 everywhere.
        asymmetry_field: Optional spatial factor on the asymmetry, in the
            same form as albedo_field; None means 1 everywhere.
    """
    field: Union[np.ndarray, Callable]
    spectrum: Optional[Callable] = None
    name: str = 'cloud'
    albedo: Union[float, Callable] = 0.0
    asymmetry: Union[float, Callable] = 0.0
    albedo_field: Union[np.ndarray, Callable, None] = None
    asymmetry_field: Union[np.ndarray, Callable, None] = None

    def field_on(self, T, P):
        """Evaluates the extinction field on the atmosphere's cells.

        Args:
            T: (nlat, nlon, ntau) temperature [K].
            P: (nlat, nlon, ntau) pressure [Pa].

        Returns:
            (nlat, nlon, ntau) extinction [1/m].

        Raises:
            ValueError: If the field has the wrong shape, or is negative or
                not finite.
        """
        f = self.field(T, P) if callable(self.field) else self.field
        f = check_field(self.name, f, np.shape(T))
        if f.size and not np.any(f > 0):
            log.warn_once(
                _logger, '%s: no cloudy cell on this atmosphere (its P runs '
                '%.3g-%.3g bar); are its pressure bounds in bar?', self.name,
                float(np.min(P)) / PA_PER_BAR,
                float(np.max(P)) / PA_PER_BAR,
                key=('empty cloud', self.name))
        return f

    def spatial_on(self, which, T, P):
        """Evaluates the spatial factor on the albedo or asymmetry.

        Args:
            which: 'albedo' or 'asymmetry'.
            T: (nlat, nlon, ntau) temperature [K].
            P: (nlat, nlon, ntau) pressure [Pa].

        Returns:
            (nlat, nlon, ntau) spatial factor; ones if it is not set.

        Raises:
            ValueError: If the factor has the wrong shape, is not finite, or
                (for the albedo) is negative.
        """
        f = getattr(self, f'{which}_field')
        if f is None:
            return np.ones(np.shape(T))
        f = np.asarray(f(T, P) if callable(f) else f, float)
        if f.shape != np.shape(T):
            raise ValueError(f'{self.name}: {which}_field has shape '
                             f'{f.shape}, the atmosphere {np.shape(T)}')
        if which == 'albedo':
            _check_nonnegative(self.name, 'albedo_field', f)
        elif not np.all(np.isfinite(f)):
            raise ValueError(f'{self.name}: asymmetry_field must be finite')
        return f

    def albedo_on(self, wavelength_um):
        """Returns the (nw,) single-scattering albedo, in [0, 1].

        Raises:
            ValueError: If any value is outside [0, 1] or not finite.
        """
        a = _spectral(self.albedo, wavelength_um)
        if not np.all((a >= 0) & (a <= 1)):  # False for NaN too
            raise ValueError(f'{self.name}: albedo must be in [0, 1] and '
                             f'finite, got min {np.min(a)}, max {np.max(a)}')
        return a

    def asymmetry_on(self, wavelength_um):
        """Returns the (nw,) asymmetry parameter, in [-1, 1].

        Raises:
            ValueError: If any value is outside [-1, 1] or not finite.
        """
        g = _spectral(self.asymmetry, wavelength_um)
        if not np.all(np.abs(g) <= 1):  # False for NaN too
            raise ValueError(f'{self.name}: asymmetry must be in [-1, 1] and '
                             f'finite, got min {np.min(g)}, max {np.max(g)}')
        return g

    def spectrum_on(self, wavelength_um):
        """Returns the (nw,) spectral shape (ones for a gray cloud).

        Raises:
            ValueError: If the shape is negative or not finite.
        """
        w = np.asarray(wavelength_um, float)
        if self.spectrum is None:
            return np.ones_like(w)
        s = np.broadcast_to(np.asarray(self.spectrum(w), float), w.shape)
        _check_nonnegative(self.name, 'spectrum', s)
        return s


@dataclasses.dataclass(eq=False)
class BinnedCloud:
    """A cloud whose optical properties vary with position and wavelength.

    The properties are not separable: each cell's extinction is
    field[cell] * ext[bin[cell], lambda], with single-scattering albedo
    albedo[bin[cell], lambda] and asymmetry asymmetry[bin[cell], lambda]. The
    tables are on table_wavelength_um and interpolated linearly in
    wavelength. gcm.read_rm builds one per Roman & Rauscher condensate
    species (field: extinction at Q_ext = 1 [1/m]; tables: Mie Q_ext, pi0, g,
    one row per pressure of the scattering data).

    Attributes:
        field: (nlat, nlon, ntau) extinction [1/m].
        bin: (nlat, nlon, ntau) int, each cell's row of the tables.
        ext: (nbin, n_table_wavelengths) extinction efficiency.
        albedo: (nbin, n_table_wavelengths) single-scattering albedo.
        asymmetry: (nbin, n_table_wavelengths) asymmetry parameter.
        table_wavelength_um: (n_table_wavelengths,) table wavelengths [um],
            ascending.
        name: Label used in messages.
        column_tau_native: (nlat, nlon) column optical depth on the GCM's
            native levels, in the same units as field (Q_ext = 1, times the
            reference Q_ext if one was applied); a diagnostic: the field's
            column integral should match it.
    """
    field: np.ndarray
    bin: np.ndarray
    ext: np.ndarray
    albedo: np.ndarray
    asymmetry: np.ndarray
    table_wavelength_um: np.ndarray
    name: str = 'cloud'
    column_tau_native: np.ndarray = None

    # P is unused, but the signature matches Cloud.field_on.
    def field_on(self, T, P):  # pylint: disable=unused-argument
        """Returns the (nlat, nlon, ntau) extinction [1/m] on these cells.

        Raises:
            ValueError: If the field's shape differs from T's, or it is
                negative or not finite.
        """
        return check_field(self.name, self.field, np.shape(T))

    def tables_on(self, wavelength_um):
        """Interpolates the tables onto a wavelength grid.

        Interpolation is linear in wavelength, held at the table ends (with
        a one-time warning per cloud when wavelengths go past them: the Mie
        tables of read_rm stop at 20 um).

        Args:
            wavelength_um: (nw,) wavelengths [um].

        Returns:
            (ext, albedo, asymmetry), each (nbin, nw); nbin may be 0.

        Raises:
            ValueError: If table_wavelength_um is not ascending, ext,
                albedo and asymmetry do not all have the shape
                (nbin, len(table_wavelength_um)), or an albedo is outside
                [0, 1] or an asymmetry outside [-1, 1] (or either is not
                finite), as for Cloud, up to rounding of 1e-9, or an ext is
                negative or not finite.
        """
        w = np.asarray(wavelength_um, float)
        tw = np.asarray(self.table_wavelength_um, float)
        shapes = [np.shape(t) for t in (self.ext, self.albedo, self.asymmetry)]
        if len(set(shapes)) > 1 or (shapes[0][0] and shapes[0][1:] !=
                                    tw.shape):
            raise ValueError(
                f'{self.name}: ext, albedo and asymmetry have shapes '
                f'{shapes}; each must be (nbin, {tw.size}), one column per '
                'table wavelength')
        _check_nonnegative(self.name, 'ext table', self.ext)
        for what, table, lo in (('albedo', self.albedo, 0.0),
                                ('asymmetry', self.asymmetry, -1.0)):
            t = np.asarray(table, float)
            if not np.all((t >= lo - _TABLE_RANGE_SLACK) &
                          (t <= 1 + _TABLE_RANGE_SLACK)):  # False for NaN too
                raise ValueError(
                    f'{self.name}: {what} table must be in [{lo:g}, 1] and '
                    f'finite, got min {np.min(t)}, max {np.max(t)}')
        if tw.size > 1:
            checks.check_ascending(f'{self.name}: table_wavelength_um', tw)
        if w.size and tw.size:
            for side, beyond, edge in (('short', w.min()
                                        < tw[0], tw[0]), ('long', w.max()
                                                          > tw[-1], tw[-1])):
                if beyond:
                    log.warn_once(
                        _logger, '%s: wavelengths beyond its tables\' %g um '
                        '(%s) edge; its optical properties are held at the '
                        'edge values there', self.name, edge, side)
        h = hashlib.sha1()
        for a in (w, tw, self.ext, self.albedo, self.asymmetry):
            a = np.ascontiguousarray(a, float)
            h.update(repr(a.shape).encode())
            h.update(a)
        key = h.digest()
        if key not in _INTERPOLATED:
            tables = tuple(
                np.stack([np.interp(w, tw, row)
                          for row in t]) if len(t) else np.zeros((0, w.size))
                for t in (self.ext, self.albedo, self.asymmetry))
            for t in tables:
                t.setflags(write=False)
            _INTERPOLATED[key] = tables
            held = sum(t.nbytes for ts in _INTERPOLATED.values() for t in ts)
            while len(_INTERPOLATED) > 1 and held > _INTERPOLATED_BYTES:
                oldest = next(iter(_INTERPOLATED))
                held -= sum(t.nbytes for t in _INTERPOLATED.pop(oldest))
        return _INTERPOLATED[key]


def check_field(name, field, shape):
    """Checks a cloud's extinction field on an atmosphere's cells.

    Args:
        name: The cloud's name, for messages.
        field: The extinction [1/m], array-like.
        shape: The atmosphere's (nlat, nlon, ntau).

    Returns:
        field as a float array.

    Raises:
        ValueError: If the shape differs, or it is negative or not finite.
    """
    f = np.asarray(field, float)
    if f.shape != tuple(shape):
        raise ValueError(f'{name}: field has shape {f.shape}, the atmosphere '
                         f'{tuple(shape)}')
    if np.any(f < 0) or not np.all(np.isfinite(f)):
        raise ValueError(f'{name}: field must be finite and >= 0 (use '
                         'OPAQUE_KAPPA for an opaque cell)')
    return f


def _spectral(x, wavelength_um):
    """Returns a number or a function of wavelength_um as an (nw,) array."""
    w = np.asarray(wavelength_um, float)
    return np.broadcast_to(np.asarray(x(w) if callable(x) else x, float),
                           w.shape).copy()


def gray_deck(p_top_bar, kappa=OPAQUE_KAPPA, albedo=0.0, asymmetry=0.0):
    """Builds a gray cloud deck.

    Every cell deeper than p_top_bar gets extinction kappa, as the C code's
    CLOUD_TOP_PRES / run.py's gray_cloud_deck.

    Args:
        p_top_bar: Pressure of the deck's top [bar].
        kappa: Extinction below the top [1/m] (default opaque).
        albedo: Single-scattering albedo, for emission (see Cloud).
        asymmetry: Asymmetry parameter, for emission (see Cloud).

    Returns:
        A Cloud.

    Raises:
        ValueError: If p_top_bar or kappa is not a finite positive number.
    """
    if not np.isfinite(p_top_bar) or p_top_bar <= 0:
        raise ValueError('gray_deck: p_top_bar must be a finite, positive '
                         f'pressure [bar], not {p_top_bar!r}')
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError('gray_deck: kappa must be a finite, positive '
                         f'extinction [1/m], not {kappa!r}')
    if p_top_bar >= _MAX_PLAUSIBLE_DECK_BAR:
        _logger.warning(
            'gray_deck: p_top_bar = %g bar is deeper than any GCM grid; is '
            'it in Pa? (it is in bar)', p_top_bar)
    return Cloud(_DeckField(p_top_bar * PA_PER_BAR, kappa), None,
                 f'gray deck {p_top_bar:g} bar', albedo, asymmetry)


def opaque_deck_top_pa(cloud, min_kappa=OPAQUE_KAPPA):
    """Returns an opaque gray deck's top pressure [Pa], or None.

    The fast transmission backend treats such a deck as a hard surface (its
    top, interpolated between columns) rather than as extinction, which
    interpolated between an opaque cell and a clear one would make
    opaque.

    Args:
        cloud: A Cloud or BinnedCloud.
        min_kappa: The smallest kappa [1/m] that counts as opaque. The
            transmission backend passes the kappa whose chord optical depth
            across one level is ~30 (far lower than OPAQUE_KAPPA).

    Returns:
        The deck's top pressure [Pa] if cloud is a gray_deck with kappa >=
        min_kappa (and no spectral shape), else None.
    """
    if (isinstance(cloud, Cloud) and isinstance(cloud.field, _DeckField) and
            cloud.spectrum is None and cloud.field.kappa >= min_kappa):
        return float(cloud.field.p_top)
    return None


# The fields and spectra of gray_deck and power_law_haze are small module-
# level classes, not closures, so the clouds can be pickled (multiprocessing).
@dataclasses.dataclass(frozen=True)
class _DeckField:
    """kappa below p_top [Pa], 0 above: a gray deck's field (T, P)."""
    p_top: float
    kappa: float

    def __call__(self, T, P):  # pylint: disable=unused-argument
        return np.where(np.asarray(P) > self.p_top, self.kappa, 0.0)


@dataclasses.dataclass(frozen=True)
class _HazeField:
    """cross_section * n between optional pressure bounds [Pa]."""
    cross_section: float
    p_min: Optional[float] = None
    p_max: Optional[float] = None

    def __call__(self, T, P):
        P, T = np.asarray(P, float), np.asarray(T, float)
        f = self.cross_section * P / (constants.K_B * T)
        if self.p_min is not None:
            f = np.where(P >= self.p_min, f, 0.0)
        if self.p_max is not None:
            f = np.where(P <= self.p_max, f, 0.0)
        return f


@dataclasses.dataclass(frozen=True)
class _PowerLaw:
    """(wavelength / reference)^gamma: a haze's spectral shape."""
    reference_um: float
    gamma: float

    def __call__(self, wavelength_um):
        return (np.asarray(wavelength_um, float) /
                self.reference_um)**self.gamma


def power_law_haze(cross_section,
                   gamma=-4.0,
                   reference_um=1.0,
                   p_min_bar=None,
                   p_max_bar=None,
                   albedo=0.0,
                   asymmetry=0.0):
    """Builds a power-law haze (enhanced Rayleigh scattering).

    kappa = cross_section * (lambda / reference_um)^gamma * n [1/m], with
    n = P / (k T) the gas number density [1/m^3], as run.py's hazes
    (gamma = -4: Rayleigh; steeper: 'super-Rayleigh').

    Args:
        cross_section: Cross section per gas molecule at reference_um, in
            m^2 (SI, not cm^2: 1 cm^2 = 1e-4 m^2). For scale, H2's Rayleigh
            cross section at 1 um is ~8e-33 m^2; values above 1e-20 m^2 get
            a warning.
        gamma: Power-law index in wavelength.
        reference_um: Reference wavelength [um].
        p_min_bar: If set, no haze at pressures below this [bar].
        p_max_bar: If set, no haze at pressures above this [bar]. A bounded
            haze's edge falls between levels, so its column converges only
            to first order in the level spacing (~13% at 60 levels, ~5% at
            240); an unbounded haze is second order.
        albedo: Single-scattering albedo, for emission (see Cloud; Rayleigh
            scattering is albedo=1, asymmetry=0).
        asymmetry: Asymmetry parameter, for emission (see Cloud).

    Returns:
        A Cloud.

    Raises:
        ValueError: If cross_section or reference_um is not a finite
            positive number, gamma is not finite, a pressure bound is not
            a finite positive number, or p_min_bar >= p_max_bar.
    """
    for name, value in (('cross_section', cross_section), ('reference_um',
                                                           reference_um)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'power_law_haze: {name} must be a finite, '
                             f'positive number, not {value!r}')
    if not np.isfinite(gamma):
        raise ValueError(f'power_law_haze: gamma must be finite, not {gamma!r}')
    for name, value in (('p_min_bar', p_min_bar), ('p_max_bar', p_max_bar)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f'power_law_haze: {name} must be a finite, '
                             f'positive pressure [bar] or None, not {value!r}')
    if (p_min_bar is not None and p_max_bar is not None and
            p_min_bar >= p_max_bar):
        raise ValueError(
            f'power_law_haze: p_min_bar ({p_min_bar:g}) must be below '
            f'p_max_bar ({p_max_bar:g}): the haze lies between them '
            '(p_min_bar is its top)')
    if cross_section > PLAUSIBLE_CROSS_SECTION:
        _logger.warning(
            'power_law_haze: cross_section=%g m^2 per molecule is above %g '
            'm^2; does it look like cm^2? (it is in m^2; 1 cm^2 = 1e-4 m^2)',
            cross_section, PLAUSIBLE_CROSS_SECTION)
    field = _HazeField(cross_section,
                       None if p_min_bar is None else p_min_bar * PA_PER_BAR,
                       None if p_max_bar is None else p_max_bar * PA_PER_BAR)
    return Cloud(field, _PowerLaw(reference_um, gamma),
                 f'power-law haze (gamma {gamma:g})', albedo, asymmetry)


def as_list(clouds):
    """Normalizes a clouds argument to a list.

    Args:
        clouds: None, one Cloud / BinnedCloud, or a sequence of them.

    Returns:
        A list of Cloud / BinnedCloud objects (empty for None).

    Raises:
        TypeError: If any element is not a Cloud or BinnedCloud.
    """
    if clouds is None:
        return []
    if isinstance(clouds, (Cloud, BinnedCloud)):
        return [clouds]
    out = list(clouds)
    if not all(isinstance(c, (Cloud, BinnedCloud)) for c in out):
        raise TypeError('clouds must be clouds.Cloud or clouds.BinnedCloud '
                        'objects (see clouds.gray_deck, '
                        'clouds.power_law_haze, gcm.read_rm)')
    # The same object twice adds its extinction twice: almost always a
    # mistake (e.g. atm.clouds + [atm.clouds[0]]).
    seen = set()
    for c in out:
        if id(c) in seen:
            log.warn_once(
                _logger, 'the cloud %r is given more than once: its '
                'extinction is added each time', getattr(c, 'name', 'cloud'))
        seen.add(id(c))
    return out


@dataclasses.dataclass(eq=False)
class CloudArrays:
    """Any list of clouds in the one form both backends use.

    Built by clouds.prepare. For each cloud c and cell::

        extinction = fields[c, cell] * ext[c, bins[c, cell], lambda]
        albedo     = clip(albedo_scale[c, cell]
                          * albedo[c, bins[c, cell], lambda], 0, 1)
        asymmetry  = clip(asymmetry_scale[c, cell]
                          * asymmetry[c, bins[c, cell], lambda], -1, 1)

    A separable Cloud is one bin; a BinnedCloud brings its own.

    Attributes:
        fields: (ncloud, nlat, nlon, ntau) extinction [1/m].
        bins: (ncloud, nlat, nlon, ntau) int table rows.
        ext: (ncloud, nbin, nw) extinction efficiency.
        albedo: (ncloud, nbin, nw) single-scattering albedo.
        asymmetry: (ncloud, nbin, nw) asymmetry parameter.
        albedo_scale: (ncloud, nlat, nlon, ntau) spatial factor on albedo.
        asymmetry_scale: (ncloud, nlat, nlon, ntau) spatial factor on
            asymmetry.
        names: The clouds' names.
        ext_peak: The largest abs(ext), kept with the tables so that a range
            check does not read them again.
    """
    fields: np.ndarray
    bins: np.ndarray
    ext: np.ndarray
    albedo: np.ndarray
    asymmetry: np.ndarray
    albedo_scale: np.ndarray
    asymmetry_scale: np.ndarray
    names: list
    ext_peak: float

    def columns(self, index):
        """Returns the same clouds on a subset of longitude columns.

        Args:
            index: Index into the second spatial axis (longitude).

        Returns:
            A CloudArrays with the spatial arrays restricted to index.
        """

        def sub(a):
            return a[:, :, index]

        return dataclasses.replace(self,
                                   fields=sub(self.fields),
                                   bins=sub(self.bins),
                                   albedo_scale=sub(self.albedo_scale),
                                   asymmetry_scale=sub(self.asymmetry_scale))


def prepare(clouds, T, P, wavelength_um):
    """Converts clouds to CloudArrays on an atmosphere's cells.

    Fields given as functions are evaluated on (T, P).

    Args:
        clouds: None, a cloud, or a list of Cloud / BinnedCloud.
        T: (nlat, nlon, ntau) temperature [K].
        P: (nlat, nlon, ntau) pressure [Pa].
        wavelength_um: (nw,) wavelengths [um].

    Returns:
        A CloudArrays on the cells of T, P and the wavelengths wavelength_um,
        or None if there are no clouds. A BinnedCloud with no table rows
        (and so no extinction anywhere) is left out.

    Raises:
        ValueError: If a BinnedCloud has extinction but no table rows.
    """
    cloud_list = []
    for c in as_list(clouds):
        if isinstance(c, BinnedCloud) and np.shape(c.ext)[0] == 0:
            if np.any(np.asarray(c.field) != 0):
                raise ValueError(f'{c.name}: extinction but no table rows')
            continue
        cloud_list.append(c)
    if not cloud_list:
        return None
    w = np.asarray(wavelength_um, float)
    parts = []
    for c in cloud_list:
        if isinstance(c, BinnedCloud):
            f, b = c.field_on(T, P), np.asarray(c.bin, int)
            tabs = c.tables_on(w)
            if b.size and (b.min() < 0 or b.max() >= tabs[0].shape[0]):
                raise ValueError(
                    f'{c.name}: bin indices {b.min()} to {b.max()} are '
                    f'outside its {tabs[0].shape[0]} table rows')
            sa = sg = np.ones(np.shape(T))
        else:
            f, b = c.field_on(T, P), np.zeros(np.shape(T), int)
            tabs = (c.spectrum_on(w)[None], c.albedo_on(w)[None],
                    c.asymmetry_on(w)[None])
            sa, sg = c.spatial_on('albedo', T,
                                  P), c.spatial_on('asymmetry', T, P)
        parts.append((f, b, tabs, sa, sg))
    ext, albedo, asymmetry, ext_peak = _stacked(
        [t for p in parts for t in p[2]])
    return CloudArrays(fields=np.stack([p[0] for p in parts]),
                       bins=np.stack([p[1] for p in parts]),
                       ext=ext,
                       albedo=albedo,
                       asymmetry=asymmetry,
                       ext_peak=ext_peak,
                       albedo_scale=np.stack([p[3] for p in parts]),
                       asymmetry_scale=np.stack([p[4] for p in parts]),
                       names=[c.name for c in cloud_list])


def _stacked(tables):
    """The clouds' tables as CloudArrays holds them, read-only.

    Args:
        tables: Each cloud's (ext, albedo, asymmetry) in turn, each (nbin,
            nw).

    Returns:
        (ext, albedo, asymmetry, ext_peak): the tables, each (ncloud, nbin,
        nw) with nbin the largest of the clouds', the others padded with
        zeros, and the largest abs(ext): the same arrays as on an earlier
        call with the same tables, among the last _STACKED_SETS sets.
    """
    sets = _STACKED.get('sets', ())
    for last in sets:
        if len(last[0]) == len(tables) and all(
                (a is b and frozen(a)) or
                (a.shape == b.shape and a.nbytes <= _SMALL_TABLE_BYTES and
                 np.array_equal(a, b)) for a, b in zip(tables, last[0])):
            return last[1]
    nb = max(t.shape[0] for t in tables)
    stacked = tuple(
        np.stack([np.pad(t, ((0, nb - t.shape[0]), (0, 0)))
                  for t in tables[i::3]]) for i in range(3))
    for t in stacked:
        t.setflags(write=False)
    ext = stacked[0]
    peak = float(max(ext.max(), -ext.min())) if ext.size else 0.0
    # (A copy of a small table that could change in place: the comparison
    # above must not be with the caller's own array.)
    kept = [t if frozen(t) or t.nbytes > _SMALL_TABLE_BYTES else t.copy()
            for t in tables]
    # (One assignment: the limb's thread stacks its set at the same time.)
    new = (kept, (*stacked, peak))
    _STACKED['sets'] = (new, *sets[:_STACKED_SETS - 1])
    return new[1]


_G0_WEIGHTINGS = ('scattering', 'extinction')


def cell_optics(fields, bins, albedo_scale, asymmetry_scale, ext, albedo,
                asymmetry, g0_weighting):
    """Combines the clouds' optics in each cell (traceable).

    The sums behind the emission solve's cell properties, for the layout of
    CloudArrays (see there for the per-cloud formulas). With the gas's
    extinction k_gas added to k_ext (the gas does not scatter), a cell's
    single-scattering albedo is k_sca / (k_gas + k_ext) and its asymmetry
    g_sum / k_sca ('scattering') or g_sum / (k_gas + k_ext) ('extinction':
    the C code's convention).

    Args:
        fields: (ncloud, ...cells...) extinction [1/m].
        bins: (ncloud, ...cells...) int table rows.
        albedo_scale: (ncloud, ...cells...) spatial factor on the albedo.
        asymmetry_scale: (ncloud, ...cells...) spatial factor on g.
        ext: (ncloud, nbin, ...batch...) extinction efficiency, with any
            trailing batch axes (e.g. wavelengths).
        albedo: (ncloud, nbin, ...batch...) single-scattering albedo.
        asymmetry: (ncloud, nbin, ...batch...) asymmetry parameter.
        g0_weighting: 'scattering' (each cloud's g weighted by its
            scattering) or 'extinction' (by its extinction).

    Returns:
        (k_ext, k_sca, g_sum), each (...cells..., ...batch...): the summed
        extinction [1/m], the summed scattering [1/m], and the sum over
        clouds of g weighted as g0_weighting says [1/m].

    Raises:
        ValueError: If g0_weighting is neither 'scattering' nor
            'extinction'.
    """
    if g0_weighting not in _G0_WEIGHTINGS:
        raise ValueError(f'g0_weighting must be one of {_G0_WEIGHTINGS}, '
                         f'not {g0_weighting!r}')
    batch = ext.ndim - 2

    def cells(a):
        return a.reshape(a.shape + (1,) * batch)

    def pick(table):
        return jax.vmap(lambda rows, b: rows[b])(table, bins)

    k_c = cells(fields) * pick(ext)
    k_sca_c = k_c * jnp.clip(pick(albedo) * cells(albedo_scale), 0.0, 1.0)
    g_c = jnp.clip(pick(asymmetry) * cells(asymmetry_scale), -1.0, 1.0)
    weights = k_sca_c if g0_weighting == 'scattering' else k_c
    return k_c.sum(axis=0), k_sca_c.sum(axis=0), (weights * g_c).sum(axis=0)
