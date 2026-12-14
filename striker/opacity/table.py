# size-limit-ok: the maintainer's module (1582 lines upstream), kept whole.
"""Total-opacity tables for the spectra backends.

A table holds log10 kappa [1/m] on a (temperature, pressure, wavelength)
grid, with the equilibrium chemistry baked in (kappa = sum over species of
cross section x number density, plus CIA and Rayleigh).

There are three sources and one table type (OpacityTable), so any backend
can use any source:

OpacityTable.from_dat
    CHIMERA-format opac<species>.dat cross-section tables, plus a CIA table
    and a chemistry table on the same (T, P) grid (the C code's inputs; e.g.
    the R = 1e6 opac*_hires.dat set).
OpacityTable.from_pca
    cortecs-form PCA-compressed cross sections (<sp>_vectors.npy,
    <sp>_pca_coeffs.npy, temperatures.txt, pressures.txt [bar], and the
    reference wavenumber grid [cm^-1]), on a chosen wavelength range and
    sampling, with the chemistry interpolated onto the PCA nodes:
    log10 sigma(T, P, wno) = sum_c vectors[T, c] coeffs[wno, c, P]
    (piecewise linear in T and log P between nodes).
OpacityTable.from_prt
    petitRADTRANS (pRT 3) line-by-line and CIA HDF5 files (striker.opacity.prt),
    read a wavelength window and stride at a time, so memory follows the
    output, not the files; prt_to_file writes a table bigger than memory
    straight to disk.

Tables save to HDF5 (.h5, chunked along wavelength: OpacityTable.load can
read just a window) or .npz.

Units: T [K], P [Pa] (as the GCM readers), wavelength [m] ascending. A table
also has the attribute names raystrike.py expects of its `grid_ref`
(temperatures, pressures_log10, lambdas), so it can be passed there.
"""
import contextlib
import dataclasses
import json
import os
import pathlib
import stat
import uuid

import h5py
import numpy as np
import tqdm

from striker import results
from striker.opacity import chimera
from striker.opacity import lookup
from striker.opacity import prt
from striker.utils import checks
from striker.utils import constants
from striker.utils import interp
from striker.utils import log
from striker.utils import paths

_logger = log.get_logger(__name__)
# Table lowest pressures whose extrapolation was already reported (info).
_LOW_P_REPORTED = set()


@dataclasses.dataclass(eq=False)
class OpacityTable:
    """A total-opacity table on a (temperature, pressure, wavelength) grid.

    Attributes:
        temperatures: (nT,) temperatures [K], ascending.
        pressures: (nP,) pressures [Pa], ascending.
        lambdas: (nw,) wavelengths [m], ascending.
        log10_kappa: (nT, nP, nw) log10 of the opacity [1/m].
        meta: Provenance of the table (sources and options).
    """
    temperatures: np.ndarray
    pressures: np.ndarray
    lambdas: np.ndarray
    log10_kappa: np.ndarray
    meta: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        """Checks the grids and log10_kappa.

        log10_kappa = -inf (kappa = 0, e.g. np.log10 of a table with zeros)
        is floored at constants.LOG10_TINY (on a copy): the lookups weight
        neighbouring nodes by 0, and 0 x -inf would give NaN.

        Raises:
            ValueError: If a grid is empty, not real numbers (bool and
                complex are refused), not strictly ascending, or not finite;
                a temperature or pressure is not positive; a wavelength is
                not in (0, 1 cm) (metres: a grid in um or nm is caught);
                log10_kappa's shape is not (nT, nP, nw); log10_kappa holds
                NaN, +inf, a value above constants.LOG10_KAPPA_MAX or
                non-real numbers; or it is float16 (too coarse for log10
                kappa).
        """
        for name in ('temperatures', 'pressures', 'lambdas'):
            g = np.asarray(getattr(self, name))
            setattr(self, name, g)  # lists work as arrays from here on
            if g.size == 0:
                raise ValueError(f'OpacityTable.{name} is empty: it needs at '
                                 'least one value')
            lookup.check_real_dtype(f'OpacityTable.{name}', g)
            if g.ndim != 1 or np.any(np.diff(g) <= 0) or not np.all(
                    np.isfinite(g)):
                raise ValueError(
                    f'OpacityTable.{name} must be a finite, strictly '
                    'ascending 1-D array (sort it, and the matching '
                    'log10_kappa axis)')
        _check_physical_grids(self.temperatures, self.pressures,
                              self.lambdas)
        if isinstance(self.log10_kappa, (list, tuple)):
            # Arrays and h5py datasets (read lazily) are kept as given.
            self.log10_kappa = np.asarray(self.log10_kappa)
        shape = (np.size(self.temperatures), np.size(self.pressures),
                 np.size(self.lambdas))
        if np.shape(self.log10_kappa) != shape:
            raise ValueError(f'log10_kappa has shape '
                             f'{np.shape(self.log10_kappa)}; the grids are '
                             f'(nT, nP, nw) = {shape}')
        self._check_log10_kappa()

    def _check_log10_kappa(self):
        """Rejects float16 log10_kappa; lookup.floor_log10_kappa rejects
        NaN and +inf and floors -inf."""
        k = self.log10_kappa
        if np.dtype(getattr(k, 'dtype', float)) == np.float16:
            raise ValueError('log10_kappa is float16, too coarse (0.06 dex '
                             'at log10 kappa ~ -30): use float32 or float64')
        self.log10_kappa = lookup.floor_log10_kappa(k)

    @property
    def pressures_log10(self):
        """(nP,) log10 of the pressures [Pa]."""
        return np.log10(self.pressures)

    @property
    def wavelength_um(self):
        """(nw,) wavelengths [um]."""
        return self.lambdas * 1e6

    @property
    def resolution(self):
        """Median lambda / dlambda of the wavelength grid (inf for one
        wavelength)."""
        if self.lambdas.size < 2:
            return float('inf')
        return float(np.median(self.lambdas[1:] / np.diff(self.lambdas)))

    def subset(self, wl_range_um=None, stride=1):
        """Restricts the table to a wavelength range and sampling.

        Args:
            wl_range_um: (lo, hi) wavelength range [um], inclusive; None keeps
                all wavelengths.
            stride: Keep every stride-th wavelength point.

        Returns:
            A new OpacityTable.

        Raises:
            ValueError: If no wavelength is in the range, or stride < 1.
        """
        _check_sampling(stride, None)
        sel = np.arange(self.lambdas.size)
        if wl_range_um is not None:
            lo, hi = _window_m(wl_range_um)
            sel = sel[(self.lambdas >= lo) & (self.lambdas <= hi)]
            if sel.size == 0:
                raise ValueError(
                    f'no wavelengths in {wl_range_um} um: the table covers '
                    f'{self.wavelength_um[0]:.6g}-'
                    f'{self.wavelength_um[-1]:.6g} um')
        sel = sel[::int(stride)]
        return dataclasses.replace(self,
                                   lambdas=self.lambdas[sel],
                                   log10_kappa=self.log10_kappa[..., sel],
                                   meta=_subset_meta(self.meta, wl_range_um,
                                                     stride))

    def to_ln_uniform(self, n=None):
        """Resamples the table onto an ln-uniform wavelength grid.

        The new grid has the same end points, and log10 kappa is
        interpolated linearly in ln lambda. The fast backend's Doppler
        shifts and
        convolve_to_resolution need this. How much it changes the table
        depends on how far the grid is from ln-uniform
        (ln_uniform_deviation, in pixels):

        - tables uniform in lambda over a narrow window (as the R = 1e6
          .dat set) are close to it (dln lambda varies by ~1% across the
          window): a sub-pixel shift, harmless where lines are resolved;
        - tables whose local resolution varies (e.g. from_pca without an
          exact ln-uniform sampling: the tutorial's R1000 table deviates by
          0.53 pixel, local R 937-2143) are resampled for real, and at
          R ~ 1000 lines are not resolved, so log10 kappa changes a lot:
          on the tutorial table >0.1 dex in 90% of pixels, >1 dex in 7%
          (up to 2 dex), and the transit spectrum by up to ~70 ppm per
          pixel (~9 ppm binned to R = 100).

        Interpolating log10 kappa gives the geometric mean of neighbouring
        samples, which sits below their arithmetic mean, so on an
        under-resolved table the resampled kappa is biased low, not just
        scattered: on the tutorial R1000 table the band-integrated kappa
        (int kappa d ln lambda, per (T, P) node) falls by a median of 19%
        (up to 46%; it never rises). On a table already ln-uniform (the
        tutorial's R = 1e6 one) nothing changes.

        Build such tables on an ln-uniform grid in the first place when you
        will need one: from_prt(resolution=...) is exactly ln-uniform
        (pRT's native grid is); from_pca(resolution=...) keeps the first
        native point in each 1/R bin, which is not.

        Args:
            n: Number of wavelength points (an integer >= 2); default the
                same count.

        Returns:
            A new OpacityTable.

        Raises:
            ValueError: If n is not an integer >= 2, or the table has fewer
                than 2 wavelengths.
        """
        if n is None:
            n = self.lambdas.size
        if (isinstance(n, bool) or not float(n).is_integer() or n < 2 or
                self.lambdas.size < 2):
            raise ValueError(
                f'to_ln_uniform needs n >= 2 wavelengths (an integer) and a '
                f'table of at least 2, not n={n!r} on {self.lambdas.size}')
        n = int(n)
        ln_old = np.log(self.lambdas)
        ln_new = np.linspace(ln_old[0], ln_old[-1], n)
        lam = np.exp(ln_new)
        flat = self.log10_kappa.reshape(-1, self.lambdas.size)
        new = np.stack([np.interp(ln_new, ln_old, row) for row in flat
                       ]).reshape(self.log10_kappa.shape[:2] + (n,))
        return dataclasses.replace(self,
                                   lambdas=lam,
                                   log10_kappa=new,
                                   meta=dict(self.meta, ln_uniform=True))

    def ln_uniform_deviation(self):
        """Returns the grid's largest deviation from ln-uniform, in pixels.

        The comparison is with an ln-uniform grid with the same end points.
        """
        ln = np.log(self.lambdas)
        if ln.size < 3:
            return 0.0
        step = (ln[-1] - ln[0]) / (ln.size - 1)
        return float(
            np.abs(ln - ln[0] - step * np.arange(ln.size)).max() / step)

    def check_covers(self, temperature, pressure, mask=None, verbose=True):
        """Logs a warning if an atmosphere goes outside the table.

        Lookups are clamped in temperature and above the highest pressure: a
        cell beyond those edges takes the edge value (not extrapolated). The
        warning says how many cells are outside and how far. Each distinct
        warning is shown once per session (log.warn_once). Below the lowest
        pressure the lookups extrapolate physically (kappa falls as P; see
        opacity.lookup.low_pressure_log10_shift): masked-out cells there
        (the isothermal extension) get only an info message, but native
        cells there still warn (often pressures in the wrong units).

        Args:
            temperature: Atmosphere temperatures [K].
            pressure: Atmosphere pressures [Pa], the same shape.
            mask: Optional bool array of that shape: only cells where it is
                True count, e.g. gcm.Atmosphere.native_mask, which leaves out
                the isothermal extension above each column's own top (low
                pressures that add almost nothing to the spectra). None, a
                mask of another shape, or one with no True cell: every cell
                counts. Masked-out cells outside the table are counted in an
                info message.
            verbose: Whether to log the info messages (warnings are
                logged either way).

        Returns:
            True if the (masked) atmosphere is inside the table, else False.
        """
        all_t = np.asarray(temperature, float).reshape(-1)
        all_p = np.asarray(pressure, float).reshape(-1)
        temperature, pressure = _masked_cells(temperature, pressure, mask)
        temperature = np.asarray(temperature, float).reshape(-1)
        pressure = np.asarray(pressure, float).reshape(-1)
        t_lo, t_hi = self.temperatures[0], self.temperatures[-1]
        p_lo, p_hi = self.pressures[0], self.pressures[-1]
        msgs = []
        n = temperature.size
        bad = (~np.isfinite(temperature) | ~np.isfinite(pressure) |
               (temperature <= 0) | (pressure <= 0))
        # warn_once keys: which bound, and how far out (an order-of-
        # magnitude bucket), not the per-call counts, so a retrieval loop
        # warns once and a much worse atmosphere warns again (round 11).
        keys = []
        if bad.any():
            keys.append(('outside table', 'non-finite'))
            msgs.append(f'{bad.sum()} of {n} cells have a non-finite or '
                        'non-positive T or P')
            temperature, pressure = temperature[~bad], pressure[~bad]
            if not temperature.size:
                temperature = pressure = np.array([np.nan])
        below, above = temperature < t_lo, temperature > t_hi
        if below.any() or above.any():
            parts = []
            if below.any():
                parts.append(f'{below.sum()} below {t_lo:.0f} K (down to '
                             f'{temperature.min():.0f} K)')
            if above.any():
                parts.append(f'{above.sum()} above {t_hi:.0f} K (up to '
                             f'{temperature.max():.0f} K)')
            msgs.append(f'T: {" and ".join(parts)} of {n} cells')
            keys.append(('outside table', 'T', bool(below.any()),
                         bool(above.any()),
                         log.magnitude(max(t_lo / temperature.min(),
                                           temperature.max() / t_hi) - 1.0,
                                       2)))
        below, above = pressure < p_lo, pressure > p_hi
        if above.any():
            msgs.append(f'P: {above.sum()} above {p_hi:.1e} Pa (by up to '
                        f'{np.log10(pressure.max() / p_hi):.1f} dex) of {n} '
                        'cells')
            keys.append(('outside table', 'P high',
                         log.magnitude(np.log10(pressure.max() / p_hi), 2)))
        for m, key in zip(msgs, keys):
            log.warn_once(_logger,
                          'atmosphere outside the opacity table (%s); the '
                          "lookups there take the table edge's value "
                          '(clamped, not extrapolated)',
                          m,
                          key=key)
        if below.any():
            msgs.append('low P')
            dex = float(np.log10(p_lo / pressure[below].min()))
            log.warn_once(
                _logger,
                '%d of %d cells are below the opacity table\'s lowest '
                'pressure %.1e Pa (by up to %.1f dex; units?): their kappa is '
                'extrapolated as kappa(P_min) * P / P_min',
                int(below.sum()),
                n,
                p_lo,
                dex,
                key=('outside table', 'P low', float(p_lo),
                     log.magnitude(dex, 2)))
        low = np.isfinite(all_p) & (all_p > 0) & (all_p < p_lo)
        if (verbose and low.sum() > below.sum() and
                float(p_lo) not in _LOW_P_REPORTED):
            # Info, once per table P_min and session: nothing is wrong.
            _LOW_P_REPORTED.add(float(p_lo))
            _logger.info(
                "%d cells above the columns' own tops (the isothermal "
                "extension) are below the opacity table's lowest pressure "
                '(%.1e Pa, by up to %.1f dex): their kappa is extrapolated as '
                'kappa(P_min) * P / P_min', int(low.sum() - below.sum()), p_lo,
                float(np.log10(p_lo / all_p[low].min())))
        if verbose and all_t.size > n:
            # Cells the mask leaves out (the isothermal extension above
            # each column's own top): reported more quietly.
            def outside(t, p):
                return int(((t < t_lo) | (t > t_hi) | (p > p_hi)).sum())

            extra = outside(all_t, all_p) - outside(temperature, pressure)
            if extra:
                _logger.info(
                    "%d cells above the columns' own tops (the isothermal "
                    'extension) are outside the opacity table too (clamped)',
                    extra)
        return not msgs

    # ------------------------------------------------------------ save / load
    def save(self, path, dtype=np.float32, strip_paths=True, overwrite=False):
        """Writes the table to disk.

        The format follows the extension. '.h5' / '.hdf5' writes HDF5,
        chunked along wavelength, so OpacityTable.load can read just a
        wavelength window of it later; anything else writes a compressed
        .npz (which load has to read whole). Load either with
        OpacityTable.load.

        Args:
            path: Output file path (a leading ~ is expanded, as results.save
                does).
            dtype: dtype of the stored log10 kappa: float32 (default; ~2e-6
                dex at log10 kappa ~ -30, far below the table's accuracy,
                and half the size) or float64.
            strip_paths: Record source paths in meta as
                utils.paths.portable_path does (relative to the working
                directory, else the file name), not where they sit on this
                machine (for tables you share), via
                utils.paths.portable_meta: absolute paths are shortened
                whether or not they exist here, and unit strings such as
                '/km/s' are kept.
            overwrite: Replace an existing file at path (as results.save).

        The file is written to a temporary name next to path and renamed into
        place when complete, so a failed save leaves no partial file and an
        existing file is replaced only by a complete one. As results.save, a
        symbolic link's target is replaced, an existing file's permission
        bits are kept, a read-only file is not replaced, and the folder must
        be writable.

        meta is stored as JSON: dict keys (str, int, float, bool or None)
        become strings, tuples lists, sets sorted lists, bytes text (UTF-8),
        NumPy values plain numbers or lists, and anything else its str().

        Raises:
            ValueError: If the extension (any case) is not .h5, .hdf5 or
                .npz, or dtype is not float32 / float64.
            FileExistsError: If path exists and overwrite is False.
            TypeError: If meta can't be written as JSON (e.g. a dict key
                that is a tuple or a NumPy integer); nothing is written.
            PermissionError: If path is an existing read-only file.
        """
        path = pathlib.Path(path).expanduser()
        _check_output_path(path, overwrite)
        _check_table_dtype(dtype)
        meta = _encode_meta(
            _portable_table_meta(self.meta) if strip_paths else self.meta)
        with _replace_atomically(path, overwrite) as tmp:
            if _is_hdf5(path):
                with h5py.File(tmp, 'w') as f:
                    dataset = _create_h5_table(f, self.temperatures,
                                               self.pressures, self.lambdas,
                                               meta, dtype)
                    dataset[...] = self.log10_kappa.astype(dtype)
            else:
                # Through an open file: savez would append '.npz' to a name
                # with another case ('x.NPZ' -> 'x.NPZ.npz').
                with open(tmp, 'wb') as fh:
                    np.savez_compressed(fh,
                                        temperatures=self.temperatures,
                                        pressures=self.pressures,
                                        lambdas=self.lambdas,
                                        log10_kappa=self.log10_kappa.astype(
                                            dtype),
                                        meta=np.array(meta))

    @classmethod
    def load(cls, path, wl_range_um=None, stride=1):
        """Reads a table written by save (log10 kappa as float64).

        From an HDF5 table only the requested window and stride are read
        from disk; an .npz table is read whole, then cut (as subset).

        Args:
            path: Path of the .h5 / .hdf5 or .npz file (a leading ~ is
                expanded).
            wl_range_um: (lo, hi) wavelength range [um], inclusive; None
                reads all wavelengths.
            stride: Keep every stride-th wavelength point.

        Returns:
            An OpacityTable, with meta['loaded_from'] set to path (as
            utils.paths.portable_path gives it).

        Raises:
            ValueError: If no wavelength is in the range, stride < 1, or the
                file is not an OpacityTable (a file without meta loads with
                an empty one).
        """
        path = pathlib.Path(path).expanduser()
        _check_sampling(stride, None)
        if not _is_hdf5(path):
            with np.load(path) as f:
                _check_table_file(path, f.files)
                meta = (json.loads(str(f['meta'])) if 'meta' in f.files else
                        {})
                table = cls(
                    f['temperatures'], f['pressures'], f['lambdas'],
                    f['log10_kappa'].astype(np.float64),
                    dict(meta, loaded_from=paths.portable_path(path)))
            if wl_range_um is None and stride == 1:
                return table
            return table.subset(wl_range_um, stride)
        with h5py.File(path, 'r') as f:
            _check_table_file(path, f.keys())
            lam = np.asarray(f['lambdas'][()], float)
            start, stop = 0, lam.size
            if wl_range_um is not None:
                lo, hi = _window_m(wl_range_um)
                start = int(np.searchsorted(lam, lo, 'left'))
                stop = int(np.searchsorted(lam, hi, 'right'))
                if stop <= start:
                    raise ValueError(
                        f'no wavelengths in {wl_range_um} um: the table '
                        f'covers {lam[0] * 1e6:.6g}-{lam[-1] * 1e6:.6g} um')
            window = slice(start, stop, int(stride))
            meta = dict(json.loads(f.attrs['meta'])
                        if 'meta' in f.attrs else {},
                        loaded_from=paths.portable_path(path))
            if wl_range_um is not None or stride != 1:
                meta = _subset_meta(meta, wl_range_um, stride)
            return cls(
                np.asarray(f['temperatures'][()], float),
                np.asarray(f['pressures'][()], float), lam[window],
                np.asarray(f['log10_kappa'][:, :, window], dtype=np.float64),
                meta)

    # ------------------------------------------------------------ sources
    @classmethod
    # size-limit-ok: one table build from .dat files, in order
    def from_dat(cls,
                 species,
                 cia_file,
                 chem_file,
                 cia_pairs=('H2-H2', 'H2-He'),
                 n_lambda=None,
                 rayleigh=True,
                 cia_columns=None,
                 verbose=True):
        """Builds a table from CHIMERA-format .dat tables.

        Args:
            species: {name: path} of CHIMERA-format cross-section tables, all
                on the same (T, P, wavelength) grid (name as in
                chimera.CHEM_KEY_OVERRIDES, e.g. 'H2O', 'CO', 'CH4', 'NH3',
                'CO2').
            cia_file: CIA table (the 14-pair opacCIA_lowres_lotemp_v3.dat
                layout or the older 8-pair layout, detected from the column
                count). If its wavelength grid differs from the species', it
                is interpolated in log10 onto it (CIA is smooth in
                wavelength).
            chem_file: Equilibrium abundances: columns 'T(k)', '#P(bar)' --
                values in Pa despite the label, as the C code -- and one
                column per species, e.g. H2O1, C1H4. Ideally on the tables'
                (T, P) grid; otherwise it is interpolated onto it (log
                abundance, bilinear in log P and T, clamped at its edges).
            cia_pairs: Pairs as 'A-B' with the chem file's species names.
            n_lambda: Wavelengths to read (default: all in the first
                species' file).
            rayleigh: Add Rayleigh scattering (chimera.rayleigh_opacity) as
                absorption (constant polarisabilities, so pure lambda^-4:
                H2 is ~14% low at 0.3 um; see chimera.rayleigh_opacity).
            cia_columns: The CIA file's pair order; None means detect it
                from the column count (see chimera.CIA).
            verbose: Show a progress bar.

        Returns:
            An OpacityTable.

        Raises:
            ValueError: If n_lambda is not a positive integer or cia_pairs is
                not a list of 'A-B' strings, the species tables are on
                different grids (to a
                relative 1e-5, i.e. printf precision), the CIA file has no
                block at one of their temperatures, a file is empty or
                compressed, or a cross section or abundance is out of range.
        """
        if not species or not isinstance(species, dict):
            raise ValueError('from_dat needs a dict of at least one species: '
                             "{'H2O': 'opacH2O.dat', ...}")
        cia_pairs = chimera.check_cia_pairs(cia_pairs)
        if n_lambda is not None:
            checks.check_positive_int('n_lambda', n_lambda)
        real = {}
        for name, path in species.items():
            key = os.path.realpath(path)
            if key in real:
                raise ValueError(
                    f'{path} is given twice (as {real[key]!r} and {name!r}): '
                    'its opacity would be counted twice')
            real[key] = name
        first = next(iter(species.values()))
        if n_lambda is None:
            counts = {p: _count_dat_wavelengths(p) for p in species.values()}
            if len(set(counts.values())) > 1:
                raise ValueError(
                    'the species tables have different numbers of '
                    f'wavelengths: {counts} (pass n_lambda to read the first '
                    'n of each, if their grids start alike)')
            n_lambda = counts[first]
        T_tab, P_tab = _dat_grid(first)
        chem = chimera.Chem(chem_file)
        if not _grid_matches(first, chem):
            _logger.warning(
                '%s is on a different (T, P) grid than the tables: '
                'interpolating it (log abundance, bilinear in log P and T, '
                'clamped at its edges; it covers %g-%g K and %.3g-%.3g Pa, '
                'the tables %g-%g K and %.3g-%.3g Pa)',
                os.path.basename(chem_file), np.min(chem.temperatures),
                np.max(chem.temperatures), np.min(chem.pressures),
                np.max(chem.pressures), np.min(T_tab), np.max(T_tab),
                np.min(P_tab), np.max(P_tab))
            chem = _GriddedChem(chem, np.sort(T_tab), np.sort(P_tab))
        # One running sum over species, in the given order (as sum() of a
        # list, so the result is the same); each species' arrays are freed
        # before the next is read.
        total, T, P, lam_file = None, None, None, None
        for name, path in tqdm.tqdm(species.items(),
                                    desc='cross sections',
                                    disable=not verbose):
            if total is not None:
                # Before Opac weights it by the abundances on the first
                # species' grid, which a different grid cannot take.
                T_i, P_i = _dat_grid(path)
                if not (_same_values(np.sort(T_i), T) and
                        _same_values(np.sort(P_i), P)):
                    raise ValueError(f'{path}: grid differs from {first}')
            op = chimera.Opac(path, n_lambda,
                              chimera.chem_abundance_for_species(name, chem))
            if total is None:
                T, P, lam_file = op.temperatures, op.pressures, op.lambdas
                total = op.opac
            elif not (_same_values(op.temperatures, T) and
                      _same_values(op.pressures, P) and
                      _same_wavelengths(op.lambdas, lam_file)):
                raise ValueError(f'{path}: grid differs from {first}')
            else:
                total += op.opac
            del op
        # (nT, nP, nw) kappa [1/m] of the molecules, in total

        # A grid that is ln-uniform up to the file's printed precision (< 1%
        # of a pixel) is snapped to the exact ln-uniform values, so Doppler
        # shifts are exact pixel fractions; otherwise it is kept as printed.
        ln = np.log(lam_file)
        exact = np.exp(np.linspace(ln[0], ln[-1], lam_file.size))
        snap = lam_file.size > 1 and np.abs(np.log(exact) - ln).max() < (
            _SNAP_PIXEL_FRACTION * (ln[-1] - ln[0]) / (lam_file.size - 1))
        lam = exact if snap else lam_file

        # Collision-induced absorption: added directly if the CIA file is on
        # the same wavelengths as the tables (compared with the printed
        # values), else interpolated onto them.
        # The CIA blocks at the tables' temperatures (a file with extra
        # temperature blocks is fine).
        cia = chimera.CIA(cia_file,
                          P,
                          None,
                          T.size,
                          P.size,
                          chem,
                          cia_pairs,
                          columns=cia_columns,
                          temperatures=T)
        if _same_wavelengths(cia.lambdas, lam_file):
            total += cia.opac
        else:
            _check_cia_wavelengths(cia.lambdas, lam, cia_file)
            total += _interp_log10_lambda(cia.opac, cia.lambdas, lam)
        del cia
        if rayleigh:
            total += chimera.rayleigh_opacity(lam, P, T, chem)
        meta = dict(source='dat',
                    species={
                        k: paths.portable_path(v) for k, v in species.items()
                    },
                    cia_file=paths.portable_path(cia_file),
                    chem_file=paths.portable_path(chem_file),
                    cia_pairs=cia_pairs,
                    rayleigh=rayleigh)
        np.maximum(total, constants.TINY, out=total)
        return cls(T, P, lam, np.log10(total, out=total), meta)

    @classmethod
    def from_pca(cls,
                 pca_dir,
                 species,
                 wl_range_um,
                 chem_file,
                 wno_file=None,
                 stride=None,
                 resolution=None,
                 file_names=None,
                 cia=('H2H2', 'H2He'),
                 rayleigh=True,
                 extra_low_p_bar=(1e-9, 1e-8, 1e-7),
                 T_range=None,
                 verbose=True):
        """Builds a table from PCA-compressed (cortecs-form) cross sections.

        Args:
            pca_dir: Directory with temperatures.txt [K], pressures.txt
                [bar], and <file>_vectors.npy (nT, nc) /
                <file>_pca_coeffs.npy (nwno, nc, nP) per species
                (claude_chimera's root NIR tables, or a subset of them).
            species: Molecule names (as in chimera.CHEM_KEY_OVERRIDES:
                'H2O', 'CO', 'CH4', 'NH3', 'HCN', 'H2S', ...).
            wl_range_um: (lo, hi) wavelength range [um].
            chem_file: Equilibrium abundances (the same format as
                from_dat's chem_file, P in Pa); interpolated bilinearly in
                (log P, T) onto the PCA nodes, clamped at its edges.
            wno_file: The coefficient rows' wavenumber grid [cm^-1,
                ascending] (default pca_dir/wno.npy).
            stride: Keep every stride-th grid point in the range (opacity
                sampling: stride 1, the default, is the native grid; a large
                stride gives a low-resolution spectrum).
            resolution: Alternatively, keep one point per 1/R in ln lambda
                (not together with stride).
            file_names: {name: file prefix} where it is not the name
                (claude_chimera: CO -> 'CO_hitemp').
            cia: PCA pseudo-species for collision-induced absorption,
                weighted by f_H2^2 ('H2H2') and f_H2 f_He ('H2He') and one
                number density (the tables carry the second), as
                claude_chimera's forward model; None or () for none.
            rayleigh: Add Rayleigh scattering (chimera.rayleigh_opacity) as
                absorption (constant polarisabilities, so pure lambda^-4:
                H2 is ~14% low at 0.3 um; see chimera.rayleigh_opacity).
            extra_low_p_bar: Pressure nodes [bar] added above the tables'
                top, with the cross sections held at the top values (line
                cores there are Doppler-limited) and the number density
                following P; the mixing ratios are the chemistry table's,
                held at its lowest pressure where it stops (it is
                interpolated in log P, clamped at its edges).
            T_range: (lo, hi) [K], lo <= hi: keep only the PCA temperature
                nodes bracketing this range (a smaller table).
            verbose: Show a progress bar.

        Returns:
            An OpacityTable.

        Raises:
            ValueError: If the range is outside the PCA grid, both stride
                and resolution are given, extra_low_p_bar has a value that
                is not finite and positive or repeats, T_range is not (lo,
                hi) with lo <= hi, or the PCA arrays don't match the grids.
        """
        names = dict(CO='CO_hitemp')
        names.update(file_names or {})

        # ---- Wavelengths: the native grid's points in the range, thinned by
        # stride or to one per 1/R in ln lambda.
        wno_file = wno_file or os.path.join(pca_dir, 'wno.npy')
        wno = np.load(wno_file)
        lam_all = 1e-2 / wno  # m, descending
        lo, hi = np.asarray(wl_range_um, float) * 1e-6
        # Ascending wavelength.
        sel = np.nonzero((lam_all >= lo) & (lam_all <= hi))[0][::-1]
        if sel.size == 0:
            raise ValueError(
                f'{wl_range_um} um is outside the PCA grid '
                f'({lam_all.min() * 1e6:.3f}-{lam_all.max() * 1e6:.3f} um)')
        _check_sampling(stride, resolution)
        if resolution is not None:
            k = np.floor(np.log(lam_all[sel]) * resolution)
            sel = sel[np.concatenate([[True], k[1:] != k[:-1]])]
        else:
            sel = sel[::int(stride or 1)]
        lam = lam_all[sel]

        # ---- (T, P) nodes: the PCA's, optionally trimmed in T, plus extra
        # pressures above the tables' top.
        T_pca = np.loadtxt(os.path.join(pca_dir, 'temperatures.txt'))
        P_pca_bar = np.loadtxt(os.path.join(pca_dir, 'pressures.txt'))
        iT = _t_range_nodes(T_pca, T_range)
        T = T_pca[iT]
        extra = _extra_low_pressures(extra_low_p_bar, P_pca_bar[0])
        P_bar = np.concatenate([extra, P_pca_bar])
        P = P_bar * 1e5
        n_extra = extra.size
        # (nT, nP) [m^-3]
        log_n = np.log10(P[None, :] / (constants.K_B * T[:, None]))

        # ---- kappa = sum over absorbers of sigma(T, P, lam) x mixing ratio
        # x number density.
        chem = chimera.Chem(chem_file)
        gchem = _GriddedChem(chem, T, P)
        # Read only this block of the (memory-mapped) rows.
        r0, r1 = sel.min(), sel.max() + 1
        total = np.zeros((T.size, P.size, lam.size))
        for name in tqdm.tqdm(list(species) + list(cia or ()),
                              desc='PCA tables',
                              disable=not verbose):
            prefix = names.get(name, name)
            # (nT, nc)
            V = np.load(os.path.join(pca_dir, f'{prefix}_vectors.npy'))[iT]
            B = np.load(os.path.join(pca_dir, f'{prefix}_pca_coeffs.npy'),
                        mmap_mode='r')
            if B.shape[0] != wno.size or B.shape[
                    2] != P_pca_bar.size or V.shape[0] != T.size:
                raise ValueError(
                    f'{prefix}: PCA arrays {V.shape} / {B.shape} do not match '
                    f'the grids ({T_pca.size} T, {P_pca_bar.size} P, '
                    f'{wno.size} wno)')
            b = np.asarray(B[r0:r1], dtype=float)[sel - r0]  # (nw, nc, nP_pca)
            b = np.concatenate([np.repeat(b[:, :, :1], n_extra, axis=2), b],
                               axis=2)  # (nw, nc, nP)
            log_sigma = np.einsum('tc,wcp->tpw', V, b)  # (nT, nP, nw)
            # CIA "cross sections" are per pair of molecules, so they scale
            # with the product of two mixing ratios.
            if name == 'H2H2':
                log_x = 2 * gchem.log10('H2')
            elif name == 'H2He':
                log_x = gchem.log10('H2') + gchem.log10('He')
            else:
                log_x = gchem.log10(name)
            # In place: 10^(log sigma + log x + log n), one temporary.
            log_sigma += (log_x + log_n)[:, :, None]
            total += np.power(10.0, log_sigma, out=log_sigma)
            del b, log_sigma
        if rayleigh:
            total += chimera.rayleigh_opacity(lam, P, T, gchem)
        meta = dict(source='pca',
                    pca_dir=paths.portable_path(pca_dir),
                    species=list(species),
                    cia=list(cia or ()),
                    chem_file=paths.portable_path(chem_file),
                    wno_file=paths.portable_path(wno_file),
                    wl_range_um=list(wl_range_um),
                    stride=int(stride or 1),
                    resolution=resolution,
                    rayleigh=rayleigh,
                    extra_low_p_bar=extra.tolist())
        np.maximum(total, constants.TINY, out=total)
        return cls(T, P, lam, np.log10(total, out=total), meta)

    @classmethod
    def from_prt(cls,
                 species,
                 wl_range_um,
                 chem_file,
                 cia=('H2-H2', 'H2-He'),
                 resolution=None,
                 stride=None,
                 chem_names=None,
                 rayleigh=True,
                 extra_low_p_bar=(1e-9, 1e-8, 1e-7),
                 T_range=None,
                 input_data_path=None,
                 max_memory_gb=1.0,
                 verbose=True):
        """Builds a table from petitRADTRANS (pRT 3) opacity files.

        Reads line-by-line cross sections (``*.xsec.petitRADTRANS.h5``) and CIA
        tables (``*.ciatable.petitRADTRANS.h5``) a wavelength block at a time:
        only the window and the sampled points are read from disk, and
        memory holds the output table plus one block (sized by
        max_memory_gb), however big the files. To build a table bigger
        than memory, use prt_to_file, which writes the blocks to disk.

        kappa = sum over species of sigma x mixing ratio x n, plus CIA
        (alpha (n_1 / L0) (n_2 / L0)) and Rayleigh, with n = P / (kB T).

        Args:
            species: {name: file path}, or a list of names to look up in
                pRT's input data (prt.find_file: pRT's default file for the
                species). Names are matched to chem_file's columns as in
                from_dat ('H2O', 'CO', 'CH4', ...; see chem_names).
            wl_range_um: (lo, hi) wavelength range [um].
            chem_file: Equilibrium abundances, as for from_dat (P in Pa),
                interpolated onto the table's (T, P) nodes.
            cia: CIA pairs: {pair: file path}, or pair names to look up
                ('H2-H2', 'H2-He'). Each partner's mixing ratio comes from
                chem_file.
            resolution: Keep one native point in every
                round(R_native / resolution): pRT's grid is uniform in ln
                wavelength, so this is a constant resolution (the one
                achieved is in meta['resolution']). The points are samples
                of the native cross sections (as pRT's
                lbl_opacity_sampling), not averages.
            stride: Alternatively, the stride itself (default 1: native).
            chem_names: {species: chem_file column} where the automatic
                match fails (e.g. {'Fe+': 'Fe1+'}).
            rayleigh: Add Rayleigh scattering (chimera.rayleigh_opacity) as
                absorption (constant polarisabilities, so pure lambda^-4:
                H2 is ~14% low at 0.3 um; see chimera.rayleigh_opacity).
            extra_low_p_bar: Pressure nodes [bar] added above the tables'
                top, with the cross sections held at the top values and the
                number density following P; the mixing ratios are the
                chemistry table's, held at its lowest pressure where it
                stops (clamped at its edges).
            T_range: (lo, hi) [K], lo <= hi: keep only the temperature nodes
                bracketing this range (a smaller table).
            input_data_path: pRT's input-data folder, for names (default:
                from pRT's configuration).
            max_memory_gb: Memory for one block [GB], beyond the output.
            verbose: Show a progress bar and the info messages.

        Returns:
            An OpacityTable on the first species' (T, P) nodes (plus
            extra_low_p_bar); the other species are interpolated onto them
            (log sigma, bilinear in log P and T, linear in sigma next to a
            zero, held at their edges: a species on a narrower T or P grid
            takes its edge value beyond it, logged at info level). CIA is
            zero outside its file's wavenumbers (a warning says how much of
            the table that is) and held at its file's edge temperatures
            (info).

        Raises:
            ValueError: If the species' wavenumber grids differ in the
                window, or the window is outside the first species' file.
        """
        build = _PRTBuild(species,
                          wl_range_um,
                          chem_file,
                          cia=cia,
                          resolution=resolution,
                          stride=stride,
                          chem_names=chem_names,
                          rayleigh=rayleigh,
                          extra_low_p_bar=extra_low_p_bar,
                          T_range=T_range,
                          input_data_path=input_data_path,
                          max_memory_gb=max_memory_gb,
                          verbose=verbose)
        log10_kappa = np.empty(build.shape)
        for window, block in build.blocks(verbose):
            log10_kappa[:, :, window] = block
        return cls(build.temperatures, build.pressures, build.lambdas,
                   log10_kappa, build.meta)


# ---------------------------------------------------------------- helpers
class _GriddedChem:
    """A Chem interpolated onto new (T, P [Pa]) nodes.

    log10 abundance is bilinear in (log10 P, T), clamped at the original
    table's edges. Has the .temperatures / .pressures / .abundance[(nP, nT)]
    interface of chimera.Chem.
    """

    def __init__(self, chem, T, P):
        self.temperatures, self.pressures = np.asarray(T, float), np.asarray(
            P, float)
        # log10 abundance bilinear in (log10 P, T), as chimera.abundance_at.
        i, wx = interp.bracket_clamped(np.log10(chem.pressures),
                                       np.log10(self.pressures))
        j, wy = interp.bracket_clamped(chem.temperatures, self.temperatures)
        i, wx, j, wy = i[:, None], wx[:, None], j[None, :], wy[None, :]
        # The source's own ranges, so chimera.check_abundance still sees a
        # negative value that the log interpolation below floors.
        self.ranges = getattr(chem, 'ranges', None) or \
            chimera.abundance_ranges(chem.abundance)
        self.path = getattr(chem, 'path', None)
        self.abundance = {}
        for k, a in chem.abundance.items():
            la = np.log10(np.maximum(np.asarray(a, float), constants.TINY))
            v = interp.bilinear(la, i, wx, j, wy)
            self.abundance[k] = 10.0**v

    def log10(self, name):
        """Returns the (nT, nP) log10 abundance of a species.

        Args:
            name: Molecule name (as in chimera.CHEM_KEY_OVERRIDES) or a
                chem key.
        """
        return np.log10(
            np.maximum(chimera.chem_abundance_for_species(name, self),
                       constants.TINY)).T


def _masked_cells(temperature, pressure, mask):
    """Returns the cells of T and P where mask is True.

    Args:
        temperature: Temperatures [K].
        pressure: Pressures [Pa], the same shape.
        mask: Bool array of that shape, or None.

    Returns:
        (temperature, pressure): 1-D arrays of the masked cells; or the
        inputs unchanged if mask is None, has another shape, or selects no
        cell.
    """
    if mask is None:
        return temperature, pressure
    mask = np.asarray(mask, bool)
    temperature, pressure = np.asarray(temperature), np.asarray(pressure)
    if (mask.shape != temperature.shape or mask.shape != pressure.shape or
            not mask.any()):
        return temperature, pressure
    return temperature[mask], pressure[mask]


def _count_dat_wavelengths(path):
    """Counts the wavelengths in a CHIMERA .dat table.

    After the T and P header lines, each wavelength is one line with the
    wavelength followed by nP lines (one per pressure, nT values each).
    """
    chimera.check_text_file(path)
    with open(path, encoding='utf-8') as f:
        f.readline()  # temperatures
        nP = len(f.readline().split())  # pressures
        n = sum(1 for line in f if line.strip())
    if not nP or not n:
        raise ValueError(f'{path}: no pressure header or no data lines (an '
                         'empty or truncated table?)')
    if n % (nP + 1):
        raise ValueError(
            f'{path}: {n} data lines is not a whole number of {nP + 1}-line '
            'wavelength blocks (is the file truncated?); pass n_lambda to '
            'read only the complete blocks')
    return n // (nP + 1)


def _dat_grid(path):
    """Returns (T [K], P [Pa]) from a .dat table's two header lines."""
    chimera.check_text_file(path)
    with open(path, encoding='utf-8') as f:
        T = np.array(f.readline().split(), float)
        P = np.array(f.readline().split(), float)
    return T, P


def _grid_matches(path, chem):
    """Returns whether a chemistry table is on a .dat table's (T, P) nodes."""
    T, P = _dat_grid(path)
    return (_same_values(np.sort(T), chem.temperatures) and
            _same_values(np.sort(P), chem.pressures, rtol=1e-4))


# Relative slack on a wavelength window's ends: um -> m (x 1e-6) and back
# moves a node by a few ulp, which must not drop it.
_WINDOW_SLACK = 1e-12


def _json_default(x):
    """JSON form of NumPy / JAX values in meta (else str)."""
    if isinstance(x, np.generic):
        return x.item()
    if hasattr(x, 'tolist') and hasattr(x, 'dtype'):
        return np.asarray(x).tolist()
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    if isinstance(x, (set, frozenset)):
        return sorted(x, key=str)
    if isinstance(x, bytes):
        return x.decode('utf-8', 'replace')
    return str(x)


def _encode_meta(meta):
    """meta as a JSON string; TypeError if it can't be encoded."""
    try:
        return json.dumps(meta, default=_json_default)
    except (TypeError, ValueError) as err:
        raise TypeError(f'cannot save the metadata as JSON: {err}') from err


@contextlib.contextmanager
def _replace_atomically(path, overwrite):
    """Yields a temporary name beside path; puts it at path on success.

    As results.save: a symbolic link's target is replaced (the link is
    kept), an existing file keeps its permission bits, and with overwrite
    False the file is put in place only if nothing is there at that moment.
    On any error the temporary file is removed and path is left as it was.
    """
    path = pathlib.Path(path)
    target = path.resolve() if path.is_symlink() else path
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(f'{target} is read-only; make it writable (or '
                              'remove it) to replace it')
    tmp = target.with_name(f'.{uuid.uuid4().hex}.tmp')
    try:
        yield tmp
        if overwrite:
            if target.exists():
                os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
            os.replace(tmp, target)
        else:
            results._place_new(tmp, target)  # pylint: disable=protected-access
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _portable_table_meta(x):
    """meta with source paths made portable (for save): utils.paths.
    portable_meta, which shortens paths (existing or not) and keeps unit
    strings such as '/km/s'."""
    return paths.portable_meta(x)


# Arrays an OpacityTable file must hold (meta is optional).
_TABLE_ARRAYS = ('temperatures', 'pressures', 'lambdas', 'log10_kappa')


def _check_table_file(path, names):
    """Raises ValueError unless a file holds an OpacityTable's arrays."""
    missing = [k for k in _TABLE_ARRAYS if k not in set(names)]
    if missing:
        raise ValueError(f'{path} is not an OpacityTable file: no '
                         f'{missing} (it has {sorted(names)[:8]})')


def _check_physical_grids(temperatures, pressures, lambdas):
    """Raises ValueError unless T > 0, P > 0 and 0 < lambda < 1 cm [m]."""
    if np.min(temperatures) <= 0:
        raise ValueError('OpacityTable.temperatures must be > 0 K, not '
                         f'{np.min(temperatures):g}')
    if np.min(pressures) <= 0:
        raise ValueError('OpacityTable.pressures must be > 0 Pa, not '
                         f'{np.min(pressures):g}')
    lo, hi = float(np.min(lambdas)), float(np.max(lambdas))
    if lo <= 0 or hi >= _MAX_PLAUSIBLE_LAMBDA_M:
        raise ValueError(
            f'OpacityTable.lambdas run {lo:.4g}-{hi:.4g}: they must be in '
            f'metres, in (0, {_MAX_PLAUSIBLE_LAMBDA_M:g}) (are they in um or '
            'nm?)')
    if hi > _FAR_IR_LAMBDA_M:
        # A table in cm (3e-5 ... 2e-4 for 0.3-2 um) looks like a far-IR one
        # in metres; say so once.
        log.warn_once(
            _logger,
            'OpacityTable.lambdas reach %.4g m (%.4g um): beyond %g m '
            '(%g um); if they are in cm, convert them to metres',
            hi,
            hi * 1e6,
            _FAR_IR_LAMBDA_M,
            _FAR_IR_LAMBDA_M * 1e6,
            key=('far-IR wavelengths', log.magnitude(hi, 2)))


def _window_m(wl_range_um):
    """Returns a (lo, hi) [um] window in metres, widened by a few ulp.

    Raises:
        ValueError: If wl_range_um is not two finite numbers, lo <= hi.
    """
    try:
        lo, hi = (float(x) for x in wl_range_um)
    except (TypeError, ValueError):
        raise ValueError(f'wl_range_um must be (lo, hi) [um], not '
                         f'{wl_range_um!r}') from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError(f'wl_range_um must be (lo, hi) [um] with lo <= hi, '
                         f'not {wl_range_um!r}')
    return lo * 1e-6 * (1 - _WINDOW_SLACK), hi * 1e-6 * (1 + _WINDOW_SLACK)


def _subset_meta(meta, wl_range_um, stride):
    """meta with this subset recorded (after any earlier ones)."""
    new = dict(wl_range_um=None if wl_range_um is None else
               [float(x) for x in wl_range_um],
               stride=int(stride))
    if 'subset' in meta:
        prev = meta['subset']
        new = (prev if isinstance(prev, list) else [prev]) + [new]
    return dict(meta, subset=new)


def _t_range_nodes(T, T_range):
    """Indices of the nodes T that bracket T_range = (lo, hi) [K].

    Raises:
        ValueError: If T_range is not two finite numbers with lo <= hi.
    """
    if T_range is None:
        return np.arange(np.size(T))
    try:
        lo, hi = (float(t) for t in T_range)
    except (TypeError, ValueError):
        raise ValueError(f'T_range must be (lo, hi) [K], not {T_range!r}'
                        ) from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError(f'T_range must be (lo, hi) [K] with lo <= hi, not '
                         f'{T_range!r}')
    a = max(int(np.searchsorted(T, lo, 'right')) - 1, 0)
    b = min(int(np.searchsorted(T, hi, 'left')) + 1, np.size(T))
    return np.arange(a, b)


def _check_sampling(stride, resolution):
    """Checks from_pca / from_prt's stride and resolution.

    Raises:
        ValueError: If both are given, stride is not a positive integer, or
            resolution is not a finite positive number.
    """
    if stride is not None and resolution is not None:
        raise ValueError('pass resolution or stride, not both (got '
                         f'resolution={resolution!r}, stride={stride!r})')
    if stride is not None and (isinstance(stride, bool) or
                               not float(stride).is_integer() or stride < 1):
        raise ValueError(f'stride must be a positive integer, not {stride!r}')
    if resolution is not None and not (np.isfinite(resolution) and
                                       resolution > 0):
        raise ValueError(
            f'resolution must be a positive number, not {resolution!r}')


def _extra_low_pressures(extra_low_p_bar, top_bar):
    """Returns the extra pressure nodes [bar] above a table's top, sorted.

    Raises:
        ValueError: If a value is not finite and positive, or one repeats.
    """
    extra = np.asarray(extra_low_p_bar, float).reshape(-1)
    if (not np.all(np.isfinite(extra)) or np.any(extra <= 0) or
            np.unique(extra).size != extra.size):
        raise ValueError('extra_low_p_bar must be finite, positive pressures '
                         f'[bar] without repeats, got {extra.tolist()}')
    return np.sort(extra[extra < top_bar])


def _interp_log10_lambda(arr, lam_from, lam_to):
    """Interpolates (..., n_from) -> (..., n_to) along wavelength.

    Interpolation is linear in log10 (floored at constants.TINY) against ln
    lambda, except next to a zero (a node at the floor), where it is linear
    in the value (prt.interp_log10_rows); outside lam_from's range the
    result is 0 (constants.TINY), as the pRT CIA reader does
    (prt.CIAFile), not the edge value held.
    """
    order = np.argsort(lam_from)
    flat = np.log10(
        np.maximum(arr.reshape(-1, lam_from.size)[:, order], constants.TINY))
    out = prt.interp_log10_rows(np.log(lam_to), np.log(lam_from[order]),
                                flat)
    return 10.0**out.reshape(arr.shape[:-1] + (lam_to.size,))


# A .dat wavelength grid within this fraction of a pixel (in ln lambda) of
# an exact ln-uniform grid is snapped onto it.
_SNAP_PIXEL_FRACTION = 0.01
# Wavelengths [m] above this are taken to be in other units (um, nm).
_MAX_PLAUSIBLE_LAMBDA_M = 1e-2
# Longest wavelength [m] taken without a note (beyond: maybe cm).
_FAR_IR_LAMBDA_M = 1e-4


def _check_cia_wavelengths(lam_cia, lam, cia_file):
    """Checks a CIA file's wavelengths against the table's.

    Args:
        lam_cia: The CIA file's wavelengths [m].
        lam: The table's wavelengths [m].
        cia_file: Its path (for messages).

    Raises:
        ValueError: If the CIA wavelengths look like they are not in metres,
            or none of the table's wavelengths is in their range.
    """
    lo, hi = float(np.min(lam_cia)), float(np.max(lam_cia))
    if hi > _MAX_PLAUSIBLE_LAMBDA_M or lo <= 0:
        raise ValueError(
            f'{cia_file}: CIA wavelengths run {lo:.4g}-{hi:.4g}: they must '
            'be in metres (are they in um?)')
    # A few ulp of slack for printed / rounded edges.
    outside = (lam < lo * (1 - 1e-9)) | (lam > hi * (1 + 1e-9))
    if outside.all():
        raise ValueError(
            f'{cia_file}: the CIA table ({lo * 1e6:.4g}-{hi * 1e6:.4g} um) '
            'does not overlap the cross-section tables '
            f'({lam[0] * 1e6:.4g}-{lam[-1] * 1e6:.4g} um)')
    if outside.any():
        _logger.warning(
            '%s covers %.4g-%.4g um; %.1f%% of the table\'s wavelengths '
            '(%.4g-%.4g um) are outside it and get no CIA', cia_file,
            lo * 1e6, hi * 1e6, 100 * outside.mean(), lam[0] * 1e6,
            lam[-1] * 1e6)


def prt_to_file(path,
                species,
                wl_range_um,
                chem_file,
                dtype=np.float32,
                verbose=True,
                overwrite=False,
                **kw):
    """Builds a table from pRT files straight into an HDF5 file.

    Like OpacityTable.from_prt, but each block goes to disk as it is
    made, so the table never has to fit in memory (e.g. R = 1e6 over a wide
    range). Read it, or a wavelength window of it, with OpacityTable.load.
    The file is built under a temporary name and renamed into place when
    complete, so a failed build leaves no partial file (and an existing
    file is replaced only by a complete one; links, permission bits and
    overwrite=False as OpacityTable.save).

    Args:
        path: Output file (.h5 or .hdf5).
        species: As for from_prt.
        wl_range_um: As for from_prt.
        chem_file: As for from_prt.
        dtype: dtype of the stored log10 kappa (float32: ~2e-6 dex at
            log10 kappa ~ -30).
        verbose: Show a progress bar.
        overwrite: Replace an existing file at path.
        **kw: from_prt's other arguments.

    Returns:
        path.

    Raises:
        ValueError: If path isn't .h5 / .hdf5, or dtype is not float32 /
            float64 (and as from_prt).
        FileExistsError: If path exists and overwrite is False.
    """
    if not _is_hdf5(path):
        raise ValueError(f'{path}: prt_to_file writes HDF5 (.h5 / .hdf5)')
    _check_output_path(path, overwrite)
    _check_table_dtype(dtype)
    build = _PRTBuild(species, wl_range_um, chem_file, verbose=verbose, **kw)
    meta = _encode_meta(_portable_table_meta(build.meta))
    with _replace_atomically(path, overwrite) as tmp:
        with h5py.File(tmp, 'w') as f:
            dataset = _create_h5_table(f, build.temperatures, build.pressures,
                                       build.lambdas, meta, dtype)
            for window, block in build.blocks(verbose):
                dataset[:, :, window] = block.astype(dtype)
    return path


def _same_values(a, b, rtol=1e-5):
    """Whether two grids have the same shape and values, to rtol (no atol).

    np.allclose's default atol (1e-8) is far too loose for grids in metres or
    pascals, so this compares relative differences only. rtol = 1e-5 allows
    for values printed with '%.5e' (5e-6).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=0.0)


def _same_wavelengths(a, b, max_pixel_fraction=1e-3):
    """Whether two wavelength grids agree to a small fraction of a pixel.

    Args:
        a: Wavelengths (any positive unit).
        b: Wavelengths, same unit.
        max_pixel_fraction: Largest allowed |ln a - ln b|, as a fraction of
            the mean d ln lambda of a.

    Returns:
        True if they have the same size and agree to that tolerance.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        return a.shape == b.shape and np.array_equal(a, b)
    step = abs(np.log(a[-1] / a[0])) / (a.size - 1)
    return bool(np.max(np.abs(np.log(a / b))) <= max_pixel_fraction * step)


def _check_output_path(path, overwrite):
    """Raises unless path has a table extension and may be written.

    np.savez_compressed would append '.npz' to any other name (so load(path)
    would then fail), so the extension is required.
    """
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    if suffix not in ('.h5', '.hdf5', '.npz'):
        raise ValueError(f'{path}: save an OpacityTable as .npz (compressed '
                         'NumPy) or .h5 / .hdf5 (windowed loads), not '
                         f'{suffix or "no extension"!r}')
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f'{path} exists; pass overwrite=True to '
                              'replace it')


def _check_table_dtype(dtype):
    """Raises unless dtype can store log10 kappa (float32 or float64)."""
    if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(
            f'dtype must be float32 or float64, not {np.dtype(dtype)} '
            '(float16 keeps log10 kappa to ~0.01 dex, integers truncate)')


def _is_hdf5(path):
    """Returns whether a path names an HDF5 table (.h5 / .hdf5)."""
    return str(path).lower().endswith(('.h5', '.hdf5'))


def _create_h5_table(f, temperatures, pressures, lambdas, meta_json, dtype):
    """Writes a table's grids and meta, and creates its log10 kappa dataset.

    The dataset is chunked along wavelength (whole (T, P) planes, up to
    4096 wavelengths per chunk) and compressed, so a wavelength window
    reads only its own chunks.

    Args:
        f: An h5py.File open for writing.
        temperatures: (nT,) [K].
        pressures: (nP,) [Pa].
        lambdas: (nw,) [m].
        meta_json: The table's meta, encoded by _encode_meta.
        dtype: dtype of log10 kappa.

    Returns:
        The (nT, nP, nw) log10_kappa dataset, to fill.
    """
    f.attrs['format'] = 'striker.OpacityTable'
    f.attrs['format_version'] = 1
    f.attrs['meta'] = meta_json
    f.create_dataset('temperatures', data=np.asarray(temperatures, float))
    f.create_dataset('pressures', data=np.asarray(pressures, float))
    f.create_dataset('lambdas', data=np.asarray(lambdas, float))
    shape = (np.size(temperatures), np.size(pressures), np.size(lambdas))
    return f.create_dataset('log10_kappa',
                            shape=shape,
                            dtype=dtype,
                            chunks=shape[:2] + (min(shape[2], 4096),),
                            compression='gzip',
                            compression_opts=4,
                            shuffle=True)


class _PRTBuild:
    """Plans a table built from pRT files and makes it block by block.

    Attributes:
        temperatures: (nT,) output temperatures [K].
        pressures: (nP,) output pressures [Pa].
        lambdas: (nw,) output wavelengths [m], ascending.
        shape: (nT, nP, nw).
        meta: The table's meta.
    """

    # pylint: disable-next=too-many-arguments,too-many-locals
    def __init__(self,  # size-limit-ok: one table build, in order
                 species,
                 wl_range_um,
                 chem_file,
                 *,
                 cia=('H2-H2', 'H2-He'),
                 resolution=None,
                 stride=None,
                 chem_names=None,
                 rayleigh=True,
                 extra_low_p_bar=(1e-9, 1e-8, 1e-7),
                 T_range=None,
                 input_data_path=None,
                 max_memory_gb=1.0,
                 verbose=True):
        """Opens the files and plans the grids; see OpacityTable.from_prt."""
        if isinstance(species, dict):
            line_paths = dict(species)
        else:
            line_paths = {
                name: prt.find_file(name, 'line_by_line', input_data_path)
                for name in species
            }
        if not line_paths:
            raise ValueError(
                'from_prt needs at least one line-by-line species: the table '
                "takes its wavelength and pressure grid from the species' "
                'files (a CIA-only table has no grid to build on)')
        if isinstance(cia, dict):
            cia_paths = dict(cia)
        else:
            cia_paths = {
                pair: prt.find_file(pair, 'cia', input_data_path)
                for pair in (cia or ())
            }
        self.lines = {
            name: prt.LineFile.open(p) for name, p in line_paths.items()
        }
        self.cias = {pair: prt.CIAFile.open(p) for pair, p in cia_paths.items()}
        self.chem_names = dict(chem_names or {})
        self.rayleigh = rayleigh

        # ---- Wavelengths: the first species' native points in the window,
        # every step-th (a constant resolution: the grid is ln-uniform).
        ref = next(iter(self.lines.values()))
        start, stop = ref.window(wl_range_um)
        _check_sampling(stride, resolution)
        if resolution is not None:
            step = max(1, int(round(ref.resolution / float(resolution))))
            if ref.resolution < float(resolution) / 1.5:
                _logger.warning(
                    'resolution=%g is above the files\' native R = %.4g: '
                    'using the native grid', resolution, ref.resolution)
        else:
            step = int(stride or 1)
        index = np.arange(start, stop, step)
        wn = ref.wavenumbers[index]
        if np.any(np.diff(wn) <= 0):
            # pRT files can repeat their last wavenumber: drop the repeat.
            if np.all(np.diff(wn)[:-1] > 0):
                index, wn = index[:-1], wn[:-1]
            else:
                raise ValueError(f'{ref.path}: repeated wavenumbers inside '
                                 'the window')
        self.index, self.step, self.wavenumbers = index, step, wn
        # Each other species' offset onto the same native points.
        self.offsets = {}
        for name, line in self.lines.items():
            offset = int(np.searchsorted(line.wavenumbers, wn[0],
                                         'left')) - (index[0])
            mine = index + offset
            if (mine[0] < 0 or mine[-1] >= line.wavenumbers.size or
                    not np.allclose(line.wavenumbers[mine], wn, rtol=1e-12)):
                raise ValueError(
                    f'{line.path}: its wavenumber grid differs from '
                    f"{ref.path}'s in the window (pRT line-by-line files "
                    'share one grid; is it another resolution?)')
            self.offsets[name] = offset
        self.lambdas = (1e-2 / wn)[::-1]

        # ---- (T, P) nodes: the first species', optionally trimmed in T,
        # plus extra pressures above the top.
        T = ref.temperatures[_t_range_nodes(ref.temperatures, T_range)]
        extra = _extra_low_pressures(extra_low_p_bar, ref.pressures_bar[0])
        self.temperatures = T
        self.pressures = np.concatenate([extra, ref.pressures_bar]) * 1e5
        self.shape = (T.size, self.pressures.size, wn.size)
        info = _logger.info if verbose else _logger.debug
        p_lo, p_hi = ref.pressures_bar[0], ref.pressures_bar[-1]
        for name, line in self.lines.items():
            t_lo, t_hi = line.temperatures[0], line.temperatures[-1]
            if T[0] < t_lo or T[-1] > t_hi:
                info(
                    '%s covers %g-%g K, narrower than the table\'s %g-%g K: '
                    'its cross sections are held at its edge values beyond',
                    name, t_lo, t_hi, T[0], T[-1])
            s_lo, s_hi = line.pressures_bar[0], line.pressures_bar[-1]
            if (p_lo < s_lo * (1 - 1e-9) or p_hi > s_hi * (1 + 1e-9)):
                info(
                    '%s covers %.3g-%.3g bar, narrower than the table\'s '
                    '%.3g-%.3g bar: its cross sections are held at its edge '
                    'values beyond', name, s_lo, s_hi, p_lo, p_hi)
        for pair, table in self.cias.items():
            c_lo, c_hi = table.wavenumbers[0], table.wavenumbers[-1]
            outside = (wn < c_lo) | (wn > c_hi)
            if outside.all():
                _logger.warning(
                    '%s (CIA %s) covers %.4g-%.4g um, outside the whole '
                    'table (%.4g-%.4g um): it adds nothing', table.path, pair,
                    1e4 / c_hi, 1e4 / c_lo, 1e4 / wn[-1], 1e4 / wn[0])
            elif outside.any():
                _logger.warning(
                    '%s (CIA %s) covers %.4g-%.4g um; %.1f%% of the table\'s '
                    'wavelengths (%.4g-%.4g um) are outside it and get no '
                    'CIA', table.path, pair, 1e4 / c_hi, 1e4 / c_lo,
                    100 * outside.mean(), 1e4 / wn[-1], 1e4 / wn[0])
            ct_lo, ct_hi = table.temperatures[0], table.temperatures[-1]
            if T[0] < ct_lo or T[-1] > ct_hi:
                info(
                    'CIA %s covers %g-%g K, narrower than the table\'s '
                    '%g-%g K: held at its edge values beyond', pair, ct_lo,
                    ct_hi, T[0], T[-1])

        # ---- Chemistry on the nodes, and each species' weight:
        # mixing ratio x number density x 1e-4 (cm^2 -> m^2).
        self.chem = _GriddedChem(chimera.Chem(chem_file), self.temperatures,
                                 self.pressures)
        # (nT, nP) [m^-3]
        self.n = self.pressures[None, :] / (constants.K_B *
                                            self.temperatures[:, None])
        self.weights = {
            name: self._mixing_ratio(name) * self.n * 1e-4
            for name in self.lines
        }
        self.cia_weights = {}
        for pair, table in self.cias.items():
            first, second = (self._mixing_ratio(p) for p in table.partners)
            # alpha [cm^-1] at 1 amagat each -> [m^-1] at n_1, n_2.
            self.cia_weights[pair] = (100.0 *
                                      (first * self.n / prt.LOSCHMIDT_M3) *
                                      (second * self.n / prt.LOSCHMIDT_M3))

        # ---- Block size, per wavelength: a species' read block (float32 on
        # disk -> float64: 12 bytes per value) and its log10 (8), and ~8
        # output-sized float64 temporaries (the running kappa, _on_nodes'
        # sum, corner, linear sum and result, the weighted product, CIA and
        # Rayleigh) plus a bool mask, in max_memory_gb.
        biggest = max(line.pressures_bar.size * line.temperatures.size
                      for line in self.lines.values())
        per_wavelength = (20 * biggest +
                          (8 * 8 + 1) * T.size * self.pressures.size)
        self.block = max(1, int(max_memory_gb * 1e9 // per_wavelength))

        self.meta = dict(source='prt',
                         species={
                             name: paths.portable_path(line.path)
                             for name, line in self.lines.items()
                         },
                         cia={
                             pair: paths.portable_path(table.path)
                             for pair, table in self.cias.items()
                         },
                         chem_file=paths.portable_path(chem_file),
                         wl_range_um=[float(w) for w in wl_range_um],
                         stride=step,
                         native_resolution=ref.resolution,
                         resolution=ref.resolution / step,
                         rayleigh=rayleigh,
                         extra_low_p_bar=extra.tolist())

    def _mixing_ratio(self, name):
        """Returns a species' (nT, nP) mixing ratio on the nodes."""
        key = self.chem_names.get(name, name)
        try:
            return 10.0**self.chem.log10(key)
        except KeyError as err:
            raise KeyError(
                f'{name!r} is not in the chemistry table; map it to a column '
                'with chem_names={...}') from err

    def _on_nodes(self, line, raw):
        """Interpolates raw (nP_s, nT_s, n) cross sections onto the nodes.

        log sigma is bilinear in (log P, T), held at the species' edges,
        except where a corner with weight is zero (at the floor): there sigma
        itself is bilinear, so the zero doesn't wipe out its neighbours. On
        its own nodes this picks the values without interpolating.

        Returns:
            (nT, nP, n) cross sections [cm^2].
        """
        ip, wp = interp.bracket_clamped(
            np.log10(line.pressures_bar),
            np.log10(self.pressures / constants.PA_PER_BAR))
        it, wt = interp.bracket_clamped(line.temperatures, self.temperatures)
        on_nodes = (np.all(np.isin(wp, (0.0, 1.0))) and
                    np.all(np.isin(wt, (0.0, 1.0))))
        if on_nodes:
            jp = ip + wp.astype(int)
            jt = it + wt.astype(int)
            return raw[jp][:, jt].transpose(1, 0, 2)
        raw = np.maximum(raw, constants.TINY)
        any_zero = bool(np.any(raw <= constants.TINY))
        logs = np.log10(raw)
        shape = (self.temperatures.size, self.pressures.size, raw.shape[-1])
        out = np.zeros(shape)
        lin = np.zeros(shape) if any_zero else None
        zero = np.zeros(shape, bool) if any_zero else None
        for dp, fp in ((0, 1.0 - wp), (1, wp)):
            for dt, ft in ((0, 1.0 - wt), (1, wt)):
                w = (ft[:, None] * fp[None, :])[:, :, None]
                corner = logs[ip + dp][:, it + dt].transpose(1, 0, 2)
                out += w * corner
                if any_zero:
                    zero |= (corner <= constants.LOG10_TINY + 1e-6) & (w > 0)
                    lin += w * raw[ip + dp][:, it + dt].transpose(1, 0, 2)
                del corner
        np.power(10.0, out, out=out)
        if any_zero:
            out[zero] = lin[zero]
        return out

    def blocks(self, verbose=True):
        """Makes the table a wavelength block at a time.

        Args:
            verbose: Show a progress bar.

        Yields:
            (window, log10_kappa): the block's slice of the output
            wavelength axis, and its (nT, nP, n) log10 kappa [1/m].
        """
        n = self.wavenumbers.size
        bar = tqdm.tqdm(total=n,
                        desc='pRT opacities',
                        unit='wavelength',
                        disable=not verbose)
        with bar:
            for a in range(0, n, self.block):
                b = min(n, a + self.block)
                yield self._block(a, b)
                bar.update(b - a)

    def _block(self, a, b):
        """Makes the block of native points index[a:b].

        Returns:
            (window, log10_kappa) as blocks yields, in ascending wavelength.
        """
        wn = self.wavenumbers[a:b]
        kappa = np.zeros(self.shape[:2] + (b - a,))
        for name, line in self.lines.items():
            first = self.index[a] + self.offsets[name]
            last = self.index[b - 1] + self.offsets[name]
            raw = line.read(first, last + 1, self.step)
            kappa += self._on_nodes(line, raw) * self.weights[name][:, :, None]
            del raw
        for pair, table in self.cias.items():
            alpha = 10.0**table.log10_alpha_on(self.temperatures, wn)
            kappa += alpha[:, None, :] * self.cia_weights[pair][:, :, None]
        if self.rayleigh:
            kappa += chimera.rayleigh_opacity(1e-2 / wn, self.pressures,
                                              self.temperatures, self.chem)
        np.maximum(kappa, constants.TINY, out=kappa)
        np.log10(kappa, out=kappa)
        n = self.wavenumbers.size
        # Wavenumber order a..b is wavelength order n-b..n-a, reversed.
        return slice(n - b, n - a), kappa[:, :, ::-1]
