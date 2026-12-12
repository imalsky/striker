"""Reading petitRADTRANS (pRT 3) opacity files, a window at a time.

pRT 3 keeps its opacities in HDF5 files under its input-data folder:

- line-by-line cross sections, ``*.xsec.petitRADTRANS.h5``: 'xsecarr' with axes
  (pressure, temperature, wavenumber) [cm^2 / molecule], the wavenumbers
  'bin_edges' [cm^-1, ascending], 'p' [bar], 't' [K], 'mol_mass' [amu] and
  'mol_name';
- collision-induced absorption, ``*.ciatable.petitRADTRANS.h5``: 'alpha' with
  axes (temperature, wavenumber) [cm^-1 amagat^-2], 'wavenumbers' [cm^-1],
  't' [K] and the two partners in 'mol_name'.

A line-by-line file covers 0.3-28 um at R = 1e6: several GB per species.
Nothing here reads a whole file. LineFile.read takes a wavelength window and
a stride (pRT's grids are uniform in ln wavelength, so a stride is a
constant resolution), and HDF5 reads only those points from disk; memory
scales with what is kept, not with the file.

OpacityTable.from_prt (in striker.opacity) builds a total-opacity table
from these readers; this module only reads.

Units: the readers return pRT's own units (above); opacity.py converts to
SI. CIA's alpha is the absorption coefficient at a density of 1 amagat of
each partner, so kappa = alpha (n_1 / L0) (n_2 / L0), with L0 the Loschmidt
number (as pRT's own Radtrans._interpolate_cia).
"""
import configparser
import dataclasses
import glob
import os

import h5py
import numpy as np

from striker.utils import checks
from striker.utils import constants
from striker.utils import interp

# Loschmidt number: the number density of an ideal gas at 0 C and 1 atm,
# i.e. one amagat [m^-3].
LOSCHMIDT_M3 = 2.6867811e25

CONFIG_FILE = os.path.join('~', '.petitradtrans',
                           'petitradtrans_config_file.ini')

_LINE_DIR = os.path.join('opacities', 'lines', 'line_by_line')
_CIA_DIR = os.path.join('opacities', 'continuum',
                        'collision_induced_absorptions')


def _open(path):
    """Opens an HDF5 file for reading, explaining a truncated download.

    Raises:
        OSError: If the file can't be opened; a truncated file (a download
            that stopped early, e.g. on a full disk) says so.
    """
    try:
        return h5py.File(path, 'r')
    except OSError as err:
        if 'truncated file' in str(err):
            size = os.path.getsize(path) / 1e9
            raise OSError(f'{path} is truncated ({size:.2f} GB on disk, '
                          'less than its header says): the download did '
                          'not finish; download it again') from err
        raise


# log10 values at or below this are zeros (floored at constants.TINY).
_FLOOR_LOG10 = constants.LOG10_TINY + 1e-6


def interp_log10_rows(x_new, x, log_rows, left=constants.LOG10_TINY,
                      right=constants.LOG10_TINY):
    """Interpolates rows of log10 values, zero-safely.

    Linear in log10 between nodes, except between two nodes either of which
    is zero (log10 at the floor, constants.LOG10_TINY): there it is linear in
    the value, so a zero next to a finite value gives a value that goes
    linearly to 0, not one that collapses to 0 at once (log-space
    interpolation of 0 and a gives 0 everywhere in between).

    Args:
        x_new: (n,) where to interpolate.
        x: (m,) ascending nodes.
        log_rows: (k, m) log10 values at the nodes.
        left, right: log10 values below / above the nodes.

    Returns:
        (k, n) log10 values.
    """
    x_new = np.asarray(x_new, float)
    out = np.empty((len(log_rows), x_new.size))
    for i, row in enumerate(log_rows):
        out[i] = np.interp(x_new, x, row, left=left, right=right)
        floor = row <= _FLOOR_LOG10
        if not floor.any():
            continue
        near = np.interp(x_new, x, floor.astype(float), left=0.0,
                         right=0.0) > 0
        if near.any():
            lin = np.interp(x_new[near], x, 10.0**row)
            out[i, near] = np.log10(np.maximum(lin, constants.TINY))
    return out


def blend_log10_zero_safe(a, b, weight):
    """(1 - w) a + w b of log10 values, linear in the value next to a zero.

    Args:
        a, b: log10 values (broadcastable).
        weight: Weight of b, broadcastable to them.

    Returns:
        The blend's log10: linear in log10, except where a (with weight < 1)
        or b (with weight > 0) is at the floor, where it is the log10 of the
        linear blend of the values.
    """
    out = (1.0 - weight) * a + weight * b
    zero = (((a <= _FLOOR_LOG10) & (weight < 1)) |
            ((b <= _FLOOR_LOG10) & (weight > 0)))
    if np.any(zero):
        lin = (1.0 - weight) * 10.0**a + weight * 10.0**b
        out = np.where(zero, np.log10(np.maximum(lin, constants.TINY)), out)
    return out


def _text(value):
    """Returns a pRT string dataset's first entry as str."""
    value = np.asarray(value).ravel()[0]
    return value.decode() if isinstance(value, bytes) else str(value)


# ------------------------------------------------------------ finding files
def read_config(config_file=None):
    """Reads pRT's configuration file.

    Args:
        config_file: Path of petitradtrans_config_file.ini (default:
            CONFIG_FILE, where pRT 3 writes it).

    Returns:
        (input_data_path, default_files): the input-data folder, and pRT's
        {key: file name} default files, keyed like
        'opacities/lines/line_by_line/h2o/1h2-16o' (lower case).

    Raises:
        FileNotFoundError: If there is no configuration file.
    """
    path = os.path.expanduser(config_file or CONFIG_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'no petitRADTRANS configuration at {path}: pass file paths, '
            'or input_data_path')
    parser = configparser.ConfigParser()
    parser.read(path)
    input_data = parser.get('Paths', 'prt_input_data_path', fallback=None)
    defaults = dict(
        parser['Default files']) if parser.has_section('Default files') else {}
    return input_data, defaults


def _pair_name(pair):
    """Returns a CIA pair in pRT's spelling, e.g. 'H2-He' -> 'H2--He'."""
    if '--' in pair:
        return pair
    first, second = pair.split('-', 1)
    return f'{first}--{second}'


def find_file(name,
              kind='line_by_line',
              input_data_path=None,
              config_file=None):
    """Finds a pRT opacity file by species (or CIA pair) name.

    The name is looked up in pRT's default files (from its configuration)
    and found under the input-data folder. A path to an existing file is
    returned as it is.

    Args:
        name: A file path, a species ('H2O', 'CO', 'Fe+'), or for
            kind='cia' a pair ('H2-H2', 'H2--He').
        kind: 'line_by_line' or 'cia'.
        input_data_path: pRT's input-data folder (default: from its
            configuration).
        config_file: pRT's configuration file (default: CONFIG_FILE).

    Returns:
        The file's path.

    Raises:
        FileNotFoundError: If no file is found; the message lists what is
            there.
        ValueError: If kind is not 'line_by_line' or 'cia'.
    """
    if os.path.isfile(name):
        return name
    if kind not in ('line_by_line', 'cia'):
        raise ValueError(f"kind must be 'line_by_line' or 'cia', not {kind!r}")
    try:
        configured, defaults = read_config(config_file)
    except FileNotFoundError:
        if input_data_path is None:
            raise
        configured, defaults = None, {}
    root = os.path.expanduser(input_data_path or configured or '')
    if kind == 'cia':
        label = _pair_name(name)
        subdir, suffix = _CIA_DIR, '.ciatable.petitRADTRANS.h5'
    else:
        # pRT writes ions with an underscore in folder names ('Fe_+').
        label = name.replace('+', '_+') if '_+' not in name else name
        subdir, suffix = _LINE_DIR, '.xsec.petitRADTRANS.h5'
    folder = os.path.join(root, subdir, label)
    # pRT's default file for this species (its configuration's keys are
    # the folders, in lower case), wherever it sits below the input data.
    # The default's own folder (its key, matched ignoring case) is searched
    # first: isotopologue folders can hold files with the same name.
    prefix = '/'.join([*subdir.split(os.sep), label]).lower() + '/'
    for key, file_name in defaults.items():
        if key.startswith(prefix):
            hits = sorted(glob.glob(os.path.join(root, '**', file_name),
                                    recursive=True))

            def rank(hit, key=key):
                rel = os.path.relpath(os.path.dirname(hit), root)
                rel = rel.replace(os.sep, '/').lower()
                return (rel != key.rstrip('/'),
                        not (rel + '/').startswith(key.rstrip('/') + '/'),
                        not (rel + '/').startswith(prefix), hit)

            if hits:
                return min(hits, key=rank)
    # Otherwise the only file of the right kind in the species' folder.
    hits = sorted(
        glob.glob(os.path.join(folder, '**', '*' + suffix), recursive=True))
    if len(hits) == 1:
        return hits[0]
    found = '\n  '.join(hits) if hits else '(none)'
    raise FileNotFoundError(
        f'no single pRT {kind} file for {label!r} under {root}; found:\n  '
        f'{found}\npass the file path instead')


# ------------------------------------------------------------ line by line
@dataclasses.dataclass(eq=False)
class LineFile:
    """A pRT line-by-line cross-section file, read a window at a time.

    Opening one reads only its small grids, not the cross sections.

    Attributes:
        path: The file.
        species: The species name in the file ('mol_name').
        mol_mass: Molecular mass [amu].
        pressures_bar: (nP,) pressures [bar], ascending.
        temperatures: (nT,) temperatures [K], ascending.
        wavenumbers: (nwn,) wavenumbers [cm^-1], ascending.
    """
    path: str
    species: str
    mol_mass: float
    pressures_bar: np.ndarray
    temperatures: np.ndarray
    wavenumbers: np.ndarray

    @classmethod
    def open(cls, path):
        """Reads a line-by-line file's grids.

        Args:
            path: A ``*.xsec.petitRADTRANS.h5`` file.

        Returns:
            A LineFile.

        Raises:
            ValueError: If the file isn't a pRT line-by-line table, its
                grids aren't finite and ascending, its wavenumbers aren't
                positive, or its temperature grid depends on pressure (not
                supported).
        """
        with _open(path) as f:
            missing = {'xsecarr', 'bin_edges', 'p', 't'} - set(f.keys())
            if missing:
                raise ValueError(f'{path}: not a pRT line-by-line table '
                                 f'(no {sorted(missing)})')
            grid_type = _text(f['temperature_grid_type'][(
            )]) if 'temperature_grid_type' in f else 'regular'
            if grid_type != 'regular':
                raise ValueError(
                    f'{path}: temperature_grid_type {grid_type!r}; only '
                    "'regular' (one temperature grid for all pressures) is "
                    'supported')
            table = cls(
                path=path,
                species=_text(f['mol_name'][()]) if 'mol_name' in f else '',
                mol_mass=float(np.ravel(f['mol_mass'][()])[0])
                if 'mol_mass' in f else float('nan'),
                pressures_bar=np.asarray(f['p'][()], float),
                temperatures=np.asarray(f['t'][()], float),
                wavenumbers=np.asarray(f['bin_edges'][()], float))
            shape = f['xsecarr'].shape
        expected = (table.pressures_bar.size, table.temperatures.size,
                    table.wavenumbers.size)
        if shape != expected:
            raise ValueError(f'{path}: xsecarr has shape {shape}, the grids '
                             f'(nP, nT, nwn) = {expected}')
        # The last wavenumber edge may repeat (see OpacityTable.from_prt).
        for name, strict in (('pressures_bar', True), ('temperatures', True),
                             ('wavenumbers', False)):
            checks.check_ascending(f'{path}: {name}',
                                   getattr(table, name),
                                   strict=strict)
        if table.wavenumbers[0] <= 0:
            raise ValueError(
                f'{path}: wavenumbers start at {table.wavenumbers[0]:g} '
                'cm^-1; they must be positive (wavelength = 1e4 / wavenumber)')
        return table

    @property
    def resolution(self):
        """Median wavenumber / spacing of the native grid."""
        wn = self.wavenumbers
        return float(np.median(wn[1:] / np.diff(wn)))

    def window(self, wl_range_um):
        """Returns the index range of a wavelength window.

        Args:
            wl_range_um: (lo, hi) wavelengths [um].

        Returns:
            (start, stop): wavenumbers[start:stop] lie in the window.

        Raises:
            ValueError: If the window is not two positive, finite numbers,
                or no wavenumber lies in it.
        """
        try:
            lo, hi = sorted(float(w) for w in wl_range_um)
        except (TypeError, ValueError):
            raise ValueError(f'wl_range_um must be (lo, hi) [um], not '
                             f'{wl_range_um!r}') from None
        if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0):
            raise ValueError(f'wl_range_um must be two positive, finite '
                             f'wavelengths [um], not {wl_range_um!r}')
        start = int(np.searchsorted(self.wavenumbers, 1e4 / hi, 'left'))
        stop = int(np.searchsorted(self.wavenumbers, 1e4 / lo, 'right'))
        if stop <= start:
            wl = 1e4 / self.wavenumbers[[-1, 0]]
            raise ValueError(f'{wl_range_um} um is outside {self.path} '
                             f'({wl[0]:.4g}-{wl[1]:.4g} um)')
        return start, stop

    def read(self, start, stop, step=1):
        """Reads cross sections at wavenumbers[start:stop:step].

        Only those points are read from disk (an HDF5 strided selection).

        Args:
            start: First wavenumber index.
            stop: End wavenumber index (exclusive).
            step: Stride.

        Returns:
            (nP, nT, n) cross sections [cm^2 / molecule], float64.
        """
        with _open(self.path) as f:
            return np.asarray(f['xsecarr'][:, :, start:stop:step],
                              dtype=np.float64)


# ------------------------------------------------------------ CIA
@dataclasses.dataclass(eq=False)
class CIAFile:
    """A pRT collision-induced absorption table (small: read whole).

    Attributes:
        path: The file.
        partners: The two colliding species, e.g. ('H2', 'He').
        temperatures: (nT,) temperatures [K], ascending.
        wavenumbers: (nwn,) wavenumbers [cm^-1], ascending.
        alpha: (nT, nwn) absorption at 1 amagat of each partner
            [cm^-1 amagat^-2].
    """
    path: str
    partners: tuple
    temperatures: np.ndarray
    wavenumbers: np.ndarray
    alpha: np.ndarray

    @classmethod
    def open(cls, path):
        """Reads a CIA file.

        Args:
            path: A ``*.ciatable.petitRADTRANS.h5`` file.

        Returns:
            A CIAFile.

        Raises:
            ValueError: If the file isn't a pRT CIA table, or its
                temperatures or wavenumbers are not monotonic (descending
                wavenumbers are flipped).
        """
        with _open(path) as f:
            missing = {'alpha', 'wavenumbers', 't', 'mol_name'} - set(f.keys())
            if missing:
                raise ValueError(
                    f'{path}: not a pRT CIA table (no {sorted(missing)})')
            names = [
                n.decode() if isinstance(n, bytes) else str(n)
                for n in np.ravel(f['mol_name'][()])
            ]
            table = cls(path=path,
                        partners=tuple(names),
                        temperatures=np.asarray(f['t'][()], float),
                        wavenumbers=np.asarray(f['wavenumbers'][()], float),
                        alpha=np.asarray(f['alpha'][()], float))
        checks.check_ascending(f'{path}: CIA temperatures', table.temperatures)
        if table.wavenumbers.size > 1 and table.wavenumbers[
                0] > table.wavenumbers[-1]:
            # Stored long-wavelength first: flip to ascending wavenumber.
            table = dataclasses.replace(table,
                                        wavenumbers=table.wavenumbers[::-1],
                                        alpha=table.alpha[:, ::-1])
        checks.check_ascending(f'{path}: CIA wavenumbers', table.wavenumbers)
        if len(table.partners) != 2:
            raise ValueError(f'{path}: expected two partners in mol_name, '
                             f'found {table.partners}')
        if table.alpha.shape != (table.temperatures.size,
                                 table.wavenumbers.size):
            raise ValueError(f'{path}: alpha has shape {table.alpha.shape}; '
                             'expected (temperature, wavenumber)')
        return table

    def log10_alpha_on(self, temperatures, wavenumbers):
        """Interpolates log10 alpha onto new temperatures and wavenumbers.

        Linear in log10 alpha against T (held at the table's edges) and
        wavenumber, except next to a zero node, where it is linear in alpha
        (interp_log10_rows); zero (log10 = -300) outside the table's
        wavenumbers.

        Args:
            temperatures: (nT_out,) temperatures [K].
            wavenumbers: (n,) wavenumbers [cm^-1], ascending.

        Returns:
            (nT_out, n) log10 alpha [cm^-1 amagat^-2].
        """
        log_alpha = np.log10(np.maximum(self.alpha, constants.TINY))
        on_wn = interp_log10_rows(wavenumbers, self.wavenumbers,
                                  log_alpha)  # (nT, n)
        index, weight = interp.bracket_clamped(self.temperatures, temperatures)
        return blend_log10_zero_safe(on_wn[index], on_wn[index + 1],
                                     weight[:, None])
