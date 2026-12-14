# size-limit-ok: the three CHIMERA file readers (Opac, Chem, CIA), 11 lines
# over the limit.
"""Readers for the files that make up the total atmospheric opacity.

Species cross-section tables (Opac), chemistry tables (Chem) and
collision-induced absorption tables (CIA), plus Rayleigh scattering
(rayleigh_opacity). The reads are slow and hold everything in memory; see
totalopac_log10.c for the original C implementation. opacity.OpacityTable
combines these into one total-opacity table.

Species names follow the chemistry table's convention: molecules have their
elements in alphabetical order, with a 1 added for an element that appears
just once (e.g. CO2 -> C1O2; see CHEM_KEY_OVERRIDES).
"""

import os

import numpy as np

from striker.utils import checks
from striker.utils import constants
from striker.utils import interp


class Opac:
    """A single-species opacity table.

    Holds the cross section kappa(temperature, pressure, wavelength) [m^2].

    File layout (verified against opacH2O.dat, see readopactable.c FORMAT=2)::

        line 1: NTEMP temperature values
        line 2: NPRESSURE pressure values
        per wavelength: 1 line with the lambda value, then NPRESSURE lines
        each holding (1 unused value, NTEMP kappa values)

    The file is read with pandas' C-engine text tokenizer rather than a
    per-line next(f)/split()/np.array() loop: pandas.read_csv(sep=r'\\s+')
    parses whitespace-delimited floats directly in C, without materializing
    one Python string/array per line. The file's per-line width isn't
    uniform (wavelength-header lines hold 1 token, pressure-data lines hold
    1+ntemp), so rows are read with a fixed column count of 1+ntemp and
    short header lines come back NaN-padded; only column 0 of those rows is
    ever used, so the padding is harmless. Only the first nlambda blocks are
    read (a file may hold more wavelengths than nlambda asks for).

    The temperature, pressure and wavelength axes are sorted ascending (with
    the cross sections) if the file has them in another order, so they pair
    with Chem's ascending abundance grids and opacity.OpacityTable's
    ascending wavelengths.

    Attributes:
        lambdas: (nlambda,) wavelengths, as in the file (sorted ascending).
        sigma: (ntemp, npressure, nlambda) raw cross section [m^2]; only set
            when chem_abundance is None (otherwise only opac is kept, to
            save memory).
        opac: (ntemp, npressure, nlambda) number-density-weighted absorption
            coefficient [1/m]; only set when chem_abundance is given.
        temperatures: (ntemp,) temperature grid [K], ascending.
        pressures: (npressure,) pressure grid, ascending.
        pressures_log10: (npressure,) log10 of pressures.
    """

    def __init__(self, filepath, nlambda, chem_abundance=None):
        """Reads a species opacity table.

        Args:
            filepath: Path of the opac<species>.dat file.
            nlambda: Number of wavelength blocks to read.
            chem_abundance: This species' (pressure, temperature) abundance
                grid from Chem.abundance, ascending along both axes (as the
                sorted grids here).
                Optional: when omitted (None), self.opac is left unset and
                only the raw, un-number-density-weighted cross section
                (self.sigma [m^2], genuinely a pure function of (T, P,
                wavelength)) is populated. That is for disequilibrium
                species, whose actual abundance isn't a function of local
                (T, P) alone, so it can't be baked in at this stage.

        Raises:
            ValueError: If the file is empty or compressed, has fewer rows
                than nlambda blocks need, repeats a temperature, pressure or
                wavelength, or holds a negative cross section.
        """
        checks.check_positive_int('nlambda', nlambda)
        check_text_file(filepath)
        with open(filepath, encoding='utf-8') as f:
            temperatures = np.array(next(f, '').split(), dtype=float)
            pressures = np.array(next(f, '').split(), dtype=float)
        if not temperatures.size or not pressures.size:
            raise ValueError(f'{filepath}: no temperature / pressure header '
                             'lines (an empty or truncated table?)')
        ntemp, npressure = len(temperatures), len(pressures)

        ncols = 1 + ntemp
        rows_per_block = 1 + npressure
        needed_rows = nlambda * rows_per_block
        # pandas is an optional dependency, only needed to read raw tables
        # (pip install striker[tables]).
        import pandas as pd  # pylint: disable=import-outside-toplevel
        values = pd.read_csv(
            filepath,
            sep=r'\s+',
            header=None,
            engine='c',
            names=range(ncols),
            skiprows=2,
            nrows=needed_rows,
        ).to_numpy()
        if values.shape[0] < needed_rows:
            raise ValueError(
                f'{filepath}: expected at least {needed_rows} lines for '
                f'{nlambda} wavelengths ({ntemp} temps x {npressure} '
                f'pressures), found {values.shape[0]}')
        blocks = values.reshape(nlambda, rows_per_block, ncols)

        self.lambdas = blocks[:, 0, 0].copy()
        # rows[:, :, 0] is the unused per-row value; rows[:, :, 1:] are the
        # ntemp kappa values, one row per pressure (these rows are always
        # full-width, so unlike the header column above they carry no NaNs)
        rows = blocks[:, 1:, :]
        # (ntemp, npressure, nlambda)
        opac = np.transpose(rows[:, :, 1:], (2, 1, 0))
        it, ip = _ascending_order(temperatures, filepath, 'temperatures'), \
            _ascending_order(pressures, filepath, 'pressures')
        if it is not None:
            temperatures, opac = temperatures[it], opac[it]
        if ip is not None:
            pressures, opac = pressures[ip], opac[:, ip]
        il = _ascending_order(self.lambdas, filepath, 'wavelengths')
        if il is not None:
            self.lambdas, opac = self.lambdas[il], opac[:, :, il]
        del values, blocks, rows
        if np.any(opac < 0):
            raise ValueError(
                f'{filepath}: {int(np.sum(opac < 0))} negative cross '
                f'section(s) (down to {np.min(opac):.3g} m^2): a cross '
                'section must be >= 0')

        if chem_abundance is not None:
            # cross section -> number-density-weighted absorption coefficient
            weight = (chem_abundance * pressures[:, None] /
                      (constants.K_B * temperatures[None, :])).T
            self.opac = opac * weight[:, :, None]
        else:
            # Raw cross section [m^2], (ntemp, npressure, nlambda); a copy,
            # so the NaN-padded text block is freed.
            self.sigma = np.ascontiguousarray(opac)

        self.temperatures = temperatures
        self.pressures = pressures
        self.pressures_log10 = np.log10(pressures)


def _ascending_order(grid, path, what):
    """Returns the sort order of a grid, or None if it is already ascending.

    Raises:
        ValueError: If the grid has a non-finite value or repeats a value.
    """
    grid = np.asarray(grid)
    if not np.all(np.isfinite(grid)):
        raise ValueError(f'{path}: {what} must be finite, got '
                         f'{int(np.sum(~np.isfinite(grid)))} NaN or inf')
    if np.all(np.diff(grid) > 0):
        return None
    order = np.argsort(grid, kind='stable')
    if np.any(np.diff(grid[order]) == 0):
        raise ValueError(f'{path}: repeated {what} in the grid')
    return order


def _check_ascending(grid, what):
    """Raises ValueError unless a grid is finite and strictly ascending."""
    grid = np.asarray(grid, float)
    if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f'{what} must be finite and strictly ascending '
                         f'(sort them, and the matching table axis), got '
                         f'{grid[:6].tolist()}')


class Chem:
    """A chemistry (equilibrium abundance) table.

    Read with pandas, since the files aren't big and this way the shape
    doesn't need to be known at read time.

    Attributes:
        pressures: Sorted unique pressures of the table (the '#P(bar)'
            column).
        temperatures: Sorted unique temperatures of the table (the 'T(k)'
            column).
        abundance: {species: (pressure, temperature) abundance grid},
            ascending along both axes.
    """

    def __init__(self, filepath):
        """Reads a chemistry table.

        Args:
            filepath: Whitespace-separated table with columns 'T(k)',
                '#P(bar)', 'mu' and one column per species, one row per
                point of a full (T, P) grid.

        Values may use Fortran 'D' exponents (1.0D-05). Abundances are
        checked (0 <= x <= 1) when a species is used
        (chem_abundance_for_species), not here: a file can carry other
        columns.

        Raises:
            ValueError: If the file is empty or compressed, lacks the 'T(k)'
                / '#P(bar)' columns (matched ignoring case; a comment line
                above the header hides them), holds values that are not
                numbers, or its (T, P) points are not a full grid.
        """
        check_text_file(filepath)
        # pandas is an optional dependency, only needed to read raw tables
        # (pip install striker[tables]).
        import pandas as pd  # pylint: disable=import-outside-toplevel
        try:
            chem_df = pd.read_csv(filepath, sep=r'\s+')
        except pd.errors.EmptyDataError:
            raise ValueError(f'{filepath}: empty chemistry table') from None
        chem_df = chem_df.rename(columns=_chem_column_names(
            chem_df.columns, filepath))
        for col in chem_df.columns:
            if not pd.api.types.is_numeric_dtype(chem_df[col]):
                try:
                    chem_df[col] = chem_df[col].astype(str).str.replace(
                        '[dD]', 'E', regex=True).astype(float)
                except (ValueError, TypeError, AttributeError):
                    raise ValueError(
                        f'{filepath}: column {col!r} holds values that are '
                        'not numbers') from None
        chem_df = chem_df.dropna()
        if chem_df.empty:
            raise ValueError(f'{filepath}: no data rows in the chemistry '
                             'table')
        cols = chem_df.columns
        non_species_cols = ['T(k)', '#P(bar)', 'mu']

        # In file order (a set's order would change between runs).
        species_list = [c for c in cols if c not in non_species_cols]

        self.pressures = np.sort(chem_df['#P(bar)'].unique())
        self.temperatures = np.sort(chem_df['T(k)'].unique())

        n = self.pressures.size * self.temperatures.size
        if len(chem_df) != n:
            raise ValueError(
                f'{filepath}: {len(chem_df)} rows, but a full grid of its '
                f'{self.pressures.size} pressures x '
                f'{self.temperatures.size} temperatures needs {n} (missing '
                'or repeated (T, P) points)')
        self.abundance = {}
        for species in species_list:
            grid = chem_df.pivot(index='#P(bar)',
                                 columns='T(k)',
                                 values=species)
            self.abundance[species] = grid.sort_index(axis=0).sort_index(
                axis=1).values
            if np.isnan(self.abundance[species]).any():
                raise ValueError(f'{filepath}: the (T, P) grid is not '
                                 f'rectangular ({species} has gaps)')
        self.path = filepath
        self.ranges = abundance_ranges(self.abundance)


def _chem_column_names(columns, filepath):
    """Maps a chemistry table's T / P column names to 'T(k)' / '#P(bar)'.

    Raises:
        ValueError: If either column is missing.
    """
    want = {'t(k)': 'T(k)', '#p(bar)': '#P(bar)', 'p(bar)': '#P(bar)'}
    names = {c: want[c.lower()] for c in columns if c.lower() in want}
    if sorted(set(names.values())) != ['#P(bar)', 'T(k)']:
        raise ValueError(
            f"{filepath}: the header line must name 'T(k)' and '#P(bar)' "
            f'(the C code\'s chemistry format); found {list(columns)[:8]} '
            '(is there a comment line above the header?)')
    return names


def abundance_ranges(abundance):
    """{species: (min, max)} of a Chem-like abundance dict (for checks)."""
    return {k: (float(np.min(v)), float(np.max(v)))
            for k, v in abundance.items()}


def check_text_file(path):
    """Raises ValueError for an empty or compressed (gzip, bz2, xz, zip)
    text table, which would otherwise fail deep in the parser."""
    with open(path, 'rb') as f:
        head = f.read(6)
    if not head.strip():
        raise ValueError(f'{path}: the file is empty')
    for magic, kind in ((b'\x1f\x8b', 'gzip'), (b'BZh', 'bzip2'),
                        (b'\xfd7zXZ', 'xz'), (b'PK\x03\x04', 'zip')):
        if head.startswith(magic):
            raise ValueError(f'{path} is {kind}-compressed: decompress it '
                             'first')


# Fixed column order in opacCIA_lowres_lotemp_v3.dat (verified against
# totalopac.c's fscanf order). Species names use the same chem.abundance-key
# convention as CIA's `cia_pairs` argument (e.g. CH4 -> 'C1H4', CO2 ->
# 'C1O2'; see CHEM_KEY_OVERRIDES). Pairs are looked up by frozenset, so a
# pair matches regardless of which order its two species are written in.
CIA_FILE_COLUMNS = [
    ('H2', 'H2'),
    ('H2', 'He'),
    ('H2', 'H'),
    ('H2', 'C1H4'),
    ('C1H4', 'Ar'),
    ('C1H4', 'C1H4'),
    ('C1O2', 'C1O2'),
    ('He', 'H'),
    ('N2', 'C1H4'),
    ('N2', 'H2'),
    ('N2', 'N2'),
    ('O2', 'C1O2'),
    ('O2', 'N2'),
    ('O2', 'O2'),
]

# Older 8-pair CIA files (e.g. the R=1e6 opacCIA_hires.dat), in
# totalopac_log10.c's fscanf order: lambda, H-e- ('Hel'), He-H, CH4-CH4,
# H2-He, H2-CH4, H2-H, H2-H2, CO2-CO2.
CIA_FILE_COLUMNS_8 = [
    ('H', 'e-'),
    ('He', 'H'),
    ('C1H4', 'C1H4'),
    ('H2', 'He'),
    ('H2', 'C1H4'),
    ('H2', 'H'),
    ('H2', 'H2'),
    ('C1O2', 'C1O2'),
]
CIA_LAYOUTS = {
    len(CIA_FILE_COLUMNS): CIA_FILE_COLUMNS,
    len(CIA_FILE_COLUMNS_8): CIA_FILE_COLUMNS_8
}


class CIA:
    """A collision-induced-absorption opacity table.

    Holds pairwise-species cross sections indexed by (temperature,
    wavelength). The raw table has no pressure dependence -- pressure enters
    later, via number density, when combining into the total opacity (see
    the CIA-combination loop in totalopac.c's TotalOpac()).

    File layout (verified against opacCIA_lowres_lotemp_v3.dat, see
    totalopac.c -- note totalopac_log10.c's reader is for the older 8-pair
    CIA layout, CIA_FILE_COLUMNS_8)::

        line 1: NTEMP temperature values (header, unused)
        per temperature block: 1 line with the temperature value, then
        one line per wavelength of (lambda, pairwise-species cross
        sections -- see CIA_FILE_COLUMNS above for this dataset's 14
        pairs and their fixed column order)

    Pair-to-column lookup is name-based (via the layout's pair list), not
    position-based: the order of `cia_pairs` doesn't need to match the
    file's physical column layout, and adding or reordering pairs can't
    silently assign a pair to the wrong column.

    The file is read with pandas' C-engine text tokenizer rather than a
    per-line next(f) loop, for the same reason as Opac's reader (short
    temperature-header lines come back NaN-padded; only column 0 of those
    rows is used). Since the per-row species count isn't known ahead of
    time, it's measured from the first data line before the bulk parse.
    Blank lines are skipped. Temperature blocks are sorted ascending if the
    file has them in another order.

    Attributes:
        temperatures: (ntemp,) temperature of each block [K].
        lambdas: (nlambda,) the file's own wavelength grid.
        opac_temp: (ntemp, nlambda, n_species) raw pair cross sections.
        opac: (ntemp, npres, nlambda) absorption coefficient of the
            requested pairs, weighted by both species' number densities.
    """

    # size-limit-ok: parses one CIA file in order (156 lines upstream)
    def __init__(self,
                 filepath,
                 pressures,
                 nlambda,
                 ntemp,
                 npres,
                 chem,
                 cia_pairs,
                 columns=None,
                 temperatures=None):
        """Reads a CIA table and combines the requested pairs.

        Args:
            filepath: Path of the CIA table.
            pressures: (npres,) pressures at which to evaluate the number
                densities, matching chem's pressure axis (ascending).
            nlambda: Wavelengths per temperature block; None means infer it
                from the file (the CIA file may be on a different wavelength
                grid than the species tables -- self.lambdas holds its own
                grid).
            ntemp: Number of temperature blocks to read.
            npres: Number of pressures in the output table.
            chem: A Chem (or anything with the same .abundance interface).
            cia_pairs: Pairs as 'A-B' strings, with chem's species names.
            columns: The file's pair order; None means pick it by the file's
                column count (CIA_LAYOUTS: the 14-pair
                opacCIA_lowres_lotemp_v3.dat layout, or the older 8-pair
                layout).
            temperatures: Optional (ntemp,) ascending temperatures [K] to
                select: every block in the file is read, and the blocks at
                these temperatures (to a relative 1e-5) are kept, so a file
                with extra temperature blocks can be used. ntemp is then
                ignored.

        Raises:
            ValueError: If the file is empty or compressed, the column count
                matches no known layout, the file is too short or its line
                count is not a whole number of blocks (truncated), a block's
                temperature differs from the header's, a requested
                temperature has no block, a pair isn't one of the file's
                columns, or pressures is not ascending.
            KeyError: If a pair's species is not in chem.
        """
        cia_pairs = check_cia_pairs(cia_pairs)
        _check_ascending(pressures, 'CIA pressures')
        if npres != len(pressures):
            raise ValueError(f'npres={npres} but {len(pressures)} pressures '
                             'were given')
        check_text_file(filepath)
        with open(filepath, encoding='utf-8') as f:
            header_temps = f.readline().split()
            # The first non-blank line is the first block's temperature, the
            # next its first data line.
            nonblank = (line for line in f if line.strip())
            next(nonblank, None)
            first_data_line = next(nonblank, None)
            if first_data_line is None:
                raise ValueError(f'{filepath}: no CIA data after the header')
            if nlambda is None:
                n_rows = 2 + sum(1 for _ in nonblank)
        # Drop the leading lambda value.
        n_species = len(first_data_line.split()) - 1
        if columns is None:
            if n_species not in CIA_LAYOUTS:
                raise ValueError(
                    f'{filepath}: {n_species} CIA columns; known layouts have '
                    f'{sorted(CIA_LAYOUTS)} -- pass columns= explicitly')
            columns = CIA_LAYOUTS[n_species]
        column_index = {frozenset(pair): i for i, pair in enumerate(columns)}
        if temperatures is not None:
            ntemp = len(header_temps)
        if nlambda is None:
            if not header_temps or n_rows % len(header_temps):
                raise ValueError(
                    f'{filepath}: {n_rows} data lines is not a whole number '
                    f'of blocks for its {len(header_temps)} temperatures '
                    '(is the file truncated?)')
            nlambda = n_rows // len(header_temps) - 1

        ncols = 1 + n_species
        rows_per_block = 1 + nlambda
        needed_rows = ntemp * rows_per_block
        # pandas is an optional dependency, only needed to read raw tables
        # (pip install striker[tables]).
        import pandas as pd  # pylint: disable=import-outside-toplevel
        values = pd.read_csv(
            filepath,
            sep=r'\s+',
            header=None,
            engine='c',
            names=range(ncols),
            skiprows=1,
            nrows=needed_rows,
        ).to_numpy()
        if values.shape[0] < needed_rows:
            raise ValueError(
                f'{filepath}: expected at least {needed_rows} lines for '
                f'{ntemp} temperatures x {nlambda} wavelengths x '
                f'{n_species} species, found {values.shape[0]}')
        blocks = values.reshape(ntemp, rows_per_block, ncols)

        block_temps = blocks[:, 0, 0]
        header = np.array(header_temps[:ntemp], float)
        if (header.size == block_temps.size and
                not np.allclose(block_temps, header, rtol=1e-5, atol=0)):
            raise ValueError(
                f"{filepath}: the blocks' temperatures {block_temps[:6]} "
                f'differ from the header line\'s {header[:6]} (a truncated '
                'or misaligned file?)')
        # rows[:, :, 0] is each row's leading lambda value (unused here);
        # rows[:, :, 1:] are the per-species cross sections (full-width
        # data rows, so no NaNs here)
        rows = blocks[:, 1:, :]
        self.lambdas = rows[0, :, 0].copy()
        opac_temp = rows[:, :, 1:]  # (ntemp, nlambda, n_species)
        it = _ascending_order(block_temps, filepath, 'temperatures')
        if it is not None:
            block_temps, opac_temp = block_temps[it], opac_temp[it]
        il = _ascending_order(self.lambdas, filepath, 'wavelengths')
        if il is not None:
            self.lambdas, opac_temp = self.lambdas[il], opac_temp[:, il]
        if temperatures is not None:
            want = np.asarray(temperatures, float)
            pick = [np.flatnonzero(np.isclose(block_temps, t, rtol=1e-5,
                                              atol=0)) for t in want]
            missing = [t for t, k in zip(want, pick) if not k.size]
            if missing:
                raise ValueError(
                    f'{filepath}: no CIA block at {missing[:6]} K (it has '
                    f'{block_temps.tolist()[:12]} K)')
            _check_ascending(want, 'CIA temperatures')
            sel = np.array([k[0] for k in pick])
            block_temps, opac_temp = block_temps[sel], opac_temp[sel]
            ntemp = sel.size
        self.temperatures = block_temps.copy()
        self.opac_temp = np.ascontiguousarray(opac_temp)
        del values, blocks, rows, opac_temp

        # Now go through the CIA pairs. Each pair's CIA cross section is
        # weighted by both species' number densities (abundance * P / (kB*T)),
        # following the per-pair loop in totalopac.c's TotalOpac().
        self.opac = np.zeros((ntemp, npres, nlambda))
        # The tolerances of OpacityTable.from_dat's chemistry-grid match.
        for axis, given, rtol in (('pressures', pressures, 1e-4),
                                  ('temperatures', self.temperatures, 1e-5)):
            nodes = getattr(chem, axis, None)
            if nodes is not None and not (
                    np.shape(nodes) == np.shape(given) and
                    np.allclose(nodes, given, rtol=rtol, atol=0.0)):
                raise ValueError(
                    f'CIA {axis} {np.asarray(given)[:6].tolist()} differ '
                    f"from the chemistry table's "
                    f'{np.asarray(nodes)[:6].tolist()}: the abundances would '
                    'be applied at the wrong nodes')
        for cia_pair in cia_pairs:
            species1, species2 = cia_pair.split('-')
            key = frozenset((species1, species2))
            if key not in column_index:
                available = sorted('-'.join(pair) for pair in columns)
                raise ValueError(
                    f"CIA pair {cia_pair!r} isn't one of this CIA file's "
                    f'columns: {available}')
            i = column_index[key]
            # (pressure, temperature) number-density grids
            x1, x2 = (_cia_partner(chem, sp, cia_pair)
                      for sp in (species1, species2))
            if x1.shape != (npres, ntemp) or x2.shape != x1.shape:
                raise ValueError(
                    f'CIA pair {cia_pair!r}: the abundances have shape '
                    f'{x1.shape}, but the pressures and temperatures given '
                    f'make ({npres}, {ntemp}); chem must be on the same '
                    'ascending (pressure, temperature) nodes')
            n1 = x1 * pressures[:, None] / (constants.K_B *
                                            self.temperatures[None, :])
            n2 = x2 * pressures[:, None] / (constants.K_B *
                                            self.temperatures[None, :])
            pair_density = (n1 * n2).T  # -> (temperature, pressure)
            pair_opac = self.opac_temp[:, :, i]  # (temperature, wavelength)
            self.opac += pair_density[:, :, None] * pair_opac[:, None, :]


def check_cia_pairs(cia_pairs):
    """Raises ValueError unless cia_pairs is a sequence of 'A-B' strings.

    One string would be read as its characters.

    Args:
        cia_pairs: The pairs, e.g. ('H2-H2', 'H2-He'); any iterable.

    Returns:
        The pairs as a list.

    Raises:
        ValueError: If it is a single string, or a pair is not 'A-B'.
    """
    if isinstance(cia_pairs, (str, bytes)):
        raise ValueError(
            'cia_pairs must be a list of pairs such as '
            f"['H2-H2', 'H2-He'], not the one string {cia_pairs!r}: wrap it "
            'in a list')
    cia_pairs = list(cia_pairs)
    for pair in cia_pairs:
        if not isinstance(pair, str) or pair.count('-') != 1:
            raise ValueError(
                f"each CIA pair must be a string 'A-B' (e.g. 'H2-He'), not "
                f'{pair!r}')
    return cia_pairs


def _cia_partner(chem, species, pair):
    """A CIA partner's checked (pressure, temperature) abundance grid.

    Raises:
        KeyError: If the species is not in chem (naming the pair).
    """
    if species not in chem.abundance:
        raise KeyError(
            f'CIA pair {pair!r}: {species!r} is not in the chemistry table '
            f'(it has {sorted(chem.abundance)}); drop the pair from '
            'cia_pairs or add the column')
    return check_abundance(species, chem.abundance[species], chem)


# Rayleigh scattering polarizabilities [m^3] (CRC Handbook, via
# totalopac_log10.c's Rayleigh block, "/* Rayleigh scattering */").
# sigma(lambda) = (8*pi/3) * alpha^2 * (2*pi/lambda)^4 is a closed-form
# function of wavelength alone (no T/P dependence, no lookup table needed) --
# only each species' number density, entering through chem.abundance, varies
# with (T, P). Keys follow chem.abundance's naming convention (see
# CHEM_KEY_OVERRIDES below). Species absent from a given chem table (e.g. O3
# -- missing from every chem table this project has, matching the C
# reference's own comment in this block: "I do not have O2 or O3 anymore?")
# are skipped in rayleigh_opacity rather than raising, since not every
# chemistry table tracks every Rayleigh-contributing species.
RAYLEIGH_POLARIZABILITIES_M3 = {
    'H2': 0.80e-30,
    'He': 0.21e-30,
    'N2': 1.74e-30,
    'H2O1': 1.45e-30,
    'C1O1': 1.95e-30,
    'C1O2': 2.91e-30,
    'H3N1': 2.26e-30,
    'C1H4': 2.59e-30,
    'O2': 1.58e-30,
    'O3': 3.21e-30,
}


def rayleigh_opacity(wavelengths, pressures, temperatures, chem):
    """Computes the Rayleigh scattering opacity on a (T, P, wavelength) grid.

    The opacity is summed over RAYLEIGH_POLARIZABILITIES_M3's species, each
    weighted by its own number density, chem.abundance[species] * P / (kB*T)
    (the same convention Opac.__init__ and CIA.__init__ use).

    The polarisabilities are constants (as in the C code), so every
    species' cross section is exactly lambda^-4: no dispersion of the
    refractive index and no King (depolarisation) factor. Against
    laboratory fits that is, for H2 (Dalgarno & Williams 1962): -14.4% at
    0.3 um, -3.7% at 0.5 um, +1.0% at 1 um and +2.3% at 2 um (H2's true
    slope from 0.3 to 1 um is about lambda^-4.14, so ~0.15 scale heights of
    transit radius at 0.3 um); N2 (Sneep & Ubachs 2005): -14.9% / -7.5% at
    0.3 / 0.5 um; He: -0.6% to +4.9%. CO2's King factor alone is ~1.14.
    It matters most in the near-UV / blue (e.g. HST STIS, 0.3-0.5 um).

    Important: this is deliberately added as plain absorption opacity
    (summed into opacity.OpacityTable's total table, just like CIA), not
    routed through the two-stream solver's w0 (single-scattering albedo) as
    true scattering. This matches the C reference's actual behavior rather
    than being a simplification invented here: totalopac_log10.c computes a
    proper single-scattering albedo alongside this (opac.alpha =
    opacscat.kappa/opac.kappa), but a grep across every RT solver file in
    the C reference (rt_emission_2stream_multiphase.c and both
    rt_transmission_*.c files) shows opac.alpha is never read by any of
    them -- Rayleigh opacity only ever flows into the plain combined
    extinction table there. Since the two-stream solver (two_stream.two_stream)
    runs the same dense matrix computation regardless of w0's value (no
    branch skips or simplifies anything for w0=0), treating Rayleigh as true
    scattering wouldn't be more expensive to run; it just isn't what the
    reference implementation does.

    Args:
        wavelengths: (nlambda,) wavelengths [m].
        pressures: (npressure,) pressures [Pa].
        temperatures: (ntemp,) temperatures [K].
        chem: A Chem instance (or anything with its .abundance interface).

    Returns:
        (ntemp, npressure, nlambda) Rayleigh opacity [1/m].

    Raises:
        ValueError: If pressures or temperatures are not ascending (they
            must pair with chem's ascending abundance grids).
    """
    _check_ascending(pressures, 'Rayleigh pressures')
    _check_ascending(temperatures, 'Rayleigh temperatures')
    # (npressure, ntemp)
    n_per_pressure_temp = pressures[:, None] / (constants.K_B *
                                                temperatures[None, :])
    # (nlambda,)
    prefactor = (8.0 * np.pi / 3.0) * (2.0 * np.pi / wavelengths)**4

    kappa = np.zeros((len(temperatures), len(pressures), len(wavelengths)))
    for species, polarizability in RAYLEIGH_POLARIZABILITIES_M3.items():
        # The C pipeline's column name, or the plain formula (FastChem
        # style); never both.
        names = [species
                ] + [k for k, v in CHEM_KEY_OVERRIDES.items() if v == species]
        present = [n for n in names if n in chem.abundance]
        if not present:
            continue
        # (ntemp, npressure)
        x = check_abundance(present[0], chem.abundance[present[0]], chem)
        species_n = (x * n_per_pressure_temp).T
        kappa += (polarizability**
                  2) * species_n[:, :, None] * prefactor[None, None, :]
    return kappa


# A species opacity file's name (e.g. 'opacH2O.dat' -> 'H2O') doesn't always
# match its chem-table column: the chem table names molecules with elements
# alphabetically ordered and explicit '1' counts (e.g. 'CO2' -> 'C1O2'), and
# 'HCN' additionally carries an isomer-disambiguation suffix ('C1H1N1_1').
CHEM_KEY_OVERRIDES = {
    'H2O': 'H2O1',
    'CO2': 'C1O2',
    'CO': 'C1O1',
    'CH4': 'C1H4',
    'NH3': 'H3N1',
    'HCN': 'C1H1N1_1',
    'TiO': 'O1Ti1',
    'VO': 'O1V1',
    'FeH': 'Fe1H1',
    'H2S': 'H2S1',
}
# SO2 isn't part of the equilibrium-chemistry table; readchemtable.c hardcodes
# its abundance to a negligible constant instead of computing it.
SO2_ABUNDANCE = 1e-99


def chem_abundance_for_species(species_name, chem):
    """Looks up a species' abundance grid in a chemistry table.

    The name is looked up as given first (FastChem-style tables use 'H2O',
    'CO', ...), then translated via CHEM_KEY_OVERRIDES (the C pipeline's
    tables use 'H2O1', 'C1O1', ...).

    Args:
        species_name: Molecule name as in the opacity file names (e.g.
            'H2O'), or a chem key.
        chem: A Chem instance (or anything with its .abundance interface).

    Returns:
        The (pressure, temperature) abundance grid. SO2 gets a constant
        SO2_ABUNDANCE grid, as readchemtable.c does.

    Raises:
        KeyError: If the species isn't in the chemistry table.
        ValueError: If its abundances are not in [0, 1].
    """
    if species_name == 'SO2':
        grid_shape = next(iter(chem.abundance.values())).shape
        return np.full(grid_shape, SO2_ABUNDANCE)
    if species_name in chem.abundance:
        return check_abundance(species_name, chem.abundance[species_name],
                               chem)
    chem_key = CHEM_KEY_OVERRIDES.get(species_name, species_name)
    if chem_key not in chem.abundance:
        raise KeyError(
            f'{species_name!r} is not in the chemistry table (tried '
            f'{species_name!r}' +
            (f' and {chem_key!r}' if chem_key != species_name else '') +
            f'; it has {sorted(chem.abundance)})')
    return check_abundance(chem_key, chem.abundance[chem_key], chem)


def check_abundance(key, grid, chem=None):
    """Returns a species' abundance grid, checked to lie in [0, 1].

    The range checked is the source file's (chem.ranges, kept by Chem and
    by interpolated copies of it) where known, so a value that
    interpolation floored is still caught.

    Raises:
        ValueError: If an abundance is negative, above 1 or NaN.
    """
    lo, hi = getattr(chem, 'ranges', {}).get(key) or (float(np.min(grid)),
                                                       float(np.max(grid)))
    if not (0 <= lo and hi <= 1 + 1e-6):  # False for NaN too
        where = getattr(chem, 'path', None)
        raise ValueError(
            f'{key!r} abundances run {lo:.3g} to {hi:.3g}' +
            (f' in {where}' if where else '') +
            ': volume mixing ratios must lie in [0, 1]')
    return grid


def abundance_at(chem, species_name, temperature, pressure):
    """Interpolates a species' abundance to any temperatures and pressures.

    log10 abundance is bilinear in (log10 P, T) between the table's nodes,
    and held at the table's edges. Vectorized: e.g. a whole GCM grid at once.

    Args:
        chem: A Chem (or anything with its interface), or the path of a
            chemistry table to read.
        species_name: Molecule name, as for chem_abundance_for_species
            ('H2O', 'CO', ...), or a column of the table.
        temperature: Temperatures [K], any shape.
        pressure: Pressures [Pa] (the table's '#P(bar)' column is in Pa, as
            the C code's), the same shape as temperature.

    Returns:
        The abundances (volume mixing ratios), the shape of temperature.

    Raises:
        KeyError: If the species isn't in the table.
    """
    if isinstance(chem, (str, os.PathLike)):
        chem = Chem(chem)
    grid = np.log10(
        np.maximum(chem_abundance_for_species(species_name, chem),
                   constants.TINY))
    log_p = np.log10(np.asarray(pressure, float))
    i, wx = interp.bracket_clamped(np.log10(chem.pressures), log_p)
    j, wy = interp.bracket_clamped(chem.temperatures,
                                   np.asarray(temperature, float))
    log_x = interp.bilinear(grid, i, wx, j, wy)
    return 10.0**log_x
