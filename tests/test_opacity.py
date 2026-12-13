"""Tests for building and checking opacity tables (opacity, chimera)."""
import json
import os

import numpy as np
import pytest

from striker import opacity
from striker.opacity import chimera
from striker.rt import fast_transit

T_GRID = np.array([500.0, 1000.0, 1500.0])
P_GRID = np.array([1e3, 1e4, 1e5])  # Pa
LAM = np.linspace(2.0e-6, 2.01e-6, 6)


def _sigma(seed):
    """A (nT, nP, nw) cross-section table [m^2], different per seed."""
    rng = np.random.default_rng(seed)
    return 10.0**rng.uniform(-28, -24, (T_GRID.size, P_GRID.size, LAM.size))


def _write_dat(path, sigma, p_order=None, truncate=0):
    """Writes a CHIMERA .dat table; p_order reorders the pressures."""
    ip = np.arange(P_GRID.size) if p_order is None else np.asarray(p_order)
    lines = [
        ' '.join(f'{t:.3f}' for t in T_GRID),
        ' '.join(f'{p:.6e}' for p in P_GRID[ip])
    ]
    for w in range(LAM.size):
        lines.append(f'{LAM[w]:.8e}')
        for k in ip:
            lines.append('0.0 ' + ' '.join(f'{v:.6e}' for v in sigma[:, k, w]))
    if truncate:
        lines = lines[:-truncate]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _write_chem(path, drop_last=False):
    """Writes a chemistry table on (T_GRID, P_GRID)."""
    lines = ['T(k) #P(bar) mu H2O1 C1O1 H2 He']
    for t in T_GRID:
        for p in P_GRID:
            x = 1e-4 * t / 1e3 * (p / 1e4)**0.3
            lines.append(f'{t} {p} 2.3 {x} 3e-4 0.85 0.15')
    if drop_last:
        lines = lines[:-1]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _write_cia(path, blank_line=False):
    """Writes an 8-pair CIA table on (T_GRID, LAM)."""
    lines = [' '.join(f'{t}' for t in T_GRID)]
    if blank_line:
        lines.append('')
    for i, t in enumerate(T_GRID):
        lines.append(f'{t}')
        for w in LAM:
            lines.append(f'{w:.8e} ' + ' '.join(
                f'{1e-50 * (i + 1) * (j + 1):.4e}' for j in range(8)))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _build(tmp_path, p_order=None, **kw):
    """Builds a table from H2O + CO .dat files written in p_order."""
    d = tmp_path / ('desc' if p_order is not None else 'asc')
    d.mkdir(exist_ok=True)
    species = {
        'H2O': _write_dat(d / 'opacH2O.dat', _sigma(0), p_order),
        'CO': _write_dat(d / 'opacCO.dat', _sigma(1), p_order),
    }
    return opacity.OpacityTable.from_dat(species,
                                         _write_cia(d / 'cia.dat'),
                                         _write_chem(d / 'chem.dat'),
                                         verbose=False,
                                         **kw)


def test_from_dat_sorts_descending_pressures(tmp_path):
    """Checks a file with descending pressures gives the ascending table."""
    asc = _build(tmp_path)
    desc = _build(tmp_path, p_order=[2, 1, 0])
    assert np.all(np.diff(desc.pressures) > 0)
    assert np.array_equal(asc.pressures, desc.pressures)
    assert np.array_equal(asc.log10_kappa, desc.log10_kappa)


def test_from_dat_running_sum_matches_sum_of_parts(tmp_path):
    """Checks the running species sum is bit-identical to sum() of a list."""
    table = _build(tmp_path, rayleigh=True)
    d = tmp_path / 'asc'
    chem = chimera.Chem(str(d / 'chem.dat'))
    parts = [
        chimera.Opac(str(d / f'opac{n}.dat'), LAM.size,
                     chimera.chem_abundance_for_species(n, chem))
        for n in ('H2O', 'CO')
    ]
    total = sum(p.opac for p in parts)
    cia = chimera.CIA(str(d / 'cia.dat'), parts[0].pressures, None, T_GRID.size,
                      P_GRID.size, chem, ['H2-H2', 'H2-He'])
    assert np.allclose(cia.lambdas, parts[0].lambdas, rtol=1e-8)
    total = total + cia.opac
    total = total + chimera.rayleigh_opacity(table.lambdas, parts[0].pressures,
                                             T_GRID, chem)
    assert np.array_equal(table.log10_kappa, np.log10(np.maximum(total,
                                                                 1e-300)))


def test_opacity_table_checks_its_grids():
    """Checks OpacityTable wants ascending grids matching log10_kappa."""
    k = np.zeros((3, 3, 6))
    opacity.OpacityTable(T_GRID, P_GRID, LAM, k)
    with pytest.raises(ValueError, match='pressures'):
        opacity.OpacityTable(T_GRID, P_GRID[::-1], LAM, k)
    with pytest.raises(ValueError, match='lambdas'):
        opacity.OpacityTable(T_GRID, P_GRID, LAM[::-1], k)
    with pytest.raises(ValueError, match='shape'):
        opacity.OpacityTable(T_GRID, P_GRID, LAM, k[:2])


def test_opacity_table_refuses_empty_non_real_and_huge_input(tmp_path):
    """Checks an empty grid, a bool or complex grid, a bool log10_kappa and a
    log10_kappa of 400 (kappa = 1e400, past float64) are refused with a
    message that names the problem, by OpacityTable and TableOpacity alike,
    and that load takes a bool stride no better than a number."""
    k = np.zeros((3, 3, 6))
    with pytest.raises(ValueError, match='temperatures is empty'):
        opacity.OpacityTable(np.array([]), P_GRID, LAM, np.zeros((0, 3, 6)))
    with pytest.raises(ValueError, match='lambdas is empty'):
        opacity.OpacityTable(T_GRID, P_GRID, np.array([]), np.zeros((3, 3, 0)))
    # [True] was accepted (as 1 K); [True] * 3 was refused as not ascending,
    # which says nothing about the dtype.
    for bad_grid in (np.array([True]), T_GRID + 0j):
        with pytest.raises(ValueError, match='temperatures must be real'):
            opacity.OpacityTable(bad_grid, P_GRID, LAM, k[:np.size(bad_grid)])
    with pytest.raises(ValueError, match='log10_kappa must be real'):
        opacity.OpacityTable(T_GRID, P_GRID, LAM, np.ones((3, 3, 6), bool))
    with pytest.raises(ValueError, match='above 100'):
        opacity.OpacityTable(T_GRID, P_GRID, LAM, np.full((3, 3, 6), 400.0))
    for bad_grid in (np.array([False, True]), T_GRID + 0j):
        with pytest.raises(ValueError, match='T must be real'):
            fast_transit.TableOpacity(k[:np.size(bad_grid)], bad_grid,
                                      np.log10(P_GRID))
    with pytest.raises(ValueError, match='above 100'):
        fast_transit.TableOpacity(k + 400.0, T_GRID, np.log10(P_GRID))
    path = str(tmp_path / 'table.npz')
    opacity.OpacityTable(T_GRID, P_GRID, LAM, k).save(path)
    with pytest.raises(ValueError, match='stride must be a positive integer'):
        opacity.OpacityTable.load(path, stride=True)


def test_from_dat_checks_n_lambda_and_cia_pairs_before_reading(tmp_path):
    """Checks from_dat refuses n_lambda of 0, True, 2.5 or '3', and cia_pairs
    given as one string, by name, before it reads any file (the paths here do
    not exist)."""
    species = {'H2O': str(tmp_path / 'none.dat')}
    args = (species, str(tmp_path / 'cia.dat'), str(tmp_path / 'chem.dat'))
    for bad in (0, True, 2.5, '3'):
        with pytest.raises(ValueError, match='n_lambda must be a positive'):
            opacity.OpacityTable.from_dat(*args, n_lambda=bad, verbose=False)
    with pytest.raises(ValueError, match='cia_pairs must be a list'):
        opacity.OpacityTable.from_dat(*args, cia_pairs='H2-H2', verbose=False)


def test_save_and_load_expand_a_leading_tilde(tmp_path, monkeypatch):
    """Checks save and load treat ~ as the home folder, as results.save does
    (they made a folder called '~')."""
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    table = opacity.OpacityTable(T_GRID, P_GRID, LAM, np.zeros((3, 3, 6)))
    for name in ('table.npz', 'table.h5'):
        table.save('~/' + name)
        assert (tmp_path / name).exists() and not (tmp_path / '~').exists()
        loaded = opacity.OpacityTable.load('~/' + name)
        np.testing.assert_array_equal(loaded.lambdas, LAM)


def test_subset_outside_the_table_raises():
    """Checks a wavelength range with no table points is an error."""
    table = opacity.OpacityTable(T_GRID, P_GRID, LAM, np.zeros((3, 3, 6)))
    assert table.subset((2.0, 2.004)).lambdas.size == 3
    with pytest.raises(ValueError, match='no wavelengths'):
        table.subset((5.0, 6.0))


def test_dat_input_checks(tmp_path):
    """Checks truncated .dat, gappy chemistry and blank-line CIA files."""
    trunc = _write_dat(tmp_path / 'opacH2O.dat', _sigma(0), truncate=1)
    chem = _write_chem(tmp_path / 'chem.dat')
    cia = _write_cia(tmp_path / 'cia.dat', blank_line=True)
    with pytest.raises(ValueError, match='truncated'):
        opacity.OpacityTable.from_dat({'H2O': trunc}, cia, chem, verbose=False)
    # The blank line after the CIA header is fine.
    full = _write_dat(tmp_path / 'opacCO.dat', _sigma(1))
    table = opacity.OpacityTable.from_dat({'CO': full},
                                          cia,
                                          chem,
                                          verbose=False)
    assert np.all(np.isfinite(table.log10_kappa))
    with pytest.raises(ValueError, match='full grid'):
        chimera.Chem(_write_chem(tmp_path / 'gap.dat', drop_last=True))


def test_table_paths_are_portable(tmp_path, monkeypatch):
    """Checks tables record no absolute paths in their metadata."""
    monkeypatch.chdir(tmp_path)
    table = _build(tmp_path)
    assert table.meta['species']['H2O'] == os.path.join('asc', 'opacH2O.dat')
    table.save(tmp_path / 't.npz')
    back = opacity.OpacityTable.load(tmp_path / 't.npz')
    assert back.meta['loaded_from'] == 't.npz'
    with np.load(tmp_path / 't.npz') as f:
        assert str(tmp_path) not in json.dumps(str(f['meta']))
