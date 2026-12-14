"""Round-7 red-team fixes in striker.opacity."""
import logging

import jax
import numpy as np
import pytest

from striker import opacity
from striker.opacity import lookup
from striker.opacity import table as table_mod
from striker.utils import constants

import test_opacity as to


def _table(k=None, nw=4):
    T = np.array([500.0, 1000.0])
    P = np.array([1e2, 1e4])
    lam = np.linspace(1e-6, 2e-6, nw)
    k = np.zeros((2, 2, nw)) if k is None else k
    return opacity.OpacityTable(T, P, lam, k)


# ------------------------------------------------------ OP-B1: -inf / NaN
def test_neg_inf_is_floored_and_the_lookup_finite():
    """Checks log10 kappa = -inf is floored, so node lookups stay finite."""
    k = np.zeros((2, 2, 4))
    k[1, 1, 2] = -np.inf
    tab = _table(k)
    assert tab.log10_kappa[1, 1, 2] == constants.LOG10_TINY
    assert k[1, 1, 2] == -np.inf  # the caller's array is not changed
    out = lookup.lookup_kappa(tab.temperatures, tab.pressures_log10,
                              tab.lambdas, tab.log10_kappa, 500.0, 1e2,
                              tab.lambdas[2])
    assert np.isfinite(out) and out == 1.0


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_nan_or_pos_inf_raises(bad):
    k = np.zeros((2, 2, 4))
    k[0, 1, 1] = bad
    with pytest.raises(ValueError, match='NaN or \\+inf'):
        _table(k)


def test_float16_raises():
    with pytest.raises(ValueError, match='float16'):
        _table(np.zeros((2, 2, 4), np.float16))


# ------------------------------------------------- OP-B4: jit with NumPy
def test_lookup_kappa_jits_with_numpy_grids():
    """Checks the docstring's 'jit/vmap-able as-is' with NumPy grids."""
    tab = _table(np.arange(16.0).reshape(2, 2, 4) * 0.1)
    f = jax.jit(lambda t, p, w: lookup.lookup_kappa(
        tab.temperatures, tab.pressures_log10, tab.lambdas, tab.log10_kappa,
        t, p, w))
    got = f(750.0, 1e3, 1.5e-6)
    want = lookup.lookup_kappa(tab.temperatures, tab.pressures_log10,
                               tab.lambdas, tab.log10_kappa, 750.0, 1e3,
                               1.5e-6)
    np.testing.assert_allclose(got, want, rtol=1e-12)


# --------------------------------------------- OP-B2: CIA outside range
def _write_cia(path, lam, scale=1.0):
    lines = [' '.join(f'{t}' for t in to.T_GRID)]
    for i, t in enumerate(to.T_GRID):
        lines.append(f'{t}')
        for w in lam:
            lines.append(f'{w * scale:.8e} ' + ' '.join(
                f'{1e-50 * (i + 1) * (j + 1):.4e}' for j in range(8)))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _from_dat(tmp_path, cia):
    species = {'H2O': to._write_dat(tmp_path / 'opacH2O.dat', to._sigma(0))}
    return opacity.OpacityTable.from_dat(species,
                                         cia,
                                         to._write_chem(tmp_path / 'c.dat'),
                                         verbose=False,
                                         rayleigh=False)


def test_cia_outside_its_range_is_zero_with_a_warning(tmp_path, caplog):
    """Checks pixels beyond a CIA table get no CIA (not its edge value)."""
    lam_cia = np.linspace(to.LAM[0], to.LAM[2], 7)  # half the range
    full = _from_dat(tmp_path, _write_cia(tmp_path / 'full.dat', to.LAM))
    with caplog.at_level(logging.WARNING, logger='striker'):
        part = _from_dat(tmp_path, _write_cia(tmp_path / 'part.dat', lam_cia))
    assert 'get no CIA' in caplog.text and '50.0%' in caplog.text
    # Inside: as with full coverage (the CIA is flat in lambda); outside:
    # less (no CIA).
    np.testing.assert_allclose(part.log10_kappa[..., :3],
                               full.log10_kappa[..., :3],
                               rtol=1e-6)
    assert np.all(part.log10_kappa[..., 3:] < full.log10_kappa[..., 3:])


def test_cia_in_um_raises(tmp_path):
    """Checks a CIA file in um (on another grid) is caught."""
    lam_cia = np.linspace(to.LAM[0], to.LAM[-1], 7)
    with pytest.raises(ValueError, match='in metres'):
        _from_dat(tmp_path, _write_cia(tmp_path / 'um.dat', lam_cia, 1e6))


# ------------------------------------------------ OP-C2: window ulps
def test_subset_keeps_exact_nodes():
    """Checks subset((x, x)) at a node and ranges keep their end nodes."""
    tab = _table(nw=956)
    tab = tab.to_ln_uniform()
    um = tab.wavelength_um
    for i in range(0, um.size, 7):
        assert tab.subset((um[i], um[i])).lambdas.size == 1
    for i in range(0, um.size - 40, 13):
        assert tab.subset((um[i], um[i + 30])).lambdas.size == 31


def test_load_window_keeps_exact_nodes(tmp_path):
    tab = _table(nw=200).to_ln_uniform()
    path = str(tmp_path / 't.h5')
    tab.save(path)
    um = tab.wavelength_um
    for i in range(0, 170, 11):
        got = opacity.OpacityTable.load(path, wl_range_um=(um[i], um[i + 20]))
        assert got.lambdas.size == 21


def test_chained_subsets_are_all_recorded():
    tab = _table(nw=40)
    um = tab.wavelength_um
    out = tab.subset((um[2], um[30])).subset(stride=2)
    assert isinstance(out.meta['subset'], list) and len(out.meta['subset']) == 2


@pytest.mark.parametrize('window', [1.0, (2.0, 1.0), 'ab'])
def test_subset_bad_window_raises(window):
    with pytest.raises(ValueError, match='wl_range_um'):
        _table().subset(window)


# ---------------------------------------- OP-C4 / OP-C6: input checks
@pytest.mark.parametrize('stride', [0, 2.7, -1])
def test_bad_stride_raises(stride):
    with pytest.raises(ValueError, match='stride'):
        _table().subset(stride=stride)
    with pytest.raises(ValueError, match='stride'):
        table_mod._check_sampling(stride, None)


@pytest.mark.parametrize('resolution', [0, -5, np.nan])
def test_bad_resolution_raises(resolution):
    with pytest.raises(ValueError, match='resolution'):
        table_mod._check_sampling(None, resolution)


def test_one_wavelength_table():
    tab = _table(nw=1)
    assert tab.resolution == np.inf
    assert tab.ln_uniform_deviation() <= 0.01


def test_from_dat_list_raises(tmp_path):
    with pytest.raises(ValueError, match='dict'):
        opacity.OpacityTable.from_dat(['opacH2O.dat'], 'cia', 'chem')


def test_check_covers_flags_nonfinite_and_zero_pressure():
    tab = _table()
    assert not tab.check_covers(np.array([np.nan, 700.0]),
                                np.array([1e3, 1e3]))
    assert not tab.check_covers(np.array([700.0, 700.0]),
                                np.array([0.0, 1e3]))
    assert tab.check_covers(np.array([700.0]), np.array([1e3]))


def test_numpy_meta_round_trips(tmp_path):
    tab = _table()
    tab.meta = dict(n=np.int64(3), x=np.float32(0.5), a=np.arange(3))
    path = str(tmp_path / 't.h5')
    tab.save(path)
    meta = opacity.OpacityTable.load(path).meta
    assert meta['n'] == 3 and meta['x'] == 0.5 and meta['a'] == [0, 1, 2]
