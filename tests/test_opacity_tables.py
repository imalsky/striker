"""Tests of OpacityTable: its checks, lookups, subsets, saving and loading,
and the warnings for pressures and wavelengths outside it."""
import logging
import os
import stat

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker import opacity
from striker.opacity import lookup
from striker.opacity import table
from striker.opacity import table as table_module
from striker.rt import fast_transit
from striker.utils import constants

import test_input_checks_gcm as tc
import test_opacity as to
import test_transmission_doppler as td
from test_gcm_inputs import _fresh_warnings
from test_gcm_inputs import _warnings


def test_wavelength_grids_must_match_to_a_small_fraction_of_a_pixel():
    """Checks a 0.5% (many-pixel) shift no longer counts as the same grid."""
    lam = np.geomspace(1e-6, 2e-6, 1000)
    # pylint: disable=protected-access
    assert table._same_wavelengths(lam, lam.copy())
    assert not table._same_wavelengths(lam, lam * 1.005)
    assert not table._same_wavelengths(lam, lam[:-1])
    assert not table._same_values(np.array([100.0, 200.0]),
                                  np.array([100.0, 200.1]))


def test_opacity_table_save_checks_suffix_and_overwrite(tmp_path):
    """Checks save refuses odd suffixes and existing files by default."""
    tab = table.OpacityTable(np.array([500.0, 1000.0]), np.array([1.0, 1e5]),
                             np.array([1e-6, 2e-6]), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match='npz'):
        tab.save(tmp_path / 'table.dat')
    tab.save(tmp_path / 'table.npz')
    with pytest.raises(FileExistsError):
        tab.save(tmp_path / 'table.npz')
    tab.save(tmp_path / 'table.npz', overwrite=True)


def test_lookup_clamps_outside_the_table(low):
    """Checks a lookup beyond the table's T, P or wavelength takes the edge.

    The C code extrapolated linearly (up to +40 dex at 10000 K).
    """
    args = (low.temperatures, low.pressures_log10, low.lambdas, low.log10_kappa)
    p = 1e3
    wl = low.lambdas[5]
    edge_hot = lookup.lookup_kappa(*args, low.temperatures[-1], p, wl)
    edge_cold = lookup.lookup_kappa(*args, low.temperatures[0], p, wl)
    for t in (5000.0, 2e4):
        assert float(lookup.lookup_kappa(*args, t, p, wl)) == float(edge_hot)
    assert float(lookup.lookup_kappa(*args, 1.0, p, wl)) == float(edge_cold)
    p_edge = lookup.lookup_kappa(*args, 1000.0, low.pressures[0], wl)
    assert float(lookup.lookup_kappa(*args, 1000.0, 1e-30,
                                     wl)) == pytest.approx(float(p_edge),
                                                           rel=1e-12)
    # The fast backend's provider too.
    tab = fast_transit.TableOpacity(low.log10_kappa,
                                    low.temperatures,
                                    low.pressures_log10,
                                    dtype=np.float64)
    arrs = tab.pad(0, low.lambdas.size)
    tav = jnp.array([[low.temperatures[-1], 1e4, 3e4]])
    ln_k = np.asarray(tab(tav, jnp.full(tav.shape, p), 0, 4, arrs=arrs))
    np.testing.assert_array_equal(ln_k[0, 1], ln_k[0, 0])
    np.testing.assert_array_equal(ln_k[0, 2], ln_k[0, 0])


def _table(k=None, nw=4):
    T = np.array([500.0, 1000.0])
    P = np.array([1e2, 1e4])
    lam = np.linspace(1e-6, 2e-6, nw)
    k = np.zeros((2, 2, nw)) if k is None else k
    return opacity.OpacityTable(T, P, lam, k)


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


@pytest.mark.parametrize('stride', [0, 2.7, -1])
def test_bad_stride_raises(stride):
    with pytest.raises(ValueError, match='stride'):
        _table().subset(stride=stride)
    with pytest.raises(ValueError, match='stride'):
        table._check_sampling(stride, None)


@pytest.mark.parametrize('resolution', [0, -5, np.nan])
def test_bad_resolution_raises(resolution):
    with pytest.raises(ValueError, match='resolution'):
        table._check_sampling(None, resolution)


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


def test_table_rejects_unphysical_grids():
    k = np.zeros((2, 2, 3))
    ok = dict(temperatures=np.array([500.0, 1000.0]),
              pressures=np.array([1.0, 10.0]),
              lambdas=np.array([1e-6, 1.1e-6, 1.2e-6]))
    opacity.OpacityTable(log10_kappa=k, **ok)
    for name, bad, match in (('lambdas', np.array([1.0, 1.1, 1.2]), 'metres'),
                             ('lambdas', np.array([0.0, 1e-6, 2e-6]), 'metres'),
                             ('pressures', np.array([0.0, 10.0]), '> 0 Pa'),
                             ('temperatures', np.array([-5.0, 10.0]), '> 0 K')):
        with pytest.raises(ValueError, match=match):
            opacity.OpacityTable(log10_kappa=k, **dict(ok, **{name: bad}))


def test_to_ln_uniform_interpolates_in_ln_lambda():
    lam = np.array([1.0, 1.05, 1.3, 1.6, 2.0]) * 1e-6
    k = np.log10((lam / 1e-6)**-3)[None, None, :] * np.ones((2, 2, 1))
    tab = opacity.OpacityTable(np.array([500.0, 1000.0]),
                               np.array([1.0, 10.0]), lam, k)
    u = tab.to_ln_uniform(9)
    assert u.ln_uniform_deviation() <= 0.01
    np.testing.assert_allclose(u.log10_kappa[0, 0],
                               np.log10((u.lambdas / 1e-6)**-3), atol=1e-12)
    for n in (0, 1, -3, 2.5, True):
        with pytest.raises(ValueError, match='n >= 2'):
            tab.to_ln_uniform(n)


def _small_table(meta=None):
    return opacity.OpacityTable(np.array([500.0, 1000.0]),
                                np.array([1.0, 10.0]),
                                np.array([1e-6, 2e-6, 3e-6]),
                                np.full((2, 2, 3), -3.0), meta or {})


def test_save_any_case_extension_and_dtypes(tmp_path):
    tab = _small_table()
    path = tmp_path / 'x.NPZ'
    tab.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['x.NPZ']
    np.testing.assert_array_equal(
        opacity.OpacityTable.load(path).log10_kappa, tab.log10_kappa)
    with pytest.raises(FileExistsError):
        tab.save(path)
    for dtype in (np.float16, np.int8, np.int32):
        with pytest.raises(ValueError, match='float32 or float64'):
            tab.save(tmp_path / 'y.npz', dtype=dtype)
    tab.save(tmp_path / 'z.h5', dtype=np.float64)


def test_save_keeps_units_and_converts_sets_and_bytes(tmp_path):
    real = tmp_path / 'real.dat'
    real.write_text('x', encoding='utf-8')
    tab = _small_table(dict(unit='/km/s', units=['/s', 'm/s'], tags={'b', 'a'},
                            blob=b'ab', src=str(real)))
    for name in ('m.npz', 'm.h5'):
        tab.save(tmp_path / name)
        meta = opacity.OpacityTable.load(tmp_path / name).meta
        assert meta['unit'] == '/km/s'
        assert meta['units'] == ['/s', 'm/s']
        assert meta['tags'] == ['a', 'b']
        assert meta['blob'] == 'ab'
        assert meta['src'] == 'real.dat'


def test_load_without_meta_and_non_table_files(tmp_path):
    np.savez(tmp_path / 'nometa.npz', temperatures=[500.0, 1000.0],
             pressures=[1.0, 10.0], lambdas=[1e-6, 2e-6],
             log10_kappa=np.zeros((2, 2, 2)))
    meta = opacity.OpacityTable.load(tmp_path / 'nometa.npz').meta
    assert list(meta) == ['loaded_from']
    np.savez(tmp_path / 'other.npz', a=[1.0])
    with pytest.raises(ValueError, match='not an OpacityTable'):
        opacity.OpacityTable.load(tmp_path / 'other.npz')
    with h5py.File(tmp_path / 'other.h5', 'w') as f:
        f.create_dataset('a', data=[1.0])
    with pytest.raises(ValueError, match='not an OpacityTable'):
        opacity.OpacityTable.load(tmp_path / 'other.h5')


def test_check_covers_info_respects_verbose(caplog):
    tab = _small_table()
    table._LOW_P_REPORTED.discard(1.0)
    temp = np.full((2, 3), 700.0)
    pres = np.array([[1e-3, 5.0, 5.0], [1e-3, 5.0, 5.0]])
    mask = np.array([[False, True, True], [False, True, True]])
    with caplog.at_level(logging.INFO, logger='striker'):
        tab.check_covers(temp, pres, mask=mask, verbose=False)
    assert not caplog.records
    with caplog.at_level(logging.INFO, logger='striker'):
        tab.check_covers(temp, pres, mask=mask)
    assert any('isothermal' in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures('_fresh_warnings')
def test_outside_table_warns_once_per_bound_and_severity(caplog):
    op = tc._tiny_opacity(t_range=(500.0, 2000.0))
    shape = (2, 3, 4)
    P = np.full(shape, 1e3)
    with caplog.at_level(logging.WARNING, logger='striker'):
        # A retrieval-like loop: slightly different hot cells every call.
        for k in range(5):
            T = np.full(shape, 1000.0)
            T[0, 0, :k + 1] = 2100.0 + k
            op.check_covers(T, P)
    assert len(_warnings(caplog, 'outside the opacity table')) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        T = np.full(shape, 1000.0)
        T[0, 0, 0] = 9000.0  # far further out: warns again
        op.check_covers(T, P)
    assert len(_warnings(caplog, 'outside the opacity table')) == 1


@pytest.mark.usefixtures('_fresh_warnings')
def test_low_pressure_note_keys_on_depth(caplog):
    op = tc._tiny_opacity()
    shape = (2, 3, 4)
    T = np.full(shape, 1000.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        for n in (1, 2, 3):
            P = np.full(shape, 1e3)
            P[0, 0, :n] = 3e-5
            op.check_covers(T, P)
        P = np.full(shape, 1e3)
        P[0, 0, 0] = 1e-12
        op.check_covers(T, P)
    assert len(_warnings(caplog, "below the opacity table's lowest")) == 2


@pytest.mark.usefixtures('_fresh_warnings')
def test_wavelengths_maybe_in_cm_warn(caplog):
    lam_cm = np.linspace(3e-5, 2e-4, 3)  # 0.3-2 um written in cm
    with caplog.at_level(logging.WARNING, logger='striker'):
        opacity.OpacityTable(np.linspace(500, 2000, 4), np.geomspace(1, 1e5, 5),
                             lam_cm, np.zeros((4, 5, 3)))
    assert _warnings(caplog, 'in cm')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        opacity.OpacityTable(np.linspace(500, 2000, 4), np.geomspace(1, 1e5, 5),
                             np.linspace(1e-6, 2e-6, 3), np.zeros((4, 5, 3)))
    assert not _warnings(caplog, 'in cm')


@pytest.mark.parametrize('name', ['t.h5', 't.npz'])
def test_failed_table_save_keeps_the_old_file(tmp_path, name):
    """save opened the file before it encoded meta: meta that JSON cannot
    encode destroyed an existing good table (overwrite=True)."""
    tab = td._line_table(nw=5)
    path = tmp_path / name
    tab.save(path)
    before = path.read_bytes()
    tab.meta = {(1, 2): 'a tuple key'}
    with pytest.raises(TypeError):
        tab.save(path, overwrite=True, strip_paths=False)
    assert path.read_bytes() == before
    np.testing.assert_allclose(opacity.OpacityTable.load(path).log10_kappa,
                               tab.log10_kappa, atol=1e-6)
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_failed_table_write_leaves_no_partial_file(tmp_path, monkeypatch):
    """An error during the write (after meta is encoded) must neither leave
    a temporary file nor touch the existing table."""
    tab = td._line_table(nw=5)
    path = tmp_path / 't.npz'
    tab.save(path)
    before = path.read_bytes()

    def fail(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez_compressed', fail)
    with pytest.raises(OSError, match='disk full'):
        tab.save(path, overwrite=True)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ['t.npz']


def test_opacity_table_accepts_list_grids():
    """Lists passed the checks and then failed at first use (.wavelength_um
    needs an array)."""
    k = np.full((2, 2, 2), -20.0)
    tab = opacity.OpacityTable([300.0, 600.0], [1.0, 10.0], [1e-6, 2e-6], k)
    np.testing.assert_allclose(tab.wavelength_um, [1.0, 2.0])
    assert isinstance(tab.temperatures, np.ndarray)
    assert tab.subset((0.5, 3.0)).lambdas.size == 2


@pytest.mark.parametrize('name', ['t.h5', 't.npz'])
def test_table_save_keeps_links_modes_and_the_no_overwrite_promise(
        tmp_path, monkeypatch, name):
    """The temporary-file save replaced a symbolic link by a file (leaving
    its target stale), dropped the old file's permission bits, replaced a
    read-only file, and with overwrite=False overwrote a file that appeared
    after the existence check; it now does as results.save."""
    tab = td._line_table(nw=5)
    real, link = tmp_path / ('real' + name), tmp_path / name
    tab.save(real)
    os.chmod(real, 0o640)
    link.symlink_to(real)
    tab.meta = {'second': 1}
    tab.save(link, overwrite=True)
    assert link.is_symlink()
    assert opacity.OpacityTable.load(real).meta['second'] == 1
    assert stat.S_IMODE(os.stat(real).st_mode) == 0o640
    os.chmod(real, 0o440)
    with pytest.raises(PermissionError, match='read-only'):
        tab.save(real, overwrite=True)
    # A file that appears between the existence check and the rename.
    fresh = tmp_path / ('fresh' + name)
    monkeypatch.setattr(table_module, '_check_output_path',
                        lambda path, overwrite: fresh.write_bytes(b'theirs'))
    with pytest.raises(FileExistsError):
        tab.save(fresh)
    assert fresh.read_bytes() == b'theirs'
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [name, 'real' + name, 'fresh' + name])


def test_opacity_table_accepts_list_log10_kappa(tmp_path):
    """A list log10_kappa passed the checks, then save and subset failed."""
    tab = td._line_table(nw=5)
    listed = opacity.OpacityTable(tab.temperatures, tab.pressures,
                                  tab.lambdas, tab.log10_kappa.tolist())
    listed.save(tmp_path / 't.npz')
    np.testing.assert_array_equal(listed.subset(stride=2).log10_kappa,
                                  tab.subset(stride=2).log10_kappa)
