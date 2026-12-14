"""Red team round 10: the opacity loaders (OL-1 to OL-12, LG-4).

Tiny synthetic CHIMERA-format and pRT-format files, written per test.
"""
import gzip
import logging
import types
import tracemalloc

import h5py
import numpy as np
import pandas  # noqa: F401  (imported lazily by the readers: not in the
# memory measurement below)
import pytest

from striker import opacity
from striker.opacity import chimera
from striker.opacity import prt
from striker.opacity import table as table_lib
from striker.utils import constants

KB = 1.380649e-23
T = np.array([500.0, 1000.0, 1500.0, 2000.0])
P = np.array([1e1, 1e3, 1e5])  # Pa
LAM = np.exp(np.linspace(np.log(0.3e-6), np.log(2.0e-6), 7))
CIA8 = [('H', 'e-'), ('He', 'H'), ('C1H4', 'C1H4'), ('H2', 'He'),
        ('H2', 'C1H4'), ('H2', 'H'), ('H2', 'H2'), ('C1O2', 'C1O2')]


def _sigma(t=T, p=P, lam=LAM):
    """Analytic H2O cross section [m^2], (nT, nP, nw)."""
    return (1e-26 * (t[:, None, None] / 1000.0)**1.5 *
            (p[None, :, None] / 1e3)**0.1 * (lam[None, None, :] / 1e-6)**-1.0)


def _write_dat(path, t=T, p=P, lam=LAM, sig=None, fmt='{:.12e}'):
    s = _sigma(np.sort(t), np.sort(p), np.sort(lam)) if sig is None else sig
    it, ip, il = (np.argsort(np.argsort(g)) for g in (t, p, lam))
    lines = [' '.join(fmt.format(v) for v in t),
             ' '.join(fmt.format(v) for v in p)]
    for w in range(len(lam)):
        lines.append(fmt.format(lam[w]))
        for k in range(len(p)):
            lines.append('0.0 ' + ' '.join(
                fmt.format(s[it[j], ip[k], il[w]]) for j in range(len(t))))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _x(col, t, p):
    return {'H2O1': 1e-4 * (t / 1e3) * (p / 1e3)**0.2, 'H2': 0.85,
            'He': 0.15}[col]


def _write_chem(path, t=T, p=P, header='T(k) #P(bar) mu H2O1 H2 He',
                values=None, fmt='{:.12e}'):
    lines = [header]
    for tt in t:
        for pp in p:
            row = [fmt.format(tt), fmt.format(pp), '2.3']
            row += [fmt.format(values(c, tt, pp) if values else _x(c, tt, pp))
                    for c in ('H2O1', 'H2', 'He')]
            lines.append(' '.join(row))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _alpha(j, t, lam):
    return 1e-55 * (j + 1) * (t / 1000.0) * (lam / 1e-6)**2


def _write_cia(path, t=T, lam=LAM, header=None):
    lines = [header or ' '.join(str(v) for v in t)]
    for tt in t:
        lines.append(f'{tt}')
        for w in lam:
            lines.append(f'{w:.12e} ' + ' '.join(
                f'{_alpha(j, tt, w):.12e}' for j in range(8)))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _from_dat(tmp_path, species=None, cia=None, chem=None, **kw):
    species = species or {'H2O': _write_dat(tmp_path / 'h2o.dat')}
    cia = cia or _write_cia(tmp_path / 'cia.dat')
    chem = chem or _write_chem(tmp_path / 'chem.dat')
    kw = dict(dict(cia_pairs=('H2-H2', 'H2-He'), verbose=False), **kw)
    return opacity.OpacityTable.from_dat(species, cia, chem, **kw)


def _expected_kappa(rayleigh=True):
    """kappa [1/m] of _from_dat's default files, analytically."""
    tt, pp = T[:, None], P[None, :]
    n = pp / (KB * tt)
    k = _sigma() * (_x('H2O1', tt, pp) * n)[:, :, None]
    for pair in (('H2', 'H2'), ('H2', 'He')):
        j = CIA8.index(pair)
        n1, n2 = (np.broadcast_to(_x(c, tt, pp), n.shape) * n for c in pair)
        k = k + (n1 * n2)[:, :, None] * _alpha(j, tt[:, :, None],
                                                LAM[None, None, :])
    if rayleigh:
        pol = {'H2O1': 1.45e-30, 'H2': 0.80e-30, 'He': 0.21e-30}
        pre = (8 * np.pi / 3) * (2 * np.pi / LAM)**4
        for c, a in pol.items():
            k = k + (a**2 * np.broadcast_to(_x(c, tt, pp), n.shape) *
                     n)[:, :, None] * pre
    return k


def test_baseline_from_dat_is_analytic(tmp_path):
    tab = _from_dat(tmp_path)
    np.testing.assert_allclose(tab.log10_kappa, np.log10(_expected_kappa()),
                               atol=1e-10)


# ---------------------------------------------------------------- OL-1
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


def test_from_dat_in_microns_is_rejected(tmp_path):
    lam_um = LAM * 1e6
    species = {'H2O': _write_dat(tmp_path / 'h2o.dat', lam=lam_um,
                                 sig=_sigma())}
    cia = _write_cia(tmp_path / 'cia.dat', lam=lam_um)
    with pytest.raises(ValueError, match='metres'):
        _from_dat(tmp_path, species=species, cia=cia)


# ---------------------------------------------------------------- OL-2
def test_negative_cross_section_is_rejected(tmp_path):
    sig = _sigma()
    sig[1, 1, 2] = -1e-20
    species = {'H2O': _write_dat(tmp_path / 'h2o.dat', sig=sig)}
    with pytest.raises(ValueError, match='negative cross section'):
        _from_dat(tmp_path, species=species)


@pytest.mark.parametrize('bad', [-1e-5, 5.0])
@pytest.mark.parametrize('gridded', [False, True])
def test_out_of_range_abundance_is_rejected_on_both_paths(tmp_path, bad,
                                                          gridded):
    def values(c, t, p):
        if c == 'H2O1' and t == 1000.0 and p == 1e3:
            return bad
        return _x(c, t, p)

    t_chem = np.append(T, 2500.0) if gridded else T
    chem = _write_chem(tmp_path / 'chem.dat', t=t_chem, values=values)
    with pytest.raises(ValueError, match=r'mixing ratios must lie in \[0, 1\]'):
        _from_dat(tmp_path, chem=chem)


# ---------------------------------------------------------------- OL-3
def test_interp_log10_rows_is_linear_next_to_a_zero():
    x = np.array([0.0, 1.0, 2.0])
    rows = np.log10(np.maximum([[4.0, 0.0, 2.0]], constants.TINY))
    got = 10**prt.interp_log10_rows(np.array([0.5, 1.5, 0.0, 2.0]), x, rows)
    np.testing.assert_allclose(got[0], [2.0, 1.0, 4.0, 2.0], rtol=1e-12)
    # Away from zeros: linear in log10 (a geometric mean).
    rows = np.log10([[4.0, 1.0, 2.0]])
    got = 10**prt.interp_log10_rows(np.array([0.5]), x, rows)
    np.testing.assert_allclose(got, [[2.0]], rtol=1e-12)


def test_cia_temperature_interpolation_next_to_a_zero_block():
    """alpha = 0 at 1250 K: 1000 K (halfway from 750 K) gets alpha(750)/2."""
    wn = np.array([5000.0, 6000.0])
    alpha = np.array([[2e-6, 4e-6], [0.0, 0.0], [1e-6, 1e-6]])
    cia = prt.CIAFile('x', ('H2', 'H2'), np.array([750.0, 1250.0, 1500.0]),
                      wn, alpha)
    got = 10**cia.log10_alpha_on(np.array([1000.0, 750.0, 1375.0]), wn)
    np.testing.assert_allclose(got[0], [1e-6, 2e-6], rtol=1e-12)
    np.testing.assert_allclose(got[1], alpha[0], rtol=1e-12)
    np.testing.assert_allclose(got[2], [0.5e-6, 0.5e-6], rtol=1e-12)


def test_interp_log10_lambda_is_exact_for_a_power_law_in_lambda():
    lam = np.exp(np.linspace(np.log(1e-6), np.log(3e-6), 5))
    fine = np.linspace(1e-6, 3e-6, 41)
    got = table_lib._interp_log10_lambda(lam[None, :]**2, lam, fine)
    np.testing.assert_allclose(got[0], fine**2, rtol=1e-12)


def test_prt_on_nodes_is_linear_next_to_a_zero_corner():
    line = types.SimpleNamespace(pressures_bar=np.array([1e-2, 1.0]),
                                 temperatures=np.array([500.0, 1500.0]))
    me = types.SimpleNamespace(pressures=np.array([1e4]),
                               temperatures=np.array([1000.0]))
    raw = np.full((2, 2, 2), 4e-22)
    raw[0, 0, 0] = 0.0  # one zero corner at the first wavenumber
    out = table_lib._PRTBuild._on_nodes(me, line, raw)
    # Halfway in log P and in T: weights 1/4 each.
    np.testing.assert_allclose(out[0, 0], [3e-22, 4e-22], rtol=1e-12)


# ---------------------------------------------------------------- OL-4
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


# ---------------------------------------------------------------- OL-6/7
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


# ---------------------------------------------------------------- OL-8
def test_compressed_and_empty_files_say_so(tmp_path):
    good = _write_dat(tmp_path / 'h2o.dat')
    gz = tmp_path / 'h2o_gz.dat'
    gz.write_bytes(gzip.compress(open(good, 'rb').read()))
    with pytest.raises(ValueError, match='gzip-compressed'):
        _from_dat(tmp_path, species={'H2O': str(gz)})
    empty = tmp_path / 'empty.dat'
    empty.write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='empty'):
        _from_dat(tmp_path, species={'H2O': str(empty)})
    with pytest.raises(ValueError, match='empty'):
        _from_dat(tmp_path, chem=str(empty))
    gzc = tmp_path / 'chem.gz'
    gzc.write_bytes(gzip.compress(b'T(k) #P(bar)\n1 2\n'))
    with pytest.raises(ValueError, match='gzip'):
        chimera.Chem(str(gzc))


def test_chem_header_variants(tmp_path):
    base = _from_dat(tmp_path).log10_kappa
    up = _write_chem(tmp_path / 'chemK.dat',
                     header='T(K) #P(bar) mu H2O1 H2 He')
    np.testing.assert_array_equal(_from_dat(tmp_path, chem=up).log10_kappa,
                                  base)
    d = _write_chem(tmp_path / 'chemD.dat', fmt='{:.12e}')
    text = open(d, encoding='utf-8').read().split('\n')
    text = [text[0]] + [line.replace('e', 'D') for line in text[1:]]
    (tmp_path / 'chemD.dat').write_text('\n'.join(text), encoding='utf-8')
    np.testing.assert_allclose(_from_dat(tmp_path, chem=d).log10_kappa, base,
                               atol=1e-12)
    com = tmp_path / 'chemc.dat'
    com.write_text('# made by hand\n' +
                   open(tmp_path / 'chem.dat', encoding='utf-8').read(),
                   encoding='utf-8')
    with pytest.raises(ValueError, match='comment line above the header'):
        _from_dat(tmp_path, chem=str(com))
    bad = tmp_path / 'chemx.dat'
    bad.write_text('T(k) #P(bar) mu H2O1 H2 He\n1000 1e3 2.3 abc 0.85 0.15\n',
                   encoding='utf-8')
    with pytest.raises(ValueError, match='not numbers'):
        chimera.Chem(str(bad))


def test_missing_cia_partner_names_the_pair(tmp_path):
    chem = tmp_path / 'chem_noHe.dat'
    lines = ['T(k) #P(bar) mu H2O1 H2']
    for t in T:
        for p in P:
            lines.append(f'{t} {p} 2.3 {_x("H2O1", t, p)} 0.85')
    chem.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with pytest.raises(KeyError, match="CIA pair 'H2-He'"):
        _from_dat(tmp_path, chem=str(chem), rayleigh=False)


def test_truncated_and_misaligned_cia_files(tmp_path):
    cia = _write_cia(tmp_path / 'cia.dat')
    text = open(cia, encoding='utf-8').read().rstrip('\n').split('\n')
    (tmp_path / 'cia_trunc.dat').write_text('\n'.join(text[:-1]) + '\n',
                                            encoding='utf-8')
    with pytest.raises(ValueError, match='truncated'):
        _from_dat(tmp_path, cia=str(tmp_path / 'cia_trunc.dat'))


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


def test_t_range_and_window_checks():
    grid = np.array([500.0, 1000.0, 1500.0])
    np.testing.assert_array_equal(table_lib._t_range_nodes(grid, (600, 900)),
                                  [0, 1])
    for bad in ((900, 600), (np.nan, 900), (600,), 'ab'):
        with pytest.raises(ValueError, match='T_range'):
            table_lib._t_range_nodes(grid, bad)
    line = prt.LineFile('x', 'H2O', 18.0, np.array([1.0]), np.array([500.0]),
                        np.linspace(4000.0, 6000.0, 11))
    for bad in ((0, 0.5), (np.nan, 0.5), (-1, 2)):
        with pytest.raises(ValueError, match='positive, finite'):
            line.window(bad)
    start, stop = line.window((1.8, 2.2))
    assert 0 <= start < stop <= 11


# ---------------------------------------------------------------- OL-9
def test_printf_precision_grids_match(tmp_path):
    """A grid printed with '%.5e' (2833.333 -> 2.83333e+03) still matches."""
    t = np.array([500.0, 1000.0, 2833.333, 3000.0])
    # Two species files whose grids differ only in printed precision, so
    # from_dat's grid comparison (_same_values) has to accept them.
    # 'H2O1' is the same chemistry column as 'H2O'.
    full = _write_dat(tmp_path / 'h2o.dat', t=t, sig=_sigma(t))
    short = _write_dat(tmp_path / 'h2o_short.dat', t=t, fmt='{:.5e}',
                       sig=_sigma(t))
    chem = _write_chem(tmp_path / 'chem.dat', t=t)
    cia = _write_cia(tmp_path / 'cia.dat', t=t)
    one = _from_dat(tmp_path, species={'H2O': full}, cia=cia, chem=chem)
    two = _from_dat(tmp_path,
                    species={'H2O': full, 'H2O1': short},
                    cia=cia,
                    chem=chem)
    assert two.temperatures.size == 4
    # The second file doubles the molecules' kappa (to its 6 digits).
    assert np.all(two.log10_kappa > one.log10_kappa)


def test_cia_extra_temperature_blocks_are_selected(tmp_path):
    base = _from_dat(tmp_path).log10_kappa
    t_more = np.array([300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0])
    cia = _write_cia(tmp_path / 'cia_more.dat', t=t_more)
    np.testing.assert_allclose(_from_dat(tmp_path, cia=cia).log10_kappa, base,
                               atol=1e-12)
    t_less = T[:-1]
    cia = _write_cia(tmp_path / 'cia_less.dat', t=t_less)
    with pytest.raises(ValueError, match='no CIA block at'):
        _from_dat(tmp_path, cia=cia)


# ---------------------------------------------------------------- OL-10
def test_descending_wavelengths_are_sorted(tmp_path):
    base = _from_dat(tmp_path)
    lam_desc = LAM[::-1]
    species = {'H2O': _write_dat(tmp_path / 'h2o_desc.dat', lam=lam_desc)}
    cia = _write_cia(tmp_path / 'cia_desc.dat', lam=lam_desc)
    tab = _from_dat(tmp_path, species=species, cia=cia)
    np.testing.assert_allclose(tab.lambdas, base.lambdas, rtol=1e-12)
    np.testing.assert_allclose(tab.log10_kappa, base.log10_kappa, atol=1e-10)


# ---------------------------------------------------------------- pRT
WN = np.sort(1e4 / (2.0 * np.exp(np.arange(200) / 1e4)))
T_PRT = np.array([500.0, 1000.0, 1500.0])
P_PRT = np.array([1e-2, 1e-1, 1.0])


def _write_line(path, sigma, p_bar=P_PRT, t=T_PRT, wn=WN):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('bin_edges', data=wn)
        f.create_dataset('xsecarr', data=sigma)
        f.create_dataset('mol_mass', data=[18.0])
        f.create_dataset('mol_name', data=[b'H2O'])
        f.create_dataset('p', data=p_bar)
        f.create_dataset('t', data=t)
        f.create_dataset('temperature_grid_type', data=[b'regular'])
    return str(path)


def _write_prt_cia(path, wn, t=T_PRT):
    with h5py.File(path, 'w') as f:
        f.create_dataset('alpha', data=np.full((t.size, wn.size), 1e-8))
        f.create_dataset('wavenumbers', data=wn)
        f.create_dataset('t', data=t)
        f.create_dataset('mol_name', data=[b'H2', b'He'])
    return str(path)


def _prt_chem(path):
    lines = ['T(k) #P(bar) mu H2O1 C1O1 H2 He']
    for t in T_PRT:
        for p in P_PRT * 1e5:
            lines.append(f'{t} {p} 2.3 1e-4 3e-4 0.85 0.15')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def test_from_prt_logs_cia_coverage_narrow_grids_and_respects_verbose(
        tmp_path, caplog):
    rng = np.random.default_rng(0)
    h2o = _write_line(tmp_path / 'h2o.h5',
                      10**rng.uniform(-24, -20, (3, 3, WN.size)))
    co = _write_line(tmp_path / 'co.h5',
                     10**rng.uniform(-24, -20, (2, 3, WN.size)),
                     p_bar=np.array([1e-2, 1e-1]))
    cia = _write_prt_cia(tmp_path / 'cia.h5', WN[:100],
                         t=np.array([800.0, 1200.0]))
    chem = _prt_chem(tmp_path / 'chem.dat')
    kw = dict(cia={'H2-He': cia}, rayleigh=False, extra_low_p_bar=())
    with caplog.at_level(logging.DEBUG, logger='striker'):
        opacity.OpacityTable.from_prt(dict(H2O=h2o, CO=co), (1.9, 2.1), chem,
                                      verbose=True, **kw)
    text = {r.levelname: [] for r in caplog.records}
    for r in caplog.records:
        text[r.levelname].append(r.getMessage())
    assert any('get no CIA' in m for m in text['WARNING'])
    assert any('CO covers' in m and 'bar' in m for m in text['INFO'])
    assert any('CIA H2-He covers' in m for m in text['INFO'])
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='striker'):
        opacity.OpacityTable.from_prt(dict(H2O=h2o, CO=co), (1.9, 2.1), chem,
                                      verbose=False, **kw)
    assert not [r for r in caplog.records if r.levelno == logging.INFO]
    assert any('get no CIA' in r.getMessage() for r in caplog.records)


def test_from_prt_stays_near_its_memory_budget(tmp_path):
    """OL-5: an off-grid species (interpolated) within ~1.3x the budget."""
    rng = np.random.default_rng(1)
    wn = np.sort(1e4 / (2.0 * np.exp(np.arange(4000) / 1e4)))
    t = np.linspace(300.0, 3000.0, 10)
    p = np.logspace(-6, 2, 9)
    h2o = _write_line(tmp_path / 'h2o.h5',
                      10**rng.uniform(-24, -20, (p.size, t.size, wn.size)),
                      p_bar=p, t=t, wn=wn)
    co = _write_line(tmp_path / 'co.h5',
                     10**rng.uniform(-24, -20, (p.size, t.size, wn.size)),
                     p_bar=p * 1.3, t=t + 7, wn=wn)
    lines = ['T(k) #P(bar) mu H2O1 C1O1 H2 He']
    for tt in t:
        for pp in p * 1e5:
            lines.append(f'{tt} {pp} 2.3 1e-4 3e-4 0.85 0.15')
    (tmp_path / 'chem.dat').write_text('\n'.join(lines) + '\n',
                                       encoding='utf-8')
    budget = 5e6
    out_bytes = t.size * p.size * wn.size * 8
    tracemalloc.start()
    opacity.OpacityTable.from_prt(dict(H2O=h2o, CO=co), (1.0, 3.0),
                                  str(tmp_path / 'chem.dat'), cia={},
                                  rayleigh=False, extra_low_p_bar=(),
                                  max_memory_gb=budget / 1e9, verbose=False)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak - out_bytes < 1.3 * budget, (peak - out_bytes) / budget


def test_find_file_prefers_the_default_folder(tmp_path):
    data = tmp_path / 'input_data'
    base = data / 'opacities' / 'lines' / 'line_by_line' / 'H2O'
    name = 'H2O__TEST.R1e4.xsec.petitRADTRANS.h5'
    sig = np.ones((3, 3, WN.size)) * 1e-22
    _write_line(base / '1H2-16O' / name, sig)
    want = _write_line(base / '1H2-17O' / name, sig)
    config = tmp_path / 'config.ini'
    config.write_text(
        '[Default files]\n'
        f'opacities/lines/line_by_line/h2o/1h2-17o = {name}\n'
        f'[Paths]\nprt_input_data_path = {data}\n', encoding='utf-8')
    assert prt.find_file('H2O', config_file=str(config)) == want


# ---------------------------------------------------------------- LG-4
def test_check_covers_info_respects_verbose(caplog):
    tab = _small_table()
    table_lib._LOW_P_REPORTED.discard(1.0)
    temp = np.full((2, 3), 700.0)
    pres = np.array([[1e-3, 5.0, 5.0], [1e-3, 5.0, 5.0]])
    mask = np.array([[False, True, True], [False, True, True]])
    with caplog.at_level(logging.INFO, logger='striker'):
        tab.check_covers(temp, pres, mask=mask, verbose=False)
    assert not caplog.records
    with caplog.at_level(logging.INFO, logger='striker'):
        tab.check_covers(temp, pres, mask=mask)
    assert any('isothermal' in r.getMessage() for r in caplog.records)
