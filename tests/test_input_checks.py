"""Input checks of the cloud and opacity-table modules."""
import types
import warnings

import numpy as np
import pytest

import test_opacity as to
import test_prt as tp
from striker import opacity
from striker.atmosphere import clouds
from striker.atmosphere import rm_clouds
from striker.opacity import chimera
from striker.opacity import prt
from striker.opacity import table as table_module


@pytest.mark.parametrize('which, bad', [('albedo', np.nan), ('albedo', 1.5),
                                        ('asymmetry', np.nan),
                                        ('asymmetry', -1.5)])
def test_cloud_albedo_and_asymmetry_refuse_nan_and_out_of_range(which, bad):
    """Checks a NaN albedo or asymmetry is refused like an out-of-range one."""
    w = np.array([1.0, 2.0])
    good = clouds.Cloud(np.ones((1, 1, 3)), albedo=0.5, asymmetry=0.1)
    good.albedo_on(w), good.asymmetry_on(w)
    for value in (bad, lambda x: np.full_like(x, bad)):
        c = clouds.Cloud(np.ones((1, 1, 3)), **{which: value})
        with pytest.raises(ValueError, match=f'{which} must be in'):
            getattr(c, f'{which}_on')(w)


# ---------------------------------------------------- the opacity readers
# (the pytest fixtures' helpers of the build tests write the synthetic files)
@pytest.fixture(name='dat')
def _dat(tmp_path):
    """Paths of a .dat species table, a chemistry table and a CIA table."""
    return dict(species=to._write_dat(tmp_path / 'a.dat', to._sigma(0)),
                chem=to._write_chem(tmp_path / 'chem.dat'),
                cia=to._write_cia(tmp_path / 'cia.dat'))


def test_from_dat_names_a_species_on_another_grid(tmp_path, dat, monkeypatch):
    """Checks a second species on another (T, P) grid is named, not crashed."""
    monkeypatch.setattr(to, 'T_GRID', to.T_GRID[:2])
    sigma = 10.0**np.random.default_rng(1).uniform(-28, -24, (2, 3, 6))
    other = to._write_dat(tmp_path / 'b.dat', sigma)
    with pytest.raises(ValueError, match='grid differs from'):
        opacity.OpacityTable.from_dat({
            'H2O': dat['species'],
            'CO': other
        },
                                      dat['cia'],
                                      dat['chem'],
                                      verbose=False)


def test_from_dat_one_wavelength_warns_of_nothing(tmp_path, dat):
    """Checks n_lambda=1 gives a table without a divide-by-zero warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        table = opacity.OpacityTable.from_dat({'H2O': dat['species']},
                                              dat['cia'],
                                              dat['chem'],
                                              n_lambda=1,
                                              verbose=False)
    assert table.lambdas.size == 1


def test_check_covers_refuses_non_positive_temperature():
    """Checks T <= 0 counts as a bad cell (no divide by zero)."""
    table = opacity.OpacityTable(to.T_GRID, to.P_GRID, to.LAM,
                                 np.zeros((3, 3, 6)))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for t in (0.0, -5.0):
            assert not table.check_covers(np.array([t, 1000.0]),
                                          np.array([1e3, 1e3]))


def test_grid_matches_compares_tiny_pressures_relatively(tmp_path, dat,
                                                         monkeypatch):
    """Checks 1e-9 Pa and 5e-9 Pa are different nodes (no absolute slack)."""
    monkeypatch.setattr(to, 'P_GRID', np.array([1e-9, 1e4, 1e5]))
    path = to._write_dat(tmp_path / 'tiny.dat', to._sigma(0))
    chem = types.SimpleNamespace(temperatures=to.T_GRID,
                                 pressures=np.array([5e-9, 1e4, 1e5]))
    assert not table_module._grid_matches(path, chem)
    chem.pressures = np.array([1e-9, 1e4, 1e5])
    assert table_module._grid_matches(path, chem)


def test_cia_refuses_descending_temperatures(dat):
    """Checks CIA temperatures out of order are refused (they misalign chem)."""
    chem = chimera.Chem(dat['chem'])
    args = (dat['cia'], to.P_GRID, None, 3, 3, chem, ['H2-H2'])
    chimera.CIA(*args, temperatures=to.T_GRID)
    with pytest.raises(ValueError, match='CIA temperatures'):
        chimera.CIA(*args, temperatures=to.T_GRID[::-1])
    with pytest.raises(ValueError, match='npres'):
        chimera.CIA(dat['cia'], to.P_GRID, None, 3, 5, chem, ['H2-H2'])


def test_nan_grids_and_abundances_are_refused():
    """Checks NaN in a grid or an abundance is refused, not passed on."""
    with pytest.raises(ValueError, match='must lie in'):
        chimera.check_abundance('H2', np.full((3, 3), np.nan))
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match='finite'):
            chimera._ascending_order(np.array([1.0, bad, 3.0]), 'f.dat',
                                     'temperatures')


@pytest.mark.parametrize('field, value', [
    ('wn', 0.0),
    ('wn', np.nan),
    ('t', np.nan),
    ('t', np.inf),
    ('p_bar', np.nan),
])
def test_line_file_refuses_non_finite_or_zero_grids(tmp_path, field, value):
    """Checks a pRT line file with a NaN, inf or zero wavenumber is refused."""
    kw = {}
    if field == 'wn':
        kw['wn'] = tp.WN.copy()
        kw['wn'][0 if value == 0 else 5] = value
    elif field == 't':
        kw['t'] = np.array([500.0, 1000.0, value])
    else:
        kw['p_bar'] = np.array([1e-2, value, 1.0])
    path = tp._write_line(tmp_path / 'l.h5', tp._sigma(1), **kw)
    with pytest.raises(ValueError, match='finite|positive'):
        prt.LineFile.open(path)


def test_prt_extra_pressures_are_checked_before_writing(tmp_path):
    """Checks prt_to_file refuses a bad extra_low_p_bar, writing nothing."""
    files = dict(H2O=tp._write_line(tmp_path / 'h2o.h5', tp._sigma(1)))
    chem = tp._write_chem(tmp_path / 'chem.dat')
    out = tmp_path / 'out.h5'
    for extra in ((0.0, 1e-8), (1e-8, 1e-8), (np.nan, )):
        with pytest.raises(ValueError, match='extra_low_p_bar'):
            opacity.prt_to_file(str(out),
                                files, (1.9, 2.2),
                                chem,
                                cia={},
                                rayleigh=False,
                                extra_low_p_bar=extra,
                                verbose=False)
        assert not out.exists()


def _write_pca_dir(path):
    """Writes a tiny PCA table set (2 components) and its chemistry."""
    rng = np.random.default_rng(0)
    temperatures = np.array([500.0, 1000.0, 1500.0])
    p_bar = np.logspace(-3, 1, 3)
    wno = np.linspace(4000.0, 10000.0, 301)
    np.save(path / 'wno.npy', wno)
    np.savetxt(path / 'temperatures.txt', temperatures)
    np.savetxt(path / 'pressures.txt', p_bar)
    for name in ('H2O', 'H2H2', 'H2He'):
        vectors = np.ones((temperatures.size, 2))
        coeffs = np.zeros((wno.size, 2, p_bar.size))
        coeffs[:, 0, :] = -27.0 + 0.1 * rng.normal(size=(wno.size, p_bar.size))
        np.save(path / f'{name}_vectors.npy', vectors)
        np.save(path / f'{name}_pca_coeffs.npy', coeffs)
    lines = ['T(k) #P(bar) mu H2 He H2O1']
    for t in temperatures:
        for p in p_bar * 1e5:
            lines.append(f'{t} {p} 2.3 0.85 0.15 1e-4')
    (path / 'chem.dat').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path), str(path / 'chem.dat')


def test_from_pca_sampling_and_cia_arguments(tmp_path):
    """Checks from_pca refuses stride with resolution and takes cia=None."""
    pca, chem = _write_pca_dir(tmp_path)
    kw = dict(rayleigh=False, extra_low_p_bar=(), verbose=False)
    with pytest.raises(ValueError, match='not both'):
        opacity.OpacityTable.from_pca(pca, ['H2O'], (1.2, 1.6), chem,
                                      stride=5, resolution=100, **kw)
    plain = opacity.OpacityTable.from_pca(pca, ['H2O'], (1.2, 1.6), chem,
                                          cia=None, **kw)
    assert plain.meta['stride'] == 1 and plain.meta['cia'] == []
    strided = opacity.OpacityTable.from_pca(pca, ['H2O'], (1.2, 1.6), chem,
                                            cia=(), stride=4, **kw)
    assert strided.lambdas.size < plain.lambdas.size
    with pytest.raises(ValueError, match='extra_low_p_bar'):
        opacity.OpacityTable.from_pca(pca, ['H2O'], (1.2, 1.6), chem,
                                      **dict(kw, extra_low_p_bar=(0.0, )))


# ------------------------------------------------- clouds and rm_clouds
def _binned(**kw):
    """A 2 x 2 x 2 BinnedCloud with two table rows and three wavelengths."""
    args = dict(field=np.ones((2, 2, 2)),
                bin=np.zeros((2, 2, 2), int),
                ext=np.ones((2, 3)),
                albedo=np.zeros((2, 3)),
                asymmetry=np.zeros((2, 3)),
                table_wavelength_um=[1.0, 2.0, 3.0])
    args.update(kw)
    return clouds.BinnedCloud(**args)


def test_prepare_refuses_bad_bins_and_table_shapes():
    """Checks prepare names a bin outside the table and mismatched tables."""
    T = np.full((2, 2, 2), 1000.0)
    P = np.full((2, 2, 2), 1e5)
    w = [1.0, 2.0, 3.0]
    assert clouds.prepare(_binned(), T, P, w).ext.shape == (1, 2, 3)
    for bad in (99, -1):
        with pytest.raises(ValueError, match='table rows'):
            clouds.prepare(_binned(bin=np.full((2, 2, 2), bad)), T, P, w)
    for name, shape in (('albedo', (1, 3)), ('asymmetry', (2, 4)),
                        ('ext', (2, 2))):
        with pytest.raises(ValueError, match='must be'):
            clouds.prepare(_binned(**{name: np.ones(shape)}), T, P, w)


@pytest.mark.parametrize('which, bad', [('albedo', np.nan), ('albedo', 7.0),
                                        ('albedo', -0.1),
                                        ('asymmetry', np.nan),
                                        ('asymmetry', -5.0),
                                        ('asymmetry', 1.5)])
def test_binned_cloud_tables_refuse_nan_and_out_of_range(which, bad):
    """Checks BinnedCloud's albedo and asymmetry tables are range-checked.

    Cloud refuses these values; the tables went into the optics unchecked.
    """
    T = np.full((2, 2, 2), 1000.0)
    P = np.full((2, 2, 2), 1e5)
    w = [1.0, 2.0, 3.0]
    ok = {'albedo': np.full((2, 3), 1.0), 'asymmetry': np.full((2, 3), -1.0)}
    clouds.prepare(_binned(**ok), T, P, w)  # the end values are valid
    # The RM Mie tables hold albedos up to 1 + 6e-13: valid input.
    clouds.prepare(_binned(albedo=np.full((2, 3), 1 + 6e-13)), T, P, w)
    table = np.zeros((2, 3))
    table[1, 2] = bad
    with pytest.raises(ValueError, match=f'{which} table must be in'):
        clouds.prepare(_binned(**{which: table}), T, P, w)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1.0])
def test_cloud_extinction_tables_and_factors_are_checked(bad):
    """Checks a negative or non-finite BinnedCloud ext, Cloud spectrum or
    albedo factor is refused when the clouds are prepared.

    A NaN reached the spectra and was blamed on float32 overflow; a weak
    negative one gave finite, wrong depths and fluxes.
    """
    T = np.full((2, 2, 2), 1000.0)
    P = np.full((2, 2, 2), 1e5)
    w = [1.0, 2.0, 3.0]
    ext = np.ones((2, 3))
    ext[1, 2] = bad
    with pytest.raises(ValueError, match='ext table must be finite'):
        clouds.prepare(_binned(ext=ext), T, P, w)
    with pytest.raises(ValueError, match='spectrum must be finite'):
        clouds.prepare(
            clouds.Cloud(np.ones(T.shape), spectrum=lambda x: np.full_like(
                x, bad)), T, P, w)
    with pytest.raises(ValueError, match='albedo_field must be finite'):
        clouds.prepare(
            clouds.Cloud(np.ones(T.shape), albedo=0.5,
                         albedo_field=np.full(T.shape, bad)), T, P, w)
    if not np.isfinite(bad):
        with pytest.raises(ValueError, match='asymmetry_field must be'):
            clouds.prepare(
                clouds.Cloud(np.ones(T.shape), asymmetry=0.3,
                             asymmetry_field=np.full(T.shape, bad)), T, P, w)
    clouds.prepare(clouds.Cloud(np.ones(T.shape), albedo=0.5,
                                albedo_field=np.full(T.shape, 3.0)), T, P, w)


def test_cell_optics_refuses_an_unknown_weighting():
    """Checks a g0_weighting typo is not read as 'extinction'."""
    args = [np.ones((1, 1)), np.zeros((1, 1), int), np.ones((1, 1)),
            np.ones((1, 1)), np.ones((1, 1, 1)), np.full((1, 1, 1), 0.5),
            np.full((1, 1, 1), 0.5)]
    for good in ('scattering', 'extinction'):
        clouds.cell_optics(*args, good)
    with pytest.raises(ValueError, match="'scatter'"):
        clouds.cell_optics(*args, 'scatter')


@pytest.mark.parametrize('p_bar', [[1e-5, np.nan], [1e-5, np.inf],
                                   [1e-4, 1e-5]])
def test_rm_cloud_tau_refuses_non_finite_or_flipped_pressures(p_bar):
    """Checks NaN, inf and flipped pressures are refused up front."""
    with pytest.raises(ValueError, match='finite, positive and strictly'):
        rm_clouds.rm_cloud_tau(np.full((1, 1, 2), 1000.0), np.array(p_bar),
                               10.0, 3600.0, [1e-4] * 10, 1.0, 5, 1.0)


def test_cloud_remap_uses_each_end_levels_own_spacing():
    """Checks a non-uniform altitude grid gives the bottom cell its own height.

    The bottom cell used the top spacing, so a thin bottom layer was diluted.
    """
    tau = np.full((1, 1, 4), 0.1)
    z_nat = np.array([[[3000.0, 2000.0, 1000.0, 0.0]]])
    dz = np.full((1, 1, 4), 1000.0)
    zq = np.array([2500.0, 1500.0, 600.0, 100.0])
    kappa = np.asarray(rm_clouds._conservative_remap(tau, z_nat, dz, zq))
    # Cell edges: 3000 (top), 2000, 1050, 350, -150 (below the column).
    # The bottom cell spans 350 m of the column (tau 0.1 per 1000 m) over
    # its own height of 500 m.
    np.testing.assert_allclose(kappa[0, 0], [1e-4, 1e-4, 1e-4, 0.035 / 500.0],
                               rtol=1e-12)
