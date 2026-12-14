"""Round-12 bug-hunt regressions: transmission, geometry helpers, utilities."""
import os
import stat

import jax
import numpy as np
import pytest

import test_prt as tp
import test_transmission_doppler as td
from striker import opacity
from striker import results
from striker.opacity import table as table_module
from striker.rt import fast_transit as ft
from striker.rt import flux
from striker.rt import raystrike
from striker.utils import interp, spectral


def test_interp_columns_gradient_is_finite_with_repeated_end_nodes():
    x = np.array([0.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 2.0])
    for xq in (0.5, 1.0, 2.0):
        grad = jax.grad(lambda y_, q=xq: interp.interp_columns(
            jax.numpy.asarray(x), np.array([q]), y_)[0].sum())(
                jax.numpy.asarray(y))
        assert np.isfinite(np.asarray(grad)).all(), xq
    got, = interp.interp_columns(x, [1.0], y)
    assert got[0] == np.interp(1.0, x, y)


@pytest.mark.parametrize('shape', [(1, 8, 5), (8, 5), (4, 8, 5)])
def test_interp_columns_broadcasts_per_column_queries(shape):
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(size=(4, 8, 10)), -1)
    y = rng.uniform(size=(4, 8, 10))
    xq = rng.uniform(size=shape)
    for conv in (np.asarray, jax.numpy.asarray):
        got, = interp.interp_columns(conv(x), conv(xq), conv(y))
        xq_full = np.broadcast_to(xq, (4, 8, 5))
        want = np.array([[np.interp(xq_full[i, j], x[i, j], y[i, j])
                          for j in range(8)] for i in range(4)])
        np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(ValueError, match='at least 1-D'):
        interp.interp_columns(x, 0.5, y)


@pytest.mark.parametrize('bad', [[0.0, 1.0, 2.0], [1.0, 2.0, np.inf],
                                 [-1.0, 1.0, 2.0], [1.0, np.nan, 2.0]])
def test_convolve_refuses_wavelengths_that_are_not_positive_and_finite(bad):
    """0 and inf passed and returned the spectrum unsmoothed; negative and
    NaN crashed on an integer conversion."""
    with pytest.raises(ValueError, match='finite and positive'):
        spectral.convolve_to_resolution(np.array(bad), np.ones(3), 100.0)


def test_band_refuses_a_zero_wavelength():
    """A 0 um entry made the Planck weights NaN, and band() then said the
    throughput was zero."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.array([0.0, 1.0, 2.0]),
                            np.ones((2, 3)), np.ones((2, 3)),
                            np.zeros((2, 3)), dict(t_star=5000.0))
    with pytest.raises(ValueError, match='positive'):
        pc.band(0.0, 2.0)


@pytest.mark.parametrize('shell', ['mid', 'c', 'linear'])
def test_raystrike_takes_pressure_products_in_float64(shell):
    """P0^2 / P1 ('mid') and the shells' sqrt(P_k P_k+1) underflowed
    float32 for P0 < 1e-19 Pa: NaN optical depths."""
    lat, lon = np.array([-45.0, 45.0]), np.arange(4) * 90.0
    alt = np.array([1e6, 5e5, 0.0])
    tab = td._line_table(nw=4)
    shape = (2, 4, 3)
    pressure = np.broadcast_to(np.array([1e-20, 1e-18, 1e-10], np.float32),
                               shape).copy()
    temperature = np.full(shape, 1000.0, np.float32)
    wind = np.zeros(shape, np.float32)
    tau = raystrike.build_raystrike_tau(
        pressure, temperature, wind, wind, lat, lon, td.R0,
        ft.ds_from_alt(alt), np.asarray(tab.wavelength_um) * 1e-6, tab,
        tab.log10_kappa, 90.0, 270.0, shell=shell)
    assert all(np.isfinite(np.asarray(t)).all() for t in tau)


def test_latitude_dphi_has_one_weight_per_latitude():
    """One latitude gave two weights (both ends were built), shape (2,)."""
    for lat in ([10.0], [-30.0, 30.0], [-60.0, 0.0, 60.0]):
        dphi = np.asarray(flux.latitude_dphi(np.array(lat)))
        assert dphi.shape == (len(lat),)
        np.testing.assert_allclose(dphi.sum(), np.pi, rtol=1e-12)


@pytest.mark.parametrize('dtype', [np.float16, np.int32])
def test_prt_to_file_refuses_a_dtype_that_cannot_hold_log10_kappa(
        tmp_path, dtype):
    """prt_to_file wrote float16 (~0.01 dex) and integer (truncated) tables
    that OpacityTable.save refuses; nothing may be written."""
    files = dict(H2O=tp._write_line(tmp_path / 'h2o.h5', tp._sigma(1)))
    chem = tp._write_chem(tmp_path / 'chem.dat')
    out = tmp_path / 'out.h5'
    with pytest.raises(ValueError, match='float32 or float64'):
        opacity.prt_to_file(out, files, (1.9, 2.2), chem, dtype=dtype,
                            cia={}, rayleigh=False, verbose=False)
    assert not out.exists()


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


def test_prt_to_file_failed_build_leaves_no_file(tmp_path, monkeypatch):
    """A failed block build left a partial table at the output path."""
    files = dict(H2O=tp._write_line(tmp_path / 'h2o.h5', tp._sigma(1)))
    chem = tp._write_chem(tmp_path / 'chem.dat')
    out = tmp_path / 'out.h5'

    def fail(self, verbose):
        raise RuntimeError('block failed')
        yield  # pylint: disable=unreachable

    monkeypatch.setattr(opacity.table._PRTBuild, 'blocks', fail)
    with pytest.raises(RuntimeError, match='block failed'):
        opacity.prt_to_file(out, files, (1.9, 2.2), chem, cia={},
                            rayleigh=False, verbose=False)
    assert not out.exists()
    assert not any(p.name.endswith('.tmp') for p in tmp_path.iterdir())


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
