"""Tests of the result classes: their checks, derived spectra, and saving and loading."""
import copy
import dataclasses
import json
import logging
import os
import pathlib
import pickle
import stat
import threading

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from striker import results
from striker.atmosphere import clouds
from striker.utils import constants
from striker.utils import log
from striker.utils import paths
from striker.utils import spectral

from test_emission_model_cache import _fresh_cache
from test_plotting_maps import _close_figures


def test_result_classes_compare_by_identity_and_hash():
    """Checks == doesn't raise on numpy fields, and objects are hashable."""
    a = results.Spectrum(np.arange(3.0), np.arange(3.0))
    b = results.Spectrum(np.arange(3.0), np.arange(3.0))
    assert a == a and a != b  # pylint: disable=comparison-with-itself
    assert len({a, b}) == 2
    deck = clouds.gray_deck(1e-2)
    assert deck in [deck]


def test_phase_curve_band_takes_t_star():
    """Checks band works without meta['t_star'] when given t_star=."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.linspace(1.0, 2.0, 5),
                            np.ones((2, 5)), np.ones((2, 5)), np.ones((2, 5)))
    with pytest.raises(ValueError, match='t_star'):
        pc.band(1.0, 2.0)
    np.testing.assert_allclose(pc.band(1.0, 2.0, t_star=5000.0), 1.0)
    assert pc.spectra is pc.spectra  # built once


_trapz = getattr(np, 'trapezoid', None) or np.trapz


@pytest.mark.usefixtures('_close_figures')
def test_save_is_atomic_and_encodes_meta_first(tmp_path):
    path = tmp_path / 's.h5'
    bad = results.Spectrum(np.arange(3.0), np.ones(3), {('a', 'b'): 1})
    with pytest.raises(TypeError, match='JSON'):
        bad.save(path)
    assert not path.exists() and not list(tmp_path.iterdir())
    good = results.Spectrum(np.arange(3.0), np.ones(3), dict(a=1))
    good.save(path)
    with pytest.raises(TypeError):
        bad.save(path, overwrite=True)
    # The old file is intact and no temporary file is left.
    assert results.load(path).meta == dict(a=1)
    assert [p.name for p in tmp_path.iterdir()] == ['s.h5']


@pytest.mark.usefixtures('_close_figures')
def test_save_meta_values(tmp_path):
    meta = dict(jax=jnp.arange(3.0),
                scalar=jnp.float64(2.5),
                path='/abs/dir/p.npz',
                units='/s',
                pathobj=pathlib.Path('/abs/dir/q.npz'))
    r = results.Spectrum(np.arange(3.0), np.ones(3), meta)
    back = results.load(r.save(tmp_path / 'm.h5'))
    assert back.meta['jax'] == [0.0, 1.0, 2.0]
    assert back.meta['scalar'] == 2.5
    assert back.meta['units'] == '/s'
    assert back.meta['path'] == 'p.npz' and back.meta['pathobj'] == 'q.npz'


@pytest.mark.usefixtures('_close_figures')
def test_save_warns_on_non_hdf5_suffix(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / 'x.npz')
    assert 'HDF5' in caplog.text
    with h5py.File(tmp_path / 'x.npz') as f:
        assert f.attrs['class'] == 'Spectrum'


@pytest.mark.usefixtures('_close_figures')
def test_spectrum_phase_deg():
    s = results.Spectrum(np.arange(3.0), np.ones((2, 3)),
                         dict(phase=[-5.0, 5.0]))
    assert np.array_equal(s.phase_deg, [-5.0, 5.0])
    assert results.Spectrum(np.arange(3.0), np.ones(3)).phase_deg is None


def _phase_curve(nw=40):
    wl = np.linspace(1.0, 2.0, nw)
    fp = np.vstack([np.full(nw, 10.0), np.linspace(0.0, 20.0, nw)])
    return results.PhaseCurve(np.array([0.0, 180.0]), wl, fp,
                              np.zeros_like(fp), np.zeros_like(fp),
                              dict(t_star=5000.0))


@pytest.mark.usefixtures('_close_figures')
def test_phase_curve_spectra_follow_reassignment():
    pc = _phase_curve()
    first = pc.spectra
    assert pc.spectra is first  # cached
    pc.fp_fs_ppm = pc.fp_fs_ppm * 2
    assert pc.spectra is not first
    assert np.array_equal(pc.spectra[1].fp_fs_ppm, pc.fp_fs_ppm[1])


@pytest.mark.usefixtures('_close_figures')
def test_band_trapezoid_and_checks():
    pc = _phase_curve()
    # A constant spectrum integrates to itself.
    assert pc.band(1.0, 2.0)[0] == pytest.approx(10.0)
    # Few samples: the trapezoid rule on a linear spectrum with flat
    # weights is exact; np.gradient's edge weights were not.
    flat = dataclasses.replace(pc, meta={})
    wl = pc.wavelength_um
    sel = (wl >= 1.2) & (wl <= 1.3)
    ref = _trapz(pc.fp_fs_ppm[1, sel] / wl[sel] *
                   spectral.planck_nu(constants.C / (wl[sel] * 1e-6), 5000.0),
                   wl[sel]) / _trapz(
                       spectral.planck_nu(constants.C /
                                          (wl[sel] * 1e-6), 5000.0) / wl[sel],
                       wl[sel])
    assert flat.band(1.2, 1.3, t_star=5000.0)[1] == pytest.approx(ref,
                                                                  rel=1e-12)
    with pytest.raises(ValueError, match='shape'):
        pc.band(1.0, 2.0, throughput=np.ones(3))
    with pytest.raises(ValueError, match='zero'):
        pc.band(1.0, 2.0, throughput=np.zeros(40))
    with pytest.raises(ValueError, match='>= 0'):
        pc.band(1.0, 2.0, throughput=-np.ones(40))
    assert pc.band(1.0, 2.0, throughput=lambda w: 0.5)[0] == pytest.approx(
        10.0)


@pytest.mark.usefixtures('_close_figures')
def test_normalized_contribution_ignores_nan():
    delta = np.array([[1.0, np.nan], [3.0, 2.0], [np.nan, 2.0]])
    c = results.Contribution(np.arange(2.0), np.arange(3.0),
                             np.full(3, np.nan), delta, np.ones(2), {})
    n = c.normalized
    assert n[:2, 0] == pytest.approx([0.25, 0.75])
    assert n[1:, 1] == pytest.approx([0.5, 0.5])
    assert np.isnan(n[2, 0]) and np.isnan(n[0, 1])


def _flat_pc(nphase=2, nw=5, **kw):
    wl = np.linspace(1.0, 2.0, nw)
    fp = np.ones((nphase, nw))
    return results.PhaseCurve(np.linspace(0.0, 180.0, nphase), wl, fp, fp,
                              0 * fp, **kw)


def test_result_meta_is_a_private_copy():
    shared = dict(phase=[0.0, 1.0], opacity=dict(name='tab'))
    a = results.Spectrum(np.arange(3.0), np.ones((2, 3)), shared)
    b = results.Spectrum(np.arange(3.0), np.ones((2, 3)), shared)
    a.meta['phase'][0] = 45.0
    a.meta['opacity']['name'] = 'changed'
    assert b.meta['phase'] == [0.0, 1.0] and shared['phase'] == [0.0, 1.0]
    assert shared['opacity']['name'] == 'tab'
    np.testing.assert_array_equal(b.phase_deg, [0.0, 1.0])


def test_phase_curve_spectra_share_no_meta():
    pc = _flat_pc(meta=dict(grid=[1, 2, 3], per_phase=[dict(n=1), dict(n=2)],
                            t_star=4650.0))
    s0, s1 = pc.spectra
    s0.meta['grid'][0] = 99
    assert s1.meta['grid'] == [1, 2, 3] and pc.meta['grid'] == [1, 2, 3]
    assert (s0.meta['n'], s1.meta['n']) == (1, 2)
    assert s1.meta['phase'] == 180.0


def test_phase_curve_checks_shapes():
    wl = np.linspace(1.0, 2.0, 5)
    with pytest.raises(ValueError, match='fp_fs_ppm'):
        results.PhaseCurve(np.array([0.0, 90.0]), wl, np.ones((3, 5)),
                           np.ones((3, 5)), np.ones((3, 5)))
    with pytest.raises(ValueError, match='per_phase'):
        _flat_pc(meta=dict(per_phase=[{}]))
    with pytest.raises(ValueError, match='emitting_radius_m'):
        _flat_pc(emitting_radius_m=np.ones((2, 4)))


@pytest.mark.parametrize('t_star', [0.0, -100.0, np.nan, 'hot'])
def test_band_rejects_bad_t_star(t_star):
    with pytest.raises(ValueError, match='t_star'):
        _flat_pc().band(1.0, 2.0, t_star=t_star)


def test_band_t_star_from_meta_string_and_ascending():
    pc = _flat_pc(meta=dict(t_star='4650'))
    np.testing.assert_allclose(pc.band(1.0, 2.0), 1.0)
    desc = results.PhaseCurve(np.array([0.0]), np.linspace(2.0, 1.0, 5),
                              np.ones((1, 5)), np.ones((1, 5)),
                              np.ones((1, 5)))
    with pytest.raises(ValueError, match='ascending'):
        desc.band(1.0, 2.0, t_star=4650.0)


def test_save_refuses_inconsistent_shapes(tmp_path):
    # Round 9: inconsistent shapes are refused at construction already.
    with pytest.raises(ValueError, match='depth_ppm'):
        results.Spectrum(np.arange(2.0), np.ones(1))
    with pytest.raises(ValueError, match='pressure_bar'):
        results.Contribution(np.arange(2.0), np.arange(3.0), np.ones(2),
                             np.ones((3, 2)), np.ones(2))
    assert not list(tmp_path.iterdir())


def test_save_refuses_string_arrays(tmp_path):
    # Round 11: non-numeric fields are refused at construction already.
    with pytest.raises(ValueError, match='real numbers'):
        results.Spectrum(np.array(['a', 'b']), np.ones(2))
    assert not list(tmp_path.iterdir())


def test_save_expands_user_and_keeps_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    s = results.Spectrum(np.arange(3.0), np.ones(3))
    s.save('~/home.h5')
    assert (tmp_path / 'home.h5').exists()
    assert results.load('~/home.h5').depth_ppm.shape == (3,)
    target = tmp_path / 'real.h5'
    s.save(target)
    link = tmp_path / 'link.h5'
    link.symlink_to(target)
    results.Spectrum(np.arange(3.0), 2 * np.ones(3)).save(link,
                                                          overwrite=True)
    assert link.is_symlink()
    np.testing.assert_array_equal(results.load(target).depth_ppm, 2.0)


def test_load_errors_are_value_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        results.load(tmp_path / 'missing.h5')
    text = tmp_path / 'not.h5'
    text.write_text('hello')
    with pytest.raises(ValueError, match='HDF5'):
        results.load(text)
    good = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path /
                                                             'g.h5')
    with h5py.File(good, 'a') as f:
        f.attrs['meta'] = json.dumps([1, 2])
    with pytest.raises(ValueError, match='not a dict'):
        results.load(good)
    grp = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path /
                                                            'grp.h5')
    with h5py.File(grp, 'a') as f:
        del f['depth_ppm']
        f.create_group('depth_ppm')
    with pytest.raises(ValueError, match='group'):
        results.load(grp)


def _random_pc(nphase=3, nw=4):
    rng = np.random.default_rng(0)
    return results.PhaseCurve(np.linspace(0, 240, nphase),
                              np.linspace(1.0, 2.0, nw),
                              rng.random((nphase, nw)),
                              rng.random((nphase, nw)),
                              np.zeros((nphase, nw)),
                              dict(t_star=4650.0, note='a'))


@pytest.mark.usefixtures('_fresh_cache')
def test_band_rejects_a_bool_t_star():
    with pytest.raises(ValueError, match='t_star'):
        _random_pc().band(1.0, 2.0, t_star=True)


@pytest.mark.usefixtures('_fresh_cache')
def test_band_says_when_the_stellar_weight_vanishes():
    with pytest.raises(ValueError, match='stellar weighting'):
        _random_pc().band(1.0, 2.0, t_star=1.0)


@pytest.mark.usefixtures('_fresh_cache')
def test_band_rejects_nan_wavelengths():
    pc = _random_pc()
    pc.wavelength_um = np.array([1.0, np.nan, 1.5, 2.0])
    with pytest.raises(ValueError, match='finite'):
        pc.band(1.0, 2.0)


@pytest.mark.usefixtures('_fresh_cache')
def test_spectra_are_checked_at_construction():
    with pytest.raises(ValueError, match='inconsistent Spectrum'):
        results.Spectrum(np.linspace(1, 2, 30), np.zeros(29))
    with pytest.raises(ValueError, match='inconsistent EmissionSpectrum'):
        results.EmissionSpectrum(np.linspace(1, 2, 30), np.zeros(30),
                                 np.zeros(29), np.zeros(30))


@pytest.mark.usefixtures('_fresh_cache')
def test_phase_curve_spectra_follow_meta_edits():
    pc = _random_pc()
    assert pc.spectra[0].meta['note'] == 'a'
    pc.meta['note'] = 'b'
    assert pc.spectra[0].meta['note'] == 'b'
    assert pc.spectra is pc.spectra  # kept while nothing changes


@pytest.mark.usefixtures('_fresh_cache')
def test_phase_curve_spectra_are_read_only_views():
    pc = _random_pc()
    s = pc.spectra[1]
    with pytest.raises(ValueError):
        s.fp_fs_ppm[0] = 5.0
    pc.fp_fs_ppm[1, 0] = 7.0
    assert pc.spectra[1].fp_fs_ppm[0] == 7.0
    assert pc.fp_fs_ppm.flags.writeable


@pytest.mark.usefixtures('_fresh_cache')
def test_save_keeps_permissions(tmp_path):
    path = tmp_path / 'pc.h5'
    _random_pc().save(path)
    os.chmod(path, 0o600)
    _random_pc().save(path, overwrite=True)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    np.testing.assert_array_equal(results.load(path).fp_fs_ppm,
                                  _random_pc().fp_fs_ppm)


def _meta_pc(n=2, nw=3, **meta):
    return results.PhaseCurve(phase_deg=np.linspace(0.0, 90.0, n),
                              wavelength_um=np.arange(1.0, nw + 1.0),
                              fp_fs_ppm=np.ones((n, nw)),
                              thermal_flux=np.ones((n, nw)),
                              reflected_flux=np.zeros((n, nw)),
                              meta=dict(meta))


def test_spectra_follow_an_in_place_phase_edit():
    pc = _meta_pc()
    assert pc.spectra[1].meta['phase'] == 90.0
    pc.phase_deg[1] = 45.0
    assert pc.spectra[1].meta['phase'] == 45.0


def test_spectra_follow_reassigned_arrays_even_if_ids_are_reused():
    pc = _meta_pc()
    for value in (45.0, 30.0, 45.0, 30.0) * 25:
        pc.phase_deg = np.array([0.0, value])
        assert pc.spectra[1].meta['phase'] == value


def test_spectra_follow_an_edit_inside_a_large_meta_array():
    pc = _meta_pc(big=np.zeros(5000))
    assert pc.spectra[0].meta['big'][2500] == 0.0
    pc.meta['big'][2500] = 1.0
    assert pc.spectra[0].meta['big'][2500] == 1.0


def test_spectra_are_reused_when_nothing_changed():
    pc = _meta_pc()
    assert pc.spectra is pc.spectra


@pytest.mark.parametrize('kw, match', [
    (dict(wavelength_um=np.ones((1, 5)), depth_ppm=np.ones(5)),
     'wavelength_um'),
    (dict(wavelength_um=np.ones(5), depth_ppm=np.ones((2, 5)),
          meta=dict(phase=[0.0, 1.0, 2.0])), "meta\\['phase'\\]"),
    (dict(wavelength_um=np.ones(5), depth_ppm=np.ones(5),
          depth_evening_ppm=np.ones((2, 5))), 'depth_evening_ppm'),
])
def test_spectrum_checks_its_shapes(kw, match):
    with pytest.raises(ValueError, match=match):
        results.Spectrum(**kw)


def test_a_consistent_multi_phase_spectrum_is_fine():
    results.Spectrum(np.ones(5), np.ones((2, 5)), dict(phase=[0.0, 10.0]))


def test_portable_meta_keeps_units_and_shortens_real_paths(tmp_path):
    from striker.utils import paths  # pylint: disable=import-outside-toplevel
    real = tmp_path / 'sub' / 'table.npz'
    real.parent.mkdir()
    real.write_text('x')
    meta = dict(units='/km/s', other='m/s', file=str(real), obj=real,
                gone='/nowhere/at/all/x.dat', nested=[{'u': '/s'}])
    out = paths.portable_meta(meta)
    assert out['units'] == '/km/s' and out['other'] == 'm/s'
    assert out['nested'][0]['u'] == '/s'
    assert out['file'] == 'table.npz' and out['obj'] == 'table.npz'
    # A path from another machine is shortened too.
    assert out['gone'] == 'x.dat'


def _pc(nphase=2, nw=3, **kw):
    return results.PhaseCurve(np.linspace(0.0, 180.0, nphase),
                              np.linspace(1.0, 2.0, nw), np.ones((nphase, nw)),
                              np.ones((nphase, nw)), np.zeros((nphase, nw)),
                              dict(t_star=4650.0), **kw)


@pytest.mark.parametrize('dup', [copy.deepcopy,
                                 lambda p: pickle.loads(pickle.dumps(p))])
def test_phase_curve_copies_rebuild_their_spectra(dup):
    pc = _pc()
    _ = pc.spectra
    pc2 = dup(pc)
    pc2.fp_fs_ppm[0, 1] = 12345.0
    assert pc2.spectra[0].fp_fs_ppm[1] == 12345.0
    assert pc.spectra[0].fp_fs_ppm[1] == 1.0
    with pytest.raises(ValueError):
        pc2.spectra[0].fp_fs_ppm[0] = 1.0  # still read-only views


def test_list_fields_become_arrays():
    pc = results.PhaseCurve([0.0, 90.0], [1.0, 2.0], [[1.0, 1.0], [1.0, 1.0]],
                            [[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]],
                            dict(t_star=4650.0))
    assert isinstance(pc.fp_fs_ppm, np.ndarray)
    _ = pc.spectra
    pc.fp_fs_ppm[0][0] = 99.0
    assert pc.spectra[0].fp_fs_ppm[0] == 99.0


def test_spectra_follow_an_edit_inside_a_big_meta_array():
    pc = _pc()
    pc.meta['big'] = np.zeros(300_000)
    first = pc.spectra
    assert pc.spectra is first  # nothing changed: reused
    pc.meta['big'][123_456] = 1.0
    again = pc.spectra
    assert again is not first and again[0].meta['big'][123_456] == 1.0


def test_portable_meta_shortens_paths_and_keeps_units(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta = dict(
        drive='/Users/someone/My Drive/opacity.npz',
        arr=np.array(['/Users/someone/secret/a.npz', 'plain']),
        objs=np.array(['/home/x/y/z.h5', 3], dtype=object),
        aset={'/opt/gcm/run', 'b'},
        tup=('/tmp/x', '/km/s'),
        short='/opt/gcm/run',
        units=['/km/s', '/photons/s', '/s', '/m/s/K', '/erg/s/cm^2/A',
               '/W/m^2/Hz', '/cm^-2', '/ppm/day', 'erg/s/cm^2', 'H2O/CO'],
        top=['/tmp', '/usr'],
        url='https://example.org/a/b.npz',
        win='C:\\Users\\x\\a.npz',
    )
    out = paths.portable_meta(meta)
    assert out['drive'] == 'opacity.npz'
    assert out['arr'] == ['a.npz', 'plain']
    assert out['objs'] == ['z.h5', 3]
    assert out['aset'] == ['b', 'run']
    assert out['tup'] == ['x', '/km/s']
    assert out['short'] == 'run'
    assert out['units'] == meta['units']
    assert out['top'] == ['/tmp', '/usr']
    assert out['url'] == meta['url']


def test_portable_path_at_the_root(monkeypatch):
    monkeypatch.chdir(os.path.abspath(os.sep))
    assert paths.portable_path('/Users/someone/project/opacity.npz') == (
        'opacity.npz')


def test_saved_meta_has_no_paths_in_arrays_or_sets(tmp_path):
    r = results.Spectrum(
        np.arange(3.0), np.ones(3),
        dict(f=np.array(['/Users/someone/secret/a.npz']),
             s={'/Users/someone/data/y.npz'}))
    back = results.load(r.save(tmp_path / 's.h5'))
    assert back.meta == dict(f=['a.npz'], s=['y.npz'])


def test_racing_saves_without_overwrite_cannot_both_win(tmp_path):
    target = tmp_path / 'race.h5'
    outcomes = []
    barrier = threading.Barrier(4)

    def go(i):
        r = results.Spectrum(np.arange(3.0), np.full(3, float(i)))
        barrier.wait()
        try:
            r.save(target)
            outcomes.append(('ok', i))
        except FileExistsError:
            outcomes.append(('exists', i))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wins = [i for o, i in outcomes if o == 'ok']
    assert len(wins) == 1
    assert results.load(target).depth_ppm[0] == wins[0]
    assert sorted(p.name for p in tmp_path.iterdir()) == ['race.h5']


def test_read_only_file_is_not_replaced(tmp_path):
    p = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / 'r.h5')
    os.chmod(p, 0o444)
    try:
        if os.access(p, os.W_OK):
            pytest.skip('running as a user who can write read-only files')
        with pytest.raises(PermissionError, match='read-only'):
            results.Spectrum(np.arange(3.0), np.zeros(3)).save(p,
                                                               overwrite=True)
        assert results.load(p).depth_ppm[0] == 1.0
    finally:
        os.chmod(p, 0o644)


def test_long_file_names_save(tmp_path):
    name = 'x' * 245 + '.h5'  # 248 characters: fits, but not with the tmp
    p = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / name)
    assert results.load(p).depth_ppm.shape == (3,)


def test_fields_must_be_real_numbers(tmp_path):
    with pytest.raises(ValueError, match='real numbers'):
        results.Spectrum(np.array(['a', 'b']), np.ones(2))
    with pytest.raises(ValueError, match='real numbers'):
        results.Spectrum(np.arange(2.0), np.ones(2) + 1j)
    p = results.Spectrum(np.arange(2.0), np.ones(2)).save(tmp_path / 's.h5')
    with h5py.File(p, 'a') as f:
        del f['depth_ppm']
        f['depth_ppm'] = np.array([b'x', b'y'])
    with pytest.raises(ValueError, match='real numbers'):
        results.load(p)


def test_load_refuses_links_and_external_data(tmp_path, monkeypatch):
    other = tmp_path / 'other.h5'
    with h5py.File(other, 'w') as f:
        f['data'] = np.array([42.0, 43.0])
    p = results.Spectrum(np.arange(2.0), np.ones(2)).save(tmp_path / 's.h5')
    with h5py.File(p, 'a') as f:
        del f['depth_ppm']
        f['depth_ppm'] = h5py.ExternalLink(str(other), 'data')
    with pytest.raises(ValueError, match='link'):
        results.load(p)
    raw = tmp_path / 'raw.bin'
    np.array([1.0, 2.0]).tofile(raw)
    with h5py.File(p, 'a') as f:
        del f['depth_ppm']
        f.create_dataset('depth_ppm', shape=(2,), dtype='f8',
                         external=[(str(raw), 0, 16)])
    with pytest.raises(ValueError, match='external'):
        results.load(p)
    with h5py.File(p, 'a') as f:
        del f['depth_ppm']
        f['depth_ppm'] = np.ones(2)
    monkeypatch.setattr(results, 'LOAD_MAX_BYTES', 8)
    with pytest.raises(ValueError, match='LOAD_MAX_BYTES'):
        results.load(p)


@pytest.mark.parametrize('attr, value', [
    ('format_version', 'abc'),
    ('format_version', np.nan),
    ('format_version', np.array([1, 2])),
    ('format_version', 1.9),
    ('format_version', -5),
    ('class', np.array([b'Spectrum', b'Spectrum'])),
    ('meta', '[' * 100_000 + ']' * 100_000),
])
def test_crafted_attributes_raise_value_errors(tmp_path, attr, value):
    p = results.Spectrum(np.arange(2.0), np.ones(2)).save(tmp_path / 's.h5')
    with h5py.File(p, 'a') as f:
        f.attrs[attr] = value
    with pytest.raises(ValueError):
        results.load(p)


def test_normalized_handles_zero_and_infinite_columns():
    delta = np.array([[0.0, 1.0, np.inf, 1e-310],
                      [0.0, 3.0, 1.0, 1e-310]], np.float32)
    c = results.Contribution(np.arange(4.0), np.arange(2.0), np.full(2,
                                                                     np.nan),
                             delta, np.zeros(4))
    with np.errstate(all='raise'):
        n = c.normalized
    assert np.all(n[:, 0] == 0.0)
    assert np.allclose(n[:, 1], [0.25, 0.75])
    assert np.allclose(n[:, 2], [1.0, 0.0])
    assert np.all(np.isfinite(n))
    d64 = delta.astype(float)
    d64[:, 3] = 1e-310
    n64 = results.Contribution(np.arange(4.0), np.arange(2.0),
                               np.full(2, np.nan), d64,
                               np.zeros(4)).normalized
    assert np.allclose(n64[:, 3], 0.5)


def test_band_warns_when_it_covers_little_of_the_band(caplog):
    pc = _pc(nw=11)  # 1.0 to 2.0 um in 0.1 um steps
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        pc.band(1.2, 1.8)
    assert 'cover' not in caplog.text
    with caplog.at_level(logging.WARNING, logger='striker'):
        pc.band(0.5, 1.3)
    assert 'cover only' in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        pc.band(1.15, 1.55)
    assert 'cover only' in caplog.text


def test_more_shape_checks():
    wl, one = np.arange(3.0), np.ones(3)
    with pytest.raises(ValueError, match='column_area_m2'):
        results.EmissionSpectrum(wl, one, one, one,
                                 column_thermal=np.ones((3, 2, 4)),
                                 column_area_m2=np.ones((2, 5)))
    with pytest.raises(ValueError, match='column_reflected'):
        results.EmissionSpectrum(wl, one, one, one,
                                 column_thermal=np.ones((3, 2, 4)),
                                 column_reflected=np.ones((3, 2, 5)))
    with pytest.raises(ValueError, match='limb_intensity'):
        results.EmissionSpectrum(wl, one, one, one,
                                 limb_intensity=np.ones((9, 3)))
    with pytest.raises(ValueError, match='limb_area_m2'):
        results.EmissionSpectrum(wl, one, one, one,
                                 limb_intensity=np.ones((2, 4, 5, 3)),
                                 limb_area_m2=np.ones((4, 6)))
    with pytest.raises(ValueError, match='baseline'):
        results.Contribution(wl, np.arange(2.0), np.ones(2), np.ones((2, 3)),
                             np.ones(4))
    with pytest.raises(ValueError, match='per_phase'):
        _pc().__class__(np.array([0.0, 1.0]), wl, np.ones((2, 3)),
                        np.ones((2, 3)), np.ones((2, 3)),
                        dict(per_phase=[1, 2]))
    with pytest.raises(ValueError, match='dict'):
        results.Spectrum(wl, one, ['not', 'a', 'dict'])
    with pytest.raises(ValueError, match='required'):
        results.Spectrum(None, one)
    with pytest.raises(ValueError, match='non-finite'):
        results.Spectrum(np.array([1.0, np.nan, 3.0]), one)


def test_band_refuses_a_zero_wavelength():
    """A 0 um entry made the Planck weights NaN, and band() then said the
    throughput was zero."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.array([0.0, 1.0, 2.0]),
                            np.ones((2, 3)), np.ones((2, 3)),
                            np.zeros((2, 3)), dict(t_star=5000.0))
    with pytest.raises(ValueError, match='positive'):
        pc.band(0.0, 2.0)
