"""Round-11 red-team fixes: results, paths, log, JAX version check."""
import copy
import logging
import os
import pickle
import threading

import h5py
import numpy as np
import pytest

import striker
from striker import results
from striker.utils import log
from striker.utils import paths


def _pc(nphase=2, nw=3, **kw):
    return results.PhaseCurve(np.linspace(0.0, 180.0, nphase),
                              np.linspace(1.0, 2.0, nw), np.ones((nphase, nw)),
                              np.ones((nphase, nw)), np.zeros((nphase, nw)),
                              dict(t_star=4650.0), **kw)


# --------------------------------------------- RS-1: copies drop the cache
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


# -------------------------------------------- RS-2 to RS-5, R-10: paths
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


# ------------------------------------------------- RS-6 to RS-8: save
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


# ------------------------------------------- RS-9 to RS-11: load hardening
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


# ------------------------------------------------ RS-12: normalized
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


# ------------------------------------------------ RS-13: band coverage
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


# ------------------------------------------------ RS-14: shape checks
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


# ----------------------------------------- R-6: stdlib setLevel kept
def test_stdlib_set_level_during_another_threads_at_level_is_kept():
    logger = logging.getLogger('striker')
    before = log.level()
    inside, release = threading.Event(), threading.Event()

    def worker():
        with log.at_level('DEBUG'):
            inside.set()
            release.wait(5)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert inside.wait(5)
        logger.setLevel(logging.ERROR)
        release.set()
        t.join(5)
        assert logger.level == logging.ERROR
        assert log.level() == logging.ERROR
    finally:
        release.set()
        t.join(5)
        log.set_level(before)


# ------------------------------------------------- TU-7: JAX version
def test_old_jax_is_refused_clearly():
    with pytest.raises(ImportError, match='0.12.1'):
        striker._check_jax_version('0.4.31')  # pylint: disable=protected-access
    striker._check_jax_version('0.12.1')  # pylint: disable=protected-access
    striker._check_jax_version('0.12.2rc1')  # pylint: disable=protected-access
