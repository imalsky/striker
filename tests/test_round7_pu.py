"""Round-7 red-team fixes in plotting, utils, results and the top-level API."""
import dataclasses
import logging
import pathlib

import matplotlib

matplotlib.use('Agg')

# pylint: disable=wrong-import-position
import h5py
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from striker import results
from striker.utils import checks
from striker.utils import constants
from striker.utils import log
from striker.utils import spectral
# pylint: enable=wrong-import-position

_trapz = getattr(np, 'trapezoid', None) or np.trapz


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


# ------------------------------------------------------------------- PU-C4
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


def test_save_warns_on_non_hdf5_suffix(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / 'x.npz')
    assert 'HDF5' in caplog.text
    with h5py.File(tmp_path / 'x.npz') as f:
        assert f.attrs['class'] == 'Spectrum'


# ------------------------------------------------------------------- PU-C6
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


def test_phase_curve_spectra_follow_reassignment():
    pc = _phase_curve()
    first = pc.spectra
    assert pc.spectra is first  # cached
    pc.fp_fs_ppm = pc.fp_fs_ppm * 2
    assert pc.spectra is not first
    assert np.array_equal(pc.spectra[1].fp_fs_ppm, pc.fp_fs_ppm[1])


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


def test_normalized_contribution_ignores_nan():
    delta = np.array([[1.0, np.nan], [3.0, 2.0], [np.nan, 2.0]])
    c = results.Contribution(np.arange(2.0), np.arange(3.0),
                             np.full(3, np.nan), delta, np.ones(2), {})
    n = c.normalized
    assert n[:2, 0] == pytest.approx([0.25, 0.75])
    assert n[1:, 1] == pytest.approx([0.5, 0.5])
    assert np.isnan(n[2, 0]) and np.isnan(n[0, 1])


def test_nan_rotation_rate_warns(caplog):
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        checks.warn_if_omega_implausible(float('nan'))
    assert 'not finite' in caplog.text
