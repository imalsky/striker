"""Tests of the emission model cache and the meta it records."""
import functools
import hashlib
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker import spectra
from striker.opacity import table
from striker.rt import emission as emission_lib
from striker.rt import fast_transit, transmission

import analytic_emission as ae


def _warm(lat, lon, z):
    del lat
    return 900.0 + 900.0 * np.exp(-z / 2e6) + 100.0 * np.cos(np.radians(lon))


LAM = np.array([2e-6, 3e-6, 4.5e-6])


@pytest.fixture(scope='module')
def atm():
    return ae.atmosphere(8, 16, 20, _warm, 1.2e7)


def _opac():
    return ae.opacity_table(8.7e-30, LAM)


def _emission(atm_, opac, **kw):
    kw.setdefault('verbose', False)
    return spectra.emission(atm_, opac, ae.R_STAR, ae.T_STAR, **kw)


@pytest.fixture
def _fresh_cache():
    emission_lib.clear_model_cache()
    yield
    emission_lib.clear_model_cache()


@pytest.mark.usefixtures('_fresh_cache')
@pytest.mark.parametrize('radius', ['limb', 'tau=2/3'])
@pytest.mark.parametrize('how', ['reassign', 'in_place'])
def test_cache_follows_in_place_table_edits(atm, radius, how):
    """Editing the table (same object) gives the fresh-cache result."""
    opac = _opac()
    kw = dict(phase=0.0, emitting_radius=radius)
    if radius == 'tau=2/3':
        kw['orbital_distance'] = ae.ORBIT
    before = _emission(atm, opac, **kw).fp_fs_ppm
    if how == 'reassign':
        opac.log10_kappa = opac.log10_kappa + 1.0
    else:
        opac.log10_kappa[...] += 1.0
    edited = _emission(atm, opac, **kw).fp_fs_ppm
    emission_lib.clear_model_cache()
    fresh = _emission(atm, opac, **kw).fp_fs_ppm
    np.testing.assert_array_equal(edited, fresh)
    assert np.max(np.abs(edited / before - 1)) > 1e-3


@pytest.mark.usefixtures('_fresh_cache')
def test_equal_tables_share_a_model(atm):
    _emission(atm, _opac(), phase=0.0)
    _emission(atm, _opac(), phase=0.0)
    assert len(emission_lib._MODEL_CACHE) == 1  # pylint: disable=protected-access


def _count_models(monkeypatch):
    built = []
    real = emission_lib.transmission.TransmissionModel

    def counting(*args, **kw):
        built.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(emission_lib.transmission, 'TransmissionModel',
                        counting)
    return built


def _one_phase_groups(monkeypatch):
    """Splits every call into one group per phase (as a small budget does
    on a large grid)."""
    monkeypatch.setattr(
        emission_lib, '_phase_groups',
        lambda atm_, phases, *a, **k: [
            np.array([i]) for i in range(np.size(phases))
        ])


@pytest.mark.usefixtures('_fresh_cache')
def test_repeated_phase_curve_reuses_every_group(atm, monkeypatch):
    phases = np.linspace(0, 360, 5, endpoint=False)
    _one_phase_groups(monkeypatch)
    groups = phases.size
    built = _count_models(monkeypatch)
    opac = _opac()
    kw = dict(verbose=False)
    first = spectra.phase_curve(atm, opac, ae.R_STAR, ae.T_STAR, phases, **kw)
    assert len(built) == groups
    second = spectra.phase_curve(atm, opac, ae.R_STAR, ae.T_STAR, phases, **kw)
    assert len(built) == groups  # nothing rebuilt
    np.testing.assert_array_equal(first.fp_fs_ppm, second.fp_fs_ppm)
    # An unrelated call: the phase curve's models are dropped.
    _emission(atm, opac, phase=33.0)
    assert len(emission_lib._MODEL_CACHE) == 1  # pylint: disable=protected-access


@pytest.mark.usefixtures('_fresh_cache')
def test_the_cache_stays_under_its_cap(atm, monkeypatch):
    phases = np.linspace(0, 360, 4, endpoint=False)
    _one_phase_groups(monkeypatch)
    opac = _opac()
    one = emission_lib._model_gb(atm, opac, [0.0], {}, np.float32)  # pylint: disable=protected-access
    monkeypatch.setattr(emission_lib, 'MODEL_CACHE_MAX_GB', 2.5 * one)
    spectra.phase_curve(atm,
                        opac,
                        ae.R_STAR,
                        ae.T_STAR,
                        phases,
                        verbose=False)
    assert len(emission_lib._MODEL_CACHE) == 2  # pylint: disable=protected-access


@pytest.mark.usefixtures('_fresh_cache')
def test_thick_top_warning_extrapolates_below_the_table(caplog):
    """kappa(P_min = 1 Pa) = 1e-6 /m, top at ~1e-4 Pa: transparent above."""
    temp = 1200.0
    h = ae.R_GAS * temp / ae.GRAVITY
    atm_ = ae.atmosphere(6, 12, 30, lambda la, lo, z: temp + 0 * z,
                         np.log(1e7 / 1e-4) * h)
    full = ae.opacity_table(1e-6 * ae.K_B * temp, LAM)
    keep = full.pressures >= 1.0
    opac = table.OpacityTable(full.temperatures, full.pressures[keep],
                              full.lambdas, full.log10_kappa[:, keep])
    with caplog.at_level(logging.WARNING, logger='striker'):
        _emission(atm_, opac, phase=180.0, emitting_radius='top')
    assert 'above the grid' not in caplog.text


@pytest.mark.usefixtures('_fresh_cache')
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_thick_top_check_matches_the_gray_table(atm, dtype):
    """Checks the optical depth of a scale height above the top against
    kappa H of the gray table, sigma P / (k T) H, in each precision."""
    sigma = 8.7e-30
    opac = ae.opacity_table(sigma, LAM)
    st = emission_lib.setup(atm, opac, ae.R_STAR, ae.T_STAR, verbose=False,
                            dtype=dtype)
    cols = st.vis[:st.nvis]
    t0 = atm.temperature[:, cols, 0].reshape(-1)
    p0 = atm.pressure[:, cols, 0].reshape(-1)
    p1 = atm.pressure[:, cols, 1].reshape(-1)
    h = (atm.z[0] - atm.z[1]) / np.log(p1 / p0)
    cells = jnp.asarray(np.stack([t0, np.log10(p0), np.log10(h)]), dtype)
    got = np.asarray(
        emission_lib._top_log10_optical_depth(  # pylint: disable=protected-access
            cells, st.tab[0], st.tab[1], st.tab[3]))
    want = np.log10(sigma * p0 / (ae.K_B * t0) * h).max()
    assert got.dtype == dtype and got.shape == LAM.shape
    # (The table is bilinear in T between nodes 2 K apart: 1e-7.)
    np.testing.assert_allclose(got, want, atol=2e-5 if dtype == np.float32
                               else 1e-6, rtol=0)


@pytest.mark.usefixtures('_fresh_cache')
@pytest.mark.parametrize('bad', ['4.88e8', [4.88e8], True])
def test_r_star_must_be_a_number(atm, bad):
    with pytest.raises(ValueError, match='r_star'):
        spectra.transmission(atm, _opac(), bad, verbose=False)


@pytest.mark.usefixtures('_fresh_cache')
def test_meta_records_the_blend_and_the_limb_time(atm, monkeypatch):
    opac = _opac()
    e = _emission(atm, opac, phase=90.0)
    # 'limb' (the default radius): the limb kernel blends ln kappa under
    # the default 'state'. The 'tau=2/3' radii follow it, unless
    # RADII_STATE_BLEND keeps the transmission backend's blend for them.
    assert e.meta['kappa_blend'] == 'log'
    assert _emission(atm, opac, phase=90.0, emitting_radius='tau=2/3'
                     ).meta['kappa_blend'] == 'log'
    with monkeypatch.context() as patch:
        patch.setattr(emission_lib, 'RADII_STATE_BLEND', True)
        assert _emission(atm, opac, phase=90.0, emitting_radius='tau=2/3'
                         ).meta['kappa_blend'] == 'state'
        assert _emission(atm, opac, phase=90.0).meta['kappa_blend'] == 'log'
    assert _emission(atm, opac, phase=90.0,
                     emitting_radius='top').meta['kappa_blend'] is None
    for kw in (dict(), dict(slant_sampling=False)):
        pc = spectra.phase_curve(atm,
                                 opac,
                                 ae.R_STAR,
                                 ae.T_STAR, [0.0, 180.0],
                                 verbose=False,
                                 **kw)
        assert pc.meta['kappa_blend'] == e.meta['kappa_blend']
        assert 0 < pc.meta['emitting_radius_seconds'] <= pc.meta['seconds']


@pytest.fixture(scope='module')
def small():
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 12)
    return (ae.atmosphere(8, 16, 20, lambda la, lo, z: 1200.0 + 0 * la, 4e6),
            ae.opacity_table(8.7e-30, lam))


def test_strided_tables_hash_like_their_contiguous_copy():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(9, 7, 50))
    for view in (a[::2], a[:, ::3], a[..., ::4], a[::-1]):
        h1, h2 = hashlib.blake2b(), hashlib.blake2b()
        emission_lib._hash_array(h1, view, block_bytes=500)  # pylint: disable=protected-access
        h2.update(np.ascontiguousarray(view).tobytes())
        assert h1.digest() == h2.digest()


def test_a_table_edited_during_the_build_is_not_cached(small, monkeypatch):
    """The model isn't cached under a fingerprint that went stale."""
    atm, opac = small
    emission_lib.clear_model_cache()
    calls = iter(range(1000))
    real = emission_lib._table_fingerprint  # pylint: disable=protected-access
    # Each call sees a "different" table, as if edited mid-build.
    monkeypatch.setattr(emission_lib, '_table_fingerprint',
                        lambda o: f'{real(o)}-{next(calls)}')
    spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert not emission_lib._MODEL_CACHE  # pylint: disable=protected-access
    monkeypatch.setattr(emission_lib, '_table_fingerprint', real)
    spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert emission_lib._MODEL_CACHE  # pylint: disable=protected-access
    emission_lib.clear_model_cache()


def test_meta_names_the_reflected_lights_radii_blend(small, monkeypatch):
    atm, opac = small
    plain = spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert plain.meta['kappa_blend'] == 'log'
    assert 'radii_kappa_blend' not in plain.meta
    refl = spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False,
                            orbital_distance=0.04 * 1.496e11)
    assert refl.meta['kappa_blend'] == 'log'
    assert refl.meta['radii_kappa_blend'] == 'log'
    monkeypatch.setattr(emission_lib, 'RADII_STATE_BLEND', True)
    kept = spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False,
                            orbital_distance=0.04 * 1.496e11)
    assert kept.meta['kappa_blend'] == 'log'
    assert kept.meta['radii_kappa_blend'] == 'state'


@pytest.mark.usefixtures('_fresh_cache')
def test_the_radii_blend_the_gas_as_the_limb_unless_set(atm, monkeypatch):
    """The 'tau=2/3' radii are a 'log' transmission model's by default, and
    the default ('state') model's under RADII_STATE_BLEND. The limb sums
    are the same either way."""
    opac = _opac()

    def geometry(method):
        # pylint: disable-next=protected-access
        return emission_lib._emitting_geometry(atm, opac, ae.R_STAR, ae.R0,
                                               [90.0], None, method)

    def reference(blend):
        model = transmission.TransmissionModel(atm, opac, ae.R_STAR,
                                               r_planet=ae.R0, phase=[90.0],
                                               dtype=np.float32,
                                               kappa_blend=blend)
        m = model.model
        # pylint: disable-next=protected-access
        args = model._inputs(atm, None)[0]
        # pylint: disable-next=protected-access
        radius = jax.jit(functools.partial(
            emission_lib._chunk_radius, m=m, r_planet=ae.R0,
            band=fast_transit.latitude_band_widths(m.lat)))
        return np.asarray(radius(m.arrs, args[0], args[1], None, None, None,
                                 ae.R0, 0))[:, :LAM.size]

    radii, _ = geometry('tau=2/3')
    limb_radii, limb = geometry('limb')
    # (On a GPU the limb kernels' float32 walk gives them: 2e-9 here.)
    np.testing.assert_allclose(radii, reference('log'), rtol=1e-8)
    np.testing.assert_array_equal(limb_radii, radii)
    monkeypatch.setattr(emission_lib, 'RADII_STATE_BLEND', True)
    kept, _ = geometry('tau=2/3')
    np.testing.assert_allclose(kept, reference('state'), rtol=1e-12)
    np.testing.assert_array_equal(geometry('limb')[1], limb)
    # The test can fail: the two blends give different radii here (4e-8
    # on this smooth atmosphere).
    assert np.abs(kept / radii - 1.0).max() > 3e-8


@pytest.mark.parametrize('blend', ['log', 'linear', 'state'])
def test_a_zero_top_pressure_stays_finite(small, blend):
    atm, opac = small
    T = jnp.asarray(atm.temperature, float)
    P = np.asarray(atm.pressure, float).copy()
    P[..., np.argmin(P[0, 0])] = 0.0
    P = jnp.asarray(P)
    m = transmission.TransmissionModel(atm, opac, ae.R_STAR, kappa_blend=blend,
                                       dtype=np.float64).model
    assert np.all(np.isfinite(m.depth(T, P)))
    grad = jax.grad(lambda p: m.depth(T, p).sum())(P)
    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(m.limb_emission(T, P)))
