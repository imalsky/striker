"""Tests of the limb emission model: its kernel against a loop over the rays,
decks, low pressures, batching and its input checks."""
import gc
import logging
import threading
import weakref

import jax.numpy as jnp
import numpy as np
import pytest

from striker import spectra
from striker.atmosphere import clouds as clouds_lib
from striker.opacity import table
from striker.rt import emission as emission_lib
from striker.rt import fast_transit
from striker.rt import transmission
from striker.utils import log as log_lib

import analytic_emission as ae
import reference_geometry


def _hot_bottom(lat, lon, z):
    """1800 K at the bottom, ~900 K at the top, warmer toward lon 0."""
    del lat
    return 900.0 + 900.0 * np.exp(-z / 2e6) + 100.0 * np.cos(np.radians(lon))


@pytest.fixture(scope='module')
def small_rays():
    """An 8 x 16 x 20 analytic atmosphere and a 3-wavelength gray table."""
    atm = ae.atmosphere(8, 16, 20, _hot_bottom, 1.2e7)
    lam = np.array([2e-6, 3e-6, 4.5e-6])
    return atm, ae.opacity_table(8.7e-30, lam)


def _model(atm, opac, phases, **kw):
    return transmission.TransmissionModel(atm,
                                          opac,
                                          ae.R_STAR,
                                          phase=phases,
                                          dtype=np.float64,
                                          **kw)


def _brute_limb(m, T, P):
    """Transit3D.limb_emission as a float64 loop over every ray."""
    pre = m.prepare(jnp.asarray(T), jnp.asarray(P))
    # pylint: disable=protected-access
    K = np.asarray(reference_geometry.kappa_on_pairs(m, pre, m.arrs, 0), float)
    K = K.reshape(-1, K.shape[-1])[:, :m.nw]
    tav = np.asarray(pre['tav'], float).reshape(-1)
    nl, nt = m.nlat, m.ntau
    nf = -(-nt // 2)
    area, _ = fast_transit.limb_weights_levels(m.alt, m.r_planet, m.r_star,
                                               m.lat)
    nu = ae.C / (m.wl * 1e-6)
    out = np.zeros((len(m.phases), m.nw))
    for q in range(len(m.phases)):
        idx, wts = m._crossing_rows(q)
        wts = np.asarray(wts, float)
        wsum = wts.sum(-1)
        # The gas's kappa blended between the crossing's cells in log
        # kappa (round 8), times the crossing's path length.
        what = np.where(wsum[:, None] > 0,
                        wts / np.where(wsum > 0, wsum, 1)[:, None], 0.0)
        dtau = wsum[:, None] * np.exp(
            np.einsum('sw,swn->sn', what, np.log(K[idx])))
        t = np.where(wsum > 0, (tav[idx] * wts).sum(-1) /
                     np.where(wsum > 0, wsum, 1), 1.0)
        with np.errstate(over='ignore'):  # (Padding crossings: T = 1 K.)
            b = 2 * ae.H_P * nu**3 / ae.C**2 / np.expm1(
                ae.H_P * nu / (ae.K_B * t[:, None]))
        dtau = dtau.reshape(nl, 2, nf, 2, nt + 1, -1)
        b = b.reshape(nl, 2, nf, 2, nt + 1, -1)
        for l in range(nl):
            for limb in range(2):
                near, far = (0, 1) if limb == 0 else (1, 0)
                for r in range(nf):
                    for j, sel in ((r, slice(0, r + 1)),
                                   (nt - 1 - r, slice(r + 1, nt + 1))):
                        if j == r and sel.start == r + 1:
                            continue  # The middle ray's second copy.
                        dn = dtau[l, limb, r, near, sel]
                        df = dtau[l, limb, r, far, sel]
                        bn = b[l, limb, r, near, sel]
                        bf = b[l, limb, r, far, sel]
                        intensity = 0.0
                        before = 0.0
                        for k in range(dn.shape[0]):
                            intensity = intensity + bn[k] * -np.expm1(
                                -dn[k]) * np.exp(-before)
                            before = before + dn[k]
                        tau_n = before
                        behind = 0.0
                        for k in range(df.shape[0] - 1, -1, -1):
                            intensity = intensity + bf[k] * -np.expm1(
                                -df[k]) * np.exp(-(tau_n + behind))
                            behind = behind + df[k]
                        out[q] += area[l, j] * intensity
    return out


def test_limb_kernel_matches_a_loop_over_the_rays(small_rays):
    """The folded float32 kernel against a float64 loop (two phases)."""
    atm, opac = small_rays
    # The loop reads the per-pair kappa, which kappa_blend='state' doesn't
    # build; the limb blends ln kappa under both, so their sums agree.
    model = _model(atm, opac, [150.0, 200.0], kappa_blend='log')
    T, P = (np.asarray(x, float) for x in (atm.temperature, atm.pressure))
    m = model.model
    got = m.limb_emission(jnp.asarray(T), jnp.asarray(P))
    np.testing.assert_allclose(got, _brute_limb(m, T, P), rtol=2e-5)
    state = _model(atm, opac, [150.0, 200.0], kappa_blend='state').model
    np.testing.assert_allclose(
        state.limb_emission(jnp.asarray(T), jnp.asarray(P)), got, rtol=1e-6)


def test_limb_sums_do_not_depend_on_the_kernel_budget(small_rays):
    """max_memory_gb changes only how many wavelengths go per gather."""
    atm, opac = small_rays
    m = _model(atm, opac, [180.0]).model
    T, P = (jnp.asarray(x, float) for x in (atm.temperature, atm.pressure))
    a = m.limb_emission(T, P, max_memory_gb=1e-6)
    b = m.limb_emission(T, P, max_memory_gb=10.0)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_phase_groups_give_the_same_phase_curve(small_rays):
    """A tiny budget splits the phases up front; the numbers don't move."""
    atm, opac = small_rays
    phases = np.arange(0.0, 360.0, 45.0)
    args = (atm, opac, ae.R_STAR, atm.meta['r_bottom'], phases)
    one = emission_lib._emitting_geometry(  # pylint: disable=protected-access
        *args, max_memory_gb=10.0, need_radii=True)
    # A budget with room for about 4 phases' crossing layouts.
    rows, width = fast_transit.crossing_layout_shape(atm.lat.size, atm.z.size)
    per_phase = rows * width * 8 / 1e9
    batch = fast_transit.batch_bytes_per_wavelength(
        atm.lat.size, atm.lon.size * atm.z.size, rows, width, 4, False, 4) * 3
    # pylint: disable-next=protected-access
    budget = (fast_transit._FIXED_GB + fast_transit._BUILD_COPIES * per_phase +
              4.5 * per_phase + batch / 1e9) / 0.75
    # pylint: disable-next=protected-access
    groups = emission_lib._phase_groups(atm, atm.meta['r_bottom'], phases,
                                        budget, np.float32, 3, True)
    assert len(groups) > 1
    np.testing.assert_array_equal(np.concatenate(groups), np.arange(8))
    many = emission_lib._emitting_geometry(  # pylint: disable=protected-access
        *args, max_memory_gb=budget, need_radii=True)
    np.testing.assert_allclose(many[0], one[0], rtol=1e-6)
    np.testing.assert_allclose(many[1], one[1], rtol=1e-6)


def test_emission_passes_max_memory_gb_to_the_limb_model(small_rays):
    """A budget too small for one phase raises, naming emission()'s knob."""
    atm, opac = small_rays
    with pytest.raises(ValueError, match='max_memory_gb= to emission'):
        spectra.emission(atm,
                         opac,
                         ae.R_STAR,
                         ae.T_STAR,
                         verbose=False,
                         orbital_distance=ae.ORBIT,
                         max_memory_gb=1e-4)


def test_doppler_limb_falls_back_on_a_slightly_uneven_grid(caplog):
    """A grid 0.2 px off ln-uniform: unshifted limb rays and a warning."""
    nw = 200
    step = 2e-5 * (1 + 0.002 * np.linspace(-1, 1, nw - 1))
    lam = np.exp(np.log(2e-6) + np.concatenate([[0], np.cumsum(step)]))
    atm = ae.atmosphere(8, 16, 20, _hot_bottom, 1.2e7)
    atm.meta['omega'] = 2 * np.pi / (3 * 86400)
    with caplog.at_level(logging.WARNING, logger='striker'):
        e = spectra.emission(atm,
                             ae.opacity_table(8.7e-30, lam),
                             ae.R_STAR,
                             ae.T_STAR,
                             verbose=False,
                             doppler=True)
    assert np.all(np.isfinite(e.fp_fs_ppm))
    assert 'not Doppler-shifted' in caplog.text


def test_r_star_in_cm_for_an_m_dwarf_warns(small_rays, caplog):
    """0.12 R_sun given in cm: the planet covers ~1e-5 of 'the star'."""
    atm, opac = small_rays
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm, opac, 0.12 * 6.957e8 * 100, verbose=False)
    assert 'is r_star in cm' in caplog.text


def test_phase_curve_returns_columns(small_rays):
    """Each phase's columns and limb rays add up to its Fp/Fs."""
    atm, opac = small_rays
    pc, spectra_ = spectra.phase_curve(atm,
                                       opac,
                                       ae.R_STAR,
                                       ae.T_STAR,
                                       phases=[90.0, 180.0],
                                       verbose=False,
                                       dtype=np.float64,
                                       return_columns=True)
    star = ae.planck(np.asarray(opac.lambdas, float),
                     ae.T_STAR) * np.pi * ae.R_STAR**2
    for k, e in enumerate(spectra_):
        disc = np.einsum('wlm,lm->w', e.column_thermal, e.column_area_m2)
        limb = np.einsum('klzw,lz->w', e.limb_intensity, e.limb_area_m2)
        np.testing.assert_allclose(1e6 * (disc + limb) / star,
                                   pc.fp_fs_ppm[k],
                                   rtol=1e-6)
    plain = spectra.phase_curve(atm,
                                opac,
                                ae.R_STAR,
                                ae.T_STAR,
                                phases=[90.0, 180.0],
                                verbose=False,
                                dtype=np.float64)
    np.testing.assert_allclose(pc.fp_fs_ppm, plain.fp_fs_ppm, rtol=1e-12)


def test_transmission_contribution_takes_transmission_keywords(small_rays):
    """verbose= and check_opacity_range= pass; raystrike is refused."""
    atm, opac = small_rays
    c = spectra.transmission_contribution(atm,
                                          opac,
                                          ae.R_STAR,
                                          by='lat',
                                          verbose=False,
                                          check_opacity_range=False)
    assert c.delta.shape[0] == atm.lat.size
    with pytest.raises(ValueError, match="backend='fast'"):
        spectra.transmission_contribution(atm,
                                          opac,
                                          ae.R_STAR,
                                          backend='raystrike')


def _iso(lat, lon, z):
    del lat, lon
    return 1200.0 + 0.0 * z


LAM = np.array([2e-6, 3e-6, 4.5e-6])


@pytest.fixture(scope='module')
def small():
    """An 8 x 16 x 20 analytic atmosphere and a 3-wavelength gray table."""
    return ae.atmosphere(8, 16, 20, _hot_bottom, 1.2e7), ae.opacity_table(
        8.7e-30, LAM)


def _emission(atm, opac, **kw):
    return spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False, **kw)


def _live_models():
    gc.collect()
    return sum(type(o) is fast_transit.Transit3D for o in gc.get_objects())


def test_models_are_freed_and_reused(small):
    """Repeat calls reuse one cached model; others are collected."""
    atm, opac = small
    emission_lib.clear_model_cache()
    base = _live_models()
    first = _emission(atm, opac).fp_fs_ppm
    (_, model), = emission_lib._MODEL_CACHE.values()  # pylint: disable=protected-access
    ref = weakref.ref(model)
    del model
    for _ in range(3):
        np.testing.assert_array_equal(_emission(atm, opac).fp_fs_ppm, first)
    # pylint: disable-next=protected-access
    assert next(iter(emission_lib._MODEL_CACHE.values()))[1] is ref()
    held = _live_models() - base
    # Other grids: the cache keeps one model, the rest are collected.
    for nz in (21, 22, 23):
        _emission(ae.atmosphere(8, 16, nz, _hot_bottom, 1.2e7), opac)
    assert ref() is None
    assert _live_models() - base == held
    emission_lib.clear_model_cache()
    assert _live_models() == base


def test_limb_kappa_function_does_not_keep_its_model(small):
    """The compiled limb opacity function holds its model only weakly."""
    atm, opac = small
    model = emission_lib.transmission.TransmissionModel(atm,
                                                        opac,
                                                        ae.R_STAR,
                                                        phase=[180.0])
    m = model.model
    args, _, _ = model._inputs(atm, None)  # pylint: disable=protected-access
    m.limb_emission(args[0], args[1])
    ref = weakref.ref(m)
    del model, m, args
    gc.collect()
    assert ref() is None


def test_model_cache_can_be_turned_off(small, monkeypatch):
    atm, opac = small
    emission_lib.clear_model_cache()
    monkeypatch.setattr(emission_lib, 'MODEL_CACHE_SIZE', 0)
    _emission(atm, opac)
    assert not emission_lib._MODEL_CACHE  # pylint: disable=protected-access


def test_a_deck_below_the_grid_changes_nothing(small):
    """A deck below the bottom leaves 'limb' as without it (the limb rays
    exactly; the disc to the solver's rounding, as clouds switch it to the
    full two-stream solve)."""
    atm, opac = small
    # float64: with clouds the solve is float64, and the two runs are
    # compared to 1e-7, so both run in the same precision.
    kw = dict(phase=0.0, return_columns=True, dtype=np.float64)
    no_deck = _emission(atm, opac, **kw)
    deck = _emission(atm, opac, clouds=clouds_lib.gray_deck(1e3), **kw)
    np.testing.assert_array_equal(deck.limb_intensity, no_deck.limb_intensity)
    np.testing.assert_allclose(deck.fp_fs_ppm, no_deck.fp_fs_ppm, rtol=1e-7)


def test_a_deck_makes_the_rays_below_it_opaque():
    """Isothermal: rays below an opaque deck emit B(T); rays above don't
    change."""
    atm = ae.atmosphere(6, 12, 24, _iso, 1.2e7)
    opac = ae.opacity_table(1e-40, LAM)  # nearly transparent gas
    P = np.asarray(atm.pressure)
    k_deck = 12
    p_deck = float(np.sqrt(P[..., k_deck - 1] * P[..., k_deck]).max())
    kw = dict(phase=90.0,
              return_columns=True,
              clouds=clouds_lib.gray_deck(p_deck / 1e5))
    with_deck = _emission(atm, opac, **kw).limb_intensity
    kw.pop('clouds')
    without = _emission(atm, opac, **kw).limb_intensity
    b = ae.planck(LAM, 1200.0)
    # (limb, lat, ray, nw): rays tangent below the deck are opaque.
    np.testing.assert_allclose(with_deck[:, :, k_deck:],
                               np.broadcast_to(b, with_deck[:, :,
                                                            k_deck:].shape),
                               rtol=2e-5)
    np.testing.assert_array_equal(with_deck[:, :, :k_deck - 1],
                                  without[:, :, :k_deck - 1])
    assert np.all(without[:, :, k_deck:] < 0.5 * b)


def _kernel_brute_geometric(m, T, P):
    """The limb's crossing optical depths blended in log kappa, by hand."""
    # pylint: disable=protected-access
    pre = m.prepare(jnp.asarray(T), jnp.asarray(P))
    K = np.asarray(reference_geometry.kappa_on_pairs(m, pre, m.arrs, 0), float)
    K = K.reshape(-1, K.shape[-1])[:, :m.nw]
    idx, wts = m._crossing_rows(0)
    wts = np.asarray(wts, float)
    wsum = wts.sum(-1)
    lin = np.einsum('sw,swn->sn', wts, K[idx])
    what = np.where(wsum[:, None] > 0,
                    wts / np.where(wsum > 0, wsum, 1)[:, None], 0.0)
    geo = wsum[:, None] * np.exp(np.einsum('sw,swn->sn', what, np.log(K[idx])))
    return lin, geo


def test_the_gas_is_blended_in_log_kappa(small):
    """The engine's optical depths are the hand-computed geometric-mean
    blend of each crossing's cells, not the linear one."""
    atm, opac = small
    model = emission_lib.transmission.TransmissionModel(atm,
                                                        opac,
                                                        ae.R_STAR,
                                                        phase=[180.0],
                                                        dtype=np.float64,
                                                        kappa_blend='log')
    m = model.model
    T, P = (np.asarray(x, float) for x in (atm.temperature, atm.pressure))
    lin, geo = _kernel_brute_geometric(m, T, P)
    # pylint: disable-next=protected-access
    ray = lambda d: np.asarray(m._ray_sums(jnp.asarray(d)), float)
    tau = np.asarray(m.tau(jnp.asarray(T), jnp.asarray(P)), float)[0]
    tau = tau[..., :m.nw]
    np.testing.assert_allclose(tau, ray(geo), rtol=1e-10, atol=1e-300)
    # The test can tell the blends apart: the linear sums differ.
    pos = ray(geo) > 0
    assert np.abs(ray(lin)[pos] / ray(geo)[pos] - 1).max() > 1e-4
    lin_model = emission_lib.transmission.TransmissionModel(
        atm, opac, ae.R_STAR, phase=[180.0], dtype=np.float64,
        kappa_blend='linear')
    tau_lin = np.asarray(
        lin_model.model.tau(jnp.asarray(T), jnp.asarray(P)), float)[0]
    np.testing.assert_allclose(tau_lin[..., :m.nw],
                               ray(lin),
                               rtol=1e-10,
                               atol=1e-300)


def _truncated(opac, p_min):
    """The same table with only its pressure nodes at or above p_min."""
    keep = np.asarray(opac.pressures) >= p_min
    return table.OpacityTable(
        np.asarray(opac.temperatures),
        np.asarray(opac.pressures)[keep], np.asarray(opac.lambdas),
        np.asarray(opac.log10_kappa)[:, keep])


@pytest.mark.parametrize('radius', ['top', 'limb'])
def test_emission_below_the_table_follows_kappa_proportional_to_p(
        small, radius):
    """Gray kappa = sigma P / kT: a table cut off above the atmosphere's top
    pressure, extrapolated as kappa ~ P, gives the full table's spectrum."""
    atm, opac = small
    p_top = float(np.asarray(atm.pressure).min())
    cut = _truncated(opac, 1e3 * p_top)
    assert float(np.asarray(cut.pressures).min()) > p_top
    full = _emission(atm, opac, emitting_radius=radius).fp_fs_ppm
    got = _emission(atm, cut, emitting_radius=radius).fp_fs_ppm
    np.testing.assert_allclose(got, full, rtol=2e-5)


def test_quieting_is_thread_safe(small):
    """Concurrent emission() calls leave striker's log level as it was."""
    atm, opac = small
    logger = logging.getLogger('striker')
    before = logger.level
    errors = []

    def run():
        try:
            _emission(atm, opac)
        except Exception as err:  # pylint: disable=broad-except
            errors.append(err)

    for _ in range(3):
        threads = [threading.Thread(target=run) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert logger.level == before
    assert not errors


def test_result_meta_is_not_shared_with_the_opacity(small):
    atm, opac = small
    spec = _emission(atm, opac)
    spec.meta['opacity']['edited'] = True
    assert 'edited' not in opac.meta


@pytest.mark.parametrize('kw, match', [
    (dict(phases=[]), 'non-empty'),
    (dict(phases=[[0.0, 90.0]]), 'non-empty 1-D'),
    (dict(phases=[0.0, np.nan]), 'finite'),
    (dict(phases=[0.0], batch=0), 'batch'),
    (dict(phases=[0.0], max_memory_gb=np.nan), 'max_memory_gb'),
    (dict(phases=[0.0], max_memory_gb=-1.0), 'max_memory_gb'),
    (dict(phases=[0.0], dtype=np.float16), 'dtype'),
])
def test_phase_curve_input_checks(small, kw, match):
    atm, opac = small
    with pytest.raises(ValueError, match=match):
        spectra.phase_curve(atm, opac, ae.R_STAR, 5000.0, verbose=False, **kw)


def test_scalar_and_keyword_checks(small):
    atm, opac = small
    with pytest.raises(ValueError, match='r_star must be a single number'):
        spectra.emission(atm, opac, [ae.R_STAR], 5000.0, verbose=False)
    with pytest.raises(ValueError, match='t_star must be a single number'):
        spectra.emission(atm, opac, ae.R_STAR, [5000.0], verbose=False)
    with pytest.raises(ValueError, match='dtype'):
        _emission(atm, opac, dtype=np.int32)
    with pytest.raises(TypeError, match='phase_curve.*bogus'):
        spectra.phase_curve(atm,
                            opac,
                            ae.R_STAR,
                            5000.0,
                            phases=[0.0],
                            bogus=1)
    with pytest.raises(TypeError, match='emission_contribution.*bogus'):
        spectra.emission_contribution(atm, opac, ae.R_STAR, 5000.0, bogus=1)


def _spy_limb_kernel(monkeypatch):
    """Records the static batch sizes of every _limb_kernel call."""
    calls = []
    real = fast_transit._limb_kernel  # pylint: disable=protected-access

    def spy(*args, **kw):
        calls.append(dict(n=kw['n'], nb=kw['nb'], sub=kw['sub']))
        return real(*args, **kw)

    monkeypatch.setattr(fast_transit, '_limb_kernel', spy)
    return calls


@pytest.mark.parametrize('n_wl, budget_wl', [(13, 12), (13, 7), (20, 19),
                                             (13, 1)])
def test_batches_waste_little_padding(monkeypatch, n_wl, budget_wl):
    """A budget of budget_wl wavelengths per batch runs the n_wl
    wavelengths in ceil(n_wl / budget_wl) batches padded by less than one
    wavelength each, and gives the same limb sums as one batch."""
    atm = ae.atmosphere(4, 8, 12, _hot_bottom, 1.2e7)
    lam = np.linspace(2e-6, 5e-6, n_wl)
    opac = ae.opacity_table(8.7e-30, lam)
    model = emission_lib.transmission.TransmissionModel(atm,
                                                        opac,
                                                        ae.R_STAR,
                                                        phase=[180.0],
                                                        dtype=np.float64)
    m = model.model
    assert m.chunk == n_wl
    T, P = (jnp.asarray(np.asarray(x, float))
            for x in (atm.temperature, atm.pressure))
    xing = m.arrs['xing']
    n_rows, width = xing['idx'][0].shape
    per_wl = fast_transit.limb_bytes_per_wavelength(n_rows, width)
    whole = m.limb_emission(T, P, max_memory_gb=1.0)
    calls = _spy_limb_kernel(monkeypatch)
    # Budget: a quarter of max_memory_gb (limb_emission's docstring).
    got = m.limb_emission(T,
                          P,
                          max_memory_gb=4 * (budget_wl + 0.5) * per_wl / 1e9)
    nb = -(-n_wl // budget_wl)
    assert calls and all(c['nb'] == nb for c in calls)
    assert all(nb * c['sub'] - n_wl < nb for c in calls)
    np.testing.assert_allclose(got, whole, rtol=1e-5)


def test_limb_over_budget_warns_and_still_runs(monkeypatch, caplog):
    """A budget below one wavelength's working memory warns once and runs
    one wavelength at a time."""
    atm = ae.atmosphere(4, 8, 12, _hot_bottom, 1.2e7)
    opac = ae.opacity_table(8.7e-30, LAM)
    model = emission_lib.transmission.TransmissionModel(atm,
                                                        opac,
                                                        ae.R_STAR,
                                                        phase=[180.0],
                                                        dtype=np.float64)
    m = model.model
    T, P = (jnp.asarray(np.asarray(x, float))
            for x in (atm.temperature, atm.pressure))
    whole = m.limb_emission(T, P, max_memory_gb=1.0)
    calls = _spy_limb_kernel(monkeypatch)
    log_lib.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        got = m.limb_emission(T, P, max_memory_gb=1e-12)
    assert any('over budget' in r.getMessage() for r in caplog.records)
    assert calls and all(c['sub'] == 1 for c in calls)
    np.testing.assert_allclose(got, whole, rtol=1e-5)


_H1 = ae.R_GAS * 1000.0 / ae.GRAVITY


def _limb_sum(nz, p_deck_bar, phase=0.0):
    """The limb rays' summed intensity with an opaque deck (T varies with
    longitude only, so only where along each ray the deck is met
    matters)."""
    atm = ae.atmosphere(
        8, 32, nz, lambda la, lo, zz: 1000.0 + 500.0 * np.cos(np.radians(lo))
        * np.cos(np.radians(la)) + 0 * zz, 10 * _H1)
    tab = ae.opacity_table(1e-32, np.array([1.0e-6, 3.0e-6]))
    m = fast_transit.Transit3D(atm.lat,
                               atm.lon,
                               atm.z,
                               ae.R0,
                               ae.R_STAR, [phase],
                               tab.wavelength_um,
                               fast_transit.TableOpacity(tab.log10_kappa,
                                                         tab.temperatures,
                                                         tab.pressures_log10,
                                                         dtype=np.float64),
                               dtype=np.float64,
                               shell='linear')
    deck = None if p_deck_bar is None else np.array([p_deck_bar * 1e5])
    return np.asarray(
        m.limb_emission(jnp.asarray(atm.temperature),
                        jnp.asarray(atm.pressure),
                        deck=deck))[0]


@pytest.mark.parametrize('p_deck_bar, phase, tol', [
    (1.0, 0.0, 0.025),
    (1.0, 180.0, 0.01),
    (1e-11, 0.0, 0.05),
    (1e-11, 180.0, 0.01),
])
def test_limb_deck_surface_at_coarse_levels(p_deck_bar, phase, tol):
    """The surface a limb ray meets emits at the temperature where it
    meets it, and the annulus straddling the deck's top is split there
    (red-team LM-3). Against 240 levels, at 30 levels: a 1 bar deck within
    1.4% / 0.5% (phase 0 / 180; it was +8.2% / -2.7% with the deck at the
    first level below it), a deck above the top within 2.5% / 0.2% (was
    +11.8% / -5.4%)."""
    ref = _limb_sum(240, p_deck_bar, phase)
    err = np.abs(_limb_sum(30, p_deck_bar, phase) / ref - 1).max()
    assert err < tol


def test_limb_deck_below_the_grid_is_still_exactly_nothing():
    np.testing.assert_array_equal(_limb_sum(20, 1e4), _limb_sum(20, None))
