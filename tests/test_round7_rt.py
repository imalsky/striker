"""Round-7 rt fixes: the limb rays' speed and memory, budgets, input checks.

The limb kernel is checked against a plain float64 loop over its rays; the
phase grouping and the memory estimate against the full model.
"""
import logging

import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
import reference_geometry
from striker import spectra
from striker.rt import emission as emission_lib
from striker.rt import fast_transit
from striker.rt import transmission


def _hot_bottom(lat, lon, z):
    """1800 K at the bottom, ~900 K at the top, warmer toward lon 0."""
    del lat
    return 900.0 + 900.0 * np.exp(-z / 2e6) + 100.0 * np.cos(np.radians(lon))


@pytest.fixture(scope='module')
def small():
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


def test_limb_kernel_matches_a_loop_over_the_rays(small):
    """The folded float32 kernel against a float64 loop (two phases)."""
    atm, opac = small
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


def test_old_path_matrix_options_are_ignored(small):
    """bands and path_matrix (the former W's options) change nothing."""
    atm, opac = small
    full = _model(atm, opac, [0.0, 90.0, 180.0]).model
    old = _model(atm, opac, [0.0, 90.0, 180.0], path_matrix=False,
                 bands=6).model
    np.testing.assert_array_equal(full.pm, old.pm)
    np.testing.assert_array_equal(full.pk, old.pk)
    T, P = (jnp.asarray(x, float) for x in (atm.temperature, atm.pressure))
    np.testing.assert_array_equal(old.limb_emission(T, P),
                                  full.limb_emission(T, P))
    np.testing.assert_array_equal(old.depth(T, P), full.depth(T, P))


def test_limb_sums_do_not_depend_on_the_kernel_budget(small):
    """max_memory_gb changes only how many wavelengths go per gather."""
    atm, opac = small
    m = _model(atm, opac, [180.0]).model
    T, P = (jnp.asarray(x, float) for x in (atm.temperature, atm.pressure))
    a = m.limb_emission(T, P, max_memory_gb=1e-6)
    b = m.limb_emission(T, P, max_memory_gb=10.0)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_phase_groups_give_the_same_phase_curve(small):
    """A tiny budget splits the phases up front; the numbers don't move."""
    atm, opac = small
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


def test_emission_passes_max_memory_gb_to_the_limb_model(small):
    """A budget too small for one phase raises, naming emission()'s knob."""
    atm, opac = small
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


def test_r_star_in_cm_for_an_m_dwarf_warns(small, caplog):
    """0.12 R_sun given in cm: the planet covers ~1e-5 of 'the star'."""
    atm, opac = small
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm, opac, 0.12 * 6.957e8 * 100, verbose=False)
    assert 'is r_star in cm' in caplog.text


def test_phase_curve_returns_columns(small):
    """Each phase's columns and limb rays add up to its Fp/Fs."""
    atm, opac = small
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


def test_transmission_contribution_takes_transmission_keywords(small):
    """verbose= and check_opacity_range= pass; raystrike is refused."""
    atm, opac = small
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


def test_lon_bracket_numpy_matches_jax():
    """Host inputs take the NumPy path, with the same brackets."""
    lon = np.arange(-178.0, 180.0, 4.0)
    target = np.linspace(-400, 400, 97)
    host = fast_transit.lon_bracket(lon, target)
    dev = fast_transit.lon_bracket(jnp.asarray(lon), jnp.asarray(target))
    assert all(isinstance(x, np.ndarray) for x in host)
    for a, b in zip(host, dev):
        np.testing.assert_allclose(a, np.asarray(b), rtol=0, atol=1e-12)
