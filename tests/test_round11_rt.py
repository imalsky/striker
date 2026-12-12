"""Round-11 red-team regressions: transmission / emission (rt/)."""
import logging

import numpy as np
import pytest

from striker import gcm, opacity, spectra
from striker.atmosphere import clouds
from striker.rt import fast_transit as ft
from striker.rt import transmission as tr
from striker.utils import log

K_B, M_H, C = 1.380649e-23, 1.6735575e-27, 299792458.0
R0, G, MU, PB = 6.5e7, 6.0, 2.3, 1e6
RGAS = K_B / (MU * M_H)
R_STAR = 0.701 * 6.957e8
DLN = 2e-6


def _lat(nlat):
    return np.linspace(-90 + 90 / nlat, 90 - 90 / nlat, nlat)


def _atm(lon, nlat=8, nz=20, u=0.0, temperature=1000.0, ztop=1.2e7):
    """A longitude-uniform isothermal atmosphere stored on columns lon."""
    lat = _lat(nlat)
    lon = np.asarray(lon, float)
    z = np.linspace(ztop, 0.0, nz)
    shp = (lat.size, lon.size, z.size)
    P = np.broadcast_to(PB * np.exp(-z * G / (RGAS * temperature)),
                        shp).copy()
    T = np.full(shp, float(temperature))
    U = np.full(shp, float(u))
    return gcm.Atmosphere(lat, lon, z, P, T, U, 0.0 * U,
                          meta=dict(r_bottom=R0, gravity=G,
                                    gas_constant=RGAS))


def _line_table(nw=121, amp=300.0, scale=1.0):
    """kappa = sigma(lam) n, one Gaussian line on an ln-uniform grid."""
    lam = 1e-6 * np.exp(DLN * (np.arange(nw) - nw // 2))
    sig = scale * 1e-29 * (1 + amp * np.exp(-0.5 * (np.log(lam / 1e-6) /
                                                    6e-6)**2))
    Tg = np.arange(300.0, 3001.0, 100.0)
    Pg = np.logspace(-30, 8, 39)
    lk = (np.log10(sig)[None, None, :] + np.log10(Pg)[None, :, None] -
          np.log10(K_B * Tg)[:, None, None])
    return opacity.OpacityTable(Tg, Pg, lam, lk)


def _centroid(lam_um, d, ncont=15):
    """Line centroid velocity [m/s], > 0 = redshift."""
    d = np.asarray(d, float)
    ex = d - np.median(np.r_[d[:ncont], d[-ncont:]])
    x = np.log(np.asarray(lam_um))
    m = ex > 0.02 * ex.max()
    return C * np.sum(ex[m] * x[m]) / np.sum(ex[m])


def _limbs(s):
    return (_centroid(s.wavelength_um, s.depth_evening_ppm),
            _centroid(s.wavelength_um, s.depth_morning_ppm))


@pytest.fixture(scope='module')
def line():
    return _line_table()


# ---------------- PH-1 / PH-2: per-crossing projection ----------------


@pytest.mark.parametrize('kw', [dict(wind=False, rotation_period_days=
                                     2 * np.pi * R0 / 3000.0 / 86400.0),
                                dict(rotation=False)])
def test_one_column_doppler_matches_raystrike(line, kw):
    """PH-1: one longitude column gives both limbs' shifts, as raystrike
    (which interpolates the winds, then projects); before, a column at lon
    0 gave no shift and one at 90 the same sign on both limbs."""
    u = 0.0 if 'wind' in kw else 1500.0
    ref = spectra.transmission(_atm(np.arange(16) * 22.5, u=u), line, R_STAR,
                               doppler=True, backend='raystrike',
                               verbose=False, dtype=np.float64, **kw)
    ev_ref, mo_ref = _limbs(ref)
    assert ev_ref < -500 and mo_ref > 500
    for lon in ([0.0], [90.0], [123.0], np.arange(4) * 90.0):
        for blend in ('state', 'log', 'linear'):
            s = spectra.transmission(_atm(lon, u=u), line, R_STAR,
                                     doppler=True, kappa_blend=blend,
                                     verbose=False, dtype=np.float64, **kw)
            ev, mo = _limbs(s)
            assert ev == pytest.approx(ev_ref, rel=0.01), (lon, blend)
            assert mo == pytest.approx(mo_ref, rel=0.01), (lon, blend)


def test_doppler_does_not_depend_on_how_many_columns_store_it(line):
    """PH-2: the same (longitude-uniform) atmosphere on 1, 4 or 64 columns
    gives the same Doppler spectrum (coarse columns were biased low)."""
    kw = dict(doppler=True, wind=False, verbose=False, dtype=np.float64,
              rotation_period_days=2 * np.pi * R0 / 3000.0 / 86400.0,
              vmax=4000.0)
    ref = spectra.transmission(_atm(np.arange(64) * 5.625), line, R_STAR, **kw)
    nod = spectra.transmission(_atm([0.0]), line, R_STAR, verbose=False,
                               dtype=np.float64)
    i0 = int(np.argmin(np.abs(nod.wavelength_um - ref.wavelength_um[0])))
    sig = np.abs(ref.depth_ppm -
                 nod.depth_ppm[i0:i0 + ref.wavelength_um.size]).max()
    assert sig > 10.0
    for lon in ([0.0], np.arange(4) * 90.0):
        s = spectra.transmission(_atm(lon), line, R_STAR, **kw)
        for f in ('depth_ppm', 'depth_evening_ppm', 'depth_morning_ppm'):
            np.testing.assert_allclose(getattr(s, f), getattr(ref, f),
                                       atol=1e-6 * sig + 1e-9)


@pytest.mark.parametrize('blend', ['state', 'log', 'linear'])
def test_shift_indexing_is_exact(line, blend, monkeypatch):
    """With every crossing cell at the same velocity (an integer number k
    of pixels), dop[i] = nodop[i + k] exactly: the per-cell reads, the
    padding and the edge trim line up."""
    k = 3
    u0 = C * np.expm1(k * DLN)
    monkeypatch.setattr(
        ft.Transit3D, '_cell_velocities',
        lambda self, pre, idx, xlon, q: np.float64(u0) + 0.0 * idx)
    atm = _atm(np.arange(8) * 45.0)
    atm.temperature[:, :4] = 1400.0     # not longitude-uniform
    kw = dict(verbose=False, dtype=np.float64, kappa_blend=blend)
    nod = spectra.transmission(atm, line, R_STAR, **kw)
    dop = spectra.transmission(atm, line, R_STAR, doppler=True,
                               rotation=False, vmax=1.5 * u0, **kw)
    i0 = int(np.argmin(np.abs(line.wavelength_um - dop.wavelength_um[0])))
    n = dop.wavelength_um.size
    for f in ('depth_ppm', 'depth_evening_ppm', 'depth_morning_ppm'):
        np.testing.assert_allclose(getattr(dop, f),
                                   getattr(nod, f)[i0 + k:i0 + k + n],
                                   rtol=0, atol=1e-8)


def test_limb_emission_doppler_does_not_depend_on_the_columns(line):
    """PH-1 in the limb emission kernel: one column = 16 columns."""
    p_rot = 2 * np.pi * R0 / 3000.0 / 86400.0
    out = []
    for lon in ([0.0], np.arange(16) * 22.5):
        atm = _atm(lon, nz=16)
        m = spectra.TransmissionModel(atm, line, R_STAR, phase=180.0,
                                      doppler=True, wind=False,
                                      rotation_period_days=p_rot,
                                      vmax=4000.0).model
        out.append(np.asarray(m.limb_emission(atm.temperature, atm.pressure,
                                              atm.vel_ew, atm.vel_ns)))
    np.testing.assert_allclose(out[0], out[1], rtol=2e-5)


def test_limb_emission_doppler_does_not_depend_on_the_sub_batches():
    """The limb kernel's last sub-batch reads nb * sub - n pixels past the
    chunk's Doppler padding. Those reads were clamped back into the array,
    which moved the batch's real wavelengths (12 % here, on a table whose
    opacity changes at every pixel)."""
    nw = 121
    lam = 1e-6 * np.exp(DLN * (np.arange(nw) - nw // 2))
    sig = 1e-29 * np.exp(1.5 * np.sin(0.9 * np.arange(nw)))
    Tg = np.arange(300.0, 3001.0, 100.0)
    Pg = np.logspace(-30, 8, 39)
    lk = (np.log10(sig)[None, None, :] + np.log10(Pg)[None, :, None] -
          np.log10(K_B * Tg)[:, None, None])
    atm = _atm(np.arange(16) * 22.5, nz=16)
    m = spectra.TransmissionModel(atm, opacity.OpacityTable(Tg, Pg, lam, lk),
                                  R_STAR, phase=180.0, doppler=True,
                                  wind=False, rotation_period_days=2 * np.pi *
                                  R0 / 3000.0 / 86400.0, vmax=4000.0,
                                  dtype=np.float64).model
    args = (atm.temperature, atm.pressure, atm.vel_ew, atm.vel_ns)
    whole = np.asarray(m.limb_emission(*args, max_memory_gb=100.0))
    n_rows, width = m.arrs['xing']['idx'][0].shape
    per_wl = ft.limb_bytes_per_wavelength(n_rows, width, False, True)
    # 10 sub-batches of 13: 9 padded wavelengths, as many as the padding.
    gb = 4 * 13.5 * per_wl / 1e9
    assert ft.limb_batches(m.chunk, n_rows, width, False, True,
                           gb) == (10, 13)
    got = np.asarray(m.limb_emission(*args, max_memory_gb=gb))
    np.testing.assert_allclose(got, whole, rtol=1e-12)


def test_velocity_range_is_per_crossing():
    """The exact speed check projects at the crossings: a one-column jet at
    lon 0 has no line-of-sight speed at its own column, but does at the
    limbs."""
    atm = _atm([0.0], u=1500.0)
    m = spectra.TransmissionModel(atm, _line_table(), R_STAR,
                                  doppler=True, rotation=False).model
    lo, hi = (float(x) for x in m.velocity_range(atm.vel_ew, atm.vel_ns))
    assert lo == pytest.approx(-1500.0, rel=1e-3)
    assert hi == pytest.approx(1500.0, rel=1e-3)


# ---------------- PH-3 / PH-4 ----------------


def _records(fn):
    log.reset_once()
    with log.at_level('WARNING'):
        logger = logging.getLogger('striker')
        recs = []
        h = logging.Handler()
        h.emit = recs.append
        logger.addHandler(h)
        try:
            fn()
        finally:
            logger.removeHandler(h)
    return [r.getMessage() for r in recs]


@pytest.mark.parametrize('kw, phase, warns', [
    (dict(backend='raystrike'), 30.0, True),
    (dict(backend='raystrike'), 0.0, False),
    (dict(backend='raystrike'), 359.5, False),
    (dict(convention='c'), 30.0, True),
    (dict(), 30.0, False),
])
def test_c_convention_doppler_warns_away_from_phase_zero(line, kw, phase,
                                                         warns):
    """PH-3: the C projection is right only at phase 0."""
    msgs = _records(lambda: spectra.transmission(
        _atm(np.arange(8) * 45.0, u=1000.0), line, R_STAR, phase=phase,
        doppler=True, rotation=False, verbose=False, **kw))
    assert any('phase 0' in m for m in msgs) == warns, msgs


def test_single_wavelength_doppler_says_why(line):
    """PH-4: a one-wavelength table can't be Doppler-shifted."""
    one = opacity.OpacityTable(line.temperatures, line.pressures,
                               line.lambdas[60:61],
                               line.log10_kappa[..., 60:61])
    with pytest.raises(ValueError, match='several wavelengths'):
        spectra.transmission(_atm(np.arange(8) * 45.0, u=1000.0), one,
                             R_STAR, doppler=True, rotation=False,
                             verbose=False)


def test_no_motion_trims_no_edge_pixels(line):
    """PH-4: doppler with zero velocities drops nothing (as raystrike)."""
    s = spectra.transmission(_atm(np.arange(8) * 45.0), line, R_STAR,
                             doppler=True, rotation=False, verbose=False)
    assert s.meta['doppler_edge_pixels_trimmed'] == [0, 0]
    assert s.wavelength_um.size == line.lambdas.size


# ---------------- R-3 / R-4: thick-top key ----------------


def test_thick_top_rewarns_for_a_much_thicker_top():
    """R-4: once every wavelength is flagged, a 1e6x thicker top warns again
    (the key follows the top rays' optical depth, not just the count)."""
    atm = _atm(np.arange(8) * 45.0, ztop=2e6)
    log.reset_once()
    seen = []
    for scale in (1e5, 1e11):
        tab = _line_table(nw=9, amp=0.0, scale=scale)
        h = logging.Handler()
        h.emit = seen.append
        logger = logging.getLogger('striker')
        logger.addHandler(h)
        try:
            with log.at_level('WARNING'):
                spectra.transmission(atm, tab, R_STAR, verbose=False,
                                     check_opacity_range=False)
        finally:
            logger.removeHandler(h)
    thick = [r.getMessage() for r in seen if 'thick near its top' in
             r.getMessage()]
    assert len(thick) == 2, thick
    assert all('9 of 9' in m for m in thick)


# ---------------- TU-4: budget warning ----------------


def test_budget_warning_names_the_padding(line, caplog):
    """TU-4: the over-budget warning says what costs the memory (the
    Doppler padding per batch) and what budget would do."""
    atm = _atm(np.arange(8) * 45.0, u=2000.0)
    m = spectra.TransmissionModel(atm, line, R_STAR, doppler=True,
                                  rotation=False, max_memory_gb=50.0).model
    per_wl = ft.batch_bytes_per_wavelength(m.nlat, m.npair, m.n_rows,
                                           m.width, 1, True, 4, 'state')
    fixed = ft._FIXED_GB + m.xing_gb + m.table_gb  # pylint: disable=protected-access
    budget = max(fixed + 2 * per_wl / 1e9, m.build_gb)
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.TransmissionModel(atm, line, R_STAR, doppler=True,
                                  rotation=False, max_memory_gb=budget)
    text = caplog.text
    assert 'padding pixels' in text and 'max_memory_gb >= ~' in text
    assert text.count('max_memory_gb=') == 1


# ---------------- TU-6: the atmosphere's own clouds ----------------


def test_clouds_none_uses_the_atmospheres_own(line):
    """TU-6: clouds=None uses atm.clouds; [] or False turns them off."""
    atm = _atm(np.arange(8) * 45.0)
    clear = spectra.transmission(atm, line, R_STAR, verbose=False).depth_ppm
    # (High enough to show above the gas: its top is near 1e-8 bar.)
    atm.clouds = [clouds.gray_deck(3e-8, kappa=1e-3)]
    own = spectra.transmission(atm, line, R_STAR, verbose=False)
    given = spectra.transmission(atm, line, R_STAR, clouds=atm.clouds,
                                 verbose=False)
    np.testing.assert_array_equal(own.depth_ppm, given.depth_ppm)
    assert own.meta['clouds'] == given.meta['clouds'] != []
    assert np.mean(own.depth_ppm - clear) > 1.0
    for off in ([], False):
        s = spectra.transmission(atm, line, R_STAR, clouds=off, verbose=False)
        np.testing.assert_array_equal(s.depth_ppm, clear)
        assert s.meta['clouds'] == []
    model = spectra.TransmissionModel(atm, line, R_STAR)
    np.testing.assert_allclose(model(atm).depth_ppm, own.depth_ppm,
                               rtol=1e-6)
    np.testing.assert_allclose(model(atm, clouds=[]).depth_ppm, clear,
                               rtol=1e-6)


def test_resolve_clouds():
    atm = _atm([0.0])
    assert tr.resolve_clouds(atm, None) == []
    deck = clouds.gray_deck(1e-2)
    atm.clouds = [deck]
    assert tr.resolve_clouds(atm, None) == [deck]
    assert tr.resolve_clouds(atm, False) == []
    assert tr.resolve_clouds(atm, []) == []
    haze = clouds.power_law_haze(1e-30)
    assert tr.resolve_clouds(atm, haze) == [haze]
