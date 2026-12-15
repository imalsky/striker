"""Tests of the Doppler shifts in transmission and in the limb emission."""
import dataclasses
import logging
import types

import jax
import numpy as np
import pytest

from striker import gcm
from striker import opacity
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import emission
from striker.rt import fast_transit as ft
from striker.rt import transmission as tr
from striker.utils import log

import conftest


def test_raystrike_doppler_without_velocities_runs(atm, high):
    """Checks raystrike with doppler on but no wind or rotation term."""
    s = spectra.transmission(atm,
                             high,
                             conftest.R_STAR,
                             backend='raystrike',
                             doppler=True,
                             wind=False,
                             rotation=False,
                             verbose=False)
    assert np.all(np.isfinite(s.depth_ppm))


def test_unresolved_shear_warns(atm, high, caplog):
    """Checks winds reversing every level warn; the GCM's own don't."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm,
                             high,
                             conftest.R_STAR,
                             doppler=True,
                             verbose=False)
        assert 'jumps by more than' not in caplog.text
        u = np.array(atm.vel_ew)
        u[..., 1::2] *= -1
        spectra.transmission(dataclasses.replace(atm, vel_ew=u),
                             high,
                             conftest.R_STAR,
                             doppler=True,
                             vmax=12e3,
                             verbose=False)
    assert 'jumps by more than' in caplog.text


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


@pytest.mark.parametrize('kw', [dict(wind=False, rotation_period_days=
                                     2 * np.pi * R0 / 3000.0 / 86400.0),
                                dict(rotation=False)])
def test_one_column_doppler_matches_raystrike(line, kw):
    """One longitude column gives both limbs' shifts, as raystrike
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
    """The same (longitude-uniform) atmosphere on 1, 4 or 64 columns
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
    """In the limb emission kernel, one column = 16 columns."""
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


def test_the_speed_check_follows_the_winds(line):
    """Checks a model called again with the same winds keeps its speed
    check's result, and that other winds are checked again: winds above vmax
    are refused, between two calls that pass."""
    atm = _atm([0.0, 90.0, 180.0, 270.0], u=1500.0)
    model = spectra.TransmissionModel(atm, line, R_STAR, doppler=True,
                                      rotation=False, vmax=3000.0)
    ranges = []
    real = model.model.velocity_range
    model.model.velocity_range = lambda *a: ranges.append(1) or real(*a)
    first = np.asarray(model(atm).depth_ppm)
    again = np.asarray(model(atm).depth_ppm)
    assert len(ranges) == 1 and first.tobytes() == again.tobytes()
    with pytest.raises(ValueError, match='above vmax'):
        model(dataclasses.replace(atm, vel_ew=3.0 * atm.vel_ew))
    slower = np.asarray(
        model(dataclasses.replace(atm, vel_ew=0.5 * atm.vel_ew)).depth_ppm)
    assert len(ranges) == 3 and not np.array_equal(slower, first)
    assert np.asarray(model(atm).depth_ppm).tobytes() == first.tobytes()
    assert len(ranges) == 4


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
    """The C projection is right only at phase 0."""
    msgs = _records(lambda: spectra.transmission(
        _atm(np.arange(8) * 45.0, u=1000.0), line, R_STAR, phase=phase,
        doppler=True, rotation=False, verbose=False, **kw))
    assert any('phase 0' in m for m in msgs) == warns, msgs


def test_single_wavelength_doppler_says_why(line):
    """A one-wavelength table can't be Doppler-shifted."""
    one = opacity.OpacityTable(line.temperatures, line.pressures,
                               line.lambdas[60:61],
                               line.log10_kappa[..., 60:61])
    with pytest.raises(ValueError, match='several wavelengths'):
        spectra.transmission(_atm(np.arange(8) * 45.0, u=1000.0), one,
                             R_STAR, doppler=True, rotation=False,
                             verbose=False)


def test_no_motion_trims_no_edge_pixels(line):
    """Doppler with zero velocities drops nothing (as raystrike)."""
    s = spectra.transmission(_atm(np.arange(8) * 45.0), line, R_STAR,
                             doppler=True, rotation=False, verbose=False)
    assert s.meta['doppler_edge_pixels_trimmed'] == [0, 0]
    assert s.wavelength_um.size == line.lambdas.size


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


def test_budget_warning_names_the_padding(line, caplog):
    """The over-budget warning says what costs the memory (the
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


def test_clouds_none_uses_the_atmospheres_own(line):
    """Clouds=None uses atm.clouds; [] or False turns them off."""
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


def test_doppler_pad_holds_a_redshift_of_vmax():
    """A redshift of vmax is farther in ln(lambda) than a blueshift: at
    R = 1e5 and vmax = 2000 km/s the old padding was 3 pixels short, and the
    depths were NaN for speeds within vmax."""
    dln, vmax = 1e-5, 2000e3
    pad = ft.doppler_pad(vmax, dln)
    assert pad - ft.DOPPLER_PAD_MARGIN >= -np.log1p(-vmax / C) / dln
    nw = 300
    lam = 1e-6 * np.exp(dln * (np.arange(nw) - nw // 2))
    tab_t, tab_p = np.arange(300.0, 3001.0, 100.0), np.logspace(-30, 8, 39)
    log_k = (-29.0 + np.log10(tab_p)[None, :, None] -
             np.log10(K_B * tab_t)[:, None, None] + 0 * lam)
    table = opacity.OpacityTable(tab_t, tab_p, lam, log_k)
    atm = _atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, table, R_STAR, doppler=True,
                                      rotation=False, vmax=vmax,
                                      dtype=np.float64).model
    for sign in (1.0, -1.0):
        wind = np.full_like(atm.vel_ew, sign * vmax)
        depth = model.depth(atm.temperature, atm.pressure, wind, atm.vel_ns)
        assert np.isfinite(np.asarray(depth)).all(), sign


def test_sky_transmittance_flags_a_speed_beyond_the_padding_when_traced():
    """depth() gives NaN when a traced speed overruns vmax; sky_transmittance
    returned clamped values instead."""
    atm = _atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, _line_table(nw=40), R_STAR,
                                      doppler=True, rotation=False,
                                      vmax=1000.0, dtype=np.float64).model
    wind = np.full_like(atm.vel_ew, 5000.0)
    sky = jax.jit(model.sky_transmittance)(atm.temperature, atm.pressure,
                                           wind, atm.vel_ns)
    assert np.isnan(np.asarray(sky)).all()
    ok = jax.jit(model.sky_transmittance)(atm.temperature, atm.pressure,
                                          0.0 * wind, atm.vel_ns)
    assert np.isfinite(np.asarray(ok)).all()


@pytest.mark.parametrize('bad', ['descending', 'constant', 'nan', 'zero'])
def test_doppler_refuses_wavelengths_it_cannot_shift(bad):
    """Descending or constant wavelengths gave a negative padding or a
    ZeroDivisionError; NaN and 0 passed unnoticed."""
    atm = _atm(np.arange(8) * 45.0, nz=12)
    tab = _line_table(nw=40)
    model = spectra.TransmissionModel(atm, tab, R_STAR, doppler=True,
                                      rotation=False).model
    wl = model.wl.copy()
    wl = {'descending': wl[::-1], 'constant': np.full(5, 1.0),
          'nan': np.r_[wl[:3], np.nan, wl[4:]],
          'zero': np.r_[0.0, wl[1:]]}[bad]
    with pytest.raises(ValueError, match='finite, positive and strictly'):
        ft.Transit3D(atm.lat, atm.lon, atm.z, R0, R_STAR, [0.0], wl,
                     model.opacity, doppler=True, rotation=False)


def test_doppler_model_without_winds_says_so():
    atm = _atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, _line_table(nw=40), R_STAR,
                                      doppler=True, rotation=False).model
    with pytest.raises(ValueError, match='wind=False'):
        model.depth(atm.temperature, atm.pressure)


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_rotation_speed_bound_holds_for_a_thick_top_shell(shell):
    """In the observer convention (the default) the line-of-sight speed is
    omega times the impact parameter, at most omega (r_planet + z.max()):
    the default vmax needs no larger radius (a claimed crash for z = 3e7,
    1.5e7, 0 and a one-day rotation). The C convention needs the top
    shell's outer radius (test_c_shell_speed_bound_holds_away_from_phase_0).
    """
    atm = _atm([0.0, 90.0, 180.0, 270.0], nlat=1, nz=3, ztop=3e7)
    z = atm.z
    tab = _line_table(nw=121)
    omega = 2 * np.pi / 86400.0
    model = spectra.TransmissionModel(atm, tab, 7e8, r_planet=R0,
                                      shell=shell, doppler=True,
                                      rotation_period_days=1.0,
                                      dtype=np.float64)
    assert model.vmax < omega * (R0 + ft.ds_from_alt(z).sum())
    v_los = max(abs(float(x)) for x in model.model.velocity_range(
        atm.vel_ew, atm.vel_ns))
    assert v_los < omega * (R0 + z.max()) * (1 + 1e-6)
    assert v_los < model.vmax
    assert np.isfinite(model(atm).depth_ppm).all()


def _fine_line_table(nw=400, resolution=1e6):
    """A table fine enough that a few hundred m/s is a pixel."""
    lam = 2e-6 * np.exp(np.arange(nw) / resolution)
    Tg = np.arange(300.0, 3001.0, 100.0)
    Pg = np.logspace(-30, 8, 39)
    lk = (np.log10(1e-32) + np.log10(Pg)[None, :, None] -
          np.log10(K_B * Tg)[:, None, None] + np.zeros(nw))
    return opacity.OpacityTable(Tg, Pg, lam, lk)


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_c_shell_speed_bound_holds_away_from_phase_0(shell):
    """In the C velocity convention the line-of-sight speed reaches omega
    (r_planet + sum(ds)) near phase arccos(b0 / (b0 + ds[0])). The bound
    stopped at the top level: 21.7 % short at phase 34.8 for z = 5e7, 3
    levels, so the fast backend refused valid input with its default vmax
    and raystrike left 6 edge pixels per side untrimmed."""
    atm = _atm(np.arange(0.0, 360.0, 15.0), nlat=5, nz=3, ztop=5e7)
    tab = _fine_line_table()
    b0 = R0 + atm.z.max()
    r_top = R0 + ft.ds_from_alt(atm.z).sum()
    phase = np.degrees(np.arccos(b0 / r_top))
    assert 20.0 < phase < 35.0
    v_true = 2 * np.pi * r_top / 86400.0
    kw = dict(shell=shell, doppler=True, wind=False, rotation_period_days=1.0,
              verbose=False, dtype=np.float64, phase=phase)
    fast = spectra.transmission(atm, tab, R_STAR, backend='fast',
                                convention='c', **kw)
    assert fast.meta['vmax'] >= v_true
    ray = spectra.transmission(atm, tab, R_STAR, backend='raystrike',
                               **kw)
    _, (n_low, n_high) = tr._doppler_trim(tab.wavelength_um, v_true)
    assert ray.meta['doppler_edge_pixels_trimmed'] == [n_low, n_high]


def test_speed_bound_grows_only_where_the_speed_does():
    """Shell 'linear' ends at the top level, and the observer convention
    stays within it: only shells 'c' and 'mid' in the C convention (and
    raystrike) take the top shell's outer radius."""
    z = np.array([5e7, 2.5e7, 0.0])
    u = np.zeros(3)
    for shell, radius in (('linear', R0 + z.max()),
                          ('c', R0 + ft.ds_from_alt(z).sum()),
                          ('mid', R0 + ft.ds_from_alt(z).sum())):
        assert ft.top_radius(R0, z, shell) == radius
    assert ft.top_radius(R0, z[:1], 'c') == R0 + z[0]
    outer = R0 + ft.ds_from_alt(z).sum()
    for backend, convention, radius in (('fast', 'obs', R0 + z.max()),
                                        ('fast', 'c', outer),
                                        ('raystrike', 'obs', outer)):
        assert tr._speed_radius(R0, z, 'c', backend,
                                convention) == radius
    assert tr._speed_bound(u, u, R0 + z.max(), 1.0, False,
                           True) == (2 * np.pi *
                                     (R0 + z.max()) / 86400.0)


def test_emission_doppler_edge_holds_a_shift_of_v_max():
    """The emission edge trim took ln(1 + v_max / c), the redshift's: a
    lookup at lambda (1 - v_max / c) from the first kept pixel fell off the
    table (4 pixels short at R = 1e5 and 2000 km/s)."""
    dln, v_max = 1e-5, 2000e3
    lam = 1e-6 * np.exp(dln * np.arange(3000))
    table = types.SimpleNamespace(lambdas=lam)
    lo, hi = emission._doppler_edge(table, np.array([v_max]), np.zeros(1),
                                    R0, 1.0, True, True, False)
    assert lam[lo] * (1 - v_max / C) >= lam[0]
    assert lam[-1 - hi] * (1 + v_max / C) <= lam[-1]
