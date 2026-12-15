"""Tests of the fast transmission engine: its geometry helpers, the kappa
blends, the longitude step and the memory budget."""
import dataclasses
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker import spectra
from striker.atmosphere import clouds as clouds_lib
from striker.opacity import table
from striker.rt import fast_transit
from striker.rt import flux
from striker.rt import raystrike
from striker.rt import transmission
from striker.utils import log as log_lib

import analytic_3d as a3
import analytic_emission as ae
import conftest
import test_transmission_doppler as td


def test_cold_columns_stay_finite_in_float32(atm, low):
    """Checks pressures below float32's range (1e-43 Pa) don't break it."""
    P = np.array(atm.pressure, float)
    P[..., :3] = np.array([3e-43, 1e-40, 1e-37])
    cold = dataclasses.replace(atm, pressure=P)
    d = spectra.transmission(cold,
                             low,
                             conftest.R_STAR,
                             check_opacity_range=False,
                             verbose=False).depth_ppm
    assert np.all(np.isfinite(d))


def test_memory_budget_counts_construction(atm, low):
    """Checks a budget too small to build the crossing layout raises."""
    with pytest.raises(ValueError, match='the crossing layout needs'):
        spectra.TransmissionModel(atm, low, conftest.R_STAR, max_memory_gb=0.1)


def test_lon_bracket_numpy_matches_jax():
    """Host inputs take the NumPy path, with the same brackets."""
    lon = np.arange(-178.0, 180.0, 4.0)
    target = np.linspace(-400, 400, 97)
    host = fast_transit.lon_bracket(lon, target)
    dev = fast_transit.lon_bracket(jnp.asarray(lon), jnp.asarray(target))
    assert all(isinstance(x, np.ndarray) for x in host)
    for a, b in zip(host, dev):
        np.testing.assert_allclose(a, np.asarray(b), rtol=0, atol=1e-12)


_KW = dict(dt=700.0, lat_dt=100.0)


@pytest.fixture(scope='module')
def coarse():
    """A 16 x 32 x 40 day-night analytic atmosphere (coarse in longitude)."""
    return a3.atmosphere(16, 32, 40, **_KW)


def _depth(atm, tab, **kw):
    model = transmission.TransmissionModel(atm,
                                           tab,
                                           a3.R_STAR,
                                           phase=0.0,
                                           dtype=np.float64,
                                           **kw)
    return model, float(np.ravel(model(atm).depth_ppm)[0])


def test_log_blend_beats_the_linear_blend(coarse):
    """On coarse columns the geometric mean is far closer to the truth."""
    ref = a3.depth_ppm(phase=0.0, **_KW)
    tab = a3.opacity_table()
    model, log = _depth(coarse, tab, kappa_blend='log')
    _, lin = _depth(coarse, tab, kappa_blend='linear')
    assert model.model.kappa_blend == 'log'
    assert model.meta['kappa_blend'] == 'log'
    assert abs(log - ref) < abs(lin - ref) / 3
    # The linear blend overweights the denser column: too deep.
    assert lin > ref


def test_log_blend_is_never_deeper(coarse):
    """Geometric <= arithmetic mean, crossing by crossing (AM-GM)."""
    tab = a3.opacity_table()
    T, P = (jnp.asarray(np.asarray(x, float))
            for x in (coarse.temperature, coarse.pressure))
    taus = {}
    for blend in ('log', 'linear'):
        m = fast_transit.Transit3D(coarse.lat,
                                   coarse.lon,
                                   coarse.z,
                                   a3.R0,
                                   a3.R_STAR, [0.0, 40.0],
                                   tab.wavelength_um,
                                   fast_transit.TableOpacity(tab.log10_kappa,
                                                             tab.temperatures,
                                                             tab.pressures_log10,
                                                             dtype=np.float64),
                                   dtype=np.float64,
                                   kappa_blend=blend)
        taus[blend] = np.asarray(m.tau(T, P))
    assert np.all(taus['log'] <= taus['linear'] * (1 + 1e-12))
    assert (taus['log'] < taus['linear'] * (1 - 1e-4)).any()


def _thin_table(scale):
    """The analytic gray table with kappa scaled by `scale`."""
    tab = a3.opacity_table()
    return table.OpacityTable(tab.temperatures, tab.pressures, tab.lambdas,
                              tab.log10_kappa + np.log10(scale))


@pytest.mark.parametrize('blend', ['log', 'linear'])
@pytest.mark.parametrize('by', ['level', 'lat', 'lon'])
def test_leave_one_out_shares_add_up(blend, by):
    """Optically thin, depth is linear in tau: the deltas sum to the gas.

    Each group loses its share of every crossing (its cells' terms, or with
    the log blend its cells' bilinear weight of the geometric mean), so the
    shares add up to each crossing's whole optical depth.
    """
    atm = a3.atmosphere(8, 16, 20, **_KW)
    tab = _thin_table(1e-11)
    model = transmission.TransmissionModel(atm,
                                           tab,
                                           a3.R_STAR,
                                           phase=0.0,
                                           dtype=np.float64,
                                           kappa_blend=blend)
    c = model.contribution(atm, by=by)
    core = 1e6 * model.model.core
    gas = np.asarray(c.baseline) - core
    assert np.all(gas > 0)
    np.testing.assert_allclose(np.asarray(c.delta).sum(axis=0), gas,
                               rtol=1e-6)


def test_unknown_kappa_blend_raises(coarse):
    with pytest.raises(ValueError, match='kappa_blend'):
        _depth(coarse, a3.opacity_table(), kappa_blend='geometric')


def _model(atm, tab, blend, dtype=np.float64, phase=0.0, **kw):
    return transmission.TransmissionModel(atm,
                                          tab,
                                          a3.R_STAR,
                                          phase=phase,
                                          dtype=dtype,
                                          kappa_blend=blend,
                                          **kw)


def _loglinear_table(b_t=2e-3):
    """ln kappa exactly linear in T and in ln P (log10 kappa = a + b T + ln
    P): the log and state blends must then agree to rounding."""
    temps = np.arange(100.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 8, 77)
    lam = np.array([1.0e-6, 1.01e-6])
    lk = (np.log10(a3.SIGMA / (a3.K_B * 1000.0)) +
          np.log10(pressures)[None, :, None] + b_t *
          (temps[:, None, None] - 1000.0)) + 0 * lam
    return table.OpacityTable(temps, pressures, lam, lk)


def _step_table(t_c=1000.0, drop=1e4):
    """The gray table, kappa / drop below t_c (a condensation-like step)."""
    temps = np.arange(100.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 8, 77)
    lam = np.array([1.0e-6, 1.01e-6])
    lk = (np.log10(a3.SIGMA) + np.log10(pressures)[None, :, None] -
          np.log10(a3.K_B * temps)[:, None, None] +
          np.where(temps < t_c, -np.log10(drop), 0.0)[:, None, None]) + 0 * lam
    return table.OpacityTable(temps, pressures, lam, lk)


def _grid_brute_force(atm, kappa, phase=0.0, nb=120, nth=48, ns=160):
    """Transit depth [ppm] along straight rays through the gridded field,
    T and ln P interpolated trilinearly (latitude clamped, longitude
    periodic), kappa = kappa(T, P) at each sample (no striker code)."""
    lat = np.asarray(atm.lat, float)
    lon = np.asarray(atm.lon, float)
    z = np.asarray(atm.z, float)[::-1]
    T = np.asarray(atm.temperature, float)[..., ::-1]
    lnp = np.log(np.asarray(atm.pressure, float))[..., ::-1]
    ztop = z.max()
    zb = np.linspace(0, ztop, nb + 1)
    b = a3.R0 + 0.5 * (zb[1:] + zb[:-1])
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    area = 0.0
    for bi, dbi in zip(b, np.diff(zb)):
        hl = np.sqrt((a3.R0 + ztop)**2 - bi**2)
        u = np.linspace(-np.arcsinh(hl / 3e5), np.arcsinh(hl / 3e5), ns)
        s = 3e5 * np.sinh(u)
        x, y = bi * np.cos(th)[:, None], bi * np.sin(th)[:, None]
        r = np.sqrt(bi**2 + s[None, :]**2)
        la = np.degrees(np.arcsin(y / r))
        lo = 180.0 - phase + np.degrees(np.arctan2(x, s[None, :]))
        i0 = np.clip(np.searchsorted(lat, la, 'right') - 1, 0, lat.size - 2)
        fl = np.clip((la - lat[i0]) / (lat[i0 + 1] - lat[i0]), 0, 1)
        t = lon[0] + (lo - lon[0]) % 360.0
        m0 = np.clip(np.searchsorted(lon, t, 'right') - 1, 0, lon.size - 1)
        m1 = np.where(m0 == lon.size - 1, 0, m0 + 1)
        hi = np.where(m0 == lon.size - 1, lon[0] + 360.0, lon[m1])
        fm = (t - lon[m0]) / (hi - lon[m0])
        k0 = np.clip(np.searchsorted(z, r - a3.R0, 'right') - 1, 0, z.size - 2)
        fk = np.clip((r - a3.R0 - z[k0]) / (z[k0 + 1] - z[k0]), 0, 1)

        def interp(a):
            out = 0.0
            for ii, wi in ((i0, 1 - fl), (i0 + 1, fl)):
                for mm, wm in ((m0, 1 - fm), (m1, fm)):
                    for kk, wk in ((k0, 1 - fk), (k0 + 1, fk)):
                        out = out + wi * wm * wk * a[ii, mm, kk]
            return out

        kap = kappa(interp(T), np.exp(interp(lnp)))
        tau = np.trapezoid(kap * 3e5 * np.cosh(u)[None, :], u, axis=1)
        area += np.sum(-np.expm1(-tau)) * (2 * np.pi / nth) * bi * dbi
    return 1e6 * (np.pi * a3.R0**2 + area) / (np.pi * a3.R_STAR**2)


@pytest.mark.parametrize('phase', [0.0, 37.0])
def test_state_equals_log_when_ln_kappa_is_linear_in_t_and_ln_p(
        coarse, phase):
    """Blending T and ln P then looking up = blending ln kappa, exactly,
    when ln kappa is linear in both (the table interpolates log10 kappa
    linearly in T and log10 P): the state blend's gathers and weights are
    the log blend's."""
    tab = _loglinear_table()
    d = {
        b: np.asarray(_model(coarse, tab, b, phase=phase)(coarse).depth_ppm)
        for b in ('log', 'state', 'linear')
    }
    np.testing.assert_allclose(d['state'], d['log'], rtol=0, atol=1e-7)
    assert np.abs(d['linear'] - d['log']).max() > 1.0


def test_state_blend_is_validated_and_recorded(coarse):
    model = _model(coarse, a3.opacity_table(), 'state')
    assert model.model.kappa_blend == 'state'
    assert model(coarse).meta['kappa_blend'] == 'state'
    with pytest.raises(ValueError, match='kappa_blend'):
        _model(coarse, a3.opacity_table(), 'State')


def test_state_blend_follows_a_condensation_step():
    """kappa / 1e4 below 1000 K: the geometric mean collapses toward the
    cold cell and is biased low; interpolating the state,
    as the brute force does, is not."""
    atm = a3.atmosphere(16, 32, 40, **_KW)
    tab = _step_table()

    def kappa(T, P):
        lk = np.interp(T, tab.temperatures,
                       np.where(tab.temperatures < 1000.0, -4.0, 0.0))
        return a3.SIGMA * P / (a3.K_B * T) * 10**lk

    ref = _grid_brute_force(atm, kappa)
    err = {
        b: float(np.ravel(_model(atm, tab, b)(atm).depth_ppm)[0]) - ref
        for b in ('log', 'state', 'linear')
    }
    # (Measured: log -128, linear +73, state +4 ppm; the level spacing
    # alone gives ~+5 ppm here.)
    assert err['log'] < -60
    assert abs(err['state']) < 15
    assert abs(err['state']) < abs(err['linear']) / 3


def test_state_blend_on_a_smooth_atmosphere(coarse):
    """On a smooth field the state and log blends agree to a few ppm, both
    far closer to the analytic depth than the linear blend."""
    ref = a3.depth_ppm(phase=0.0, **_KW)
    tab = a3.opacity_table()
    d = {
        b: float(np.ravel(_model(coarse, tab, b)(coarse).depth_ppm)[0])
        for b in ('log', 'state', 'linear')
    }
    assert abs(d['state'] - d['log']) < 1.0
    assert abs(d['state'] - ref) < abs(d['linear'] - ref) / 2


def test_state_blend_in_float32(coarse):
    tab = a3.opacity_table()
    d64 = np.asarray(_model(coarse, tab, 'state')(coarse).depth_ppm)
    d32 = np.asarray(
        _model(coarse, tab, 'state', dtype=np.float32)(coarse).depth_ppm)
    np.testing.assert_allclose(d32, d64, rtol=0, atol=0.05)


@pytest.mark.parametrize('by', ['level', 'lat', 'lon'])
def test_state_leave_one_out_shares_add_up(by):
    """Optically thin, each group takes its cells' bilinear-weight share of
    every crossing's gas optical depth: the deltas sum to the gas."""
    atm = a3.atmosphere(8, 16, 20, **_KW)
    tab = a3.opacity_table()
    tab = table.OpacityTable(tab.temperatures, tab.pressures, tab.lambdas,
                             tab.log10_kappa - 11.0)
    model = _model(atm, tab, 'state')
    c = model.contribution(atm, by=by)
    gas = np.asarray(c.baseline) - 1e6 * model.model.core
    assert np.all(gas > 0)
    np.testing.assert_allclose(np.asarray(c.delta).sum(axis=0),
                               gas,
                               rtol=1e-6)
    assert np.asarray(c.delta).min() >= -1e-9 * gas.max()


def test_state_blend_gradient_matches_finite_differences():
    """d(depth)/d(T scale) through the per-crossing lookup."""
    atm = a3.atmosphere(8, 16, 20, **_KW)
    tab = a3.opacity_table()
    m = fast_transit.Transit3D(atm.lat,
                               atm.lon,
                               atm.z,
                               a3.R0,
                               a3.R_STAR, [0.0],
                               tab.wavelength_um,
                               fast_transit.TableOpacity(tab.log10_kappa,
                                                         tab.temperatures,
                                                         tab.pressures_log10,
                                                         dtype=np.float64),
                               dtype=np.float64,
                               kappa_blend='state')
    T0 = jnp.asarray(np.asarray(atm.temperature, float))
    P0 = jnp.asarray(np.asarray(atm.pressure, float))

    def f(s):
        return m.depth(T0 * s, P0).sum()

    g = float(jax.grad(f)(1.0))
    h = 1e-5
    fd = float((f(1.0 + h) - f(1.0 - h)) / (2 * h))
    assert g == pytest.approx(fd, rel=1e-5)
    assert g != 0.0


def test_state_blend_with_doppler_is_close_to_log():
    """Rotation only: each crossing's shift is its cells' blended shift.
    On a smooth line-free table the two blends barely differ, and both
    shift the depth the same way."""
    atm = a3.atmosphere(8, 16, 20, **_KW)
    temps = np.arange(100.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 8, 77)
    lam = np.exp(np.linspace(np.log(1e-6), np.log(1.0002e-6), 41))
    line = 1.0 + 30.0 * np.exp(-0.5 * ((np.arange(41) - 20) / 2.0)**2)
    lk = (np.log10(a3.SIGMA) + np.log10(pressures)[None, :, None] -
          np.log10(a3.K_B * temps)[:, None, None] + np.log10(line))
    tab = table.OpacityTable(temps, pressures, lam, lk)
    d = {}
    for b in ('log', 'state'):
        for dop in (False, True):
            kw = dict(doppler=True, rotation_period_days=1.0) if dop else {}
            sp = _model(atm, tab, b, **kw)(atm)
            d[b, dop] = (np.asarray(sp.wavelength_um),
                         np.ravel(np.asarray(sp.depth_ppm)))
    # Doppler drops the edge pixels: compare on the kept ones.
    keep = np.isin(d['log', False][0], d['log', True][0])
    d = {k: v[1] if k[1] else v[1][keep] for k, v in d.items()}
    for b in ('log', 'state'):
        assert np.abs(d[b, True] - d[b, False]).max() > 1.0
    sig_log = d['log', True] - d['log', False]
    sig_state = d['state', True] - d['state', False]
    assert np.abs(sig_state - sig_log).max() < 0.1 * np.abs(sig_log).max()


def test_state_memory_estimate_counts_the_crossings():
    """'state' looks up on one phase's crossings, not on every pair."""
    per = {
        b: fast_transit.batch_bytes_per_wavelength(16, 2000, 50000, 4, 3, False, 8, b)
        for b in ('log', 'state')
    }
    assert per['state'] == 8 * 50000 * (fast_transit._PAIR_ARRAYS + 4 + fast_transit._ROW_ARRAYS)  # pylint: disable=protected-access
    assert per['log'] == 8 * (16 * 2000 * fast_transit._PAIR_ARRAYS + 50000 *  # pylint: disable=protected-access
                              (4 + fast_transit._ROW_ARRAYS))  # pylint: disable=protected-access


def _built_layout(nlat, nlon, nz):
    """One phase's built crossing layout: its (rows, width) and its bytes."""
    model = transmission.TransmissionModel(a3.atmosphere(nlat, nlon, nz, **_KW),
                                           a3.opacity_table(),
                                           a3.R_STAR,
                                           phase=0.0,
                                           dtype=np.float32)
    xing = model.model.arrs['xing']
    idx, wts = xing['idx'][0], xing['wts'][0]
    return idx.shape, idx.nbytes + wts.nbytes


def test_crossing_layout_size_follows_latitudes_and_levels_only():
    """The README's sizes: ~11 MB per phase at 48 x 96 x 60 in float32,
    whatever the longitude grid, growing as nlat x levels^2."""
    shape, size = _built_layout(48, 96, 60)
    assert size == pytest.approx(11e6, rel=0.05)
    assert _built_layout(48, 48, 60) == (shape, size)
    assert _built_layout(24, 96, 60)[1] * 2 == size
    # (levels / 2) x (levels + 1) crossings per latitude and limb: 3.97x.
    assert _built_layout(48, 96, 120)[1] == pytest.approx(4 * size, rel=0.02)


def _observer(phase):
    """Unit vector toward the observer in the planet frame (x toward lon 0,
    y toward lon 90, z the north pole): the observer sits over longitude
    180 - phase (the night side faces us at mid-transit)."""
    a = np.radians(180.0 - phase)
    return np.array([np.cos(a), np.sin(a), 0.0])


def _unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)])


@pytest.mark.parametrize('phase', [0.0, 30.0, 90.0, 200.0, 359.9, -45.0])
def test_limb_centers_are_perpendicular_to_the_line_of_sight(phase):
    """Both limb centres lie on the equator 90 deg from the sub-observer
    longitude (180 - phase): east (evening) at -90 from it, west at +90."""
    east, west = fast_transit.limb_centers(phase)
    o = _observer(phase)
    sub = 180.0 - phase
    for lon, want in ((east, sub - 90.0), (west, sub + 90.0)):
        assert 0.0 <= lon < 360.0
        assert abs(np.dot(_unit(0.0, lon), o)) < 1e-12
        diff = (lon - want + 180.0) % 360.0 - 180.0
        assert abs(diff) < 1e-9


def _hand_crossing(b, r, lat, phase=0.0):
    """Where the ray tangent at radius b, latitude lat (on the east limb)
    crosses radius r on the observer's side: (latitude, longitude offset
    from the limb centre) [deg], by walking along the ray in 3D."""
    east, _ = fast_transit.limb_centers(phase)
    p0 = b * _unit(lat, east)
    o = _observer(phase)
    assert abs(np.dot(p0, o)) < 1e-6 * b
    s = np.sqrt(r**2 - b**2)
    p = p0 + s * o
    assert np.isclose(np.linalg.norm(p), r, rtol=1e-12)
    lat_c = np.degrees(np.arcsin(p[2] / r))
    lon_c = np.degrees(np.arctan2(p[1], p[0]))
    dlon = (lon_c - east + 180.0) % 360.0 - 180.0
    return lat_c, abs(dlon)


def test_crossing_latitude_and_angle_match_3d_rays():
    r_planet = 7.0e7
    b = r_planet + np.array([0.0, 1e5, 2e6, 5e6])
    r = r_planet + np.array([0.0, 1e5, 2e6, 5e6, 8e6])
    lat = np.array([-80.0, -37.5, 0.0, 12.0, 67.5])
    got_lat = np.asarray(fast_transit.crossing_latitude(b, r, lat))
    # pylint: disable-next=protected-access
    got_phi = np.asarray(fast_transit._crossing_angle(b, r, lat))
    checked = 0
    for phase in (0.0, 37.0):
        for li, la in enumerate(lat):
            for j, bj in enumerate(b):
                for k, rk in enumerate(r):
                    if rk < bj:
                        continue
                    want_lat, want_phi = _hand_crossing(bj, rk, la, phase)
                    assert got_lat[li, j, k] == pytest.approx(want_lat,
                                                              abs=1e-9)
                    # (arccos near 1: ~1e-5 deg of rounding at r = b.)
                    assert got_phi[li, j, k] == pytest.approx(want_phi,
                                                              abs=2e-5)
                    checked += 1
    assert checked > 50


def _hand_bracket(lon, t):
    """The bracketing columns of t on the periodic grid lon, by trying
    every column pair and every 360-degree copy of t."""
    n = len(lon)
    for m in range(n):
        lo = lon[m]
        hi = lon[m + 1] if m + 1 < n else lon[0] + 360.0
        for shift in (-720.0, -360.0, 0.0, 360.0, 720.0):
            x = t + shift
            if lo <= x < hi:
                return m, (m + 1) % n, (x - lo) / (hi - lo)
    raise AssertionError('no bracket')


@pytest.mark.parametrize('lon', [
    np.arange(0.0, 360.0, 15.0) + 7.5,
    np.linspace(-178.6, 178.6, 24),
    np.array([0.0, 10.0, 40.0, 100.0, 200.0, 300.0]),
    np.array([-90.0, 90.0]),
])
def test_lon_bracket_matches_a_hand_search(lon):
    targets = np.array([0.0, 7.5, 89.9, 90.0, 179.0, 180.0, 181.0, 269.99,
                        359.999, -0.5, -179.0, 400.0, 725.0])
    m, mn, f = fast_transit.lon_bracket(lon, targets)
    for i, t in enumerate(targets):
        hm, hmn, hf = _hand_bracket(lon, t)
        assert (m[i], mn[i]) == (hm, hmn)
        assert f[i] == pytest.approx(hf, abs=1e-12)


def _iso(lat, lon, z):
    del lat, lon
    return 1000.0 + 0.0 * z


@pytest.fixture(scope='module')
def blob_setup():
    atm = ae.atmosphere(8, 24, 20, _iso, 1.2e7)
    opac = ae.opacity_table(1e-36, np.array([2e-6, 3e-6]))
    return atm, opac


def _blob(atm, lon_index, k=8):
    field = np.zeros(np.shape(atm.temperature))
    field[3, lon_index, k] = 1e-9
    return clouds_lib.Cloud(field, name='blob')


def _cloud_depth(atm, opac, cloud, **kw):
    return spectra.transmission(atm,
                                opac,
                                ae.R_STAR,
                                verbose=False,
                                dtype=np.float64,
                                clouds=cloud,
                                **kw).depth_ppm


def test_lon_step_splits_array_clouds_without_bias(blob_setup):
    """A one-column cloud blob near the east limb gives the same depth on
    either side of the limb centre with lon_step (columns half-way between
    GCM columns take half of each), and about the native depth.

    At phase 7.5 the east limb centre is lon 82.5, half-way between the GCM
    columns 75 and 90 and on a lon_step=5 column: the old nearest-column map
    (ties to the lower column) gave that column to 75 only, so the two
    blobs differed.
    """
    atm, opac = blob_setup
    lon = np.asarray(atm.lon)
    lo, hi = int(np.searchsorted(lon, 75.0)), int(np.searchsorted(lon, 90.0))
    assert lon[lo] == 75.0 and lon[hi] == 90.0
    kw = dict(phase=7.5)
    clear = _cloud_depth(atm, opac, None, lon_step=5.0, **kw)
    d_lo = _cloud_depth(atm, opac, _blob(atm, lo), lon_step=5.0, **kw) - clear
    d_hi = _cloud_depth(atm, opac, _blob(atm, hi), lon_step=5.0, **kw) - clear
    assert np.all(d_lo > 0) and np.all(d_hi > 0)
    np.testing.assert_allclose(d_lo, d_hi, rtol=1e-3)
    clear = _cloud_depth(atm, opac, None, **kw)
    native = _cloud_depth(atm, opac, _blob(atm, lo), **kw) - clear
    np.testing.assert_allclose(d_lo, native, rtol=0.25)


def test_lon_step_coarser_than_the_grid_warns(blob_setup, caplog):
    atm, opac = blob_setup
    log_lib.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        _cloud_depth(atm, opac, None, lon_step=30.0)
    assert 'coarser than the GCM grid' in caplog.text


def test_lon_step_columns_keep_the_gcm_longitude_range(blob_setup):
    atm, opac = blob_setup
    model = transmission.TransmissionModel(atm,
                                           opac,
                                           ae.R_STAR,
                                           lon_step=5.0)
    lon0 = float(np.asarray(atm.lon)[0])
    assert np.all(np.diff(model.lon) > 0)
    assert model.lon[0] >= lon0 and model.lon[-1] < lon0 + 360.0
    contrib = model.contribution(atm, by='lon')
    np.testing.assert_allclose(contrib.coordinate, model.lon)


@pytest.mark.parametrize('blend', ['bogus', 3, 'LOG'])
def test_kappa_blend_is_validated(blob_setup, blend):
    atm, opac = blob_setup
    with pytest.raises(ValueError, match='kappa_blend'):
        spectra.transmission(atm, opac, ae.R_STAR, kappa_blend=blend,
                             verbose=False)
    with pytest.raises(ValueError, match='kappa_blend'):
        spectra.transmission(atm, opac, ae.R_STAR, kappa_blend=blend,
                             backend='raystrike', verbose=False)
    with pytest.raises(ValueError, match='kappa_blend'):
        transmission.TransmissionModel(atm, opac, ae.R_STAR,
                                       kappa_blend=blend)


def test_kappa_blend_with_raystrike_warns(blob_setup, caplog):
    atm, opac = blob_setup
    log_lib.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        spec = spectra.transmission(atm, opac, ae.R_STAR, kappa_blend='log',
                                    backend='raystrike', verbose=False)
    assert 'ignored by backend' in caplog.text
    assert spec.meta.get('kappa_blend') is None


def test_transmission_model_checks_convention(blob_setup):
    atm, opac = blob_setup
    with pytest.raises(ValueError, match='convention'):
        transmission.TransmissionModel(atm, opac, ae.R_STAR,
                                       convention='C')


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
        fast_transit.ds_from_alt(alt), np.asarray(tab.wavelength_um) * 1e-6, tab,
        tab.log10_kappa, 90.0, 270.0, shell=shell)
    assert all(np.isfinite(np.asarray(t)).all() for t in tau)


def test_latitude_dphi_has_one_weight_per_latitude():
    """One latitude gave two weights (both ends were built), shape (2,)."""
    for lat in ([10.0], [-30.0, 30.0], [-60.0, 0.0, 60.0]):
        dphi = np.asarray(flux.latitude_dphi(np.array(lat)))
        assert dphi.shape == (len(lat),)
        np.testing.assert_allclose(dphi.sum(), np.pi, rtol=1e-12)


def test_a_shift_past_the_padding_reads_the_rows_edge():
    """A Doppler shift beyond the padding reads the row's first or last
    pixels. (A shift below the padding read the last ones: lax.dynamic_slice
    takes a negative start from the end.)"""
    pad, n = 3, 5
    rows = np.random.default_rng(0).normal(size=(2, n + 2 * pad))
    pixel = jnp.asarray([-pad - 4, -pad, pad + 4, pad - 1])
    got = np.asarray(fast_transit.doppler_rows(
        jnp.asarray(rows[[0, 0, 1, 1]]), pixel, jnp.full(4, 0.25), pad, n))
    low = 0.75 * rows[0, :n] + 0.25 * rows[0, 1:n + 1]
    high = 0.75 * rows[1, -n - 1:-1] + 0.25 * rows[1, -n:]
    np.testing.assert_allclose(got, [low, low, high, high], rtol=1e-14)
    assert np.abs(low - high).min() > 1e-3
    slices = np.asarray(fast_transit._row_slices(
        jnp.asarray(rows), jnp.asarray([0, 0, 1, 1]), pad + pixel, n + 1))
    np.testing.assert_array_equal(
        slices, np.stack([rows[0, :n + 1], rows[0, :n + 1],
                          rows[1, -n - 1:], rows[1, -n - 1:]]))


def test_limb_shifts_past_the_padding_are_clipped_in_every_sub_batch():
    """_limb_kernel with shifts up to 4 pixels past the padding equals the
    same call with each cell's pixel clipped to the padding by hand, for one
    wavelength batch and for several. (With several, only the first and the
    last batch were clipped, at lnk's ends: the batches between read the
    neighbouring batch's pixels.)"""
    rng = np.random.default_rng(3)
    nl, nt, n, pad = 2, 5, 12, 2
    nf, p = -(-nt // 2), nt + 1
    n_rows = nl * 2 * nf * 2 * p
    n_cells = 30
    pref, x0 = fast_transit.limb_planck_factors(np.geomspace(1.0, 12.0, n),
                                                np.float64)
    args = (jnp.asarray(rng.normal(-1.0, 1.0, (n_cells, n + 2 * pad))), None,
            jnp.asarray(rng.integers(0, n_cells, (n_rows, 2)), jnp.int32),
            jnp.asarray(rng.uniform(0.5, 1.5, (n_rows, 2))),
            jnp.asarray(rng.uniform(500.0, 3000.0, n_cells)), pref, x0,
            jnp.asarray(fast_transit.limb_fold(nt)[1]),
            jnp.asarray(rng.uniform(0.1, 1.0, (nl, 2, nf, 2))), None, None)
    shift = rng.uniform(-pad - 4.0, pad + 4.0, (n_rows, 2))
    pixel = np.floor(shift)
    clipped = np.clip(pixel, -pad, pad - 1) + (shift - pixel)
    assert np.mean(clipped != shift) > 0.5

    def sums(shift, nb, sub):
        return np.asarray(fast_transit._limb_kernel(
            *args, jnp.asarray(shift), nl=nl, nt=nt, n=n, nb=nb, sub=sub,
            return_rays=False, pad=pad))

    want = sums(clipped, 1, n)
    assert np.all(want > 0)
    for nb, sub in ((1, n), (3, 4), (4, 5)):
        np.testing.assert_allclose(sums(shift, nb, sub), want, rtol=1e-6,
                                   err_msg=f'{nb} batches of {sub}')
    # The test can fail: one pixel moves the sums by far more than that.
    assert np.abs(sums(clipped + 1.0, 1, n) / want - 1).max() > 1e-3
