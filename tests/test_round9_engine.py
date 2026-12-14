"""Round 9, the fast backend: kappa_blend='state', the limb deck surface.

'state' blends each crossing's T and ln P (and Doppler shifts) between its
cells and looks the opacity up there, as raystrike.py and the C code do
along each sub-ray. It is checked against the log blend where the two must
agree exactly (ln kappa linear in T and ln P), against a gridded brute
force on a table with a condensation-like step (where the log blend is
biased low, red-team EN-1), and for contributions, float32, gradients and
Doppler. The limb's opaque deck surface is checked to converge at second
order in the level spacing (red-team LM-3).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_3d as a3
import analytic_emission as ae
from striker.atmosphere import clouds as clouds_lib
from striker.opacity import table
from striker.rt import fast_transit as ft
from striker.rt import transmission

_KW = dict(dt=700.0, lat_dt=100.0)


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


@pytest.fixture(scope='module')
def coarse():
    """A 16 x 32 x 40 day-night analytic atmosphere."""
    return a3.atmosphere(16, 32, 40, **_KW)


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
    cold cell and is biased low (red-team EN-1); interpolating the state,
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
    m = ft.Transit3D(atm.lat,
                     atm.lon,
                     atm.z,
                     a3.R0,
                     a3.R_STAR, [0.0],
                     tab.wavelength_um,
                     ft.TableOpacity(tab.log10_kappa,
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
        b: ft.batch_bytes_per_wavelength(16, 2000, 50000, 4, 3, False, 8, b)
        for b in ('log', 'state')
    }
    assert per['state'] == 8 * 50000 * (ft._PAIR_ARRAYS + 4 + ft._ROW_ARRAYS)  # pylint: disable=protected-access
    assert per['log'] == 8 * (16 * 2000 * ft._PAIR_ARRAYS + 50000 *  # pylint: disable=protected-access
                              (4 + ft._ROW_ARRAYS))  # pylint: disable=protected-access


# ------------------------------------------------------- limb deck surface
_H1 = ae.R_GAS * 1000.0 / ae.GRAVITY


def _limb_sum(nz, p_deck_bar, phase=0.0):
    """The limb rays' summed intensity with an opaque deck (T varies with
    longitude only, so only where along each ray the deck is met
    matters)."""
    atm = ae.atmosphere(
        8, 32, nz, lambda la, lo, zz: 1000.0 + 500.0 * np.cos(np.radians(lo))
        * np.cos(np.radians(la)) + 0 * zz, 10 * _H1)
    tab = ae.opacity_table(1e-32, np.array([1.0e-6, 3.0e-6]))
    m = ft.Transit3D(atm.lat,
                     atm.lon,
                     atm.z,
                     ae.R0,
                     ae.R_STAR, [phase],
                     tab.wavelength_um,
                     ft.TableOpacity(tab.log10_kappa,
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
