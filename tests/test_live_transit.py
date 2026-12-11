"""Transit3DLive, its hydrostatics and the PCA opacity providers."""
import numpy as np
import jax.numpy as jnp

from striker.opacity.providers import GridOpacity, PCAOpacity
from striker.rt import fast_transit, live_transit
from striker.utils import constants

R_P, MASS, R_STAR = 8.6e7, 1.7e27, 7.6e8
LAT = np.array([-67.5, -22.5, 22.5, 67.5])
LON = live_transit.fine_lon(10.0)


def _table(nw=96, seed=0):
    """A non-gray log10 kappa [1/m] table on (T, log10 P [bar]) nodes: a
    continuum and lines a few pixels wide."""
    rng = np.random.default_rng(seed)
    t_nodes = np.linspace(800.0, 3000.0, 6)
    logp = np.linspace(-8.0, 2.0, 11)
    lines = np.convolve(rng.normal(size=nw + 2), np.ones(3) / 3.0, 'valid')
    table = (-6.0 + 0.6 * logp[None, :, None] + 4e-4 *
             (t_nodes[:, None, None] - 1500.0) + 1.5 * lines[None, None, :])
    return table, t_nodes, logp


def _atmosphere(nlev, z_top=4.0e6):
    """A day-night planet on nlev levels: (alt, T, P [bar], u, v)."""
    alt = z_top * np.linspace(1.0, 0.0, nlev)
    lonr, latr = np.radians(LON), np.radians(LAT)
    shape = (LAT.size, LON.size, nlev)
    T = (1300.0 + 500.0 * np.cos(lonr)[None, :, None] *
         np.cos(latr)[:, None, None]) * np.ones(shape)
    P = 10.0 * np.exp(-alt / 5.0e5)[None, None, :] * np.ones(shape)
    u = 4.0e3 * np.ones(shape)
    v = 1.0e3 * np.sin(lonr)[None, :, None] * np.ones(shape)
    return alt, T, P, u, v


def test_hydrostatic_levels_match_the_isothermal_closed_form():
    """Checks an isothermal column against P(r) = P0 exp(-(1/r0 - 1/r) mu
    m_u G M / (k T)), on the levels and above the native top (where the
    columns are extrapolated isothermally)."""
    t_iso, mu = 1500.0, 2.3
    P_nat = np.logspace(1, -6, 400)
    T_nat = jnp.full((2, 3, P_nat.size), t_iso)
    _, _, z = live_transit.columns_on_levels(T_nat, P_nat, jnp.zeros(2), R_P,
                                             MASS, mu)
    alt = 1.3 * float(z[0, 0, -1]) * np.linspace(1.0, 0.0, 30)
    T, P, _ = live_transit.columns_on_levels(T_nat, P_nat, alt, R_P, MASS,
                                             mu)
    scale = (mu * float(constants.AMU) * float(constants.G) * MASS /
             (float(constants.K_B) * t_iso))
    want = P_nat[0] * np.exp(-(1.0 / R_P - 1.0 / (R_P + alt)) * scale)
    np.testing.assert_allclose(np.asarray(P[1, 2]), want, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(T), t_iso, rtol=1e-12)


def test_live_equals_the_fixed_geometry_model_without_doppler():
    """Checks the dense path-weight product against Transit3D's crossing
    sums (shell='linear', linear blend in longitude, no latitude drift): the
    same quadrature, so the same depths to rounding, at three phases."""
    table, t_nodes, logp = _table()
    wl = 0.5 * np.exp(np.arange(table.shape[-1]) * 3e-5)
    alt, T, P, u, v = _atmosphere(24)
    phases = np.array([-12.0, 0.0, 9.0])
    opac = fast_transit.TableOpacity(table, t_nodes, logp, dtype=np.float64)
    live = live_transit.Transit3DLive(LAT, LON, alt.size, R_STAR, phases, wl,
                                      opac, 1.2 * alt[0] / R_P, chunk=32,
                                      doppler='off', dtype=np.float64)
    S, _ = live.channels(*(jnp.asarray(x) for x in (T, P, u, v, alt)), R_P)
    got = 1e6 * np.asarray(S).sum((1, 2))
    for k, ph in enumerate(phases):
        fixed = fast_transit.Transit3D(LAT, LON, alt, R_P, R_STAR, [ph], wl,
                                       opac, dtype=np.float64,
                                       shell='linear', kappa_blend='linear',
                                       latitude_drift=False)
        want = np.asarray(fixed.depth(jnp.asarray(T),
                                      jnp.asarray(P)))[0] - 1e6 * fixed.core
        np.testing.assert_allclose(got[k], want, rtol=1e-10)


def test_second_order_doppler_approaches_exact_shifts():
    """Checks that the expansion around reference phases is far closer to
    exact per-phase shifts than ignoring the Doppler shift: 'second' is
    within 0.5% of the Doppler signal (exact - off; 0.18% here), 'first'
    within 1% (0.31%), and 'second' is the closer."""
    table, t_nodes, logp = _table(nw=160, seed=1)
    wl = 0.5 * np.exp(np.arange(table.shape[-1]) * 1e-5)
    alt, T, P, u, v = _atmosphere(20)
    args = [jnp.asarray(x) for x in (T, P, u, v, alt)]
    phases = np.linspace(-15.0, 15.0, 5)
    opac = fast_transit.TableOpacity(table, t_nodes, logp, dtype=np.float64)
    depth = {}
    for mode in live_transit.DOPPLER_MODES:
        live = live_transit.Transit3DLive(LAT, LON, alt.size, R_STAR, phases,
                                          wl, opac, 1.2 * alt[0] / R_P,
                                          chunk=64, doppler=mode, p_rot=2.0,
                                          dtype=np.float64,
                                          ref_phases=(-7.5, 7.5))
        depth[mode] = np.asarray(live.channels(*args, R_P)[0]).sum((1, 2))
    signal = np.abs(depth['exact'] - depth['off']).max()
    lines = depth['exact'] - depth['exact'].mean(-1, keepdims=True)
    assert signal > 0.05 * np.abs(lines).max()
    error = {m: np.abs(depth[m] - depth['exact']).max() / signal
             for m in ('first', 'second')}
    assert error['second'] < min(0.005, error['first'])
    assert error['first'] < 0.01


def test_pca_and_grid_providers_match_the_expansion_at_nodes():
    """Checks PCAOpacity against the PCA sum written out at a (T, P) node,
    and GridOpacity against PCAOpacity there (the grid is exact at its
    nodes)."""
    rng = np.random.default_rng(2)
    n_sp, n_c, nw = 2, 3, 40
    p_lay = np.logspace(-6, 2, 9)
    log_t = np.linspace(np.log10(800.0), np.log10(3000.0), 7)
    coef = rng.normal(size=(n_sp, n_c, p_lay.size, nw)) * 0.2
    coef[:, 0] -= 27.0
    vec = np.stack([np.ones_like(log_t), log_t - 3.0, (log_t - 3.0)**2], -1)
    op = dict(coefT=coef, vec=np.stack([vec] * n_sp), logT=log_t)
    rows = np.log([1e-3, 1e-5])
    pca = PCAOpacity(op, p_lay, rows, dtype=np.float64)
    grid = GridOpacity(PCAOpacity(op, p_lay, rows, dtype=np.float64),
                       10.0**log_t[1:5])
    pca.pad(0, nw)
    grid.pad(0, nw)
    i_t, i_p = 2, 4
    t, p = jnp.asarray([10.0**log_t[i_t]]), jnp.asarray([p_lay[i_p]])
    ln_sigma = np.log(10.0) * np.einsum('sc,scw->sw', vec[i_t] * np.ones(
        (n_sp, 1)), coef[:, :, i_p])
    n = p_lay[i_p] * 1e5 / (float(constants.K_B) * 10.0**log_t[i_t])
    want = np.log(np.exp(ln_sigma + rows[:, None]).sum(0)) + np.log(n)
    np.testing.assert_allclose(np.asarray(pca(t, p, 0, nw))[0], want,
                               rtol=1e-12)
    np.testing.assert_allclose(np.asarray(grid(t, p, 0, nw)),
                               np.asarray(pca(t, p, 0, nw)),
                               rtol=1e-12)
