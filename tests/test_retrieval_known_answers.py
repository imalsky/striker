"""Known-answer tests of the retrieval transmission model and its opacity
providers: the providers against an independent NumPy interpolation, float32
against float64, and reverse-mode gradients against finite differences.

The Doppler 'exact' mode is checked against the forward code by convergence
order, not to rounding: Transit3D shifts each crossing cell at the crossing's
own longitude, Transmission3D shifts each pair at its column's longitude, so
the two agree only as the longitude step goes to zero.
test_retrieval_transmission.py compares them without Doppler.
"""
import dataclasses

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from striker.opacity.providers import GridOpacity, PCAOpacity
from striker.retrieval import (DopplerSettings, Grid, Transmission3D,
                               depth_ppm)
from striker.retrieval import state as state_lib
from striker.rt import fast_transit
from striker.utils import constants
from test_retrieval_transmission import (LAT, PA_PER_BAR, R_P, R_STAR, _state,
                                         _table)

LN10 = float(np.log(10.0))
K_B = float(constants.K_B)


def _pca_arrays(nw=20, seed=7, log10_sigma=-27.0):
    """Inputs of PCAOpacity: 2 species with 3 components, and a T-only table.

    log10_sigma [m^2] sets the size of the cross sections.

    Returns:
      (op, layer_pa, abundances, tonly): abundances are the 3 ln mixing
      ratios (2 PCA species, 1 T-only).
    """
    rng = np.random.default_rng(seed)
    layer_pa = np.logspace(-6, 2, 9) * PA_PER_BAR
    log_t = np.linspace(np.log10(800.0), np.log10(3000.0), 7)
    coef = rng.normal(size=(2, 3, layer_pa.size, nw)) * 0.3
    coef[:, 0] += log10_sigma
    vec = np.stack([np.ones_like(log_t), log_t - 3.0, (log_t - 3.0)**2], -1)
    op = dict(coefT=coef, vec=np.stack([vec, vec]), logT=log_t)
    tonly = log10_sigma + 1.0 + 0.5 * rng.normal(size=(1, log_t.size, nw))
    return op, layer_pa, np.log([1e-3, 1e-5, 1e-4]), tonly


def _lin(nodes, values, x):
    """Linear interpolation of values (n, ...) on ascending nodes at x, with x
    clamped to the end nodes. Returns x.shape + values.shape[1:]. It brackets
    with searchsorted, not with the providers' bracket_weight."""
    x = np.clip(x, nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x, side='right') - 1, 0, nodes.size - 2)
    w = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    w = w.reshape(w.shape + (1,) * (values.ndim - 1))
    return values[i] * (1 - w) + values[i + 1] * w


def _ln_n(temperature, pressure_pa):
    return np.log(pressure_pa / (K_B * temperature))


def _pca_ln_kappa(op, layer_pa, abund, tonly, temperature, pressure_pa):
    """PCAOpacity's definition in plain NumPy: ln of the sum over species of
    exp(ln sigma + ln mixing ratio), plus ln(P / k T). A PCA species has ln
    sigma = ln10 sum_c v_c(log T) coef_c(log P), a T-only one ln10 times its
    table; all linear in log10 T and log10 P and clamped to the tables."""
    lt, lp = np.log10(temperature), np.log10(pressure_pa)
    n_pca = op['coefT'].shape[0]
    total = 0.0
    for s in range(n_pca):
        v = _lin(np.asarray(op['logT']), np.asarray(op['vec'])[s], lt)
        c = _lin(np.log10(layer_pa),
                 np.moveaxis(np.asarray(op['coefT'])[s], 1, 0), lp)
        total = total + np.exp(LN10 * np.einsum('...c,...cw->...w', v, c) +
                               abund[s])
    for e in range(tonly.shape[0]):
        log_sigma = _lin(np.asarray(op['logT']), tonly[e], lt)
        total = total + np.exp(LN10 * log_sigma + abund[n_pca + e])
    return np.log(total) + _ln_n(temperature, pressure_pa)[..., None]


def _random_points(log_t_nodes, log_p_nodes, seed, n=40):
    """Random (T [K], P [Pa]) over the table's range, plus 0.15 dex (log T)
    and 1 dex (log P) beyond it, so some points are clamped."""
    rng = np.random.default_rng(seed)
    t = 10**rng.uniform(log_t_nodes[0] - 0.15, log_t_nodes[-1] + 0.15, n)
    p = 10**rng.uniform(log_p_nodes[0] - 1.0, log_p_nodes[-1] + 1.0, n)
    return t, p


def test_providers_equal_numpy_bilinear_interpolation_off_the_nodes():
    """PCAOpacity (with a T-only table) and GridOpacity at random (T, P) off
    the nodes and past the table edges equal a NumPy interpolation, linear in
    (log10 T, log10 P) and clamped, to rtol 1e-12 in float64."""
    op, layer_pa, abund, tonly = _pca_arrays()
    nw, lo = op['coefT'].shape[-1], 2  # lo: a nonzero batch start
    log_t = np.asarray(op['logT'])

    pca = PCAOpacity(op, layer_pa, abund, dtype=np.float64, tonly=tonly)
    pca.pad(lo, nw + 2 * lo)
    t, p = _random_points(log_t, np.log10(layer_pa), seed=11)
    got = np.asarray(pca(jnp.asarray(t), jnp.asarray(p), lo, nw))
    np.testing.assert_allclose(
        got, _pca_ln_kappa(op, layer_pa, abund, tonly, t, p), rtol=1e-12)

    # The grid's nodes are off the layers, and its top node is above them.
    t_nodes = np.array([900.0, 1300.0, 1900.0, 2600.0])
    p_nodes = np.logspace(-5.5, 3.0, 6) * PA_PER_BAR
    grid = GridOpacity(
        PCAOpacity(op, layer_pa, abund, dtype=np.float64, tonly=tonly),
        t_nodes, p_nodes)
    grid.pad(lo, nw + 2 * lo)
    tn, pn = np.meshgrid(t_nodes, p_nodes, indexing='ij')
    node_ln_kappa = (_pca_ln_kappa(op, layer_pa, abund, tonly, tn, pn) -
                     _ln_n(tn, pn)[..., None])  # (nT, nP, nw)
    tg, pg = _random_points(np.log10(t_nodes), np.log10(p_nodes), seed=12)
    # Bilinear: linear in log T of the rows that are linear in log P.
    rows = np.stack([
        _lin(np.log10(p_nodes), node_ln_kappa[i], np.log10(pg))
        for i in range(t_nodes.size)
    ])  # (nT, npoint, nw)
    want = np.stack([
        _lin(np.log10(t_nodes), rows[:, k], np.log10(tg[k]))
        for k in range(tg.size)
    ]) + _ln_n(tg, pg)[:, None]
    got = np.asarray(grid(jnp.asarray(tg), jnp.asarray(pg), lo, nw))
    np.testing.assert_allclose(got, want, rtol=1e-12)


# Cross sections that keep the limb partly transparent: the arrays of
# test_retrieval_transmission._pca_model are opaque at every wavelength, which
# would hide any error behind a constant area.
LOG10_SIGMA_M2 = -31.0


def _model(doppler,
           dtype,
           nw=12,
           lon_step=30.0,
           n_levels=6,
           phases=(-8.0, 8.0)):
    """A Transmission3D with a PCA + T-only provider, its state (float64) and
    its ln abundances."""
    op, layer_pa, abund, tonly = _pca_arrays(nw=nw,
                                             log10_sigma=LOG10_SIGMA_M2)
    lon = fast_transit.fine_lon(lon_step)
    wl = 0.5 * np.exp(np.arange(nw) * 2e-5)
    opac = PCAOpacity(op, layer_pa, abund, dtype=dtype, tonly=tonly)
    model = Transmission3D(Grid(LAT, lon, n_levels, phases, wl, 0.1), R_STAR,
                           opac, chunk=nw,
                           doppler=DopplerSettings(doppler,
                                                   rotation_period_days=2.0))
    return model, _state(n_levels, z_top=3.0e6, lon=lon), jnp.asarray(abund)


@pytest.mark.parametrize('doppler', ['off', 'exact'])
def test_float32_model_equals_float64_at_float32_rounding(doppler):
    """A float32 Transmission3D (the default dtype) on the same state gives
    the float64 sector areas to rtol 2e-5.

    Measured: 4.3e-6 ('off') and 3.8e-6 ('exact'), about 35 float32
    roundings (1.2e-7): the exp of the optical depth, the shifts and the sums
    over pairs amplify the rounding. The bound is five times that, for
    platform differences in the matrix products.
    """
    shape = dict(nw=48, lon_step=10.0, n_levels=12, phases=(-10.0, 0.0, 10.0))
    m64, state, _ = _model(doppler, np.float64, **shape)
    m32, _, _ = _model(doppler, np.float32, **shape)
    want = np.asarray(m64.model(state).sector_area)
    got = np.asarray(m32.model(state.astype(np.float32)).sector_area)
    assert got.dtype == np.float32
    # Not opaque: the area changes with wavelength, so an error would show.
    assert np.ptp(want, axis=-1).min() > 0.1 * want.max()
    np.testing.assert_allclose(got, want, rtol=2e-5)


_ARGS = ('temperature', 'ln_pressure', 'altitude_scale', 'abundances')
PPM = 1e6  # outputs in ppm of the stellar disc keep the gradients near 1


@pytest.mark.parametrize('doppler, name', [
    ('off', n) for n in _ARGS
] + [('exact', n) for n in _ARGS + ('wind_ew', 'wind_ns')])
def test_gradients_match_finite_differences_and_are_finite(doppler, name):
    """Reverse-mode gradients of the sector and level areas with respect to
    one input agree with finite differences (jax.test_util.check_grads,
    float64, order 1, rtol 1e-5) and are finite and not all zero.

    Pressure enters as ln P and altitude as a scale on the levels: a step in
    raw Pa would turn a thin cell's pressure negative, and one in raw m
    would be noise against radii of 1e7 m (as in test_retrieval_emission).
    The base pressure is 7 bar, not the state's 10 bar: 10 bar is a layer
    node of the provider's table, where the interpolation has a kink and a
    central difference averages the two slopes.
    """
    model, state, abund = _model(doppler, np.float64)
    state = dataclasses.replace(state, pressure_pa=0.7 * state.pressure_pa)
    base = dict(temperature=state.temperature,
                ln_pressure=jnp.log(state.pressure_pa),
                altitude_scale=jnp.asarray(1.0),
                abundances=abund,
                wind_ew=state.vel_ew,
                wind_ns=state.vel_ns)

    def f(x):
        a = {**base, name: x}
        s = state_lib.AtmosphereState(a['temperature'],
                                      jnp.exp(a['ln_pressure']), a['wind_ew'],
                                      a['wind_ns'],
                                      a['altitude_scale'] * state.altitude,
                                      state.r_planet)
        res = model.model(s, arrs=model.arrs, abundances=a['abundances'])
        return PPM * res.sector_area, PPM * res.level_area

    out, vjp = jax.vjp(f, base[name])
    grad = np.asarray(vjp(jax.tree_util.tree_map(jnp.ones_like, out))[0])
    assert np.all(np.isfinite(grad)), f'{np.isnan(grad).sum()} NaN in grad'
    assert np.abs(grad).max() > 0
    jax.test_util.check_grads(f, (base[name],),
                              order=1,
                              modes=['rev'],
                              atol=1e-8,
                              rtol=1e-5)


def test_exact_doppler_converges_to_the_forward_code_at_second_order():
    """Transmission3D(doppler='exact') differs from Transit3D's per-crossing
    Doppler by an error that falls as the square of the longitude step.

    RMS error over phases and wavelengths at steps 10, 5 and 2.5 deg: 0.591,
    0.138 and 0.0343 ppm (observed orders 2.1 and 2.0). The tent weights make
    the first-order error of reading a crossing's shift at its column's
    longitude cancel, so the bound is an order within 1.8 to 2.3. At 2.5 deg
    the Doppler signal (exact minus off, RMS 174 ppm) agrees to 1.3e-4
    (asserted below 3e-4), and the RMS error is 2.0e-4 of it (asserted below
    4e-4: twice the measured, so a constant error in the projection longitude
    of half a step fails it, which the order alone does not see).
    """
    table, t_nodes, logp = _table()
    wl = 0.5 * np.exp(np.arange(table.shape[-1]) * 1e-5)
    phases = np.array([-12.0, 0.0, 9.0])
    opac = fast_transit.TableOpacity(table, t_nodes, logp, dtype=np.float64)
    steps = np.array([10.0, 5.0, 2.5])
    errors = []
    for step in steps:
        lon = fast_transit.fine_lon(step)
        state = _state(12, lon=lon)
        depth = {}
        for mode in ('off', 'exact'):
            model = Transmission3D(Grid(LAT, lon, 12, phases, wl, 0.1),
                                   R_STAR, opac, chunk=32,
                                   doppler=DopplerSettings(
                                       mode, rotation_period_days=2.0))
            depth[mode] = np.asarray(depth_ppm(model.model(state)))
        forward = np.stack([
            np.asarray(
                fast_transit.Transit3D(LAT, lon, np.asarray(state.altitude),
                                       R_P, R_STAR, [ph], wl, opac,
                                       dtype=np.float64, shell='linear',
                                       kappa_blend='linear',
                                       latitude_drift=False, doppler=True,
                                       p_rot=2.0).depth(
                                           state.temperature,
                                           state.pressure_pa, state.vel_ew,
                                           state.vel_ns))[0] for ph in phases
        ])
        errors.append(np.sqrt(np.mean((depth['exact'] - forward)**2)))
    errors = np.array(errors)
    orders = np.log(errors[:-1] / errors[1:]) / np.log(steps[:-1] / steps[1:])
    print(f'errors [ppm] {errors}, orders {orders}')
    assert np.all((orders > 1.8) & (orders < 2.3))
    rms = lambda x: np.sqrt(np.mean(x**2))  # noqa: E731
    signal = rms(forward - depth['off'])
    assert signal > 100.0  # ppm: the shifts matter
    assert abs(rms(depth['exact'] - depth['off']) - signal) < 3e-4 * signal
    assert errors[-1] < 4e-4 * signal
