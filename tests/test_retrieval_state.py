"""AtmosphereState, the hydrostatic level builders and the PCA providers."""
import dataclasses
import inspect

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from striker.atmosphere import gcm
from striker.opacity.lookup import blend_bilinear
from striker.opacity.providers import GridOpacity, PCAOpacity
from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import settings
from striker.retrieval import state as state_lib
from striker.rt.fast_transit import TableOpacity
from striker.utils import constants

R_P, MASS = 8.6e7, 1.7e27
PA_PER_BAR = float(constants.PA_PER_BAR)


def test_hydrostatic_levels_match_the_isothermal_closed_form():
    """Checks an isothermal column against P(r) = P0 exp(-(1/r0 - 1/r) mu
    m_u G M / (k T)), on the levels and above the native top (where the
    columns are extrapolated isothermally). The interpolation is linear in
    1 / r, so it is exact: to rounding, not to an interpolation error."""
    t_iso, mu = 1500.0, 2.3
    p_nat = np.logspace(1, -6, 400) * PA_PER_BAR
    t_nat = jnp.full((2, 3, p_nat.size), t_iso)
    z = state_lib.native_altitudes(t_nat, p_nat, R_P, MASS, mu)
    alt = 1.3 * float(z[0, 0, -1]) * np.linspace(1.0, 0.0, 30)
    t, p = state_lib.on_altitude_levels(t_nat, p_nat, alt, R_P, MASS, mu)
    scale = (mu * float(constants.AMU) * float(constants.G) * MASS /
             (float(constants.K_B) * t_iso))
    want = p_nat[0] * np.exp(-(1.0 / R_P - 1.0 / (R_P + alt)) * scale)
    np.testing.assert_allclose(np.asarray(p[1, 2]), want, rtol=1e-11)
    np.testing.assert_allclose(np.asarray(t), t_iso, rtol=1e-12)


def test_on_altitude_levels_keeps_the_input_precision():
    """Checks float32 temperature and pressure come back float32 and the
    native altitudes stay float64 (the geometry needs them), within float32
    rounding of the float64 result, and that a non-floating input is
    refused."""
    p_nat = np.logspace(1, -6, 60) * PA_PER_BAR
    t_nat = 1200.0 + 300.0 * np.linspace(0.0, 1.0, 60) * np.ones((2, 3, 60))
    z = state_lib.native_altitudes(t_nat, p_nat, R_P, MASS, 2.3)
    alt = 1.1 * float(z.max()) * np.linspace(1.0, 0.0, 20)
    t64, p64 = state_lib.on_altitude_levels(t_nat, p_nat, alt, R_P, MASS, 2.3)
    t32, p32 = state_lib.on_altitude_levels(
        t_nat.astype(np.float32), p_nat.astype(np.float32), alt, R_P, MASS,
        2.3)
    assert (t32.dtype, p32.dtype) == (np.float32, np.float32)
    z32 = state_lib.native_altitudes(t_nat.astype(np.float32),
                                     p_nat.astype(np.float32), R_P, MASS, 2.3)
    assert z32.dtype == np.float64
    np.testing.assert_allclose(np.asarray(t32), np.asarray(t64), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(p32), np.asarray(p64), rtol=3e-5)
    with pytest.raises(ValueError, match='floating'):
        state_lib.on_altitude_levels(np.full((60,), 1000, np.int32),
                                     np.arange(60, 0, -1) * 1000, alt, R_P,
                                     MASS, 2.3)


def test_on_altitude_levels_traces():
    """Checks jit gives the eager numbers (to rounding), as a retrieval
    needs."""
    p_nat = np.logspace(1, -6, 60) * PA_PER_BAR
    t_nat = 1200.0 + 300.0 * np.linspace(0.0, 1.0, 60) * np.ones((2, 3, 60))
    alt = 2e6 * np.linspace(1.0, 0.0, 20)
    want = state_lib.on_altitude_levels(t_nat, p_nat, alt, R_P, MASS, 2.3)
    got = jax.jit(lambda t, m: state_lib.on_altitude_levels(
        t, p_nat, alt, R_P, m, 2.3))(jnp.asarray(t_nat), MASS)
    for a, b in zip(got, want):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12)


def test_levels_cap_and_floor_count():
    """Checks level_altitudes (top = min(highest column top, zmax_ratio *
    r_planet)) and floor_columns (a column whose gas is unbound counts)."""
    z_native = jnp.asarray([[0.0, 1e6], [0.0, 2e6]])
    alt = state_lib.level_altitudes(z_native, R_P, 10.0, 5)
    np.testing.assert_allclose(np.asarray(alt), 2e6 * np.linspace(1, 0, 5))
    alt = state_lib.level_altitudes(z_native, R_P, 1e6 / R_P, 5)
    np.testing.assert_allclose(np.asarray(alt), 1e6 * np.linspace(1, 0, 5))
    with pytest.raises(ValueError, match='n_levels'):
        state_lib.level_altitudes(z_native, R_P, 1.0, 1)
    # Hot, light gas over a short pressure range stays bound; a huge scale
    # height (no gravity) hits the cap of 20 r_planet.
    p_nat = np.logspace(1, -6, 50) * PA_PER_BAR
    t_nat = jnp.stack([jnp.full(p_nat.size, 1000.0),
                       jnp.full(p_nat.size, 1e9)])
    z = state_lib.native_altitudes(t_nat, p_nat, R_P, MASS, 2.3)
    assert int(state_lib.floor_columns(z, R_P)) == 1


def test_state_is_a_pytree_through_jit_and_vmap():
    """Checks a state passes through jit and vmap with its fields batched,
    and that astype changes the precision of the fields but not the
    geometry."""
    shape = (2, 3, 4)
    one = state_lib.AtmosphereState(
        jnp.ones(shape), 2.0 * jnp.ones(shape), jnp.zeros(shape),
        jnp.zeros(shape), jnp.linspace(3.0, 0.0, 4), jnp.asarray(5.0))
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, 2.0 * x]), one)
    out = jax.jit(jax.vmap(lambda s: s.temperature * s.r_planet))(batch)
    np.testing.assert_allclose(np.asarray(out),
                               np.stack([5.0 * np.ones(shape),
                                         20.0 * np.ones(shape)]))
    low = one.astype(np.float32)
    assert low.temperature.dtype == np.float32
    assert low.altitude.dtype == one.altitude.dtype
    assert low.r_planet.dtype == one.r_planet.dtype
    # Winds are optional without Doppler; astype raised on None.
    calm = dataclasses.replace(one, vel_ew=None, vel_ns=None).astype(
        np.float32)
    assert calm.pressure_pa.dtype == np.float32 and calm.vel_ew is None


def test_from_atmosphere_copies_the_fields_and_refuses_bad_altitudes():
    """Checks from_atmosphere keeps the gcm fields in SI and rejects a
    column grid that does not descend to 0."""
    shape = (2, 3, 4)
    rng = np.random.default_rng(0)
    fields = {n: rng.uniform(1.0, 2.0, shape) for n in
              ('pressure', 'temperature', 'vel_ew', 'vel_ns')}
    atm = gcm.Atmosphere(lat=np.array([-30.0, 30.0]),
                         lon=np.array([0.0, 120.0, 240.0]),
                         z=np.linspace(3e6, 0.0, 4), **fields)
    st = state_lib.from_atmosphere(atm, R_P)
    np.testing.assert_array_equal(np.asarray(st.pressure_pa),
                                  fields['pressure'])
    np.testing.assert_array_equal(np.asarray(st.vel_ns), fields['vel_ns'])
    np.testing.assert_array_equal(np.asarray(st.altitude), atm.z)
    assert float(st.r_planet) == R_P
    atm.z = np.linspace(3e6, 1e5, 4)
    with pytest.raises(ValueError, match='descend to 0'):
        state_lib.from_atmosphere(atm, R_P)
    # NaN passes "diff >= 0", and an empty z has no last level.
    for z in (np.array([np.nan, 0.0]), np.array([3e6, np.nan, 0.0]),
              np.array([])):
        atm.z = z
        with pytest.raises(ValueError, match='descend to 0'):
            state_lib.from_atmosphere(atm, R_P)


def _pca(dtype=np.float64, n_sp=2, n_c=3, nw=40, seed=2):
    rng = np.random.default_rng(seed)
    p_lay_bar = np.logspace(-6, 2, 9)
    log_t = np.linspace(np.log10(800.0), np.log10(3000.0), 7)
    coef = rng.normal(size=(n_sp, n_c, p_lay_bar.size, nw)) * 0.2
    coef[:, 0] -= 27.0
    vec = np.stack([np.ones_like(log_t), log_t - 3.0, (log_t - 3.0)**2], -1)
    op = dict(coefT=coef, vec=np.stack([vec] * n_sp), logT=log_t)
    rows = np.log([1e-3, 1e-5])
    return op, p_lay_bar, log_t, vec, coef, rows


def test_pca_and_grid_providers_match_the_expansion_at_nodes():
    """Checks PCAOpacity (pressures in Pa) against the PCA sum written out
    at a (T, P) node, and GridOpacity against PCAOpacity there (the grid is
    exact at its nodes)."""
    op, p_lay_bar, log_t, vec, coef, rows = _pca()
    n_sp, nw = coef.shape[0], coef.shape[-1]
    p_lay_pa = p_lay_bar * PA_PER_BAR
    pca = PCAOpacity(op, p_lay_pa, rows, dtype=np.float64)
    grid = GridOpacity(PCAOpacity(op, p_lay_pa, rows, dtype=np.float64),
                       10.0**log_t[1:5])
    pca.pad(0, nw)
    grid.pad(0, nw)
    i_t, i_p = 2, 4
    t, p = jnp.asarray([10.0**log_t[i_t]]), jnp.asarray([p_lay_pa[i_p]])
    ln_sigma = np.log(10.0) * np.einsum('sc,scw->sw', vec[i_t] * np.ones(
        (n_sp, 1)), coef[:, :, i_p])
    n = p_lay_pa[i_p] / (float(constants.K_B) * 10.0**log_t[i_t])
    want = np.log(np.exp(ln_sigma + rows[:, None]).sum(0)) + np.log(n)
    np.testing.assert_allclose(np.asarray(pca(t, p, 0, nw))[0], want,
                               rtol=1e-12)
    np.testing.assert_allclose(np.asarray(grid(t, p, 0, nw)),
                               np.asarray(pca(t, p, 0, nw)), rtol=1e-12)
    assert grid.pressure_grid_pa.shape == (4, p_lay_pa.size)
    np.testing.assert_allclose(np.asarray(grid.pressure_grid_pa[0]),
                               p_lay_pa, rtol=1e-14)


def test_providers_take_abundances_per_call_and_check_their_layers():
    """Checks that abundances passed to a call replace the default (adding
    ln 2 to every row doubles kappa), and that layer pressures in the wrong
    unit are refused."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    nw = op['coefT'].shape[-1]
    pca = PCAOpacity(op, p_lay_bar * PA_PER_BAR, rows, dtype=np.float64)
    pca.pad(0, nw)
    t, p = jnp.asarray([1500.0]), jnp.asarray([1e4])
    base = pca(t, p, 0, nw)
    doubled = pca(t, p, 0, nw, abundances=jnp.asarray(rows) + np.log(2.0))
    np.testing.assert_allclose(np.asarray(doubled - base), np.log(2.0),
                               atol=1e-12)
    with pytest.raises(ValueError, match='layer_pressure_pa'):
        PCAOpacity(op, p_lay_bar[::-1] * PA_PER_BAR, rows)
    with pytest.raises(ValueError, match='pressure_nodes_pa'):
        GridOpacity(pca, 10.0**log_t[1:5], np.array([1.0]))


def test_providers_check_the_abundance_rows():
    """Checks a provider refuses abundances without one row per species,
    in the constructor and in a call (a short array failed deep in the scan,
    an extra row was ignored), for PCAOpacity and GridOpacity, with and
    without T-only species."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    nw = op['coefT'].shape[-1]
    p_lay_pa = p_lay_bar * PA_PER_BAR
    t, p = jnp.asarray([1500.0]), jnp.asarray([1e4])
    with pytest.raises(ValueError, match='one ln mixing ratio row'):
        PCAOpacity(op, p_lay_pa, rows[:1])
    tonly = np.full((1, log_t.size, nw), -25.0)
    with pytest.raises(ValueError, match='2 PCA species and 1 T-only'):
        PCAOpacity(op, p_lay_pa, rows, tonly=tonly)
    for tonly_rows in (None, tonly):
        n_rows = 2 + (0 if tonly_rows is None else 1)
        pca = PCAOpacity(op, p_lay_pa, np.log(np.full(n_rows, 1e-4)),
                         dtype=np.float64, tonly=tonly_rows)
        grid = GridOpacity(pca, 10.0**log_t[1:5])
        pca.pad(0, nw)
        for provider in (pca, grid):
            provider(t, p, 0, nw, abundances=jnp.zeros(n_rows))
            for bad in (n_rows - 1, n_rows + 1):
                with pytest.raises(ValueError, match='abundances has shape'):
                    provider(t, p, 0, nw, abundances=jnp.zeros(bad))


def test_providers_share_one_call_signature_and_refuse_use_before_pad():
    """Checks PCAOpacity, GridOpacity and TableOpacity take the same first
    arguments and expose dtype and nw, that a call before pad raises
    RuntimeError, that PCAOpacity (and so GridOpacity) cannot be padded twice
    while TableOpacity can, and that a table refuses abundances."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    nw = op['coefT'].shape[-1]
    p_lay_pa = p_lay_bar * PA_PER_BAR
    pca = PCAOpacity(op, p_lay_pa, rows, dtype=np.float64)
    grid = GridOpacity(pca, 10.0**log_t[1:5])
    rng = np.random.default_rng(0)
    table = TableOpacity(rng.normal(-6.0, 1.0, (5, 9, nw)),
                         np.linspace(800.0, 3000.0, 5),
                         np.log10(p_lay_pa), dtype=np.float64)
    names = ['temperature', 'pressure_pa', 'start', 'n', 'abundances', 'arrs']
    for provider in (pca, grid, table):
        assert list(inspect.signature(
            provider.__call__).parameters)[:6] == names
        assert provider.nw == nw and provider.dtype == np.float64
    t, p = jnp.asarray([1500.0]), jnp.asarray([1e4])
    for provider in (pca, grid, table):
        with pytest.raises(RuntimeError, match='pad'):
            provider(t, p, 0, nw)
    arrs = table.pad(2, nw + 4)
    assert table.pad(0, nw)['tab'].shape[-1] == nw  # repeatable
    assert table(t, p, 2, nw, arrs=arrs).shape == (1, nw)
    with pytest.raises(ValueError, match='no abundances'):
        table(t, p, 2, nw, abundances=jnp.zeros(2), arrs=arrs)
    grid.pad(0, nw)
    for provider in (pca, grid):
        with pytest.raises(RuntimeError, match='already padded'):
            provider.pad(0, nw)


def test_providers_floor_an_underflowing_cross_section_sum():
    """Checks that where the summed cross sections underflow in float32
    (1e-38 x 1e-4 is below the smallest normal number, and GPUs flush it to
    0) ln kappa stays finite at ln(tiny) + ln n and its gradient with respect
    to the abundances is finite (log(0) is -inf, whose gradient is NaN), for
    PCAOpacity and for GridOpacity on it. A sum above the floor is not
    touched."""
    n_wl, n_layer = 4, 3
    tiny = float(np.finfo(np.float32).tiny)
    temperature = jnp.full((2,), 1500.0, jnp.float32)
    pressure = jnp.asarray([1e-2, 1e4], jnp.float32)
    ln_n = np.log(np.asarray(pressure, np.float64) /
                  (float(constants.K_B) * 1500.0))
    ln_abundance = np.array([np.log(1e-4)])
    for log10_sigma, floored in ((-30.0, False), (-38.0, True)):
        coef = np.full((1, 1, n_layer, n_wl), log10_sigma)
        op = dict(coefT=coef,
                  vec=np.ones((1, 2, 1)),
                  logT=np.log10([500.0, 3000.0]))
        pca = PCAOpacity(op,
                         np.array([1.0, 1e2, 1e4]),
                         ln_abundance,
                         dtype=np.float32)
        grid = GridOpacity(PCAOpacity(op,
                                      np.array([1.0, 1e2, 1e4]),
                                      ln_abundance,
                                      dtype=np.float32),
                           np.array([800.0, 2000.0]),
                           np.array([1e-2, 1e4]))
        for provider in (pca, grid):
            arrs = provider.pad(0, n_wl)

            def total(a):
                return jnp.sum(
                    jnp.exp(
                        provider(temperature,
                                 pressure,
                                 0,
                                 n_wl,
                                 abundances=a,
                                 arrs=arrs)))

            ln_kappa = np.asarray(
                provider(temperature, pressure, 0, n_wl, arrs=arrs))
            grad = jax.grad(total)(jnp.asarray(ln_abundance, jnp.float32))
            assert np.all(np.isfinite(ln_kappa)) and np.all(np.isfinite(grad))
            if floored:
                np.testing.assert_allclose(ln_kappa[:, 0],
                                           np.log(tiny) + ln_n,
                                           rtol=1e-5)
            else:
                assert np.all(ln_kappa[:, 0] > np.log(tiny) + ln_n + 5.0)


@pytest.mark.parametrize('kind', ['pca', 'grid'])
def test_number_density_gradient_survives_a_recomputed_chunk(kind):
    """Checks the float32 providers' gradient in ln P is finite at 1e-20 Pa
    when the lookup runs in a checkpointed wavelength loop, as the models'
    backward pass recomputes a chunk. XLA turned the chain rule of
    ln(P / (k T)) into a division by P k T, which is 0 in float32 there,
    giving inf. Also checks an integer T or P passes when the other input is
    differentiated (its tangent is float0)."""
    op, p_lay_bar, _, _, _, rows = _pca(np.float32, nw=8)
    provider = PCAOpacity(op, p_lay_bar * PA_PER_BAR, rows, dtype=np.float32)
    if kind == 'grid':
        provider = GridOpacity(provider, np.array([800.0, 2000.0]))
    arrs = provider.pad(0, 8)

    def total(temperature, pressure_pa):

        def chunk(start):
            return jnp.sum(provider(temperature, pressure_pa, start, 4,
                                    arrs=arrs))

        return jnp.sum(jax.lax.map(jax.checkpoint(chunk), jnp.arange(2) * 4))

    temperature = jnp.full((3,), 1500.0, jnp.float32)
    ln_p = jnp.log(jnp.asarray([1e-20, 1e2, 1e4]))
    grad = jax.jit(jax.grad(lambda x: total(
        temperature, jnp.exp(x).astype(jnp.float32))))(ln_p)
    assert np.all(np.isfinite(np.asarray(grad)))
    integer_t = jnp.full((3,), 1500, jnp.int32)
    pressure_pa = jnp.asarray([1e2, 1e3, 1e4], jnp.float32)
    grad = jax.grad(total, argnums=1)(integer_t, pressure_pa)
    assert np.all(np.isfinite(np.asarray(grad)))
    grad = jax.grad(total)(temperature, jnp.asarray([100, 1000, 10000]))
    assert np.all(np.isfinite(np.asarray(grad)))


def test_native_pressures_must_descend_when_concrete_and_may_be_traced():
    """Checks native_altitudes and on_altitude_levels refuse pressures given
    top first (the altitudes came out negative, silently), or not finite or
    positive, and accept list inputs; and that a traced pressure (under jit)
    is not checked and gives the eager numbers."""
    p_nat = np.logspace(1, -6, 60) * PA_PER_BAR
    t_nat = 1200.0 * np.ones((2, 3, 60))
    alt = 2e6 * np.linspace(1.0, 0.0, 20)
    for bad in (p_nat[::-1].copy(), np.where(np.arange(60) == 7, np.nan,
                                             p_nat), -p_nat,
                np.where(np.arange(60) == 7, p_nat[6], p_nat)):
        with pytest.raises(ValueError, match='strictly descending'):
            state_lib.native_altitudes(t_nat, bad, R_P, MASS, 2.3)
        with pytest.raises(ValueError, match='strictly descending'):
            state_lib.on_altitude_levels(t_nat, bad, alt, R_P, MASS, 2.3)
    want = state_lib.on_altitude_levels(t_nat, p_nat, alt, R_P, MASS, 2.3)
    as_lists = state_lib.on_altitude_levels(t_nat.tolist(), list(p_nat), alt,
                                            R_P, MASS, 2.3)
    traced = jax.jit(lambda t, p: state_lib.on_altitude_levels(
        t, p, alt, R_P, MASS, 2.3))(t_nat, p_nat)
    for got in (as_lists, traced):
        for a, b in zip(got, want):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       rtol=1e-12)


def test_check_state_reads_a_concrete_altitude_and_skips_a_traced_one():
    """Checks check_state refuses a concrete altitude that is not strictly
    descending or not finite, names the level, ends at 0 only when asked,
    and lets a traced altitude (jit, vmap over samples) through."""
    shape = (2, 3, 4)
    fields = dict(temperature=jnp.ones(shape), pressure_pa=jnp.ones(shape),
                  vel_ew=jnp.zeros(shape), vel_ns=jnp.zeros(shape),
                  r_planet=jnp.asarray(R_P))

    def state(altitude):
        return state_lib.AtmosphereState(altitude=jnp.asarray(altitude),
                                         **fields)

    state_lib.check_state(state([3.0, 2.0, 1.0, 0.0]), shape, True, True)
    state_lib.check_state(state([4.0, 3.0, 2.0, 1.0]), shape, True)
    for bad in ([0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 2.0, 0.0],
                [3.0, np.nan, 1.0, 0.0]):
        with pytest.raises(ValueError, match='state.altitude'):
            state_lib.check_state(state(bad), shape, True)
    with pytest.raises(ValueError, match='must end at 0, not 5'):
        state_lib.check_state(state([8.0, 7.0, 6.0, 5.0]), shape, True, True)
    state_lib.check_state(state([8.0, 7.0, 6.0, 0.5]), shape, True, True)
    with pytest.raises(ValueError, match='level 2 .* not below level 1'):
        state_lib.check_state(state([3.0, 2.0, 2.0, 0.0]), shape, True)
    with pytest.raises(ValueError, match=r'state.altitude has shape \(3,\)'):
        state_lib.check_state(state([2.0, 1.0, 0.0]), shape, True)
    ascending = state([0.0, 1.0, 2.0, 3.0])
    jax.jit(lambda s: state_lib.check_state(s, shape, True, True))(ascending)
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), ascending)
    jax.vmap(lambda s: state_lib.check_state(s, shape, True, True))(batch)


def test_native_inputs_must_be_physical_when_concrete():
    """Checks native_altitudes and on_altitude_levels refuse a concrete
    temperature, radius, mass or mean molecular weight that is zero,
    negative or not finite (mu_amu = 0 gave NaN altitudes), and that a traced
    one is not checked."""
    p_nat = np.logspace(1, -6, 20) * PA_PER_BAR
    t_nat = 1200.0 * np.ones((2, 20))
    alt = 2e6 * np.linspace(1.0, 0.0, 5)
    cold = t_nat.copy()
    cold[1, 7] = 0.0
    for name, kw in (('mu_amu', dict(mu_amu=0.0)),
                     ('mu_amu', dict(mu_amu=np.nan)),
                     ('mass', dict(mass=-MASS)),
                     ('r_planet', dict(r_planet=0.0)),
                     ('mass', dict(mass=np.inf)),
                     ('temperature', dict(temperature=cold))):
        args = dict(temperature=t_nat, r_planet=R_P, mass=MASS, mu_amu=2.3)
        args.update(kw)
        with pytest.raises(ValueError, match=rf'{name} .* finite and positive'):
            state_lib.native_altitudes(pressure_pa=p_nat, **args)
        with pytest.raises(ValueError, match=rf'{name} .* finite and positive'):
            state_lib.on_altitude_levels(pressure_pa=p_nat, altitude=alt,
                                         **args)
    want = state_lib.native_altitudes(t_nat, p_nat, R_P, MASS, 2.3)
    got = jax.jit(lambda m, mu: state_lib.native_altitudes(
        t_nat, p_nat, R_P, m, mu))(MASS, 2.3)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12)



def test_a_list_of_traced_altitudes_works_under_jit():
    """Checks check_state and on_altitude_levels take an altitude given as a
    Python list of traced scalars (the concrete-value checks crashed on it)."""
    shape = (2, 3, 4)
    fields = dict(temperature=jnp.ones(shape), pressure_pa=jnp.ones(shape),
                  vel_ew=jnp.zeros(shape), vel_ns=jnp.zeros(shape),
                  r_planet=jnp.asarray(R_P))

    def check(levels):
        state = state_lib.AtmosphereState(altitude=list(levels), **fields)
        state_lib.check_state(state, shape, True, True)
        return levels.sum()

    jax.jit(check)(jnp.asarray([3.0, 2.0, 1.0, 0.0]))
    p_nat = np.logspace(1, -6, 20) * PA_PER_BAR
    t_nat = 1200.0 * np.ones((2, 20))
    levels = 2e6 * np.linspace(1.0, 0.0, 5)
    want = state_lib.on_altitude_levels(t_nat, p_nat, levels, R_P, MASS, 2.3)
    got = jax.jit(lambda z: state_lib.on_altitude_levels(
        t_nat, p_nat, list(z), R_P, MASS, 2.3))(jnp.asarray(levels))
    np.testing.assert_allclose(np.asarray(got[0]), np.asarray(want[0]),
                               rtol=1e-12)



def test_check_state_says_the_winds_are_missing_with_doppler_shifts():
    """Checks a state without winds, given to a Doppler model, gets a message
    that names the winds (it said only 'shape ()')."""
    shape = (2, 3, 4)
    state = state_lib.AtmosphereState(
        temperature=jnp.ones(shape), pressure_pa=jnp.ones(shape),
        vel_ew=None, vel_ns=None, altitude=jnp.asarray([3.0, 2.0, 1.0, 0.0]),
        r_planet=jnp.asarray(R_P))
    state_lib.check_state(state, shape, False)
    with pytest.raises(ValueError, match='Doppler shifts need the winds'):
        state_lib.check_state(state, shape, True)



def test_check_state_refuses_a_non_finite_concrete_temperature_or_pressure():
    """Checks check_state names a concrete NaN or inf temperature or
    pressure and its cell (the CUDA kernels' clips turned a NaN into a
    finite spectrum), and lets traced ones through."""
    shape = (2, 3, 4)
    good = state_lib.AtmosphereState(
        temperature=jnp.ones(shape), pressure_pa=jnp.ones(shape),
        vel_ew=jnp.zeros(shape), vel_ns=jnp.zeros(shape),
        altitude=jnp.asarray([3.0, 2.0, 1.0, 0.0]), r_planet=jnp.asarray(R_P))
    for name, bad in (('temperature', np.nan), ('pressure_pa', np.nan),
                      ('pressure_pa', np.inf), ('temperature', -np.inf)):
        x = np.ones(shape)
        x[1, 2, 3] = bad
        state = dataclasses.replace(good, **{name: jnp.asarray(x)})
        with pytest.raises(ValueError,
                           match=rf'state.{name} .* \(1, 2, 3\) is {bad}'):
            state_lib.check_state(state, shape, True)
        jax.jit(lambda s: state_lib.check_state(s, shape, True))(state)


def test_pca_tables_are_checked_for_order_and_shape():
    """Checks PCAOpacity refuses a logT axis that descends or has another
    length than vec, vec and tonly that do not match coefT (each gave wrong
    values or an error inside the scan), and a non-finite logT."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    nw = op['coefT'].shape[-1]
    p_lay_pa = p_lay_bar * PA_PER_BAR

    def build(**changes):
        return PCAOpacity(dict(op, **changes), p_lay_pa, rows,
                          dtype=np.float64)

    build()
    with pytest.raises(ValueError, match='logT.*strictly ascending'):
        build(logT=log_t[::-1].copy())
    with pytest.raises(ValueError, match='logT.*finite'):
        build(logT=np.where(np.arange(log_t.size) == 2, np.nan, log_t))
    with pytest.raises(ValueError, match=r'logT.* with 7 values'):
        build(logT=log_t[:-1])
    with pytest.raises(ValueError, match=r'op\["vec"\] must be \(S, nT, c\)'):
        build(vec=op['vec'][:, :, :2])
    with pytest.raises(ValueError, match=r'op\["coefT"\] must be'):
        build(coefT=op['coefT'][0])
    tonly = np.full((1, log_t.size, nw), -25.0)
    with pytest.raises(ValueError, match='tonly must be'):
        PCAOpacity(op, p_lay_pa, np.log(np.full(3, 1e-4)),
                   tonly=tonly[:, :-1])
    with pytest.raises(ValueError, match='tonly must be'):
        PCAOpacity(op, p_lay_pa, np.log(np.full(3, 1e-4)),
                   tonly=tonly[..., :-1])
    PCAOpacity(op, p_lay_pa, np.log(np.full(3, 1e-4)), tonly=tonly)


def test_blend_bilinear_follows_the_table_rank():
    """Checks blend_bilinear on a 2-D table (the result was a wrong (3, 3)
    array) and a 4-D one (a broadcast error), against the blend written out,
    and that a 3-D table is unchanged."""
    rng = np.random.default_rng(0)
    i, j = np.array([0, 1, 2]), np.array([3, 0, 2])
    wi, wj = np.array([0.2, 0.5, 0.9]), np.array([0.7, 0.1, 0.4])
    for shape in ((4, 5), (4, 5, 6), (4, 5, 6, 7)):
        table = rng.normal(size=shape)
        w = lambda x: x.reshape((3,) + (1,) * (len(shape) - 2))
        want = ((1 - w(wi)) * ((1 - w(wj)) * table[i, j] +
                               w(wj) * table[i, j + 1]) + w(wi) *
                ((1 - w(wj)) * table[i + 1, j] + w(wj) * table[i + 1, j + 1]))
        got = blend_bilinear(table, i, wi, j, wj)
        assert got.shape == want.shape == (3,) + shape[2:]
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-14)


def test_table_opacity_axes_are_checked():
    """Checks TableOpacity refuses a T or logP axis that descends or has
    another length than the table's, and a table that is not 3-D (each gave
    wrong values, silently)."""
    table = np.zeros((5, 9, 4))
    t, logp = np.linspace(800.0, 3000.0, 5), np.linspace(-3.0, 5.0, 9)
    TableOpacity(table, t, logp)
    with pytest.raises(ValueError, match='T must be strictly ascending'):
        TableOpacity(table, t[::-1].copy(), logp)
    with pytest.raises(ValueError, match='logP must be strictly ascending'):
        TableOpacity(table, t, logp[::-1].copy())
    with pytest.raises(ValueError, match='logP must be 1-D with 9 values'):
        TableOpacity(table, t, logp[:-1])
    with pytest.raises(ValueError, match=r'table must be \(nT, nP, nw\)'):
        TableOpacity(table[0], t, logp)


def test_table_opacity_floors_zero_opacity_and_refuses_nan_and_inf():
    """Checks TableOpacity takes log10 kappa as OpacityTable does: -inf
    (kappa = 0) is floored at LOG10_TINY in the padded table the lookups
    read (-inf x 0 in the blend gave NaN, and a wrong finite value on the
    CUDA kernels), the caller's array is left as it is, a nested list is
    taken as its array (pad() failed on it), and NaN or +inf is refused."""
    t, logp = np.linspace(800.0, 3000.0, 5), np.linspace(-3.0, 5.0, 9)
    table = np.zeros((5, 9, 4))
    table[:, 2, 1] = -np.inf
    padded = np.asarray(TableOpacity(table, t, logp).pad(0, 4)['tab'])
    want = np.where(np.isneginf(table), constants.LOG10_TINY, table)
    assert np.array_equal(padded, want)
    assert np.isneginf(table[0, 2, 1])
    from_list = TableOpacity(want.tolist(), t, logp).pad(0, 4)['tab']
    assert np.array_equal(np.asarray(from_list), padded)
    for bad in (np.nan, np.inf):
        table[0, 0, 0] = bad
        with pytest.raises(ValueError, match=r'NaN or \+inf'):
            TableOpacity(table, t, logp)


def test_count_and_positive_checks_take_numbers_only():
    """A 0-d array is a count (it was refused) and 2**70 is checked without
    a TypeError; a string or a bool is not a radius (float() took them)."""
    for count in (np.array(32), jnp.asarray(32), 32, 8.0, 2**70):
        settings.check_count('chunk', count)
    for bad in (True, 'a', 1.5, np.nan, np.inf, 0, np.array([3])):
        with pytest.raises(ValueError, match='chunk must be'):
            settings.check_count('chunk', bad)
    for radius in (7.6e8, np.float32(2.0), jnp.asarray(3.0)):
        settings.check_positive('r_star [m]', radius)
    for bad in ('7.6e8', True, np.bool_(True), 0.0, np.nan):
        with pytest.raises(ValueError, match='finite and positive'):
            settings.check_positive('r_star [m]', bad)
    with pytest.raises(ValueError, match='pass a scalar'):
        settings.check_positive('r_star [m]', np.array([7.6e8]))
    # The same refusal where a Starlight takes the distance.
    for bad in ('1e9', True):
        with pytest.raises(ValueError, match='orbital_distance'):
            settings.Starlight(bad)


def test_gray_deck_with_a_nan_top_is_nan():
    """A NaN top compared False everywhere: silently no deck."""
    pressure = jnp.asarray([1.0, 1e3, 1e5])
    kappa = retrieval_clouds.gray_deck_kappa(pressure, jnp.nan, np.float64)
    assert np.isnan(np.asarray(kappa)).all()
    kappa = retrieval_clouds.gray_deck_kappa(pressure, 1e3, np.float64)
    np.testing.assert_array_equal(
        np.asarray(kappa) > 0, [False, True, True])


def test_on_altitude_levels_refuses_levels_below_the_native_data():
    """Levels below altitude 0 got the deepest native level's T and P: an
    isothermal column's 1e7 Pa at 0 stayed 1e7 Pa at -1e6 m."""
    p_nat = np.logspace(2, -6, 40) * PA_PER_BAR
    t_nat = jnp.full((2, 3, p_nat.size), 1000.0)
    with pytest.raises(ValueError, match='below 0'):
        state_lib.on_altitude_levels(t_nat, p_nat,
                                     np.linspace(2e6, -1e6, 10), R_P, MASS,
                                     2.3)


def test_pca_call_takes_python_numbers_and_lists():
    """Checks PCAOpacity (alone and under GridOpacity) takes abundances as a
    list and temperature and pressure as Python floats, as TableOpacity does,
    and gives the array result (it raised AttributeError on .ndim)."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    nw = op['coefT'].shape[-1]
    pca = PCAOpacity(op, p_lay_bar * PA_PER_BAR, rows, dtype=np.float64)
    pca.pad(0, nw)
    want = pca(jnp.asarray(1500.0), jnp.asarray(1e4), 0, nw)
    np.testing.assert_array_equal(np.asarray(pca(1500.0, 1e4, 0, nw)),
                                  np.asarray(want))
    t, p = jnp.asarray([1500.0, 1600.0]), jnp.asarray([1e4, 1e3])
    np.testing.assert_array_equal(
        np.asarray(pca(t, p, 0, nw, abundances=list(rows))),
        np.asarray(pca(t, p, 0, nw)))
    grid = GridOpacity(pca, 10.0**log_t[1:5])
    np.testing.assert_array_equal(
        np.asarray(grid(t, p, 0, nw, abundances=list(rows))),
        np.asarray(grid(t, p, 0, nw)))
    # GridOpacity's own log10 of T and P raised TypeError on lists.
    np.testing.assert_array_equal(
        np.asarray(grid([1500.0, 1600.0], [1e4, 1e3], 0, nw)),
        np.asarray(grid(t, p, 0, nw)))


def test_float32_radius_gives_the_float64_cap_count():
    """Checks floor_columns counts a column native_altitudes capped when
    r_planet is a float32 scalar. For this radius the two caps, each rounded
    in float32, differed by more than the tolerance and the count was 0. A
    bound column is still not counted."""
    p_nat = np.logspace(1, -6, 60) * PA_PER_BAR
    r32 = jnp.float32(1.7717336e7)
    hot = np.full((1, 1, 60), 4000.0)
    z = state_lib.native_altitudes(hot, p_nat, r32, 1e24, 2.3)
    np.testing.assert_allclose(float(z[0, 0, -1]), 19.0 * float(r32),
                               rtol=1e-9)
    assert int(state_lib.floor_columns(z, r32)) == 1
    cold = np.full((1, 1, 60), 300.0)
    z = state_lib.native_altitudes(cold, p_nat, r32, 1e27, 2.3)
    assert int(state_lib.floor_columns(z, r32)) == 0
    assert state_lib.level_altitudes(z, r32, 0.6, 5).dtype == np.float64


def test_infinite_pressures_and_nodes_are_refused():
    """Checks a +inf layer pressure, node, or cloud pressure is refused when
    built (each passed the sign and order checks and gave NaN later)."""
    op, p_lay_bar, log_t, _, _, rows = _pca()
    p_lay_pa = p_lay_bar * PA_PER_BAR
    pca = PCAOpacity(op, p_lay_pa, rows, dtype=np.float64)
    with pytest.raises(ValueError, match='layer_pressure_pa.*finite'):
        PCAOpacity(op, np.append(p_lay_pa[:-1], np.inf), rows)
    with pytest.raises(ValueError, match='temperature_nodes.*finite'):
        GridOpacity(pca, [500.0, np.inf])
    with pytest.raises(ValueError, match='pressure_nodes_pa.*finite'):
        GridOpacity(pca, 10.0**log_t[1:5], [1.0, np.inf])
    with pytest.raises(ValueError, match='finite'):
        retrieval_clouds.RMClouds(
            '', [np.inf, 1e5, 1e4], [1.0], 0.0, [], 1.0, 1.0, [1.0])


def test_check_state_refuses_a_radius_that_is_not_a_scalar():
    """Checks check_state refuses r_planet of shape (1,) or (n_levels,)
    (the first gave a (1, nphase, nw) depth, the second a wrong geometry,
    silently)."""
    shape = (2, 3, 4)
    fields = dict(temperature=jnp.ones(shape), pressure_pa=jnp.ones(shape),
                  vel_ew=jnp.zeros(shape), vel_ns=jnp.zeros(shape),
                  altitude=jnp.asarray([3.0, 2.0, 1.0, 0.0]))
    state_lib.check_state(
        state_lib.AtmosphereState(r_planet=jnp.asarray(R_P), **fields), shape,
        True)
    for radius in ([R_P], [R_P] * 4):
        with pytest.raises(ValueError, match='r_planet.*must be a scalar'):
            state_lib.check_state(
                state_lib.AtmosphereState(r_planet=jnp.asarray(radius),
                                          **fields), shape, True)


def test_axes_with_one_value_are_refused():
    """Checks native pressures, a table's T and logP, and the PCA's logT with
    one value are refused: the lookups need a pair of nodes (a 1-row table's
    bracket index was -1, and 1 native level gave altitude 0 everywhere)."""
    with pytest.raises(ValueError, match='at least 2 levels'):
        state_lib.native_altitudes(np.full((1, 1, 1), 1000.0), [1e5], R_P,
                                   MASS, 2.3)
    with pytest.raises(ValueError, match='T must have at least 2'):
        TableOpacity(np.zeros((1, 5, 3)), [1000.0], np.linspace(0.0, 4.0, 5))
    with pytest.raises(ValueError, match='logP must have at least 2'):
        TableOpacity(np.zeros((5, 1, 3)), np.linspace(800.0, 3000.0, 5),
                     [2.0])
