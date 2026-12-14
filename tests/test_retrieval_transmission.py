"""Transmission3D: the dense path-weight model against the fixed-geometry
model, the Doppler modes, batching and the argument checks."""
import dataclasses
import re

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from striker.opacity.providers import PCAOpacity
from striker.retrieval import (AtmosphereState, DopplerSettings, Emission3D,
                               Grid, Transmission3D, depth_ppm, geometry)
from striker.rt import fast_transit

R_P, R_STAR = 8.6e7, 7.6e8
PA_PER_BAR = 1e5
LAT = np.array([-67.5, -22.5, 22.5, 67.5])
LON = fast_transit.fine_lon(10.0)


def _table(nw=96, seed=0):
    """A non-gray log10 kappa [1/m] table on (T, log10 P [Pa]) nodes: a
    continuum and lines a few pixels wide."""
    rng = np.random.default_rng(seed)
    t_nodes = np.linspace(800.0, 3000.0, 6)
    logp_pa = np.linspace(-8.0, 2.0, 11) + 5.0
    lines = np.convolve(rng.normal(size=nw + 2), np.ones(3) / 3.0, 'valid')
    table = (-6.0 + 0.6 * (logp_pa[None, :, None] - 5.0) + 4e-4 *
             (t_nodes[:, None, None] - 1500.0) + 1.5 * lines[None, None, :])
    return table, t_nodes, logp_pa


def _state(nlev, z_top=4.0e6, lon=LON, alt=None):
    """A day-night planet on nlev levels, as an AtmosphereState (SI)."""
    if alt is None:
        alt = z_top * np.linspace(1.0, 0.0, nlev)
    lonr, latr = np.radians(lon), np.radians(LAT)
    shape = (LAT.size, lon.size, nlev)
    t = (1300.0 + 500.0 * np.cos(lonr)[None, :, None] *
         np.cos(latr)[:, None, None]) * np.ones(shape)
    p = 10.0 * PA_PER_BAR * np.exp(-alt / 5.0e5)[None, None, :] * np.ones(
        shape)
    u = 4.0e3 * np.ones(shape)
    v = 1.0e3 * np.sin(lonr)[None, :, None] * np.ones(shape)
    return AtmosphereState(*(jnp.asarray(x, float) for x in (t, p, u, v, alt,
                                                              R_P)))


def _doppler(mode, **kw):
    """The DopplerSettings of a test model: a 2-day rotation unless given."""
    kw.setdefault('rotation_period_days', 2.0)
    return DopplerSettings(mode, **kw)


def _model(table_args, nlev, phases, doppler, chunk, **kw):
    """A float64 Transmission3D on a table; doppler is a mode, and kw may
    hold DopplerSettings fields."""
    table, t_nodes, logp_pa = table_args
    wl = 0.5 * np.exp(np.arange(table.shape[-1]) * kw.pop('dlnl', 3e-5))
    opac = fast_transit.TableOpacity(table, t_nodes, logp_pa, dtype=np.float64)
    fields = {
        k: kw.pop(k)
        for k in ('rotation_period_days', 'ref_phases_deg', 'vmax') if k in kw
    }
    grid = Grid(LAT, LON, nlev, phases, wl, kw.pop('zmax_ratio', 0.1))
    return Transmission3D(grid, R_STAR, opac, chunk=chunk,
                          doppler=_doppler(doppler, **fields), **kw)


# (longitude step [deg], levels, zmax_ratio / the state's z_top / r_planet,
# geometric level spacing): an atmosphere far below zmax_ratio on few,
# unevenly spaced levels crosses levels at offsets the largest atmosphere
# does not, and the pair superset must still hold them.
@pytest.mark.parametrize('lon_step, nlev, zmax_factor, spacing', [
    (10.0, 24, 1.2, False),
    (3.0, 6, 20.0, False),
    (3.0, 12, 20.0, True),
])
def test_model_equals_the_fixed_geometry_model_without_doppler(
        lon_step, nlev, zmax_factor, spacing):
    """Checks the dense path-weight product against Transit3D's crossing
    sums (shell='linear', linear blend in longitude, no latitude drift): the
    same quadrature, so the same depths to rounding, at three phases. The
    depth includes the opaque core (depth_ppm)."""
    table, t_nodes, logp = _table()
    wl = 0.5 * np.exp(np.arange(table.shape[-1]) * 3e-5)
    lon = fast_transit.fine_lon(lon_step)
    z_top = 4.0e6
    alt = z_top * np.linspace(1.0, 0.0, nlev)
    if spacing:
        alt = z_top * (np.geomspace(1.0, 50.0, nlev)[::-1] - 1.0) / 49.0
    state = _state(nlev, lon=lon, alt=alt)
    phases = np.array([-12.0, 0.0, 9.0])
    opac = fast_transit.TableOpacity(table, t_nodes, logp, dtype=np.float64)
    live = Transmission3D(Grid(LAT, lon, nlev, phases, wl,
                               zmax_factor * z_top / R_P), R_STAR, opac,
                          chunk=32)
    got = np.asarray(depth_ppm(live.model(state)))
    for k, ph in enumerate(phases):
        fixed = fast_transit.Transit3D(LAT, lon, np.asarray(state.altitude),
                                       R_P, R_STAR, [ph], wl, opac,
                                       dtype=np.float64, shell='linear',
                                       kappa_blend='linear',
                                       latitude_drift=False)
        want = np.asarray(
            fixed.depth(state.temperature, state.pressure_pa))[0]
        np.testing.assert_allclose(got[k], want, rtol=1e-10)


def test_second_order_doppler_approaches_exact_shifts():
    """Checks that the expansion around reference phases is far closer to
    exact per-phase shifts than ignoring the Doppler shift: 'second' is
    within 0.5% of the Doppler signal (exact - off; 0.18% here), 'first'
    within 1% (0.31%), and 'second' is the closer."""
    table = _table(nw=160, seed=1)
    state = _state(20)
    phases = np.linspace(-15.0, 15.0, 5)
    depth = {}
    for mode in ('off', 'exact', 'first', 'second'):
        model = _model(table, 20, phases, mode, 64, dlnl=1e-5,
                       zmax_ratio=1.2 * float(state.altitude[0]) / R_P,
                       rotation_period_days=2.0, ref_phases_deg=(-7.5, 7.5))
        depth[mode] = np.asarray(model.model(state).sector_area).sum((1, 2))
    signal = np.abs(depth['exact'] - depth['off']).max()
    lines = depth['exact'] - depth['exact'].mean(-1, keepdims=True)
    assert signal > 0.05 * np.abs(lines).max()
    error = {m: np.abs(depth[m] - depth['exact']).max() / signal
             for m in ('first', 'second')}
    assert error['second'] < min(0.005, error['first'])
    assert error['first'] < 0.01


def test_gradient_memory_does_not_grow_with_the_batches():
    """The gradient's compiled temporaries are flat in the number of
    wavelength batches: the backward pass recomputes each batch. Keeping every
    batch's optical depths makes them 2.5 times larger at 8 batches than at
    2."""
    temps = []
    for nchunk in (2, 8):
        model = _model(_table(32 * nchunk), 24, [0.0], 'off', 32)
        state = _state(24)

        def loss(temperature, model=model, state=state):
            sample = dataclasses.replace(state, temperature=temperature)
            return jnp.sum(depth_ppm(model.model(sample))**2)

        compiled = jax.jit(jax.grad(loss)).lower(state.temperature).compile()
        temps.append(compiled.memory_analysis().temp_size_in_bytes)
    assert temps[1] < 1.5 * temps[0]


def test_wavelength_padding_stays_out_of_the_level_area_mean():
    """Checks the results do not depend on the batch size when the last
    batch is padded past the wavelength grid: 96 wavelengths in batches of
    96 (no padding) and 40 (24 padded). The padded wavelengths must not enter
    level_area's mean."""
    table = _table()
    state = _state(16)
    res = {
        chunk: _model(table, 16, [0.0], 'off', chunk).model(state)
        for chunk in (96, 40)
    }
    np.testing.assert_allclose(res[40].sector_area, res[96].sector_area,
                               rtol=1e-10)
    np.testing.assert_allclose(res[40].level_area, res[96].level_area,
                               rtol=1e-10)


@pytest.mark.parametrize('lon', [LON, LON - 178.6])
def test_column_weight_is_the_periodic_tent(lon):
    """Checks column_weight against the closed form of the interpolation
    tent, 1 - |dlon| / spacing within one spacing of the column, on grids
    starting at 0 and not, across the periodic wrap."""
    dlon = float(lon[1] - lon[0])
    target = np.linspace(-400.0, 700.0, 211)[:, None]
    column = np.arange(lon.size)
    got = np.asarray(geometry.column_weight(lon, column, target))
    d = (target - lon[None, :] + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(got, np.clip(1.0 - np.abs(d) / dlon, 0, 1),
                               atol=1e-12)


def test_disc_weights_trace_to_the_host_values():
    """Checks fast_transit.limb_weights_levels gives the same numbers on JAX
    input as on host arrays: bitwise when run eagerly, and to 1e-12 under
    jit (XLA fuses the arithmetic and moves it by a few ulp), with and
    without explicit latitude weights."""
    alt = 1.7e6 * np.linspace(1, 0, 25)
    gl = np.array([0.6, 0.97, 0.97, 0.6])
    for lat, band in ((LAT, None), (LAT[:1], None), (LAT, gl)):
        want_w, want_core = fast_transit.limb_weights_levels(
            alt, R_P, R_STAR, lat, band)
        w, core = fast_transit.limb_weights_levels(jnp.asarray(alt), R_P,
                                                   R_STAR, lat, band)
        np.testing.assert_array_equal(np.asarray(w), want_w)
        assert float(core) == float(want_core)
        w, core = jax.jit(lambda a, r, lat=lat, band=band: (
            fast_transit.limb_weights_levels(a, r, R_STAR, lat, band)))(
                jnp.asarray(alt), R_P)
        np.testing.assert_allclose(np.asarray(w), want_w, rtol=1e-12)
        np.testing.assert_allclose(float(core), want_core, rtol=1e-12)
    np.testing.assert_array_equal(geometry.band_widths(LAT, gl), gl)


def _pca_model(dtype, doppler, **kw):
    rng = np.random.default_rng(4)
    nw, n_sp, n_c = 48, 2, 3
    p_lay = np.logspace(-6, 2, 9) * PA_PER_BAR
    log_t = np.linspace(np.log10(800.0), np.log10(3000.0), 7)
    coef = rng.normal(size=(n_sp, n_c, p_lay.size, nw)) * 0.3
    coef[:, 0] -= 27.0
    vec = np.stack([np.ones_like(log_t), log_t - 3.0, (log_t - 3.0)**2], -1)
    op = dict(coefT=coef, vec=np.stack([vec] * n_sp), logT=log_t)
    abund = np.log([1e-3, 1e-5])
    opac = PCAOpacity(op, p_lay, abund, dtype=dtype)
    wl = 0.5 * np.exp(np.arange(nw) * 2e-5)
    fields = {k: kw.pop(k) for k in ('vmax',) if k in kw}
    grid = Grid(LAT, LON, 12, [-10.0, 0.0, 10.0], wl, 0.1)
    return Transmission3D(grid, R_STAR, opac, chunk=32,
                          doppler=_doppler(doppler, **fields), **kw), abund


@pytest.mark.parametrize('doppler', ['off', 'exact', 'second'])
def test_jit_and_vmap_equal_eager_calls(doppler):
    """Checks lax.map over vmap under jit (how a retrieval calls the model)
    gives the eager per-sample results, with a cloud deck and per-call
    abundances, and that a clean run counts no clamps."""
    model, abund = _pca_model(np.float64, doppler)
    state = _state(12, z_top=3.0e6)
    states = [
        dataclasses.replace(state, temperature=state.temperature * f)
        for f in (1.0, 1.2, 0.9, 1.1)
    ]
    batch = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *states)
    shift = jnp.asarray([0.0, 0.3, -0.2, 0.1])

    def run(s, a):
        return model.model(s, arrs=model.arrs,
                           abundances=jnp.asarray(abund) + a,
                           cloud_top_pa=1e4)

    f = jax.jit(lambda b, a: jax.lax.map(
        lambda x: jax.vmap(run)(*x),
        (jax.tree_util.tree_map(lambda x: x.reshape((2, 2) + x.shape[1:]), b),
         a.reshape(2, 2))))
    got = f(batch, shift)
    for i in range(4):
        one = run(jax.tree_util.tree_map(lambda x: x[i], batch), shift[i])
        np.testing.assert_allclose(np.asarray(got.sector_area)[i // 2, i % 2],
                                   np.asarray(one.sector_area), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(got.level_area)[i // 2, i % 2],
                                   np.asarray(one.level_area), rtol=1e-10)
    assert int(np.sum(got.diagnostics.doppler_over_vmax)) == 0
    assert int(np.sum(got.diagnostics.top_above_zmax)) == 0
    assert np.asarray(depth_ppm(got)).shape == (2, 2, 3, 48)


def test_diagnostics_count_the_clamps():
    """Checks the counts of Doppler shifts past vmax and of a top level above
    zmax_ratio * r_planet."""
    model, _ = _pca_model(np.float64, 'exact', vmax=1.0)
    state = _state(12, z_top=3.0e6)
    diag = model.model(state).diagnostics
    assert int(diag.doppler_over_vmax) > 0  # 4 km/s winds, vmax 1 m/s
    assert int(diag.top_above_zmax) == 0
    high = _state(12, z_top=2.0e7)  # 0.23 r_planet > zmax_ratio 0.1
    assert int(model.model(high).diagnostics.top_above_zmax) == 1
    # A top below zmax_ratio * r_planet over a bottom below 0: the rays
    # tangent at the core's bottom reach pairs the superset does not hold.
    deep = _state(12, alt=np.linspace(0.05, -0.6, 12) * R_P)
    assert int(model.model(deep).diagnostics.top_above_zmax) == 1
    # Emission3D reports the same function; its bottom is at altitude 0.
    flag = lambda top: int(geometry.top_above_zmax(
        np.array([top, 0.0]) * R_P, R_P, 0.1))
    assert (flag(0.099), flag(0.101)) == (0, 1)


def _build(**kw):
    """A float64 Transmission3D on a table, with the Grid fields and the
    arguments in kw replaced."""
    table, t_nodes, logp = _table()
    grid = dict(lat=LAT, lon=LON, n_levels=8, phases_deg=[0.0],
                wavelength_um=0.5 * np.exp(np.arange(table.shape[-1]) * 3e-5),
                zmax_ratio=0.1, lat_weights=None)
    args = dict(r_star=R_STAR,
                opacity=fast_transit.TableOpacity(table, t_nodes, logp,
                                                  dtype=np.float64))
    for name, value in kw.items():
        (grid if name in grid else args)[name] = value
    return Transmission3D(Grid(**grid), **args)


def test_construction_and_call_checks_name_the_value_and_the_fix():
    """Checks the errors of bad arguments: provider dtype, a Doppler setting
    given as a string, lon grid, wavelength grid, and a state of the wrong
    shape."""
    # The model runs in its provider's dtype, which must be float32 or
    # float64.
    table, t_nodes, logp = _table()
    half = fast_transit.TableOpacity(table, t_nodes, logp, dtype=np.float64)
    half.dtype = np.float16
    with pytest.raises(ValueError, match='opacity provider'):
        _build(opacity=half)
    with pytest.raises(TypeError, match='DopplerSettings'):
        _build(doppler='exact')
    with pytest.raises(ValueError, match='uniform periodic'):
        _build(lon=LON + 0.1 * np.arange(LON.size))
    with pytest.raises(ValueError, match=r'span .* deg, not 360'):
        _build(lon=LON + 0.1 * np.arange(LON.size))
    with pytest.raises(ValueError, match='ln-uniform'):
        _build(wavelength_um=np.linspace(0.5, 0.6, 96),
               doppler=_doppler('exact'))
    with pytest.raises(ValueError, match='precision'):
        _build(precision='fast')
    with pytest.raises(ValueError, match='state.temperature'):
        _build().model(_state(9))


def test_wavelength_count_and_provider_members_are_checked():
    """Checks wavelength_um must be as long as the provider's grid (it was
    accepted silently), and a provider without dtype, nw or pad is refused
    by name."""
    with pytest.raises(ValueError, match='96 wavelengths'):
        _build(wavelength_um=0.5 * np.exp(np.arange(90) * 3e-5))

    class Bare:
        dtype = np.float64

        def pad(self, lo, total):
            return {}

    with pytest.raises(TypeError, match='lacks nw'):
        _build(opacity=Bare())


@pytest.mark.parametrize('kw, match', [
    (dict(mode='third'), 'mode must be one of'),
    (dict(mode='exact'), 'rotation_period_days'),
    (dict(rotation_period_days=0.0), 'finite, positive'),
    (dict(rotation_period_days=-2.0), 'finite, positive'),
    (dict(vmax=np.inf), 'speeds reach'),
    (dict(vmax=0.0), 'vmax .* must be positive'),
    (dict(vmax=True), 'vmax .* must be positive'),
    (dict(vmax='3e4'), 'vmax .* must be positive'),
    (dict(vmax=0.02 * 299792458.0), 'speeds reach'),
    (dict(ref_phases_deg=()), 'ref_phases_deg'),
])
def test_doppler_settings_refuse_bad_values(kw, match):
    """Checks DopplerSettings refuses each bad value with a message naming
    it: an unknown mode, a missing, zero or negative rotation period, and a
    vmax that is infinite, zero or above 0.01 c (a zero period raised a bare
    ZeroDivisionError, an infinite vmax an OverflowError, and a negative
    period was accepted)."""
    with pytest.raises(ValueError, match=match):
        DopplerSettings(**kw)
    DopplerSettings('exact', rotation=False)  # no period needed


def test_descending_latitudes_and_bad_lat_weights_are_refused():
    """Checks latitudes that are not ascending are refused (descending ones
    gave negative band areas and a depth 19 % off, silently), and that
    lat_weights must be positive, finite, and sum to pi, with the fix for raw
    Gauss-Legendre weights (sum 2) in the message."""
    with pytest.raises(ValueError, match='strictly ascending'):
        _build(lat=LAT[::-1])
    nodes, weights = np.polynomial.legendre.leggauss(LAT.size)
    lat = np.degrees(np.arcsin(nodes))
    with pytest.raises(ValueError, match=r'multiply them by pi / 2'):
        _build(lat=lat, lat_weights=weights)
    with pytest.raises(ValueError, match='finite and positive'):
        _build(lat=lat, lat_weights=-0.5 * np.pi * weights)
    with pytest.raises(ValueError, match='finite and positive'):
        _build(lat=lat, lat_weights=np.where(weights > 0.5, np.nan, weights))
    with pytest.raises(ValueError, match='must match lat'):
        _build(lat=lat, lat_weights=0.5 * np.pi * weights[:-1])
    _build(lat=lat, lat_weights=0.5 * np.pi * weights)


@pytest.mark.parametrize('wavelength_um', [
    0.5 * np.exp(-np.arange(96) * 3e-5),
    np.r_[0.5 * np.exp(np.arange(95) * 3e-5), 0.5],
])
def test_descending_or_repeated_wavelengths_are_refused(wavelength_um):
    """Checks a Grid refuses wavelengths that are not strictly ascending (a
    descending grid with Doppler shifts gave a negative pad, and the forward
    code's wavelengths are ascending), and still accepts a single one."""
    with pytest.raises(ValueError, match='strictly ascending'):
        _build(wavelength_um=wavelength_um)
    with pytest.raises(ValueError, match='strictly ascending'):
        _build(wavelength_um=wavelength_um, doppler=_doppler('exact'))
    Grid(LAT, LON, 8, [0.0], [0.5], 0.1)


def test_winds_are_checked_only_with_doppler():
    """Checks the winds' shapes count only with Doppler shifts, as in
    Emission3D: wrong-shaped winds change nothing without them (they are not
    read), and are refused with them."""
    state = _state(8)
    bad = dataclasses.replace(state, vel_ew=state.vel_ew[:, :-1],
                              vel_ns=state.vel_ns[:1])
    off = _build()
    np.testing.assert_array_equal(off.model(bad).sector_area,
                                  off.model(state).sector_area)
    with pytest.raises(ValueError, match='state.vel_ew'):
        _build(doppler=_doppler('exact')).model(bad)


def test_models_refuse_to_be_built_with_float64_mode_off():
    """Checks both models refuse to be built with jax_enable_x64 off, naming
    the fix (a float64 provider would otherwise run in float32, silently),
    and work again once it is on."""
    table, t_nodes, logp = _table()
    provider = fast_transit.TableOpacity(table, t_nodes, logp,
                                         dtype=np.float64)
    grid = Grid(LAT, LON, 8, [0.0], 0.5 * np.exp(
        np.arange(table.shape[-1]) * 3e-5), 0.1)
    jax.config.update('jax_enable_x64', False)
    try:
        with pytest.raises(RuntimeError, match=r'Transmission3D needs float64'
                           r'.*jax_enable_x64.*True'):
            Transmission3D(grid, R_STAR, provider)
        with pytest.raises(RuntimeError, match=r'Emission3D needs float64'
                           r'.*jax_enable_x64.*True'):
            Emission3D(grid, R_STAR, 5000.0, provider)
    finally:
        jax.config.update('jax_enable_x64', True)
    Transmission3D(grid, R_STAR, provider)


def test_wavelength_grid_must_be_ln_uniform_only_with_doppler():
    """Checks the Doppler modes accept a grid the forward code accepts
    (rounded to 8 decimals: 0.0018 pixel off ln-uniform, which a relative
    test of 1e-5 on the steps would refuse), refuse one that is not (with
    the deviation and the fix in the message), and that no Doppler accepts
    any grid."""
    nw = _table()[0].shape[-1]
    rounded = np.round(0.5 * np.exp(np.arange(nw) * 1e-5), 8)
    assert 0 < fast_transit.ln_uniform_deviation(rounded) < 0.01
    _build(wavelength_um=rounded, doppler=_doppler('exact'))
    crooked = np.linspace(0.5, 0.6, nw)
    with pytest.raises(ValueError, match=r'deviates by .* pixels.*Resample'):
        _build(wavelength_um=crooked, doppler=_doppler('exact'))
    _build(wavelength_um=crooked)


@pytest.mark.parametrize(
    'chunk', [None, 1.5, 0, -2, np.nan, np.inf, True, '64'])
def test_chunk_must_be_a_positive_integer(chunk):
    """Checks a non-integer chunk is refused (1.5 was silently made 1), as
    are zero, negative and non-finite ones, None and a string (TypeErrors
    from np.isfinite) and a bool (True was taken as 1); an integral float is
    accepted."""
    with pytest.raises(ValueError, match='positive integer'):
        _build(chunk=chunk)
    _build(chunk=8.0)


def test_float64_state_on_a_float32_model_runs_the_lookup_in_float32():
    """Checks a float64 state gives, bit for bit, the result of the same
    state with its temperature and pressure rounded to float32 (the lookup
    is in the model's precision, as Emission3D's), and the same number of
    float64 operations: a lookup in float64 would run at 1/64 of the
    speed on GPUs with slow float64."""
    model, _ = _pca_model(np.float32, 'off')
    state = _state(12)
    rounded = dataclasses.replace(
        state,
        temperature=state.temperature.astype(np.float32),
        pressure_pa=state.pressure_pa.astype(np.float32))
    np.testing.assert_array_equal(model.model(state).sector_area,
                                  model.model(rounded).sector_area)
    # (the conversions of the inputs themselves are not counted)
    heavy = re.compile(r':f64\[[^\]]*\] = (exp|log|dot_general|pow)')
    assert len(heavy.findall(str(jax.make_jaxpr(model.model)(state)))) == len(
        heavy.findall(str(jax.make_jaxpr(model.model)(rounded))))


@pytest.mark.parametrize('mode', ['exact', 'first', 'second'])
def test_vmax_just_above_the_largest_speed_changes_nothing(mode):
    """Checks a model whose vmax is 1e-9 above the largest line-of-sight
    speed gives, bit for bit, the sector areas of the default vmax, and
    counts no speed over it: the padding that vmax sets (with the margin of
    the expansion's central differences) holds up to the last speed."""
    table = _table(nw=160, seed=1)
    state = _state(12)
    phases = np.linspace(-15.0, 15.0, 5)
    kw = dict(dlnl=1e-5, zmax_ratio=0.1, ref_phases_deg=(-7.5, 7.5))
    big = _model(table, 12, phases, mode, 32, **kw)
    speeds = np.concatenate([
        np.asarray(big.velocities(state)).ravel(),
        np.asarray(big.velocities(state, big.ref_phases_deg)).ravel()
    ])
    vmax = np.abs(speeds).max() * (1 + 1e-9)
    tight = _model(table, 12, phases, mode, 32, vmax=vmax, **kw)
    assert tight.pad < big.pad
    result = tight.model(state)
    assert int(result.diagnostics.doppler_over_vmax) == 0
    np.testing.assert_array_equal(result.sector_area,
                                  big.model(state).sector_area)


@pytest.mark.parametrize('p_top', [1e-43, 1e-20])
@pytest.mark.parametrize('doppler', ['off', 'exact', 'first', 'second'])
def test_a_float32_model_keeps_gradients_where_the_pressure_underflows(
        doppler, p_top):
    """A top level at 1e-43 Pa (a column cooled far below the table) is 0 in
    float32; the lookup's log(0) gave NaN gradients, and in 'first' and
    'second' a NaN depth. At 1e-20 Pa, P k T is 0 in float32, and the
    recomputed batches of the backward pass divided by it."""
    model, _ = _pca_model(np.float32, doppler)
    state = _state(12)
    p = np.array(state.pressure_pa)
    p[:, :, 0] = p_top

    def total(ln_p):
        sample = dataclasses.replace(state, pressure_pa=jnp.exp(ln_p))
        return model.model(sample).sector_area.sum()

    ln_p = jnp.log(jnp.asarray(p))
    assert np.isfinite(total(ln_p))
    assert np.all(np.isfinite(jax.grad(total)(ln_p)))


def test_reference_phases_are_periodic():
    """Checks a node at 350 deg takes the reference phase at -7.5 deg (2.5 deg
    away) and not the one at 7.5 (it took that one, 342.5 deg the long way),
    so nodes given as 350 and 355 deg give, to rounding, the sector areas of
    the same nodes given as -10 and -5 deg in mode 'second' (it was 40 times
    off); level_area's node nearest 0 is periodic too; and the distance is
    |a - b| to the last bit within 180 deg."""
    table = _table(nw=160, seed=1)
    state = _state(14)
    kw = dict(dlnl=1e-5, zmax_ratio=0.1, ref_phases_deg=(-7.5, 7.5))
    signed = _model(table, 14, [-10.0, -5.0, 0.0, 5.0, 10.0], 'second', 64,
                    **kw)
    wrapped = _model(table, 14, [350.0, 355.0, 0.0, 5.0, 10.0], 'second', 64,
                     **kw)
    np.testing.assert_array_equal(wrapped.node_ref, signed.node_ref)
    np.testing.assert_array_equal(wrapped.at_ref, signed.at_ref)
    assert list(wrapped.node_ref) == [0, 0, 0, 1, 1]
    a, b = signed.model(state), wrapped.model(state)
    peak = np.abs(np.asarray(a.sector_area)).max()
    np.testing.assert_allclose(b.sector_area, a.sector_area, rtol=1e-9,
                               atol=1e-9 * peak)
    nearest = _model(table, 14, [355.0, 10.0], 'off', 64, **kw)
    assert nearest.q_ref == 0  # 5 deg from 0, where 10 is 10 deg
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-90.0, 90.0, (2, 50))
    np.testing.assert_array_equal(geometry.phase_distance_deg(a, b),
                                  np.abs(a - b))
    assert geometry.phase_distance_deg(350.0, -7.5) == 2.5


@pytest.mark.parametrize('bad', ['ascending', 'duplicate', 'nan'])
def test_a_concrete_altitude_must_be_finite_and_strictly_descending(bad):
    """Checks a state whose altitudes ascend (a flat wrong depth), repeat a
    level (NaN) or hold a NaN is refused with the level named."""
    model = _model(_table(), 12, [0.0], 'off', 32)
    state = _state(12)
    z = np.asarray(state.altitude).copy()
    z = dict(ascending=z[::-1],
             duplicate=np.where(np.arange(12) == 5, z[4], z),
             nan=np.where(np.arange(12) == 5, np.nan, z))[bad]
    with pytest.raises(ValueError, match=r'state.altitude .* level \d'):
        model.model(dataclasses.replace(state, altitude=jnp.asarray(z)))


def test_the_altitude_check_leaves_jit_vmap_and_the_zero_point_alone():
    """Checks jit and vmap over samples (the altitude is a tracer, so it is
    not checked) give the eager numbers; that a last level above 0 is
    accepted, because the depth depends on the radii r_planet + altitude only
    (the same atmosphere with its zero moved gives the same depth); and that
    a float32 altitude and radius give the result of the same values in
    float64 (the geometry was computed in float32)."""
    model = _model(_table(), 12, [0.0], 'off', 32)
    state = _state(12)
    eager = depth_ppm(model.model(state))
    np.testing.assert_allclose(depth_ppm(jax.jit(model.model)(state)), eager,
                               rtol=1e-12)
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), state)
    np.testing.assert_allclose(depth_ppm(jax.vmap(model.model)(batch))[1],
                               eager, rtol=1e-12)
    shifted = dataclasses.replace(state,
                                  altitude=state.altitude + 1e5,
                                  r_planet=state.r_planet - 1e5)
    np.testing.assert_allclose(depth_ppm(model.model(shifted)), eager,
                               rtol=1e-12)
    low = dataclasses.replace(state,
                              altitude=state.altitude.astype(jnp.float32),
                              r_planet=state.r_planet.astype(jnp.float32))
    same = dataclasses.replace(low,
                               altitude=low.altitude.astype(jnp.float64),
                               r_planet=low.r_planet.astype(jnp.float64))
    np.testing.assert_array_equal(model.model(low).sector_area,
                                  model.model(same).sector_area)
