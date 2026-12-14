"""Emission3D against known answers and the forward emission code.

The disc and limb of Emission3D are the forward code's own functions on
geometry computed in every call, so the forward spectra.emission and
Transit3D are the references. Most tests take the columns' own cells
(slant_sampling=False in both codes): the helpers build the model that way,
and the slant-sampling tests ask for the rays. The analytic cases
(an isothermal atmosphere, a gray atmosphere with B linear in tau) check the
physics those functions implement.
"""
import dataclasses

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds as clouds_lib
from striker.opacity import table
from striker.opacity.providers import PCAOpacity
from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import geometry as retrieval_geometry
from striker.retrieval import state as state_lib
from striker.retrieval.emission import Emission3D
from striker.retrieval.grid import Grid
from striker.retrieval.settings import DopplerSettings
from striker.rt import fast_transit
from striker.rt import two_stream
from striker.utils import constants

NLAT, NLON, NLEV, Z_TOP = 8, 16, 20, 1.2e7
LAM = np.array([2e-6, 3e-6, 4.5e-6, 8e-6])
SIGMA = np.array([1e-31, 1e-30, 1e-29, 1e-28])  # cross sections [m^2]
T_STAR = 5000.0
PHASES = [0.0, 70.0, 180.0]


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon)) +
            100.0 * np.sin(np.radians(lat)))


def _table(sigma, lam=LAM):
    """kappa = sigma(wavelength) P / (k T), as analytic_emission's, with a
    cross section that varies with wavelength."""
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temps)[:, None, None])
    return table.OpacityTable(temps, pressures, np.asarray(lam, float), log_k)


def _provider(opac, dtype):
    return fast_transit.TableOpacity(opac.log10_kappa,
                                     opac.temperatures,
                                     opac.pressures_log10,
                                     dtype=dtype)


def _grid(atm, opac, phases=PHASES, lat_weights=None):
    return Grid(atm.lat, atm.lon, atm.z.size, phases, opac.wavelength_um, 1.0,
                lat_weights=lat_weights)


def _model(atm, opac, phases=PHASES, dtype=np.float64, lat_weights=None,
           slant_sampling=False, **kw):
    return Emission3D(_grid(atm, opac, phases, lat_weights), ae.R_STAR,
                      T_STAR, _provider(opac, dtype),
                      slant_sampling=slant_sampling, **kw)


def _state(atm, dtype=np.float64):
    return state_lib.from_atmosphere(atm, ae.R0).astype(dtype)


def _star_flux(lam):
    return np.pi * np.asarray(two_stream.planck_nu(constants.C / lam, T_STAR))


@pytest.fixture(scope='module')
def hot_atm():
    return ae.atmosphere(NLAT, NLON, NLEV, _hot, Z_TOP)


@pytest.fixture(scope='module')
def opac():
    return _table(SIGMA)


@pytest.fixture(scope='module')
def f64(hot_atm, opac):
    """The float64 model, its state and its result."""
    model = _model(hot_atm, opac)
    state = _state(hot_atm)
    return model, state, jax.jit(model.model)(state)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_matches_forward_emission(hot_atm, opac, f64, dtype):
    """Disc and limb equal spectra.emission(slant_sampling=False).

    float64: the disc to rounding (the same thermal solve and weights; the
    lookup is exp(ln kappa) against 10**log10 kappa). The limb to 1e-7 of
    the peak: the layout's weights are computed in a different XLA program,
    which moves a few of them by one rounding, and the kernel keeps a few
    float32 constants. float32: the disc lookups differ at float32 rounding.
    """
    if dtype is np.float64:
        model, state, res = f64
    else:
        model = _model(hot_atm, opac, dtype=dtype)
        state = _state(hot_atm, dtype)
        res = jax.jit(model.model)(state)
    f_star = _star_flux(LAM)
    disc_tol, limb_tol = (1e-12, 1e-7) if dtype is np.float64 else (1e-5, 1e-7)
    for q, phase in enumerate(PHASES):
        fwd = spectra.emission(hot_atm,
                               opac,
                               ae.R_STAR,
                               T_STAR,
                               phase=phase,
                               dtype=dtype,
                               slant_sampling=False,
                               verbose=False)
        disc = 1e6 * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2 / f_star
        limb = fwd.fp_fs_ppm - disc
        np.testing.assert_allclose(res.disc_ppm[q], disc, rtol=disc_tol)
        np.testing.assert_allclose(res.limb_ppm[q],
                                   limb,
                                   rtol=limb_tol,
                                   atol=limb_tol * np.abs(fwd.fp_fs_ppm).max())
        np.testing.assert_allclose(res.fp_fs_ppm[q],
                                   fwd.fp_fs_ppm,
                                   rtol=max(disc_tol, limb_tol))
        # The test can fail: the limb is a visible part of the spectrum.
        assert np.abs(limb / fwd.fp_fs_ppm).max() > 1e-2


def _tilted(lat, lon, z):
    """_hot plus a term odd in longitude: the cells east and west of a ray
    differ, at every phase."""
    return _hot(lat, lon, z) + 120.0 * np.sin(np.radians(lon))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_slant_sampling_matches_the_default_forward_emission(opac, dtype):
    """With slant_sampling the disc equals spectra.emission's default, clear
    and with a gray deck, at three phases; jit(vmap) gives the same.

    The rays' cells are the forward sampler's on the same levels, so the
    float64 disc agrees to rounding and the float32 one to its lookups'
    rounding. The deck's reference is the forward gray_deck with the
    retrieval's kappa. The limb does not depend on the sampling.
    """
    atm = ae.atmosphere(NLAT, NLON, NLEV, _tilted, Z_TOP)
    state = _state(atm, dtype)
    model = _model(atm, opac, dtype=dtype, slant_sampling=True)
    column = jax.jit(_model(atm, opac, dtype=dtype).model)(state)
    p_top = float(np.median(np.asarray(state.pressure_pa)))
    clear = jax.jit(model.model)(state)
    decked = jax.jit(lambda s: model.model(s, cloud_top_pa=p_top))(state)
    deck = [clouds_lib.gray_deck(p_top / clouds_lib.PA_PER_BAR,
                                 kappa=retrieval_clouds.GRAY_DECK_KAPPA_PER_M)]
    f_star = _star_flux(LAM)
    disc_tol, limb_tol = (1e-12, 1e-7) if dtype is np.float64 else (1e-5, 1e-7)
    for q, phase in enumerate(PHASES):
        for res, clouds in ((decked, deck), (clear, None)):
            fwd = spectra.emission(atm, opac, ae.R_STAR, T_STAR, phase=phase,
                                   dtype=dtype, clouds=clouds, verbose=False)
            disc = 1e6 * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2 / f_star
            np.testing.assert_allclose(res.disc_ppm[q], disc, rtol=disc_tol)
        # (The clear case is the last of the loop's.)
        np.testing.assert_allclose(
            clear.limb_ppm[q], fwd.fp_fs_ppm - disc, rtol=limb_tol,
            atol=limb_tol * np.abs(fwd.fp_fs_ppm).max())
        # The test can fail: the rays' cells move the disc by 1000
        # tolerances at least (measured 5.6e-2, 8e-3 and 2.1e-2), and the
        # deck by far more.
        assert np.abs(clear.disc_ppm[q] / column.disc_ppm[q] - 1).max() > 5e-3
        assert np.abs(decked.disc_ppm[q] / clear.disc_ppm[q] - 1).max() > 0.1
    cool = dataclasses.replace(state, temperature=state.temperature * 0.9)
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), state, cool)
    got = jax.jit(jax.vmap(model.model))(batch).disc_ppm
    for sample, want in zip(got, (clear, jax.jit(model.model)(cool))):
        np.testing.assert_allclose(sample, want.disc_ppm, rtol=disc_tol)


def test_slant_sampling_gradients_match_finite_differences():
    """With slant_sampling the disc's reverse-mode gradients with respect to
    temperature, ln pressure, an altitude scale and the planet's radius
    agree with central differences and are finite.

    The altitude and the radius move the rays' cells. The grid has columns
    on the edge of the visible disc, where the viewing angle's arccos is at
    its edge on the bottom level (rt.flux.disk_viewing_angles), and a
    padded column at phase 70. The sampled fields are piecewise bilinear in
    the rays' angles, with a kink where a ray crosses a grid latitude or
    longitude. The bottom level's samples sit on grid nodes but do not move
    (its altitude stays 0); no other ray is within a step of a kink.
    """
    atm = ae.atmosphere(4, 8, 8, _tilted, Z_TOP)
    opac = _table(SIGMA[:2], LAM[:2])
    model = _model(atm, opac, phases=[0.0, 70.0], slant_sampling=True)
    state = _state(atm)

    def result(temperature, ln_pressure, scale, r_planet):
        s = state_lib.AtmosphereState(temperature, jnp.exp(ln_pressure),
                                      state.vel_ew, state.vel_ns,
                                      scale * state.altitude, r_planet)
        return model.model(s).disc_ppm

    args = (state.temperature, jnp.log(state.pressure_pa),
            jnp.ones_like(state.altitude), jnp.asarray(state.r_planet))
    for g in jax.jacrev(result, argnums=(0, 1, 2, 3))(*args):
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.abs(np.asarray(g)).max() > 0
    jax.test_util.check_grads(lambda t, p: result(t, p, *args[2:]), args[:2],
                              order=1, modes=['rev'], atol=1e-5, rtol=1e-5)
    jax.test_util.check_grads(lambda sc: result(*args[:2], sc, args[3]),
                              args[2:3], order=1, modes=['rev'], atol=1e-5,
                              rtol=1e-5)
    # (A step of 1e-4 of the radius, as the altitude scale's.)
    jax.test_util.check_grads(
        lambda x: result(*args[:3], x * args[3]), (jnp.ones(()),), order=1,
        modes=['rev'], atol=1e-5, rtol=1e-5)


def test_limb_order_near_side_first():
    """A hot near side and a cold far side (or the reverse) change the limb
    as the forward kernel says: the integration order along each chord is
    the forward kernel's.

    At phase 0 the observer is at longitude 180, so T hottest at 180 puts
    the hot gas on the near side of both limbs.
    """
    opac = _table(np.full(4, 1e-30))

    def near(lat, lon, z):
        return 1100.0 + 500.0 * np.cos(np.radians(lon - 180.0)) + 0 * z + lat

    def far(lat, lon, z):
        return 1100.0 - 500.0 * np.cos(np.radians(lon - 180.0)) + 0 * z + lat

    limbs = []
    for temperature in (near, far):
        atm = ae.atmosphere(NLAT, NLON, NLEV, temperature, Z_TOP)
        model = _model(atm, opac, phases=[0.0])
        limb = np.asarray(model.model(_state(atm)).limb_ppm[0])
        fwd = spectra.emission(atm,
                               opac,
                               ae.R_STAR,
                               T_STAR,
                               phase=0.0,
                               dtype=np.float64,
                               slant_sampling=False,
                               verbose=False)
        disc = 1e6 * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2 / _star_flux(LAM)
        np.testing.assert_allclose(limb, fwd.fp_fs_ppm - disc, rtol=2e-7)
        limbs.append(limb)
    assert np.all(np.abs(limbs[0] / limbs[1] - 1) > 0.05)


def test_isothermal_equals_the_transmission_depth(opac):
    """An isothermal atmosphere: every disc column and the whole limb emit
    B(T) (1 - e^-tau) summed along the chord, so
    Fp / Fs * B(T_star) / B(T) = the transit depth of Transit3D on the same
    crossings (shell='linear', log kappa blend, latitude drift), core and
    limb sectors, at every wavelength and phase. The pressure varies with
    longitude, so the blend of the cells matters.
    """
    temp = 1200.0
    atm = ae.atmosphere(NLAT, NLON, NLEV, lambda la, lo, z: temp + 0 * z, Z_TOP)
    lon_factor = 1.0 + 0.9 * np.cos(np.radians(atm.lon))[None, :, None]
    pressure = np.asarray(atm.pressure) * lon_factor
    state = _state(atm)
    state = state_lib.AtmosphereState(state.temperature,
                                      jnp.asarray(pressure), state.vel_ew,
                                      state.vel_ns, state.altitude,
                                      state.r_planet)
    res = _model(atm, opac, dtype=np.float32).model(state.astype(np.float32))
    depth_model = fast_transit.Transit3D(atm.lat,
                                         atm.lon,
                                         atm.z,
                                         ae.R0,
                                         ae.R_STAR,
                                         PHASES,
                                         opac.wavelength_um,
                                         _provider(opac, np.float32),
                                         kappa_blend='log')
    depth = np.asarray(
        depth_model.depth(jnp.asarray(np.asarray(atm.temperature)),
                          jnp.asarray(pressure)))
    ratio = ae.planck(LAM, temp) / ae.planck(LAM, T_STAR)
    # float32 sums of ~1e2 terms: 1e-5 (the disc is exactly pi B in each
    # column, the limb is float32).
    np.testing.assert_allclose(np.asarray(res.fp_fs_ppm) / ratio,
                               depth,
                               rtol=1e-5)
    # The depth is not trivial: the limb is a visible part of it.
    assert np.abs(np.asarray(res.limb_ppm) / np.asarray(res.fp_fs_ppm)).min() > (
        1e-3)


def _gray_atmosphere(n_levels, nlat, nlon, kappa, tau_top_to_bottom, b0, b1,
                     wavelength):
    """A thin gray atmosphere whose Planck function is linear in the
    vertical optical depth: B = b0 + b1 tau, with kappa constant.

    Returns:
        (atm, opac): the analytic atmosphere (z_top = tau / kappa) and the
        constant-kappa table.
    """
    z_top = tau_top_to_bottom / kappa
    nu = constants.C / wavelength
    pref = 2.0 * constants.H * nu**3 / constants.C**2
    x0 = constants.H * nu / constants.K_B
    z = np.linspace(z_top, 0.0, n_levels)
    tau = kappa * (z_top - z)
    temp = x0 / np.log1p(pref / (b0 + b1 * tau))
    atm = ae.atmosphere(nlat, nlon, n_levels, lambda la, lo, zz: temp, z_top)
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    log_k = np.full((temps.size, pressures.size, 2), np.log10(kappa))
    return atm, table.OpacityTable(temps, pressures,
                                   np.array([wavelength, 1.1 * wavelength]),
                                   log_k)


def test_gray_atmosphere_disc_flux_is_pi_b0_plus_two_thirds_b1():
    """Constant kappa, B linear in tau, optically thick, thin: the disc's
    flux is pi (B0 + 2 B1 / 3) (the emergent intensity at angle mu is
    B0 + B1 mu, and the disc weights mu).

    Measured (24 x 48 columns, 8 / 16 / 32 / 64 levels): the relative error
    is 2.0e-4, 9.2e-5, 3.3e-5, 8.0e-6. It falls as the vertical scheme
    (layer-mean interface temperatures) is refined, down to what the disc's
    quadrature and the atmosphere's curvature (z_top / r_planet = 5e-4)
    leave.
    """
    wavelength = 3e-6
    b_top = ae.planck(wavelength, 1000.0)
    b1 = 0.5 * b_top / 30.0
    kappa, tau_total = 30.0 / 3e4, 60.0
    errors = []
    for n_levels in (8, 16, 32, 64):
        atm, opac = _gray_atmosphere(n_levels, 24, 48, kappa, tau_total, b_top,
                                     b1, wavelength)
        res = _model(atm, opac, phases=[180.0]).model(_state(atm))
        # Back to the flux: disc_ppm = 1e6 flux (r_planet / r_star)^2 / (pi B*).
        flux_disc = (np.asarray(res.disc_ppm)[0, 0] * 1e-6 *
                     _star_flux(wavelength) * (ae.R_STAR / ae.R0)**2)
        errors.append(flux_disc / (np.pi * (b_top + 2.0 * b1 / 3.0)) - 1.0)
    errors = np.abs(errors)
    assert errors[-1] < 2e-5
    assert np.all(errors[1:] < 0.6 * errors[:-1])


def test_jit_and_vmap_equal_an_eager_call(hot_atm, opac, f64):
    """jit, vmap and lax.map over a batch of samples give the eager numbers
    (float64 disc to 1e-12; the limb to 1e-6)."""
    model, state, _ = f64
    cool = state_lib.AtmosphereState(state.temperature * 0.9,
                                     state.pressure_pa, state.vel_ew,
                                     state.vel_ns, state.altitude,
                                     state.r_planet)
    batch = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), state, cool)
    eager = [model.model(s) for s in (state, cool)]
    for fn in (jax.vmap(model.model),
               lambda b: jax.lax.map(model.model, b),
               jax.jit(jax.vmap(model.model))):
        got = fn(batch)
        for i, ref in enumerate(eager):
            np.testing.assert_allclose(got.disc_ppm[i],
                                       ref.disc_ppm,
                                       rtol=1e-12)
            np.testing.assert_allclose(got.limb_ppm[i],
                                       ref.limb_ppm,
                                       rtol=1e-6,
                                       atol=1e-6 * np.abs(ref.fp_fs_ppm).max())
    # The two samples differ, so the batch axis is really mapped.
    assert np.abs(eager[0].fp_fs_ppm / eager[1].fp_fs_ppm - 1).min() > 1e-3
    assert int(eager[0].diagnostics.top_above_zmax) == 0


def test_gray_cloud_and_latitude_weights(hot_atm, opac, f64):
    """No cell is at or below a cloud top of 1e30 Pa (the result is the
    clear one); a cloud top inside the atmosphere changes it; lat_weights
    equal to the default latitude cells change nothing."""
    model, state, clear = f64
    same = model.model(state, cloud_top_pa=1e30)
    # (The reference is jitted, these calls are eager: the limb sums
    # differ at ~1e-9. The cloud also turns on the limb kernel's linear
    # term and sizes its sub-batches differently.)
    np.testing.assert_allclose(same.fp_fs_ppm, clear.fp_fs_ppm, rtol=1e-7)
    p_mid = float(np.median(np.asarray(state.pressure_pa)))
    cloudy = model.model(state, cloud_top_pa=p_mid)
    assert np.abs(cloudy.fp_fs_ppm / clear.fp_fs_ppm - 1).max() > 1e-3
    weights = retrieval_geometry.band_widths(hot_atm.lat)
    other = _model(hot_atm, opac, lat_weights=weights)
    np.testing.assert_allclose(other.model(state).fp_fs_ppm,
                               clear.fp_fs_ppm,
                               rtol=1e-7)


def test_memory_estimate_bounds_the_compiled_program(hot_atm, opac):
    """The model's per-wavelength working-memory estimate is above the
    measured growth of the compiled program's temporaries with the chunk."""
    temps = []
    for chunk in (2, 4):
        model = _model(hot_atm, opac, dtype=np.float32, chunk=chunk)
        state = _state(hot_atm, np.float32)
        analysis = jax.jit(model.model).lower(state).compile().memory_analysis()
        temps.append(analysis.temp_size_in_bytes)
    slope = (temps[1] - temps[0]) / 2
    assert slope <= model._memory_per_wavelength()
    # With slant sampling the lookups are inside the loop over phases. The
    # estimate counts the grid's cells, and XLA keeps the batch's slice of
    # the table as a temporary there (one value per table row), so this
    # table is small: 900 rows, of the size of a real one.
    nw = 40
    temperatures, pressures = np.linspace(300, 3000, 30), np.logspace(-6, 8, 30)
    log_k = (np.linspace(-31, -28, nw) + np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temperatures)[:, None, None])
    small = table.OpacityTable(temperatures, pressures,
                               np.geomspace(2e-6, 8e-6, nw), log_k)
    temps = []
    for chunk in (10, 20):
        model = _model(hot_atm, small, dtype=np.float32, chunk=chunk,
                       slant_sampling=True)
        analysis = jax.jit(model.model).lower(state).compile().memory_analysis()
        temps.append(analysis.temp_size_in_bytes)
    slope = (temps[1] - temps[0]) / 10
    assert 0 < slope <= model._memory_per_wavelength()


def test_gradient_memory_does_not_grow_with_the_chunks(hot_atm):
    """The gradient's compiled temporaries are flat in the number of
    wavelength chunks: the backward pass recomputes each chunk. They were 3.1
    times larger at 8 chunks than at 2 when every chunk's intermediates were
    kept."""
    temps = []
    for nchunk in (2, 8):
        nw = 4 * nchunk
        opac = _table(np.geomspace(1e-31, 1e-28, nw),
                      np.geomspace(2e-6, 8e-6, nw))
        model = _model(hot_atm, opac, [180.0], dtype=np.float32, chunk=4)
        # The plain-JAX path, whose gradient the kernel path's also is.
        model.uses_kernels = False
        state = _state(hot_atm, np.float32)

        def loss(temperature, model=model, state=state):
            sample = dataclasses.replace(state, temperature=temperature)
            return jnp.sum(model.model(sample).fp_fs_ppm**2)

        compiled = jax.jit(jax.grad(loss)).lower(state.temperature).compile()
        temps.append(compiled.memory_analysis().temp_size_in_bytes)
    assert temps[1] < 1.5 * temps[0]


def test_construction_refuses_bad_input(hot_atm, opac):
    with pytest.raises(ValueError, match='not implemented in Emission3D yet'):
        _model(hot_atm, opac,
               doppler=DopplerSettings('first', rotation_period_days=2.0))
    with pytest.raises(ValueError, match='ln-uniform'):
        _model(hot_atm, opac,
               doppler=DopplerSettings('exact', rotation_period_days=2.0))
    # The model runs in its provider's dtype, which must be float32 or
    # float64.
    half = _provider(opac, np.float64)
    half.dtype = np.float16
    with pytest.raises(ValueError, match='dtype'):
        Emission3D(_grid(hot_atm, opac), ae.R_STAR, T_STAR, half)
    with pytest.raises(ValueError, match='t_star'):
        Emission3D(_grid(hot_atm, opac), ae.R_STAR, -1.0,
                   _provider(opac, np.float64))
    # A ray from a pole has no finite gradient: slant sampling refuses a
    # latitude row there, and the column's own cells do not.
    polar = Grid(np.linspace(-90.0, 90.0, NLAT), hot_atm.lon, NLEV, PHASES,
                 opac.wavelength_um, 1.0)
    with pytest.raises(ValueError, match='slant_sampling=False'):
        Emission3D(polar, ae.R_STAR, T_STAR, _provider(opac, np.float64))
    with pytest.raises(TypeError, match='slant_sampling must be True'):
        _model(hot_atm, opac, slant_sampling='False')
    Emission3D(polar, ae.R_STAR, T_STAR, _provider(opac, np.float64),
               slant_sampling=False)
    model = _model(hot_atm, opac)
    bad = _state(hot_atm)
    bad = state_lib.AtmosphereState(bad.temperature[:, :-1], bad.pressure_pa,
                                    bad.vel_ew, bad.vel_ns, bad.altitude,
                                    bad.r_planet)
    with pytest.raises(ValueError, match='state.temperature'):
        model.model(bad)


@pytest.mark.parametrize('bad', ['ascending', 'duplicate', 'nan',
                                  'bottom'])
def test_a_concrete_altitude_must_descend_finite_to_zero(f64, bad):
    """Checks a state whose altitudes ascend, repeat a level or hold a NaN
    is refused, and so is one whose last level is above 0: the disc's area
    scales with r_planet ** 2 while its geometry uses r_planet + altitude, so
    a bottom 1e5 m up made the flux 2e-3 off, silently. jit and vmap (a
    traced altitude) are not checked and still run."""
    model, state, clear = f64
    z = np.asarray(state.altitude).copy()
    z = dict(ascending=z[::-1],
             duplicate=np.where(np.arange(z.size) == 5, z[4], z),
             nan=np.where(np.arange(z.size) == 5, np.nan, z),
             bottom=z + 1e5)[bad]
    with pytest.raises(ValueError, match='state.altitude'):
        model.model(dataclasses.replace(state, altitude=jnp.asarray(z)))
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), state)
    np.testing.assert_allclose(jax.jit(jax.vmap(model.model))(batch).disc_ppm[1],
                               clear.disc_ppm, rtol=1e-12)


def test_a_float64_model_compares_the_temperature_range_in_float64(hot_atm,
                                                                    opac):
    """Checks cells exactly on the bounds of temperature_range are inside for
    a float64 model (the range was rounded to float32, so the upper bound,
    1400.1 in float64, counted as outside), and a cell above it is outside."""
    low, high = 1300.1, 1400.1
    model = _model(hot_atm, opac, temperature_range=(low, high))
    state = _state(hot_atm)
    shape = state.temperature.shape
    edge = dataclasses.replace(
        state, temperature=jnp.where(jnp.arange(shape[-1]) % 2 == 0, low,
                                     high) * jnp.ones(shape))
    assert int(model.temperature_outside_range(edge)) == 0
    over = dataclasses.replace(
        state, temperature=edge.temperature.at[0, 0, 0].set(high + 1e-6))
    assert int(model.temperature_outside_range(over)) == 1


@pytest.mark.parametrize('chunk', [True, float('inf'), '64', 0, 1.5, -3])
def test_chunk_must_be_none_or_a_positive_integer(hot_atm, opac, chunk):
    """Checks the chunk is refused with a ValueError that names it: inf
    was an OverflowError and True was taken as 1."""
    with pytest.raises(ValueError, match='chunk must be a positive integer'):
        _model(hot_atm, opac, chunk=chunk)
    _model(hot_atm, opac, chunk=None)
    _model(hot_atm, opac, chunk=8.0)


@pytest.mark.parametrize('part', ['disc_ppm', 'limb_ppm'])
def test_gradients_match_finite_differences_and_are_finite(part):
    """Reverse-mode gradients of the disc and of the limb with respect to
    temperature, pressure and altitude agree with central differences
    (jax.test_util.check_grads, order 1, float64) and have no NaN or inf.

    The grid is small to keep the finite differences cheap. Its coarse
    latitudes put rays on the clipped edges of the crossing geometry
    (r_cross below r_tangent, |sin| at 1), where the gradient is finite
    by construction (geometry.arccos_le1 and friends).
    """
    atm = ae.atmosphere(4, 8, 8, _hot, Z_TOP)
    opac = _table(SIGMA[:2], LAM[:2])
    model = _model(atm, opac, phases=[0.0, 70.0])
    state = _state(atm)

    # Pressure enters as its logarithm: a step in P itself would be negative
    # in the thin cells. Altitude enters as a scale on the reference levels.
    def result(temperature, ln_pressure, scale):
        s = state_lib.AtmosphereState(temperature, jnp.exp(ln_pressure),
                                      state.vel_ew, state.vel_ns,
                                      scale * state.altitude, state.r_planet)
        return getattr(model.model(s), part)

    args = (state.temperature, jnp.log(state.pressure_pa),
            jnp.ones_like(state.altitude))
    grads = jax.jacrev(result, argnums=(0, 1, 2))(*args)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.abs(np.asarray(g)).max() > 0
    jax.test_util.check_grads(lambda t, p: result(t, p, args[2]),
                              args[:2],
                              order=1,
                              modes=['rev'],
                              atol=1e-5,
                              rtol=1e-5)
    # The limb's altitude differences are noisy: its crossing lengths are
    # differences of squares of radii of ~1e7 m, so a value carries ~1e-8
    # relative rounding that a small step turns into error in the slope.
    # The best step (1e-3 in the scale) agrees to 5e-5.
    jax.test_util.check_grads(lambda sc: result(args[0], args[1], sc),
                              args[2:],
                              order=1,
                              modes=['rev'],
                              eps=1e-3,
                              atol=2e-4,
                              rtol=2e-4)


def test_gradients_with_respect_to_the_abundances():
    """Reverse-mode gradients of the disc and the limb with respect to the
    ln mixing ratios of a PCAOpacity agree with central differences.

    The solve clips a layer's optical depth at two_stream.DTAU_MAX in its
    exponentials, so the result has kinks of order exp(-30) where a layer
    reaches it. These abundances keep every layer off the kinks by more than
    the difference step.
    """
    atm = ae.atmosphere(4, 8, 8, _hot, Z_TOP)
    rng = np.random.default_rng(4)
    n_species, n_comp, n_wave = 2, 3, 2
    layer_pa = np.logspace(-1, 9, 9)
    log_t = np.linspace(np.log10(500.0), np.log10(3500.0), 7)
    coef = rng.normal(size=(n_species, n_comp, layer_pa.size, n_wave)) * 0.3
    coef[:, 0] -= 27.0
    vec = np.stack([np.ones_like(log_t), log_t - 3.0, (log_t - 3.0)**2], -1)
    ln_abundance = np.log([3e-4, 1e-5])

    def build(slant_sampling):
        # (A provider is padded once, so each model gets its own.)
        provider = PCAOpacity(
            dict(coefT=coef, vec=np.stack([vec] * n_species), logT=log_t),
            layer_pa, ln_abundance, dtype=np.float64)
        return Emission3D(grid, ae.R_STAR, T_STAR, provider,
                          slant_sampling=slant_sampling)

    grid = Grid(atm.lat, atm.lon, atm.z.size, [0.0, 70.0],
                np.array([2.0, 4.5]), 1.0)
    model = build(False)
    state = _state(atm)
    for part in ('disc_ppm', 'limb_ppm'):

        def result(abundances):
            res = model.model(state, arrs=model.arrs, abundances=abundances)
            return getattr(res, part)

        grad = jax.jacrev(result)(jnp.asarray(ln_abundance))
        assert np.all(np.isfinite(np.asarray(grad)))
        assert np.abs(np.asarray(grad)).max() > 0
        jax.test_util.check_grads(result, (jnp.asarray(ln_abundance),),
                                  order=1,
                                  modes=['rev'],
                                  atol=1e-5,
                                  rtol=1e-5)
    # With slant sampling, abundances given with cell axes are blended on
    # the rays as the temperature is (the blend is linear): ones
    # proportional to the temperature stay proportional to the sampled
    # temperature, and a per-latitude shape is the same field per cell.
    slanted = build(True)
    disc = slanted._disc  # pylint: disable=protected-access
    samples = disc.samples(state.altitude, state.r_planet)
    slope = jnp.asarray([1e-3, -2e-3])[:, None, None, None]
    cells = disc.cells(samples, state.temperature, state.pressure_pa,
                       np.float64, abundances=slope * state.temperature)
    np.testing.assert_allclose(
        cells.abundances, slope[None] * cells.temperature[:, None],
        rtol=1e-13)
    assert float(jnp.abs(cells.temperature[0] -
                         state.temperature[:, disc.columns.index[0]]
                         ).max()) > 1.0
    by_latitude = (slope * state.temperature)[:, :, :1]
    per_cell = jnp.broadcast_to(by_latitude,
                                (n_species,) + state.temperature.shape)
    np.testing.assert_array_equal(
        disc.cells(samples, state.temperature, state.pressure_pa, np.float64,
                   abundances=by_latitude).abundances,
        disc.cells(samples, state.temperature, state.pressure_pa, np.float64,
                   abundances=per_cell).abundances)
    assert disc.cells(samples, state.temperature, state.pressure_pa,
                      np.float64,
                      abundances=jnp.asarray(ln_abundance)).abundances is None
    # The model takes them: the same value in every cell is the
    # per-species call.
    uniform = jnp.broadcast_to(
        jnp.asarray(ln_abundance)[:, None, None, None],
        (n_species,) + state.temperature.shape)
    want = slanted.model(state, arrs=slanted.arrs,
                         abundances=jnp.asarray(ln_abundance))
    got = slanted.model(state, arrs=slanted.arrs, abundances=uniform)
    np.testing.assert_allclose(got.fp_fs_ppm, want.fp_fs_ppm, rtol=1e-12)
    assert np.abs(want.disc_ppm / model.model(
        state, arrs=model.arrs,
        abundances=jnp.asarray(ln_abundance)).disc_ppm - 1).max() > 1e-3
