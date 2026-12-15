"""Emission3D with Roman & Rauscher clouds and reflected starlight.

The references are the forward spectra.emission (slant_sampling=False, and
its default in the slant case) on the same atmosphere, with the clouds placed
by the same functions: RMClouds.state gives each species' extinction on the
sample's levels, and the forward code gets it as a BinnedCloud with the same
Mie tables. The synthetic Mie tables are those of
tests/data/rm_clouds_columns.npz.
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
from striker.atmosphere import rm_clouds
from striker.opacity import table
from striker.retrieval import clouds as rclouds
from striker.retrieval import emission as emission_module
from striker.retrieval import state as state_lib
from striker.retrieval.emission import Emission3D
from striker.retrieval.grid import Grid
from striker.retrieval.settings import Starlight
from striker.rt import emission as forward_emission
from striker.rt import fast_transit
from striker.rt import two_stream
from striker.utils import constants
from test_retrieval_clouds import mie_dir, ref  # noqa: F401

GAS_CONSTANT, MTLX, LAYERS, MET, QEXT_REFERENCE = 3523.0, 0.7, 6, 1.0, 2
NLAT, NLON, NLEV, Z_TOP = 8, 16, 20, 1.2e7
LAM = np.array([0.5e-6, 0.8e-6, 1.2e-6, 2e-6])
T_STAR = 5000.0
PHASES = [0.0, 70.0, 180.0]
GRAVITY = 6.0
STAR = Starlight(ae.ORBIT)


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon)) +
            100.0 * np.sin(np.radians(lat)))


@pytest.fixture(scope='module')
def atm():
    return ae.atmosphere(NLAT, NLON, NLEV, _hot, Z_TOP)


SIGMA = np.array([1e-31, 1e-30, 1e-29, 1e-28])  # cross sections [m^2]


def _table(lam, sigma):
    """kappa = sigma(wavelength) P / (k T), as analytic_emission's."""
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temps)[:, None, None])
    return table.OpacityTable(temps, pressures, lam, log_k)


@pytest.fixture(scope='module')
def opac():
    return _table(LAM, SIGMA)


def _native(ref, nlat=NLAT, nlon=NLON):
    """The native columns, deepest level first: (temperature, altitude).

    Hot columns whose temperature varies with longitude, on the reference's
    native levels, so that several species condense.
    """
    lon = np.radians(np.arange(nlon) * 360.0 / nlon)
    t_profile = ref['T'][0, 0][::-1]
    temperature = (t_profile[None, None] *
                   (1.0 + 0.1 * np.cos(lon))[None, :, None] *
                   np.ones((nlat, 1, 1)))
    altitude = np.broadcast_to(ref['z_nat'][0, 0][::-1],
                               temperature.shape).copy()
    return temperature, altitude


def _clouds(ref, mie_dir, wavelength_um, dtype=np.float64, **kw):
    return rclouds.RMClouds(mie_dir,
                            ref['p_bar'][::-1] * 1e5,
                            ref['molef'],
                            MTLX,
                            LAYERS,
                            MET,
                            GAS_CONSTANT,
                            wavelength_um,
                            qext_reference=QEXT_REFERENCE,
                            dtype=dtype,
                            **kw)


def _model(atm, opac, clouds, dtype=np.float64, phases=PHASES,
           slant_sampling=False, **kw):
    provider = fast_transit.TableOpacity(opac.log10_kappa,
                                         opac.temperatures,
                                         opac.pressures_log10,
                                         dtype=dtype)
    grid = Grid(atm.lat, atm.lon, atm.z.size, phases, opac.wavelength_um, 1.0)
    return Emission3D(grid, ae.R_STAR, T_STAR, provider, clouds=clouds,
                      slant_sampling=slant_sampling, **kw)


def _state(atm, scale=1.0):
    state = state_lib.from_atmosphere(atm, ae.R0)
    return state_lib.AtmosphereState(scale * state.temperature,
                                     state.pressure_pa, state.vel_ew,
                                     state.vel_ns, state.altitude,
                                     state.r_planet)


def _cloud_state(ref, clouds, state, scale=1.0):
    """The sample's clouds on its levels, from its native temperatures."""
    temperature, altitude = _native(ref, *state.temperature.shape[:2])
    return clouds.state(scale * temperature, altitude, state.altitude,
                        state.pressure_pa, GRAVITY)


def _forward_clouds(mie_dir, ref, clouds, cloud_state):
    """The forward code's BinnedClouds for a CloudState."""
    return [
        clouds_lib.BinnedCloud(np.asarray(cloud_state.extinction[i]),
                               np.asarray(cloud_state.row),
                               *rm_clouds.read_mie_tables(mie_dir, name),
                               ref['w_tab'], name)
        for i, name in enumerate(clouds.species)
    ]


def _star_flux(lam):
    return np.pi * np.asarray(two_stream.planck_nu(constants.C / lam, T_STAR))


def _forward(atm, opac, phase, forward_clouds, dtype=np.float64,
             slant_sampling=False, **kw):
    return spectra.emission(atm,
                            opac,
                            ae.R_STAR,
                            T_STAR,
                            phase=phase,
                            dtype=dtype,
                            slant_sampling=slant_sampling,
                            clouds=forward_clouds,
                            verbose=False,
                            **kw)


@pytest.fixture
def forward_log_blend(monkeypatch):
    """The forward radii's gas blend set to the limb kernel's (ln kappa):
    Emission3D uses the limb's blend for the reflected light's radius."""
    monkeypatch.setattr(fast_transit, 'DEFAULT_KAPPA_BLEND', 'log')


# name -> the clouds' weighting, Emission3D's keywords, the Starlight's
# options, spectra.emission's keywords, the model's dtype and the tolerance of
# the disc's flux (the lookup's rounding in float32).
CASES = {
    'scattering': ('scattering', {}, {}, {}, np.float64, 1e-12),
    'extinction': ('extinction', dict(delta_eddington=False),
                   dict(stellar_angle='phase', incident_frac=0.5),
                   dict(delta_eddington=False,
                        stellar_angle='phase',
                        incident_frac=0.5), np.float64, 1e-12),
    'float32': ('scattering', {}, {}, {}, np.float32, 1e-5),
    # The cells of the rays: the clouds' extinction is blended between the
    # columns and their Mie rows are the nearest cell's, as the forward
    # sampler's.
    'slant': ('scattering', dict(slant_sampling=True), {},
              dict(slant_sampling=True), np.float64, 1e-12),
}


@pytest.mark.parametrize('case', CASES)
def test_disc_and_limb_match_forward_with_clouds_and_reflected_light(
        atm, opac, ref, mie_dir, forward_log_blend, case):
    """With RM clouds and starlight, the disc's thermal flux, its
    reflected light and the limb equal spectra.emission, at three phases.

    The thermal disc is the same solve (float64, whatever the model's
    dtype): 1e-12 in float64, the lookup's rounding in float32. The
    reflected light is the same solve spread over the tau = 2/3 radius of
    the limb's chords: it is the difference between the models with and
    without starlight, against the forward reflected flux times
    the forward tau = 2/3 radii (with the limb kernel's gas blend: the
    default 'state' blend moves the reflected light by 5e-7 to 2e-6). The limb to
    1e-7 of the peak (float32 kernel). The cases use both weightings of the
    asymmetry, and the other options of the starlight.
    """
    weighting, kw, light_kw, fwd_kw, dtype, tol = CASES[case]
    star_kw = dict(kw, starlight=Starlight(ae.ORBIT, **light_kw))
    state64 = _state(atm)
    state = state64.astype(dtype)
    clouds = _clouds(ref, mie_dir, opac.wavelength_um, dtype,
                     asymmetry_weighting=weighting)
    cloud_state = _cloud_state(ref, clouds, state64)
    with_star = _model(atm, opac, clouds, dtype, **star_kw)
    without = _model(
        atm, opac,
        _clouds(ref, mie_dir, opac.wavelength_um, dtype,
                asymmetry_weighting=weighting), dtype, **kw)
    got = with_star.model(state, cloud_state=cloud_state)
    dark = without.model(state, cloud_state=cloud_state)
    reflected_ppm = np.asarray(got.reflected_ppm)
    np.testing.assert_array_equal(dark.reflected_ppm, 0.0)
    forward_clouds = _forward_clouds(mie_dir, ref, clouds, cloud_state)
    f_star = _star_flux(LAM)
    for q, phase in enumerate(PHASES):
        fwd = _forward(atm,
                       opac,
                       phase,
                       forward_clouds,
                       dtype=dtype,
                       orbital_distance=ae.ORBIT,
                       asymmetry_weighting=weighting,
                       **fwd_kw)
        # pylint: disable-next=protected-access
        radius = forward_emission._emitting_geometry(
            atm, opac, ae.R_STAR, ae.R0, [phase], forward_clouds, 'tau=2/3',
            need_radii=True)[0][0]
        thermal = 1e6 * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2 / f_star
        reflected = (1e6 * fwd.reflected_flux * (radius / ae.R_STAR)**2 /
                     f_star)
        limb = fwd.fp_fs_ppm - thermal - reflected
        peak = np.abs(fwd.fp_fs_ppm).max()
        np.testing.assert_allclose(dark.disc_ppm[q], thermal, rtol=tol,
                                   atol=tol * peak)
        np.testing.assert_allclose(reflected_ppm[q], reflected,
                                   rtol=max(tol, 1e-7), atol=1e-9 * peak)
        np.testing.assert_allclose(got.limb_ppm[q], limb, rtol=1e-7,
                                   atol=1e-7 * peak)
        np.testing.assert_allclose(got.fp_fs_ppm[q], fwd.fp_fs_ppm,
                                   rtol=max(tol, 1e-6), atol=1e-6 * peak)
        # The test can fail: the starlight is a large share of the signal
        # at the shortest wavelength where the star lights the disc (the
        # 'phase' angle lights it only between quadratures).
        lit = phase == 180.0 or (phase == 70.0 and
                                 fwd_kw.get('stellar_angle') != 'phase')
        if lit:
            assert reflected[0] / fwd.fp_fs_ppm[0] > 0.1
        else:
            assert np.all(reflected == 0.0)
        # And the clouds change the thermal flux.
        clear = _forward(atm, opac, phase, [], dtype=dtype)
        assert np.abs(1.0 - fwd.thermal_flux / clear.thermal_flux).max() > 1e-2
        if fwd_kw.get('slant_sampling'):
            # So do the rays' cells, and the rays' Mie rows: the rows differ
            # between neighbouring columns.
            column = _forward(atm, opac, phase, forward_clouds, dtype=dtype,
                              orbital_distance=ae.ORBIT,
                              asymmetry_weighting=weighting)
            assert np.abs(1.0 - fwd.thermal_flux /
                          column.thermal_flux).max() > 1e-3
            row = np.asarray(cloud_state.row)
            assert np.any(row != np.roll(row, 1, axis=1))


def test_jit_vmap_and_lax_map_equal_an_eager_call(atm, opac, ref, mie_dir):
    """jit, vmap and lax.map over two samples (their own temperatures and
    cloud states, the arrays passed as arguments) give the eager numbers:
    the disc to 1e-12, the limb to 1e-6 of the peak."""
    clouds = _clouds(ref, mie_dir, opac.wavelength_um)
    model = _model(atm, opac, clouds, starlight=STAR)
    samples = [_state(atm, scale) for scale in (1.0, 0.9)]
    cloud_states = [
        _cloud_state(ref, clouds, s, scale)
        for s, scale in zip(samples, (1.0, 0.9))
    ]
    stack = lambda a, b: jax.tree_util.tree_map(lambda x, y: jnp.stack([x, y]),
                                                a, b)
    batch = (stack(*samples), stack(*cloud_states))

    def call(state, cloud_state, arrs, cloud_arrs):
        return model.model(state, arrs=arrs, cloud_state=cloud_state,
                           cloud_arrs=cloud_arrs)

    arrays = (model.arrs, model.cloud_arrs)
    eager = [call(s, c, *arrays) for s, c in zip(samples, cloud_states)]
    mapped = (jax.vmap(call, in_axes=(0, 0, None, None)),
              lambda *a: jax.lax.map(lambda sc: call(*sc, *a[2:]),
                                     (a[0], a[1])),
              jax.jit(jax.vmap(call, in_axes=(0, 0, None, None))))
    for fn in mapped:
        got = fn(*batch, *arrays)
        for i, expected in enumerate(eager):
            peak = np.abs(expected.fp_fs_ppm).max()
            np.testing.assert_allclose(got.disc_ppm[i], expected.disc_ppm,
                                       rtol=1e-12, atol=1e-12 * peak)
            np.testing.assert_allclose(got.reflected_ppm[i],
                                       expected.reflected_ppm,
                                       rtol=1e-12, atol=1e-12 * peak)
            np.testing.assert_allclose(got.limb_ppm[i], expected.limb_ppm,
                                       rtol=1e-6, atol=1e-6 * peak)
    # The samples differ, so the batch axis is really mapped.
    assert np.abs(eager[0].disc_ppm / eager[1].disc_ppm - 1).max() > 1e-3


@pytest.mark.parametrize('part', ['disc_ppm', 'limb_ppm', 'reflected_ppm'])
def test_gradients_with_clouds_and_reflected_light(ref, mie_dir, part):
    """Reverse-mode gradients of the disc (thermal, scattering clouds), of
    the reflected light (spread over the tau = 2/3 radius) and of the limb with
    respect to temperature, ln pressure and an altitude scale agree with
    central differences (jax.test_util.check_grads, order 1, float64) and
    are finite. The clouds are recomputed from the sample inside the
    function (RMClouds.state), so the native temperature's scale is one more
    argument.

    The grid is small, as in test_retrieval_emission's gradient test.
    """
    _check_cloudy_gradients(ref, mie_dir, part, False)


def test_slant_sampling_gradients_with_clouds(ref, mie_dir):
    """With slant_sampling the disc's gradients pass through the clouds'
    extinction blended on the rays (the Mie rows are the nearest cell's, a
    step with no gradient)."""
    _check_cloudy_gradients(ref, mie_dir, 'disc_ppm', True)


def _check_cloudy_gradients(ref, mie_dir, part, slant_sampling):
    atm = ae.atmosphere(4, 8, 8, _hot, Z_TOP)
    opac = _table(LAM[1::2], SIGMA[1::2])
    clouds = _clouds(ref, mie_dir, opac.wavelength_um)
    model = _model(atm, opac, clouds, phases=[70.0, 180.0],
                   starlight=STAR, slant_sampling=slant_sampling)
    state = _state(atm)
    native_temperature, native_altitude = _native(
        ref, *state.temperature.shape[:2])

    def result(temperature, ln_pressure, scale, native_scale):
        s = state_lib.AtmosphereState(temperature, jnp.exp(ln_pressure),
                                      state.vel_ew, state.vel_ns,
                                      scale * state.altitude, state.r_planet)
        cloud_state = clouds.state(native_scale * native_temperature,
                                   native_altitude, s.altitude, s.pressure_pa,
                                   GRAVITY)
        return getattr(model.model(s, cloud_state=cloud_state), part)

    args = (state.temperature, jnp.log(state.pressure_pa),
            jnp.ones_like(state.altitude), jnp.ones(()))
    assert float(clouds.state(native_temperature, native_altitude,
                              state.altitude, state.pressure_pa,
                              GRAVITY).extinction.max()) > 0
    grads = jax.jacrev(result, argnums=(0, 1, 2, 3))(*args)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.abs(np.asarray(g)).max() > 0
    jax.test_util.check_grads(lambda t, p: result(t, p, *args[2:]),
                              args[:2],
                              order=1,
                              modes=['rev'],
                              atol=1e-5,
                              rtol=1e-5)
    # The limb's altitude differences are noisy (see test_retrieval_emission).
    jax.test_util.check_grads(lambda sc: result(*args[:2], sc, args[3]),
                              args[2:3],
                              order=1,
                              modes=['rev'],
                              eps=1e-3,
                              atol=2e-4,
                              rtol=2e-4)
    jax.test_util.check_grads(lambda sc: result(*args[:3], sc),
                              args[3:],
                              order=1,
                              modes=['rev'],
                              atol=1e-5,
                              rtol=1e-5)


def test_memory_estimate_bounds_the_cloudy_program(atm, opac, ref, mie_dir):
    """The model's per-wavelength working-memory estimate is above the
    measured growth of the compiled program's temporaries with the chunk,
    with clouds and reflected light (float32 and float64). On a GPU the
    clouds' solve takes a chunk's wavelengths together: on the second grid,
    with many longitudes, its float64 arrays are most of that memory."""
    wide = ae.atmosphere(8, 384, 10, _hot, Z_TOP)
    for grid_atm, dtype in ((atm, np.float32), (atm, np.float64),
                            (wide, np.float32)):
        temps = []
        for chunk in (2, 4):
            clouds = _clouds(ref, mie_dir, opac.wavelength_um, dtype)
            model = _model(grid_atm, opac, clouds, dtype=dtype, chunk=chunk,
                           starlight=STAR)
            state = _state(grid_atm).astype(dtype)
            cloud_state = _cloud_state(ref, clouds, state)
            compiled = jax.jit(model.model).lower(
                state, cloud_state=cloud_state).compile()
            temps.append(compiled.memory_analysis().temp_size_in_bytes)
        slope = (temps[1] - temps[0]) / 2
        assert slope <= model._memory_per_wavelength(), grid_atm.lon.size


def test_a_chunk_given_by_hand_does_not_set_the_solve_batch(
        monkeypatch, opac, ref, mie_dir):
    """On a GPU the clouds' solve takes together only the wavelengths whose
    arrays fit the chunk's budget. With a budget that holds one, the growth
    of the compiled program's temporaries with a chunk given by hand has no
    term of the solve, and the spectrum is that of the default budget."""
    wide = ae.atmosphere(8, 384, 10, _hot, Z_TOP)
    state = _state(wide).astype(np.float32)

    def run(chunk):
        clouds = _clouds(ref, mie_dir, opac.wavelength_um, np.float32)
        model = _model(wide, opac, clouds, dtype=np.float32, chunk=chunk,
                       starlight=STAR)
        cloud_state = _cloud_state(ref, clouds, state)
        compiled = jax.jit(model.model).lower(
            state, cloud_state=cloud_state).compile()
        return (model, compiled.memory_analysis().temp_size_in_bytes,
                np.asarray(compiled(state, cloud_state=cloud_state).fp_fs_ppm))

    model, _, want = run(4)
    one_wavelength = (emission_module._SOLVE_CELL_ARRAYS_REFLECTED *
                      model.nlat * model.ncol * model.nlev * 8)
    monkeypatch.setattr(
        emission_module, 'WORKING_MEMORY_GB', 1.5 * one_wavelength /
        (1e9 * emission_module.CHUNK_MEMORY_FRACTION))
    (model, low, _), (_, high, got) = run(2), run(4)
    assert ((high - low) / 2 <=
            model._memory_per_wavelength() - model._solve_bytes())
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_cloudy_gradient_memory_does_not_grow_with_the_chunks(ref, mie_dir):
    """With clouds and reflected light the emitting radius is differentiated
    too; its chunks are recomputed in the backward pass, so the gradient's
    compiled temporaries are flat in the number of chunks. Kept, its
    intermediates outgrow memory the program reuses only past about 8
    chunks: 2.4 times larger at 64 chunks than at 2."""
    temps = []
    for nchunk in (2, 64):
        nw = 2 * nchunk
        opac = _table(np.geomspace(0.5e-6, 2e-6, nw),
                      np.geomspace(1e-31, 1e-28, nw))
        atm = ae.atmosphere(NLAT, NLON, NLEV, _hot, Z_TOP)
        clouds = _clouds(ref, mie_dir, opac.wavelength_um)
        model = _model(atm, opac, clouds, phases=[180.0], chunk=2,
                       starlight=STAR)
        model.uses_kernels = False
        state = _state(atm)
        cloud_state = _cloud_state(ref, clouds, state)

        def loss(temperature, model=model, state=state,
                 cloud_state=cloud_state):
            sample = dataclasses.replace(state, temperature=temperature)
            result = model.model(sample, cloud_state=cloud_state)
            return jnp.sum(result.fp_fs_ppm**2)

        compiled = jax.jit(jax.grad(loss)).lower(
            jnp.asarray(state.temperature)).compile()
        temps.append(compiled.memory_analysis().temp_size_in_bytes)
    assert temps[1] < 1.5 * temps[0]


def test_arguments_are_checked_and_a_clear_atmosphere_reflects_nothing(
        atm, opac, ref, mie_dir):
    """The model refuses clouds that do not match its construction, and a
    bad starlight; without clouds the starlight changes nothing (the gas
    does not scatter), as in the forward code."""
    state = _state(atm)
    clouds = _clouds(ref, mie_dir, opac.wavelength_um)
    cloud_state = _cloud_state(ref, clouds, state)
    cloudy = _model(atm, opac, clouds)
    with pytest.raises(ValueError, match='cloud_state'):
        cloudy.model(state)
    clear = _model(atm, opac, None)
    with pytest.raises(ValueError, match='without clouds'):
        clear.model(state, cloud_state=cloud_state)
    bad = rclouds.CloudState(cloud_state.extinction[:1], cloud_state.row)
    with pytest.raises(ValueError, match='cloud_state.extinction'):
        cloudy.model(state, cloud_state=bad)
    with pytest.raises(ValueError, match='clouds have'):
        _model(atm, opac,
               _clouds(ref, mie_dir, opac.wavelength_um[:2]))
    with pytest.raises(ValueError, match='clouds are in float64 .* float32: '
                       'build the RMClouds with dtype=np.float32'):
        _model(atm, opac, clouds, dtype=np.float32)
    with pytest.raises(ValueError, match='clouds are in float32 .* float64: '
                       'build the RMClouds with dtype=np.float64'):
        _model(atm, opac,
               _clouds(ref, mie_dir, opac.wavelength_um, np.float32))
    with pytest.raises(ValueError, match='orbital_distance'):
        _model(atm, opac, None, starlight=Starlight(ae.R_STAR / 2))
    with pytest.raises(ValueError, match='incident_frac'):
        Starlight(ae.ORBIT, incident_frac=2.0)
    with pytest.raises(ValueError, match='stellar_angle'):
        Starlight(ae.ORBIT, stellar_angle='sub')
    with pytest.raises(ValueError, match='orbital_distance'):
        Starlight(-ae.ORBIT)
    with_star = _model(atm, opac, None, starlight=STAR)
    np.testing.assert_array_equal(with_star.model(state).fp_fs_ppm,
                                  clear.model(state).fp_fs_ppm)


def test_gray_deck_adds_to_the_clouds(atm, opac, ref, mie_dir):
    """A gray deck and the RM clouds work together: the deck's extinction
    adds to the clouds' on the limb and to the gas's on the disc."""
    state = _state(atm)
    clouds = _clouds(ref, mie_dir, opac.wavelength_um)
    cloud_state = _cloud_state(ref, clouds, state)
    model = _model(atm, opac, clouds, starlight=STAR)
    p_mid = float(np.median(np.asarray(state.pressure_pa)))
    plain = model.model(state, cloud_state=cloud_state)
    decked = model.model(state, cloud_state=cloud_state, cloud_top_pa=p_mid)
    assert np.all(np.isfinite(np.asarray(decked.fp_fs_ppm)))
    assert np.abs(decked.fp_fs_ppm / plain.fp_fs_ppm - 1).max() > 1e-3
    # No cell is at or below a top of 1e30 Pa.
    same = model.model(state, cloud_state=cloud_state, cloud_top_pa=1e30)
    np.testing.assert_allclose(same.fp_fs_ppm, plain.fp_fs_ppm, rtol=1e-7)


def test_a_float32_model_looks_up_its_clouds_in_float32(atm, opac, ref,
                                                        mie_dir):
    """A float64 CloudState on a float32 model gives, bit for bit, the result
    of the same state with its extinction rounded to float32: the lookup is
    in the model's precision (the disc's solve stays in float64). The lookup
    was in float64, at 1/64 of the speed on GPUs, because the state's
    extinction is."""
    clouds = _clouds(ref, mie_dir, opac.wavelength_um, np.float32)
    model = _model(atm, opac, clouds, np.float32, starlight=STAR)
    assert model.solve_dtype == np.float64
    state = _state(atm).astype(np.float32)
    cloud_state = _cloud_state(ref, clouds, _state(atm))
    assert cloud_state.extinction.dtype == np.float64
    rounded = rclouds.CloudState(cloud_state.extinction.astype(np.float32),
                                 cloud_state.row)
    got = model.model(state, cloud_state=cloud_state)
    want = model.model(state, cloud_state=rounded)
    assert np.abs(got.reflected_ppm).max() > 0
    for name in ('disc_ppm', 'limb_ppm', 'reflected_ppm'):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
