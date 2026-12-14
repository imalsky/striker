"""Emission3D with Doppler shifts (mode 'exact') against the forward code.

The references are the forward spectra.emission (doppler=True, with
slant_sampling=False except in the slant test) on the same atmosphere, winds
and rotation, and the model itself without Doppler. The table is ln-uniform,
with lines a few pixels wide (1 pixel is about 9 km/s), so that winds of a
few km/s change the spectrum.
"""
import dataclasses

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

import analytic_emission as ae
import test_retrieval_emission_clouds as clouds_tests
from striker import spectra
from striker.opacity import table
from striker.retrieval import emission as emission_module
from striker.retrieval import state as state_lib
from striker.retrieval.emission import Emission3D
from striker.retrieval.grid import Grid
from striker.retrieval.settings import DopplerSettings, Starlight
from striker.rt import _cuda, fast_transit, two_stream
from striker.rt import emission as forward_emission
from striker.utils import constants

# The Mie tables and the forward radii's blend of the clouds test (fixtures).
from test_retrieval_emission_clouds import (  # noqa: F401
    forward_log_blend, mie_dir, ref)

NLAT, NLON, NLEV, Z_TOP = 8, 16, 20, 1.2e7
NW, DLNLAM = 200, 3e-5  # ln-uniform step: 1 pixel is c * DLNLAM = 9 km/s
LINE_CENTERS, LINE_WIDTH, LINE_CONTRAST = (40, 90, 150), 4.0, 30.0
T_STAR = 5000.0
PERIOD_DAYS = 3.0
PHASES = [0.0, 70.0, 180.0]
# Tolerances as test_retrieval_emission's: the float64 disc is the same solve,
# the limb has float32 constants in its kernel (of the peak of the spectrum).
DISC_RTOL, LIMB_RTOL = 1e-12, 1e-7


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon)) +
            100.0 * np.sin(np.radians(lat)))


def _winds(lat, lon, z):
    """Eastward and northward winds [m/s] that vary with all three axes."""
    la, lo = np.radians(lat), np.radians(lon)
    east = 3e3 * np.cos(la) * (1 + 0.5 * np.sin(lo)) * (0.5 + z / Z_TOP)
    north = 1.5e3 * np.sin(2 * la) * np.cos(lo)
    return east, north


def _atmosphere(nlat=NLAT, nlon=NLON, nlev=NLEV):
    atm = ae.atmosphere(nlat, nlon, nlev, _hot, Z_TOP)
    lat, lon, z = np.meshgrid(atm.lat, atm.lon, atm.z, indexing='ij')
    east, north = _winds(lat, lon, z)
    return dataclasses.replace(atm, vel_ew=east, vel_ns=north)


def _table(nw=NW, dlnlam=DLNLAM, start=3e-6, centers=LINE_CENTERS,
           width=LINE_WIDTH):
    """kappa = sigma(wavelength) P / (k T) on an ln-uniform grid from start
    [m], with Gaussian lines in sigma."""
    pixel = np.arange(nw)
    sigma = 1e-30 * (1 + LINE_CONTRAST * sum(
        np.exp(-0.5 * ((pixel - c) / width)**2) for c in centers))
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temps)[:, None, None])
    return table.OpacityTable(temps, pressures,
                              start * np.exp(dlnlam * pixel), log_k)


def _doppler(mode='exact', **kw):
    return DopplerSettings(mode, rotation_period_days=PERIOD_DAYS, **kw)


def _model(atm, opac, phases=PHASES, dtype=np.float64, doppler=None,
           slant_sampling=False, **kw):
    provider = fast_transit.TableOpacity(opac.log10_kappa, opac.temperatures,
                                         opac.pressures_log10, dtype=dtype)
    grid = Grid(atm.lat, atm.lon, atm.z.size, phases, opac.wavelength_um, 1.0)
    return Emission3D(grid, ae.R_STAR, T_STAR, provider,
                      doppler=DopplerSettings() if doppler is None else doppler,
                      slant_sampling=slant_sampling, **kw)


def _state(atm, dtype=np.float64):
    return state_lib.from_atmosphere(atm, ae.R0).astype(dtype)


def _scaled(state, temperature=1.0, wind=1.0):
    return dataclasses.replace(state,
                               temperature=temperature * state.temperature,
                               vel_ew=wind * state.vel_ew,
                               vel_ns=wind * state.vel_ns)


def _star_flux(lam):
    return np.pi * np.asarray(two_stream.planck_nu(constants.C / lam, T_STAR))


@pytest.fixture(scope='module', name='atm')
def _atm():
    return _atmosphere()


@pytest.fixture(scope='module', name='opac')
def _opac():
    return _table()


@pytest.fixture(scope='module', name='doppler_model')
def _doppler_model(atm, opac):
    return _model(atm, opac, doppler=_doppler())


@pytest.mark.parametrize('dtype, wind, rotation', [
    (np.float64, True, True),
    (np.float64, True, False),
    (np.float64, False, True),
    (np.float32, True, True),
])
def test_matches_forward_emission_with_doppler(atm, opac, dtype, wind,
                                               rotation):
    """Disc and limb equal spectra.emission(slant_sampling=False,
    doppler=True), at three phases, with the winds, the rotation, or both.

    float64: the disc to rounding (the forward disc interpolates between the
    table pixels linearly in wavelength, and so does the model's), the limb to
    1e-7 of the peak (the forward kernel keeps float32 constants). float32:
    the lookups differ at float32 rounding. The forward code drops the table's
    end pixels, which a shift may read past, so they are left out here.
    """
    _check_against_forward(atm, opac, dtype, wind, rotation, False)


def test_slant_sampling_matches_forward_emission_with_doppler(atm, opac):
    """With slant_sampling the disc equals the default spectra.emission with
    Doppler shifts: the winds are sampled on the rays, and projected at the
    ray's angles at each level."""
    slant = _check_against_forward(atm, opac, np.float64, True, True, True)
    column = _model(atm, opac, doppler=_doppler()).model(_state(atm))
    # The test can fail: the rays' cells move the disc by far more than the
    # tolerance.
    assert np.abs(slant.disc_ppm / column.disc_ppm - 1).max() > 1e-3


def _check_against_forward(atm, opac, dtype, wind, rotation, slant_sampling):
    """Compares the model with spectra.emission; returns the model's result."""
    model = _model(atm, opac, dtype=dtype, slant_sampling=slant_sampling,
                   doppler=_doppler(wind=wind, rotation=rotation))
    off = _model(atm, opac, dtype=dtype, slant_sampling=slant_sampling)
    state = _state(atm, dtype)
    res, dark = model.model(state), off.model(state)
    f_star = _star_flux(opac.lambdas)
    # (float32: the two lookups round differently; measured 1.4e-5 at most.)
    disc_tol, limb_tol = ((DISC_RTOL, LIMB_RTOL) if dtype is np.float64 else
                          (3e-5, 1e-6))
    assert int(res.diagnostics.doppler_over_vmax) == 0
    for q, phase in enumerate(PHASES):
        fwd = spectra.emission(atm, opac, ae.R_STAR, T_STAR, phase=phase,
                               dtype=dtype, slant_sampling=slant_sampling,
                               doppler=True, rotation_period_days=PERIOD_DAYS,
                               wind=wind, rotation=rotation, verbose=False)
        lo, hi = fwd.meta['doppler_edge_pixels_trimmed']
        keep = slice(lo, NW - hi)
        disc = 1e6 * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2 / f_star[keep]
        limb = fwd.fp_fs_ppm - disc
        peak = np.abs(fwd.fp_fs_ppm).max()
        np.testing.assert_allclose(res.disc_ppm[q][keep], disc, rtol=disc_tol)
        np.testing.assert_allclose(res.limb_ppm[q][keep], limb, rtol=limb_tol,
                                   atol=limb_tol * peak)
        # The test can fail: the shifts move the disc by at least 1e-4
        # (relative; rotation alone, at one phase: 5e-4) and the limb by 50
        # tolerances.
        assert np.abs(dark.disc_ppm[q][keep] / disc - 1).max() > 1e-4
        assert (np.abs(dark.limb_ppm[q][keep] - limb).max() / peak >
                50 * limb_tol)
    return res


def test_no_wind_and_no_rotation_equal_the_model_without_doppler(
        atm, opac, doppler_model):
    """Zero line-of-sight speeds give the Doppler-off numbers exactly, from
    switches or from a state without winds (with the rotation off)."""
    off = _model(atm, opac)
    state = _state(atm)
    still = _scaled(state, wind=0.0)
    for model, sample in (
        (_model(atm, opac, doppler=_doppler(wind=False, rotation=False)),
         state),
        (_model(atm, opac, doppler=_doppler(rotation=False)), still),
    ):
        got, ref = model.model(sample), off.model(sample)
        for name in ('fp_fs_ppm', 'disc_ppm', 'limb_ppm'):
            np.testing.assert_array_equal(getattr(got, name),
                                          getattr(ref, name))
    # And the winds really matter in this setup.
    moved = doppler_model.model(state).fp_fs_ppm
    assert np.abs(moved / off.model(state).fp_fs_ppm - 1).max() > 1e-4


def test_jit_vmap_and_lax_map_equal_an_eager_call(atm, doppler_model):
    """jit, vmap and lax.map over two samples that differ in temperature and
    winds give the eager numbers (the disc to 1e-12, the limb to 1e-6)."""
    state = _state(atm)
    samples = [state, _scaled(state, temperature=0.9, wind=0.6)]
    batch = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), *samples)
    eager = [doppler_model.model(s) for s in samples]
    for fn in (jax.vmap(doppler_model.model),
               lambda b: jax.lax.map(doppler_model.model, b),
               jax.jit(jax.vmap(doppler_model.model))):
        got = fn(batch)
        for i, ref in enumerate(eager):
            np.testing.assert_allclose(got.disc_ppm[i], ref.disc_ppm,
                                       rtol=1e-12)
            np.testing.assert_allclose(got.limb_ppm[i], ref.limb_ppm,
                                       rtol=1e-6,
                                       atol=1e-6 * np.abs(ref.fp_fs_ppm).max())
    # The samples differ, so the batch axis is really mapped.
    assert np.abs(eager[0].fp_fs_ppm / eager[1].fp_fs_ppm - 1).min() > 1e-3


@pytest.mark.parametrize('part', ['disc_ppm', 'limb_ppm'])
def test_gradients_match_finite_differences_and_are_finite(part):
    """Reverse-mode gradients with respect to temperature, ln pressure, an
    altitude scale and a wind scale agree with central differences
    (jax.test_util.check_grads, order 1, float64) and have no NaN or inf.

    The result is piecewise linear in a cell's shift (it reads ln kappa
    between two pixels), so the steps keep every shift inside its pixels. The
    limb kernel keeps the fractions of its shifts in float32: below a 3% step
    in the winds the differences of the limb are noise (measured: the sum's
    slope off by 0.3% at a 1% step, by 40% at 0.01%), so it takes a large step
    and a loose tolerance (a wrong slope is off by order 1). The limb's
    altitude differences are noisy for the reason test_retrieval_emission
    gives.
    """
    atm = _atmosphere(4, 8, 8)
    opac = _table(12, centers=(5.5,), width=2.5)  # the line spans the table
    model = _model(atm, opac, phases=[0.0, 70.0], doppler=_doppler())
    state = _state(atm)

    def result(temperature, ln_pressure, altitude_scale, wind_scale):
        s = dataclasses.replace(state, temperature=temperature,
                                pressure_pa=jnp.exp(ln_pressure),
                                vel_ew=wind_scale * state.vel_ew,
                                vel_ns=wind_scale * state.vel_ns,
                                altitude=altitude_scale * state.altitude)
        return getattr(model.model(s), part)

    args = (state.temperature, jnp.log(state.pressure_pa),
            jnp.ones_like(state.altitude), jnp.ones(()))
    grads = jax.jacrev(result, argnums=(0, 1, 2, 3))(*args)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.abs(np.asarray(g)).max() > 0
    disc = part == 'disc_ppm'
    steps = dict(altitude=(1e-4, 1e-5) if disc else (1e-3, 2e-4),
                 wind=(1e-4, 1e-5) if disc else (1e-1, 5e-3))
    jax.test_util.check_grads(lambda t, p: result(t, p, *args[2:]), args[:2],
                              order=1, modes=['rev'], atol=1e-5, rtol=1e-5)
    for index, name in ((2, 'altitude'), (3, 'wind')):
        eps, tol = steps[name]

        def along(x, index=index):
            return result(*args[:index], x, *args[index + 1:])

        jax.test_util.check_grads(along, (args[index],), order=1,
                                  modes=['rev'], eps=eps, atol=tol, rtol=tol)


def test_diagnostics_count_the_speeds_above_vmax(atm, opac):
    """With a uniform eastward wind and no rotation the speed of a cell is
    u0 |sin(longitude + phase)|: the count of speeds above vmax is that of the
    real disc cells and of the limb crossing cells with weight, whose
    longitudes the model's layout gives. It is 0 when vmax covers the wind."""
    u0 = 4e3
    uniform = dataclasses.replace(atm, vel_ew=np.full_like(atm.vel_ew, u0),
                                  vel_ns=np.zeros_like(atm.vel_ns))
    state = _state(uniform)
    vmax = 0.5 * u0
    model = _model(uniform, opac, doppler=_doppler(rotation=False, vmax=vmax))
    phases = np.asarray(PHASES)
    columns = model._disc.columns.index
    angle = np.radians(uniform.lon[columns] + phases[:, None])
    fast = u0 * np.abs(np.sin(angle)) > vmax  # (nphase, ncol)
    disc = NLAT * NLEV * np.sum(fast & np.asarray(model._disc.columns.real))
    layouts = model._limb.layout(state.altitude, state.r_planet)
    limb = sum(
        np.sum((u0 * np.abs(np.sin(np.radians(np.asarray(c.longitude) + p)))
                [:, None] > vmax) & (np.asarray(c.wts) > 0))
        for c, p in zip(layouts, phases))
    counted = int(model.model(state).diagnostics.doppler_over_vmax)
    assert counted == disc + limb
    # The count is not trivial.
    assert disc > 0 and limb > 0
    covered = _model(uniform, opac,
                     doppler=_doppler(rotation=False, vmax=1.01 * u0))
    assert int(covered.model(state).diagnostics.doppler_over_vmax) == 0


def test_chunks_and_limb_batches_do_not_change_the_result(atm, monkeypatch):
    """Wavelength chunks, and sub-batches of the limb kernel inside a chunk,
    give the one-chunk numbers.

    The kernel's last sub-batch reads past a chunk's Doppler padding by the
    padding it adds to the chunk (here 100 wavelengths in 15 sub-batches of
    7: 5 pixels); the forward limb kernel pads for it. Before, a slice that
    overshot was moved back, which shifted the last wavelengths of a chunk by
    up to 0.1% of the peak.
    """
    fine = _table(200, 1e-5)  # 1 pixel is 3 km/s: the winds shift by 2 pixels
    doppler = _doppler(vmax=9e3)
    state = _state(atm)
    ref = _model(atm, fine, doppler=doppler, chunk=200).model(state)
    chunked = _model(atm, fine, doppler=doppler, chunk=100)
    assert chunked.nchunk == 2
    got = chunked.model(state)
    peak = np.abs(ref.fp_fs_ppm).max()
    np.testing.assert_allclose(got.disc_ppm, ref.disc_ppm, rtol=1e-12)
    np.testing.assert_allclose(got.limb_ppm, ref.limb_ppm, rtol=1e-12,
                               atol=1e-12 * peak)
    # A budget for 7.5 wavelengths of the limb kernel: limb_batches lets it
    # use a quarter of max_memory_gb = WORKING_MEMORY_GB * 4 / itemsize [GB].
    per_pixel = fast_transit.limb_bytes_per_wavelength(*chunked._rows_shape,
                                                       False, True)
    max_memory_gb = 7.5 * per_pixel * 4 / 1e9
    monkeypatch.setattr(emission_module, 'WORKING_MEMORY_GB',
                        max_memory_gb * 8 / 4)
    assert fast_transit.limb_batches(100, *chunked._rows_shape, False, True,
                                     max_memory_gb) == (15, 7)
    batched = chunked.model(state)
    # A sub-batch slice that overshoots the padding is off by 1e-3 of the
    # peak. A GPU rounds the sub-batched sums differently (measured 5e-10 of
    # the peak; the CPU is equal to 1e-12).
    np.testing.assert_allclose(batched.limb_ppm, ref.limb_ppm, rtol=1e-8,
                               atol=1e-8 * peak)
    # The shifts matter at this step.
    off = _model(atm, fine, chunk=200).model(state)
    assert np.abs(off.limb_ppm - ref.limb_ppm).max() > 1e-3 * peak


def test_doppler_with_fewer_than_two_wavelengths_has_its_own_error(atm):
    """Checks one wavelength with Doppler shifts is refused for its count
    (a shift is a fraction of the pixel step), not with the message about a
    grid that is not ln-uniform."""
    one = _table(nw=1)
    with pytest.raises(ValueError, match='at least 2 wavelengths') as err:
        _model(atm, one, doppler=_doppler())
    assert 'ln-uniform' not in str(err.value)
    _model(atm, one)


def test_construction_refuses_what_it_cannot_shift(atm, opac):
    for mode in ('first', 'second'):
        with pytest.raises(ValueError, match='not implemented in Emission3D'):
            _model(atm, opac, doppler=_doppler(mode))
    coarse = table.OpacityTable(opac.temperatures, opac.pressures,
                                np.array([2e-6, 3e-6, 4.5e-6, 8e-6]),
                                opac.log10_kappa[..., :4])
    with pytest.raises(ValueError, match='ln-uniform'):
        _model(atm, coarse, doppler=_doppler())
    model = _model(atm, opac, doppler=_doppler())
    bad = _state(atm)
    bad = dataclasses.replace(bad, vel_ns=bad.vel_ns[:, :-1])
    with pytest.raises(ValueError, match='state.vel_ns'):
        model.model(bad)
    # Without Doppler the winds are not read.
    _model(atm, opac).model(bad)
    # The kernels cannot be switched on for a model that has none (here:
    # float64, no GPU table, Doppler on); switching them off is always fine.
    with pytest.raises(ValueError, match='uses_kernels cannot be set'):
        model.uses_kernels = True
    model.uses_kernels = False
    assert not model.uses_kernels


@pytest.mark.skipif(jax.default_backend() != 'gpu',
                    reason='the kernel path needs a GPU')
def test_a_model_with_doppler_takes_the_jax_path(atm, opac):
    """A float32 table on a GPU runs the CUDA kernels without Doppler shifts,
    and the plain-JAX path with them."""
    # Every 50th temperature and a temperature range, so that the rows a call
    # uses fit a block's shared memory.
    coarse = table.OpacityTable(opac.temperatures[::50], opac.pressures,
                                opac.lambdas,
                                opac.log10_kappa[::50])
    still = _model(atm, coarse, dtype=np.float32,
                   temperature_range=(800.0, 2100.0))
    moving = _model(atm, coarse, dtype=np.float32, doppler=_doppler())
    assert still.uses_kernels == _cuda.nvrtc_available()
    assert not moving.uses_kernels
    res = moving.model(_state(atm, np.float32))
    assert np.all(np.isfinite(np.asarray(res.fp_fs_ppm)))


def test_doppler_with_clouds_and_reflected_light_matches_forward(
        atm, ref, mie_dir, forward_log_blend):
    """With RM clouds and starlight, the disc's thermal flux, its
    reflected light and the limb equal spectra.emission with Doppler shifts.

    The clouds' optics are not shifted, the gas's opacity is, in the disc's
    scattering solve and in the chords the emitting radius is found from (the
    forward radii with the limb kernel's gas blend, as in the clouds test,
    shifted by the forward code's own Doppler keywords).
    """
    opac = _table(40, 1e-4, 1e-6, (12, 28))  # 1 pixel is 30 km/s
    clouds = clouds_tests._clouds(ref, mie_dir, opac.wavelength_um)
    state = _state(atm)
    cloud_state = clouds_tests._cloud_state(ref, clouds, state)
    model = _model(atm, opac, doppler=_doppler(), clouds=clouds,
                   starlight=Starlight(ae.ORBIT))
    got = model.model(state, cloud_state=cloud_state)
    still = _model(atm, opac, clouds=clouds_tests._clouds(
        ref, mie_dir, opac.wavelength_um), starlight=Starlight(ae.ORBIT))
    dark = still.model(state, cloud_state=cloud_state)
    forward_clouds = clouds_tests._forward_clouds(mie_dir, ref, clouds,
                                                  cloud_state)
    doppler_kw = dict(rotation_period_days=PERIOD_DAYS, wind=True,
                      rotation=True)
    f_star = _star_flux(opac.lambdas)
    for q, phase in enumerate(PHASES):
        fwd = spectra.emission(atm, opac, ae.R_STAR, T_STAR, phase=phase,
                               dtype=np.float64, slant_sampling=False,
                               clouds=forward_clouds,
                               orbital_distance=ae.ORBIT, doppler=True,
                               verbose=False, **doppler_kw)
        radius = forward_emission._emitting_geometry(
            atm, opac, ae.R_STAR, ae.R0, [phase], forward_clouds, 'limb',
            None, doppler_kw=doppler_kw)[0][0]
        lo, hi = fwd.meta['doppler_edge_pixels_trimmed']
        keep = slice(lo, opac.lambdas.size - hi)
        scale = 1e6 / f_star[keep]
        thermal = scale * fwd.thermal_flux * (ae.R0 / ae.R_STAR)**2
        reflected = scale * fwd.reflected_flux * (radius[keep] /
                                                  ae.R_STAR)**2
        limb = fwd.fp_fs_ppm - thermal - reflected
        peak = np.abs(fwd.fp_fs_ppm).max()
        np.testing.assert_allclose(got.disc_ppm[q][keep], thermal, rtol=1e-12)
        np.testing.assert_allclose(got.reflected_ppm[q][keep], reflected,
                                   rtol=1e-7, atol=1e-9 * peak)
        # The limb's float32 constants: measured 1.6e-7 of the peak here.
        np.testing.assert_allclose(got.limb_ppm[q][keep], limb, rtol=3e-7,
                                   atol=3e-7 * peak)
        # The test can fail: where the star lights the disc, the shifts move
        # the reflected light (through the gas of the scattering solve and
        # the radius) well above the tolerance.
        if phase == 0.0:
            assert np.all(reflected == 0.0)
        else:
            assert (np.abs(dark.reflected_ppm[q][keep] - reflected).max() >
                    1e-5 * peak)
