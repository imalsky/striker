"""Emission3D's CUDA kernel path against its plain-JAX path, on a GPU.

The kernel path (retrieval/emission_kernels.py) runs the disc and the limb
with the forward code's FFI kernels in float32. The JAX path is the
reference: the same model with uses_kernels set to False. Reverse mode on the
kernel path runs the adjoint kernels, and for the opacity table, or with
clouds, the JAX path. Skipped without a GPU and NVRTC; run with
JAX_PLATFORMS=cuda,cpu.
"""
import dataclasses
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
import test_retrieval_emission_clouds as cloud_tests
import test_retrieval_emission_doppler as doppler_tests
from striker.opacity import table
from striker.retrieval import emission_kernels, emission_limb
from striker.retrieval import state as state_lib
from striker.retrieval.emission import Emission3D
from striker.retrieval.grid import Grid
from striker.retrieval.settings import DopplerSettings, Starlight
from striker.rt import _cuda, fast_transit
from striker.utils import constants
from test_retrieval_clouds import mie_dir, ref  # noqa: F401

pytestmark = pytest.mark.skipif(
    jax.default_backend() != 'gpu' or not _cuda.nvrtc_available(),
    reason='the emission kernels run on a GPU')

NLAT, NLON, NLEV, Z_TOP = 8, 16, 12, 1.2e7
NW, CHUNK = 20, 8  # 20 wavelengths in 3 chunks of 8: the table is padded to 24
LAM = np.geomspace(1.5e-6, 8e-6, NW)
SIGMA = np.geomspace(1e-31, 1e-28, NW)  # cross sections [m^2]
# 30 x 30 = 900 rows of 17 x 4 bytes: over a block's 48 KiB of free shared
# memory, as the production table's 1372 rows are.
T_NODES = np.linspace(300.0, 3000.0, 30)
P_NODES_PA = np.logspace(-1.0, 8.0, 30)
T_STAR = 5000.0
PHASES = [0.0, 70.0, 180.0]
# The temperatures of _hot (and of its states scaled by T_FACTORS) are within
# about 620 to 2150 K.
T_RANGE = (600.0, 2300.0)
N_SAMPLES = 4
T_FACTORS = (1.0, 0.95, 1.03, 0.98)
# float32 rounding of the two paths' lookups and sums (measured: at most 5e-7
# in any value of the disc and the limb).
PATH_RTOL = 2e-6
# Single calls against vmap and lax.map (measured: bitwise equal). The kernels
# are; a looser bound leaves room for XLA's fusion of the float32 arithmetic
# around them.
BATCH_RTOL = 1e-6
# Reverse-mode gradients of a chi-square, relative to the largest gradient.
# The adjoint kernels are float32, as the JAX path here: measured 3.4e-6 at
# most in the state's fields.
GRAD_RTOL = 2e-5
# The same in the winds, where a gradient is a small difference of sums over
# the two sides of a line. Measured 4.3e-5 to 9.4e-5: the JAX path's float32
# limb and its gradient change in their last bits from one process to the
# next (the kernel path's repeat). Against the float64 JAX path the kernel
# path is within 7.4e-5 and the float32 JAX path within 4.4e-5.
WIND_RTOL = 3e-4
OUTPUTS = ('disc_ppm', 'limb_ppm', 'fp_fs_ppm')
# Doppler shifts: an ln-uniform grid where 1 pixel is c x DLNLAM = 9 km/s, with
# lines a few pixels wide; a vmax of 8 km/s pads the table by 3 pixels.
DOPPLER_NW, DLNLAM, VMAX_M_S, PAD = 40, 3e-5, 8e3, 3
LINE_CENTERS, LINE_WIDTH, LINE_CONTRAST = (9, 22, 31), 3.0, 30.0
# Winds of doppler_tests times this reach 6 pixels on the limb and the disc,
# in both directions: past the padding, where the shifted reads are clipped.
FAST_WINDS = 8.0
# A coarse grid, where the disc's blend weight (linear in wavelength) is up to
# COARSE_DLNLAM / 8 from the shift's pixel fraction: winds of doppler_tests
# times COARSE_WINDS reach 2 pixels, under a vmax just below the largest
# speed the Doppler code accepts (0.01 c).
COARSE_DLNLAM, COARSE_VMAX_M_S, COARSE_WINDS = 3e-3, 2.9e6, 300.0


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon))
            + 100.0 * np.sin(np.radians(lat)))


def _opacity_table(n_pressure=30):
    pressures = np.logspace(-1.0, 8.0, n_pressure)
    log_k = (np.log10(SIGMA)[None, None, :] + np.log10(pressures)[None, :, None]
             - np.log10(ae.K_B * T_NODES)[:, None, None])
    return table.OpacityTable(T_NODES, pressures, LAM, log_k)


def _model(atm, opac, dtype=np.float32, slant_sampling=False, **kwargs):
    provider = fast_transit.TableOpacity(opac.log10_kappa, opac.temperatures,
                                         opac.pressures_log10, dtype=dtype)
    grid = Grid(atm.lat, atm.lon, atm.z.size, PHASES, opac.wavelength_um, 1.0)
    return Emission3D(grid, ae.R_STAR, T_STAR, provider, chunk=CHUNK,
                      slant_sampling=slant_sampling, **kwargs)


def _state(atm, factor=1.0):
    state = state_lib.from_atmosphere(atm, ae.R0).astype(np.float32)
    return dataclasses.replace(
        state, temperature=state.temperature * jnp.float32(factor))


def _doppler_table(dlnlam=DLNLAM):
    """kappa = sigma(wavelength) P / (k T) on an ln-uniform grid, with
    Gaussian lines in sigma; T_NODES x P_NODES_PA rows."""
    pixel = np.arange(DOPPLER_NW)
    sigma = 1e-30 * (1 + LINE_CONTRAST * sum(
        np.exp(-0.5 * ((pixel - c) / LINE_WIDTH)**2) for c in LINE_CENTERS))
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(P_NODES_PA)[None, :, None] -
             np.log10(ae.K_B * T_NODES)[:, None, None])
    return table.OpacityTable(T_NODES, P_NODES_PA,
                              3e-6 * np.exp(dlnlam * pixel), log_k)


def _doppler(vmax=VMAX_M_S):
    return DopplerSettings('exact',
                           rotation_period_days=doppler_tests.PERIOD_DAYS,
                           vmax=vmax)


def _moving(state, wind=1.0, temperature=1.0):
    return dataclasses.replace(
        state, temperature=state.temperature * jnp.float32(temperature),
        vel_ew=state.vel_ew * jnp.float32(wind),
        vel_ns=state.vel_ns * jnp.float32(wind))


def _stack(states):
    return jax.tree.map(lambda *x: jnp.stack(x), *states)


def _peak_rtol(got, want):
    """Largest |got - want| over the largest |want|."""
    got, want = np.asarray(got), np.asarray(want)
    return np.abs(got - want).max() / np.abs(want).max()


def _check_gradients(kernel, plain, state, values, **call):
    """Checks reverse mode on the kernel path against the JAX path.

    The chi-squares of the disc, of the limb and of Fp/Fs, each against the
    JAX path's spectrum of a 4 % hotter state, are differentiated with
    respect to every entry of values: fields of the state by name, or
    'tab' (the opacity table). call holds model()'s other arguments. Each
    gradient must be finite, not all zero on the JAX path, and within
    GRAD_RTOL (the winds': WIND_RTOL) of the JAX path's, relative to its
    largest entry. (The
    cotangent depends on the kernel's value, so a sum of the spectrum would
    test less; the disc and the limb apart, so neither hides under the
    other.)

    Returns:
      The largest relative difference.
    """
    hot = dataclasses.replace(
        state, temperature=state.temperature * jnp.float32(1.04))
    target = jax.jit(lambda s: plain.model(s, **call))(hot)

    def gradients(model):
        def chi_squares(values):
            fields = {k: v for k, v in values.items() if k != 'tab'}
            arrs = {**model.arrs, 'tab': values.get('tab', model.arrs['tab'])}
            result = model.model(dataclasses.replace(state, **fields),
                                 arrs=arrs, **call)
            return jnp.stack([
                jnp.sum(((getattr(result, name) - getattr(target, name)) /
                         (0.05 * jnp.mean(getattr(target, name))))**2)
                for name in OUTPUTS])

        return jax.jit(jax.jacrev(chi_squares))(values)

    got, want = gradients(kernel), gradients(plain)
    worst = 0.0
    for key in values:
        for i, name in enumerate(OUTPUTS):
            mine, reference = got[key][i], want[key][i]
            assert np.all(np.isfinite(mine)), (key, name)
            assert np.abs(reference).max() > 0, (key, name)
            worst = max(worst, _peak_rtol(mine, reference))
            rtol = WIND_RTOL if key.startswith('vel_') else GRAD_RTOL
            assert _peak_rtol(mine, reference) < rtol, (key, name)
    return worst


def _fields(state, *more):
    """The state's fields every gradient test differentiates, by name."""
    names = ('temperature', 'pressure_pa', 'altitude', 'r_planet') + more
    return {name: jnp.asarray(getattr(state, name)) for name in names}


@pytest.fixture(name='atm', scope='module')
def _atm():
    return ae.atmosphere(NLAT, NLON, NLEV, _hot, Z_TOP)


@pytest.fixture(name='opac', scope='module')
def _opac():
    return _opacity_table()


@pytest.fixture(name='models', scope='module')
def _models(atm, opac):
    """The kernel model and the JAX path of an identical one."""
    kernel = _model(atm, opac, temperature_range=T_RANGE)
    plain = _model(atm, opac, temperature_range=T_RANGE)
    plain.uses_kernels = False
    return kernel, plain


def test_the_kernel_path_is_taken_with_the_budget_of_the_range(models, atm):
    """The model picks the kernels (so the other checks test them), with the
    rows of the temperature nodes that bracket the range times all pressure
    nodes."""
    kernel, plain = models
    assert kernel.uses_kernels and not plain.uses_kernels
    low = np.searchsorted(T_NODES, T_RANGE[0], side='right') - 1
    high = np.searchsorted(T_NODES, T_RANGE[1], side='right') - 1
    assert kernel.max_table_rows == (high - low + 2) * P_NODES_PA.size
    assert kernel.max_table_rows < T_NODES.size * P_NODES_PA.size
    assert _model(atm, _opacity_table()).max_table_rows is None


def test_kernel_path_equals_the_jax_path(models, atm):
    """Disc and limb of the kernels agree with plain JAX to float32 rounding,
    and the reflected light is exactly 0."""
    kernel, plain = models
    state = _state(atm)
    got, want = jax.jit(kernel.model)(state), jax.jit(plain.model)(state)
    assert np.all(np.isfinite(got.fp_fs_ppm))
    for name in ('disc_ppm', 'limb_ppm', 'fp_fs_ppm'):
        np.testing.assert_allclose(getattr(got, name), getattr(want, name),
                                   rtol=PATH_RTOL)
    # The test can fail: the limb is a visible part of the signal.
    assert np.abs(want.limb_ppm / want.fp_fs_ppm).max() > 1e-2
    assert not np.any(np.asarray(got.reflected_ppm))


def test_slant_sampling_on_the_kernel_path_equals_the_jax_path(atm, opac):
    """With slant_sampling the kernels solve the rays' cells: the values,
    a vmap over states and the gradients of a chi-square agree with plain
    JAX, as they do on the columns' own cells."""
    kernel = _model(atm, opac, temperature_range=T_RANGE, slant_sampling=True)
    plain = _model(atm, opac, temperature_range=T_RANGE, slant_sampling=True)
    plain.uses_kernels = False
    assert kernel.uses_kernels and kernel.slant_sampling
    state = _state(atm)
    got, want = jax.jit(kernel.model)(state), jax.jit(plain.model)(state)
    column = jax.jit(_model(atm, opac, temperature_range=T_RANGE).model)(state)
    for name in ('disc_ppm', 'limb_ppm', 'fp_fs_ppm'):
        np.testing.assert_allclose(getattr(got, name), getattr(want, name),
                                   rtol=PATH_RTOL)
    # The test can fail: the rays' cells move the disc by 1000 tolerances.
    assert np.abs(got.disc_ppm / column.disc_ppm - 1).max() > 1000 * PATH_RTOL
    states = _stack([_state(atm, f) for f in T_FACTORS])
    singles = np.stack([np.asarray(jax.jit(kernel.model)(_state(atm, f))
                                   .fp_fs_ppm) for f in T_FACTORS])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(kernel.model))(states).fp_fs_ppm, singles,
        rtol=BATCH_RTOL)
    _check_gradients(kernel, plain, state,
                     {**_fields(state), 'tab': plain.arrs['tab']})


@pytest.mark.parametrize('slant_sampling', [False, True])
def test_a_gray_deck_on_the_kernel_path_equals_the_jax_path(
        atm, opac, slant_sampling):
    """With cloud_top_pa the kernels add the deck's kappa to the disc's cells
    and its optical depth to the limb's crossings: the values for a deck in
    the middle of the atmosphere, above its top and below its bottom, a vmap
    over states and tops, and the gradients of a chi-square agree with plain
    JAX. A NaN top gives NaN, as there."""
    kernel = _model(atm, opac, temperature_range=T_RANGE,
                    slant_sampling=slant_sampling)
    plain = _model(atm, opac, temperature_range=T_RANGE,
                   slant_sampling=slant_sampling)
    plain.uses_kernels = False
    state = _state(atm)
    pressure = np.asarray(state.pressure_pa)
    tops = np.asarray([np.median(pressure), 0.1 * pressure.min(),
                       10.0 * pressure.max()], np.float32)
    run = lambda model: jax.jit(
        lambda s, top: model.model(s, cloud_top_pa=top))
    clear = jax.jit(kernel.model)(state)
    for top in tops:
        got, want = run(kernel)(state, top), run(plain)(state, top)
        assert np.all(np.isfinite(got.fp_fs_ppm))
        for name in ('disc_ppm', 'limb_ppm', 'fp_fs_ppm'):
            np.testing.assert_allclose(getattr(got, name),
                                       getattr(want, name), rtol=PATH_RTOL)
        moved = np.abs(got.fp_fs_ppm / clear.fp_fs_ppm - 1).max()
        # The test can fail: a deck in the atmosphere moves the spectrum by
        # 1000 tolerances; one below the bottom leaves the clear call's.
        assert (moved < PATH_RTOL if top > pressure.max()
                else moved > 1000 * PATH_RTOL)
    assert np.all(np.isnan(run(kernel)(state, np.float32(np.nan)).fp_fs_ppm))
    states = _stack([_state(atm, f) for f in T_FACTORS[:len(tops)]])
    singles = np.stack([
        np.asarray(run(kernel)(_state(atm, f), top).fp_fs_ppm)
        for f, top in zip(T_FACTORS, tops)])
    batched = jax.jit(jax.vmap(
        lambda s, top: kernel.model(s, cloud_top_pa=top)))(states, tops)
    np.testing.assert_allclose(batched.fp_fs_ppm, singles, rtol=BATCH_RTOL)
    _check_gradients(kernel, plain, state,
                     {**_fields(state), 'tab': plain.arrs['tab']},
                     cloud_top_pa=tops[0])


@pytest.mark.parametrize('slant_sampling', [False, True])
def test_doppler_shifts_on_the_kernel_path_equal_the_jax_path(slant_sampling):
    """With Doppler shifts the kernels read each cell's kappa at its own
    shift: the values with winds inside the padding and far past it (where
    both paths clip the shift), with a gray deck, a vmap over states, the
    count of speeds above vmax, and the gradients of a chi-square (the winds'
    too) agree with plain JAX."""
    atm = doppler_tests._atmosphere(NLAT, NLON, NLEV)
    opac = _doppler_table()
    kernel, plain = (_model(atm, opac, temperature_range=T_RANGE,
                            slant_sampling=slant_sampling, doppler=_doppler())
                     for _ in range(2))
    plain.uses_kernels = False
    assert kernel.uses_kernels and kernel.pad == PAD
    state = _state(atm)
    assert (FAST_WINDS * np.abs(np.asarray(state.vel_ew)).max() >
            (PAD + 2) * constants.C_M_S * DLNLAM)
    run = lambda model: jax.jit(
        lambda s, top: model.model(s, cloud_top_pa=top))
    bottom = np.float32(10.0 * np.asarray(state.pressure_pa).max())
    middle = np.float32(np.median(np.asarray(state.pressure_pa)))
    still = jax.jit(_model(atm, opac, temperature_range=T_RANGE,
                           slant_sampling=slant_sampling).model)(state)
    for wind, top in ((1.0, bottom), (FAST_WINDS, bottom), (1.0, middle)):
        sample = _moving(state, wind)
        got, want = run(kernel)(sample, top), run(plain)(sample, top)
        assert np.all(np.isfinite(got.fp_fs_ppm))
        for name in ('disc_ppm', 'limb_ppm', 'fp_fs_ppm'):
            np.testing.assert_allclose(getattr(got, name),
                                       getattr(want, name), rtol=PATH_RTOL)
        np.testing.assert_array_equal(got.diagnostics.doppler_over_vmax,
                                      want.diagnostics.doppler_over_vmax)
        assert wind == 1.0 or int(got.diagnostics.doppler_over_vmax) > 0
        # The test can fail: the shifts move the disc and the limb by 1000
        # tolerances.
        for name in ('disc_ppm', 'limb_ppm'):
            moved = np.abs(getattr(got, name) / getattr(still, name) - 1)
            assert top != bottom or moved.max() > 1000 * PATH_RTOL
    samples = [_moving(state, w, f) for w, f in zip((1.0, 0.5, -1.0, 2.0),
                                                    T_FACTORS)]
    singles = np.stack([np.asarray(jax.jit(kernel.model)(x).fp_fs_ppm)
                        for x in samples])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(kernel.model))(_stack(samples)).fp_fs_ppm, singles,
        rtol=BATCH_RTOL)
    _check_gradients(kernel, plain, state,
                     {**_fields(state, 'vel_ew', 'vel_ns'),
                      'tab': plain.arrs['tab']})


# Clouds on the kernel path: the model's arguments, the clouds', and whether
# the call has a gray deck.
CLOUD_CASES = {
    'starlight': (dict(starlight=Starlight(ae.ORBIT)), {}, False),
    'slant sampling and a deck': (dict(starlight=Starlight(ae.ORBIT),
                                       slant_sampling=True), {}, True),
    'other options': (dict(starlight=Starlight(
        ae.ORBIT, np.linspace(0.2, 1.0, NLAT * NLON).reshape(NLAT, NLON),
        'phase'), delta_eddington=False),
                      dict(asymmetry_weighting='extinction'), False),
    'doppler and starlight': (dict(doppler=_doppler(),
                                   starlight=Starlight(ae.ORBIT)), {}, False),
}
# The deck's top as a quantile of the cells' pressures: inside the clouds,
# where it moves the disc by 4e-3 and the reflected light by 68 %. (At 0.8
# it sat under the photosphere and moved the disc by 9e-7, under the
# tolerance.)
DECK_QUANTILE = 0.65


@pytest.mark.parametrize('case', CLOUD_CASES)
def test_clouds_on_the_kernel_path_equal_the_jax_path(case, ref, mie_dir,
                                                      monkeypatch):
    """With Roman & Rauscher clouds the kernel path's disc (the float32
    scattering kernels), limb and reflected light agree with plain JAX
    (the float64 scattering solve): with and without slant sampling, a gray
    deck, Doppler shifts, an incident fraction per column with the phase's
    stellar angle, and the other weighting and scaling. The reflected
    light's radius is the limb kernels' (the JAX radius is not traced on
    the kernel path). In the first case a
    vmap over states equals single calls, and the gradient in the
    temperature and in the clouds' extinction, and a forward-mode tangent
    in the temperature, are the JAX path's."""
    arguments, cloud_arguments, deck = CLOUD_CASES[case]
    doppler = 'doppler' in arguments
    atm = doppler_tests._atmosphere(NLAT, NLON, NLEV)
    opac = _doppler_table() if doppler else _opacity_table()
    kernel, plain = (_model(
        atm, opac, temperature_range=T_RANGE, **arguments,
        clouds=cloud_tests._clouds(ref, mie_dir, opac.wavelength_um,
                                   np.float32, **cloud_arguments))
                     for _ in range(2))
    plain.uses_kernels = False
    assert kernel.uses_kernels
    state = _state(atm)
    cloud_state = cloud_tests._cloud_state(ref, kernel.clouds, state)
    call = dict(cloud_state=cloud_state)
    if deck:
        call['cloud_top_pa'] = np.float32(
            np.quantile(np.asarray(state.pressure_pa), DECK_QUANTILE))
    with monkeypatch.context() as patch:

        def not_traced(*args, **kwargs):
            raise AssertionError('the kernel path traced the JAX radius')

        patch.setattr(emission_limb.Limb, 'emitting_radius', not_traced)
        got = jax.jit(lambda s: kernel.model(s, **call))(state)
    want = jax.jit(lambda s: plain.model(s, **call))(state)
    names = OUTPUTS + (('reflected_ppm',) if 'starlight' in arguments else ())
    for name in names:
        assert np.abs(getattr(want, name)).max() > 0, name
        assert _peak_rtol(getattr(got, name),
                          getattr(want, name)) < PATH_RTOL, name
    # The test can fail: the clouds move the disc by over 800 tolerances.
    clear = jax.jit(_model(atm, opac, temperature_range=T_RANGE,
                           **{k: v for k, v in arguments.items()
                              if k != 'starlight'}).model)(state)
    assert _peak_rtol(got.disc_ppm, clear.disc_ppm) > 800 * PATH_RTOL
    if case != 'starlight':
        return
    samples = [_state(atm, f) for f in T_FACTORS[:2]]
    states = [cloud_tests._cloud_state(ref, kernel.clouds, x, f)
              for x, f in zip(samples, T_FACTORS)]
    run = jax.jit(lambda s, c: kernel.model(s, cloud_state=c).fp_fs_ppm)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(run))(_stack(samples), _stack(states)),
        np.stack([np.asarray(run(x, c)) for x, c in zip(samples, states)]),
        rtol=BATCH_RTOL)

    def gradient(model):
        def total(temperature, extinction):
            return jnp.sum(model.model(
                dataclasses.replace(state, temperature=temperature),
                cloud_state=dataclasses.replace(
                    cloud_state, extinction=extinction)).fp_fs_ppm**2)

        return jax.jit(jax.grad(total, (0, 1)))(state.temperature,
                                                cloud_state.extinction)

    for mine, reference in zip(gradient(kernel), gradient(plain)):
        assert np.abs(reference).max() > 0
        assert _peak_rtol(mine, reference) < GRAD_RTOL

    def tangent(model):
        def spectrum(temperature):
            return model.model(
                dataclasses.replace(state, temperature=temperature),
                cloud_state=cloud_state).fp_fs_ppm

        return jax.jit(lambda t: jax.jvp(spectrum, (t,), (0.01 * t,))[1])(
            state.temperature)

    # Forward mode, which the kernels alone do not have.
    mine, reference = tangent(kernel), tangent(plain)
    assert np.abs(reference).max() > 0
    assert _peak_rtol(mine, reference) < GRAD_RTOL


def test_the_disc_kernel_blends_pixels_linearly_in_wavelength():
    """The disc reads a shifted kappa between two pixels linearly in
    wavelength, the limb linearly in pixels. On a fine grid the two weights
    agree to the tolerance, so the test above cannot tell which the disc
    kernel gets; on this coarse one they differ by up to 4e-4, and the
    kernel path still equals plain JAX."""
    atm = doppler_tests._atmosphere(NLAT, NLON, NLEV)
    opac = _doppler_table(COARSE_DLNLAM)
    kernel, plain = (_model(atm, opac, temperature_range=T_RANGE,
                            doppler=_doppler(COARSE_VMAX_M_S))
                     for _ in range(2))
    plain.uses_kernels = False
    assert kernel.uses_kernels
    sample = _moving(_state(atm), COARSE_WINDS)
    got, want = (jax.jit(model.model)(sample) for model in (kernel, plain))
    assert int(got.diagnostics.doppler_over_vmax) == 0
    for name in ('disc_ppm', 'limb_ppm'):
        np.testing.assert_allclose(getattr(got, name), getattr(want, name),
                                   rtol=PATH_RTOL)


def test_doppler_rows_that_do_not_fit_take_the_jax_path(caplog):
    """The Doppler padding widens each staged table row: with the default
    vmax (6 pixels of padding here) the table's 900 rows no longer fit a
    block's shared memory, though they do without shifts. The model then
    logs why and runs the JAX path; a temperature range makes them fit."""
    atm = doppler_tests._atmosphere(NLAT, NLON, NLEV)
    opac = _doppler_table()
    assert _model(atm, opac).uses_kernels
    with caplog.at_level(logging.WARNING, logger='striker'):
        wide = _model(atm, opac, doppler=_doppler(vmax=30e3))
    assert wide.pad == 6 and not wide.uses_kernels
    assert any('kernels are unavailable' in r.getMessage()
               and 'shared memory' in r.getMessage() for r in caplog.records)
    assert _model(atm, opac, temperature_range=T_RANGE,
                  doppler=_doppler(vmax=30e3)).uses_kernels


def test_jit_vmap_and_lax_map_equal_single_calls(models, atm):
    kernel, _ = models
    states = _stack([_state(atm, f) for f in T_FACTORS])
    one = jax.jit(kernel.model)
    want = np.stack([np.asarray(one(_state(atm, f)).fp_fs_ppm)
                     for f in T_FACTORS])
    assert len({row.tobytes() for row in want}) == N_SAMPLES
    batched = jax.jit(jax.vmap(kernel.model))(states).fp_fs_ppm
    grouped = jax.tree.map(lambda x: x.reshape((2, 2) + x.shape[1:]), states)
    mapped = jax.jit(lambda s: jax.lax.map(jax.vmap(kernel.model), s))(
        grouped).fp_fs_ppm.reshape(want.shape)
    for got in (batched, mapped):
        np.testing.assert_allclose(got, want, rtol=BATCH_RTOL)


def test_gradients_equal_the_jax_paths(models, atm, monkeypatch):
    """Checks the gradients in the state's fields (the radius too) without
    the JAX path, which a model that fell back to it would run, then the
    table's, which is the JAX path's, and that forward mode is refused."""
    kernel, plain = models
    state = _state(atm)
    jax_flux = kernel._jax_flux

    def refuse(*args, **kwargs):
        raise AssertionError('the kernel path ran the JAX path')

    monkeypatch.setattr(kernel, '_jax_flux', refuse)
    _check_gradients(kernel, plain, state, _fields(state))
    monkeypatch.setattr(kernel, '_jax_flux', jax_flux)
    _check_gradients(kernel, plain, state, {'tab': plain.arrs['tab']})
    with pytest.raises(TypeError, match='(?i)jvp'):
        jax.jvp(lambda t: kernel.model(dataclasses.replace(
            state, temperature=t)).fp_fs_ppm, (state.temperature,),
                (state.temperature,))


def test_the_flag_counts_cells_outside_the_range_and_the_budget_gives_nan(
        models, atm, opac):
    kernel, _ = models
    inside, outside = _state(atm), _state(atm, 1.5)
    assert int(kernel.temperature_outside_range(inside)) == 0
    assert int(kernel.temperature_outside_range(outside)) > 0
    assert np.all(np.isfinite(jax.jit(kernel.model)(inside).fp_fs_ppm))
    # A range far narrower than the state's temperatures: its budget is a
    # few rows, which the call exceeds.
    narrow = _model(atm, opac, temperature_range=(1300.0, 1400.0))
    assert narrow.uses_kernels and narrow.max_table_rows < 100
    assert int(narrow.temperature_outside_range(inside)) > 0
    result = jax.jit(narrow.model)(inside)
    assert np.all(np.isnan(result.fp_fs_ppm))
    assert int(result.diagnostics.temperature_outside_range) == int(
        narrow.temperature_outside_range(inside))
    assert int(_model(atm, opac).temperature_outside_range(outside)) == 0


def _edge_state(atm, beyond=False):
    """A state whose cells touch every row the range's budget has: the
    temperatures sit in every bracket of the table from the one of t_min
    (exactly t_min there) to the one of t_max (exactly t_max there), and the
    pressures on every table pressure node, in every combination. With
    beyond, one more bracket of temperature is added above the range."""
    low = np.searchsorted(T_NODES, T_RANGE[0], side='right') - 1
    high = np.searchsorted(T_NODES, T_RANGE[1], side='right') - 1
    temperatures = [T_RANGE[0]]
    temperatures += [T_NODES[i] + 1.0 for i in range(low + 1, high)]
    temperatures += [T_RANGE[1]]
    if beyond:
        temperatures.append(T_NODES[high + 1] + 1.0)
    cell = np.arange(NLAT * NLON * NLEV)
    n_t = len(temperatures)
    shape = (NLAT, NLON, NLEV)
    return dataclasses.replace(
        _state(atm),
        temperature=jnp.asarray(
            np.asarray(temperatures)[cell % n_t].reshape(shape), jnp.float32),
        pressure_pa=jnp.asarray(
            P_NODES_PA[(cell // n_t) % P_NODES_PA.size].reshape(shape),
            jnp.float32))


def test_a_call_that_touches_exactly_the_budget_is_finite(models, atm):
    """A state with the temperatures exactly at t_min and t_max and cells on
    every pressure node touches exactly the rows of the budget, and the
    result is finite; one more temperature node above the range exceeds the
    budget by a node's rows, and every result is NaN. (The budget's formula
    is not recomputed here, so a budget that is too small fails this.)"""
    kernel, plain = models
    assert kernel.uses_kernels
    edge = _edge_state(atm)
    assert int(kernel.temperature_outside_range(edge)) == 0
    result = jax.jit(kernel.model)(edge)
    assert np.all(np.isfinite(result.fp_fs_ppm))
    assert _peak_rtol(result.fp_fs_ppm, plain.model(edge).fp_fs_ppm) < PATH_RTOL
    over = _edge_state(atm, beyond=True)
    assert int(kernel.temperature_outside_range(over)) > 0
    assert np.all(np.isnan(jax.jit(kernel.model)(over).fp_fs_ppm))


def test_the_jax_path_is_used_where_the_kernels_are_not(atm, opac, caplog):
    """Expected cases (CPU arrays, float64) are silent. A table too large for
    a block's shared memory logs why."""
    cpu = jax.devices('cpu')[0]
    with caplog.at_level(logging.WARNING, logger='striker'):
        with jax.default_device(cpu):
            assert not _model(atm, opac).uses_kernels
        assert not _model(atm, opac, dtype=np.float64).uses_kernels
        assert not caplog.records
        big = _opacity_table(n_pressure=60)  # 1800 rows: over the 99 KiB
        assert not _model(atm, big).uses_kernels
    assert any('kernels are unavailable' in r.getMessage()
               and 'shared memory' in r.getMessage() for r in caplog.records)
    assert _model(atm, big, temperature_range=(1300.0, 1400.0)).uses_kernels


def test_a_bad_temperature_range_is_refused(atm, opac):
    for bad in ((2300.0, 700.0), (0.0, 1000.0), (700.0,), (700.0, np.nan)):
        with pytest.raises(ValueError, match='temperature_range'):
            _model(atm, opac, temperature_range=bad)


def test_a_nan_temperature_counts_as_outside_the_range():
    """Checks that a NaN cell is counted: it compares False to both ends,
    and the row budget does not hold for it."""
    temperature = jnp.asarray([[[1000.0, jnp.nan, 3000.0, 500.0]]],
                              jnp.float32)
    assert int(emission_kernels.temperature_outside_range(
        temperature, (600.0, 2300.0))) == 3
    assert int(emission_kernels.temperature_outside_range(
        temperature, None)) == 0


def test_a_nan_cell_gives_nan_where_the_jax_path_does(models, atm):
    """Checks that a NaN temperature or pressure, or an infinite
    temperature, in one cell, under jit (check_state refuses it eagerly),
    gives NaN in the same values of the disc and the limb as the JAX path,
    and that the other values agree as for a finite state. The kernels'
    clips made a NaN temperature 1 K and a NaN optical depth transparent or
    opaque, and the limb's skip dropped a NaN or an infinite B behind opaque
    crossings (the bottom cell)."""
    kernel, plain = models
    run_kernel, run_plain = jax.jit(kernel.model), jax.jit(plain.model)
    middle, bottom = (3, 4, NLEV // 2), (3, 4, NLEV - 1)
    for name, cell, bad in (('temperature', middle, np.nan),
                            ('pressure_pa', middle, np.nan),
                            ('pressure_pa', bottom, np.nan),
                            ('temperature', bottom, np.inf)):
        values = np.asarray(getattr(_state(atm), name)).copy()
        values[cell] = bad
        state = dataclasses.replace(_state(atm), **{name: jnp.asarray(values)})
        got, want = run_kernel(state), run_plain(state)
        for out in ('disc_ppm', 'limb_ppm'):
            g, w = np.asarray(getattr(got, out)), np.asarray(getattr(want, out))
            nan = np.isnan(w)
            assert nan.any(), (name, cell, out)
            assert np.array_equal(np.isnan(g), nan), (name, cell, out)
            finite = np.logical_not(nan)
            if finite.any():
                assert _peak_rtol(g[finite], w[finite]) < PATH_RTOL
