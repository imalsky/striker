"""Forward emission with Doppler shifts or an opaque deck, on the CUDA kernels.

The kernels' gray and Doppler features (column_cuda.flux_ffi for the disc,
limb_cuda.sums_ffi with a deck's surface for the limb) against the same
model in float64, which runs the 'point' kernel and the XLA limb. Skipped
without a GPU.
"""
import dataclasses

import jax
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds
from striker.opacity import table
from striker.rt import emission, fast_transit, limb_cuda

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu',
                                reason='the emission kernels run on a GPU')

NW, DLNLAM = 200, 3e-5  # ln-uniform step: 1 pixel is c * DLNLAM = 9 km/s
PERIOD_DAYS = 3.0
# float32 kernels against the float64 model, of the largest value: measured
# 4.9e-7 at most in the disc, 9.6e-8 in the limb and 3.8e-7 in Fp/Fs. (The
# float32 'point' kernel is 1.3e-5 from the float64 one with Doppler: it
# shifts float32 wavelengths.) Without the deck's surface temperature the
# limb of the 'deck' case is off by 6.0e-2, without its depth by 3.7e-2.
RTOL = 2e-6
CASES = {
    'doppler': dict(doppler=True, rotation_period_days=PERIOD_DAYS),
    'deck': dict(clouds=[clouds.gray_deck(0.01)]),
    'doppler and deck': dict(doppler=True, rotation_period_days=PERIOD_DAYS,
                             clouds=[clouds.gray_deck(0.01)]),
}


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon)) +
            100.0 * np.sin(np.radians(lat)))


def _atmosphere():
    """An atmosphere whose winds vary with all three axes."""
    atm = ae.atmosphere(8, 16, 20, _hot, 1.2e7)
    lat, lon, z = np.meshgrid(np.radians(atm.lat), np.radians(atm.lon), atm.z,
                              indexing='ij')
    east = 3e3 * np.cos(lat) * (1 + 0.5 * np.sin(lon)) * (0.5 + z / 1.2e7)
    north = 1.5e3 * np.sin(2 * lat) * np.cos(lon)
    return dataclasses.replace(atm, vel_ew=east, vel_ns=north)


def _table(temperature_step=100.0, off_grid=0.0):
    """kappa = sigma(wavelength) P / (k T) on an ln-uniform grid, with lines
    a few pixels wide in sigma, so that winds of a few km/s change the
    spectrum. The step sets how many table rows the cells use; off_grid
    moves the wavelengths off the ln-uniform grid by up to that [pixels]."""
    pixel = np.arange(NW)
    sigma = 1e-30 * (1 + 30.0 * sum(
        np.exp(-0.5 * ((pixel - c) / 4.0)**2) for c in (40, 90, 150)))
    temps = np.arange(50.0, 4001.0, temperature_step)
    pressures = np.logspace(-30, 9, 79)
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temps)[:, None, None])
    wavelength = 3e-6 * np.exp(DLNLAM * (pixel + off_grid * np.sin(pixel)))
    return table.OpacityTable(temps, pressures, wavelength, log_k)


def _run(monkeypatch, atm, opac, **kw):
    """emission()'s result, its limb sums, and which kernel paths ran:
    (result, limb, {'disc': bool, 'limb': bool})."""
    columns = emission._kernel_columns
    limb_ffi = fast_transit.Transit3D._limb_ffi_sums
    limb_emission = fast_transit.Transit3D.limb_emission
    ran, limb = dict(disc=False, limb=False), []

    def disc_spy(st, dl):
        out = columns(st, dl)
        ran['disc'] = out is not None
        return out

    def limb_spy(self, *args):
        out = limb_ffi(self, *args)
        ran['limb'] = out is not None
        return out

    def keep(self, *args, **kwargs):
        out = limb_emission(self, *args, **kwargs)
        # (With returned rays: the sums, the rays and their areas.)
        limb.append(np.array(out[0] if isinstance(out, tuple) else out))
        return out

    monkeypatch.setattr(emission, '_kernel_columns', disc_spy)
    monkeypatch.setattr(fast_transit.Transit3D, '_limb_ffi_sums', limb_spy)
    monkeypatch.setattr(fast_transit.Transit3D, 'limb_emission', keep)
    res = spectra.emission(atm, opac, ae.R_STAR, ae.T_STAR, verbose=False, **kw)
    monkeypatch.undo()
    return res, limb[-1], ran


def _close(got, want, rtol=RTOL):
    got, want = np.asarray(got, float), np.asarray(want, float)
    return np.abs(got - want).max() <= rtol * np.abs(want).max()


@pytest.mark.parametrize('case', CASES)
def test_kernels_match_the_float64_model(monkeypatch, case):
    """Checks the disc flux, the limb sums and Fp/Fs against the float64
    model, at three phases and without slant sampling, and that the kernels
    ran in float32 and not in float64."""
    atm, opac = _atmosphere(), _table()
    for phase, slant in ((0.0, True), (70.0, True), (180.0, True),
                         (70.0, False)):
        kw = dict(CASES[case], phase=phase, slant_sampling=slant)
        got, limb, ran = _run(monkeypatch, atm, opac, **kw)
        want, limb64, ran64 = _run(monkeypatch, atm, opac, dtype=np.float64,
                                   **kw)
        assert ran == dict(disc=True, limb=True), (phase, slant)
        assert ran64 == dict(disc=False, limb=False)
        assert np.all(np.asarray(got.thermal_flux) > 0)
        assert _close(got.thermal_flux, want.thermal_flux), (phase, slant)
        assert _close(limb, limb64), (phase, slant)
        assert _close(got.fp_fs_ppm, want.fp_fs_ppm), (phase, slant)
        assert not np.any(np.asarray(got.reflected_flux))


def test_the_kernels_decline_what_they_cannot_do(monkeypatch, caplog):
    """Checks which calls keep the 'point' kernel in the disc: a cloud that
    scatters, is not gray or has a kappa float32 cannot hold, the full
    solve, returned columns, and Doppler shifts on a grid that is ln-uniform
    only to a file's rounding (with a warning). The limb takes its kernels
    unless a cloud is extinction there or the rays are returned (a deck is a
    surface on the limb whatever its albedo). A thin gray absorber takes the
    disc's kernels and not the limb's."""
    atm, opac = _atmosphere(), _table()
    doppler = dict(doppler=True, rotation_period_days=PERIOD_DAYS)
    declined = {
        'white deck': (dict(clouds=[clouds.gray_deck(0.01, albedo=0.5)],
                            orbital_distance=ae.ORBIT), True),
        'haze': (dict(clouds=[clouds.power_law_haze(1e-30)]), False),
        'kappa beyond float32': (dict(clouds=[clouds.gray_deck(0.01,
                                                               kappa=1e39)]),
                                 True),
        'full solve': (dict(doppler, full_solve=True), True),
        'columns': (dict(doppler, return_columns=True), False),
    }
    for name, (kw, limb_kernels) in declined.items():
        res, _, ran = _run(monkeypatch, atm, opac, **kw)
        assert ran == dict(disc=False, limb=limb_kernels), name
        assert np.all(np.isfinite(np.asarray(res.fp_fs_ppm))), name
    # The disc's kernels shift by the mean step, so they need a closer grid
    # than the limb, which is defined on the mean step.
    assert 'ln-uniform' not in caplog.text
    _, _, ran = _run(monkeypatch, atm, _table(off_grid=1e-3), **doppler)
    assert ran == dict(disc=False, limb=True)
    assert 'ln-uniform' in caplog.text and "'point' kernel" in caplog.text
    # A thin gray absorber is extinction on the limb (the XLA path's linear
    # term), and a gray kappa in the disc's kernels.
    thin = dict(clouds=[clouds.gray_deck(0.05, kappa=3e-7)])
    got, _, ran = _run(monkeypatch, atm, opac, **thin)
    want, _, _ = _run(monkeypatch, atm, opac, dtype=np.float64, **thin)
    assert ran == dict(disc=True, limb=False)
    assert _close(got.thermal_flux, want.thermal_flux)


def test_more_table_rows_than_a_block_holds_fall_back(monkeypatch, caplog):
    """Checks a call whose cells use more table rows than fit a block's
    shared memory runs the slower paths, says so, and gives their result."""
    atm, opac = _atmosphere(), _table(temperature_step=2.0)
    kw = dict(doppler=True, rotation_period_days=PERIOD_DAYS, phase=70.0)
    before = emission._FALLBACKS['column_cuda.flux_ffi']
    got, limb, ran = _run(monkeypatch, atm, opac, **kw)
    assert ran == dict(disc=False, limb=False)
    assert emission._FALLBACKS['column_cuda.flux_ffi'] == before + 1
    assert 'table rows' in caplog.text and 'slower path' in caplog.text
    monkeypatch.setattr(emission, '_kernel_columns', lambda st, dl: None)
    monkeypatch.setattr(limb_cuda, 'ffi_supported', lambda *_: False)
    emission.clear_model_cache()
    want, limb_xla, _ = _run(monkeypatch, atm, opac, **kw)
    assert np.asarray(got.thermal_flux).tobytes() == np.asarray(
        want.thermal_flux).tobytes()
    assert _close(limb, limb_xla, rtol=1e-6)


def _hot_cloud(temperature, pressure):
    """A thin gray absorber where the gas is hotter than 1500 K."""
    del pressure
    return np.where(temperature > 1500.0, 3e-7, 0.0)


def test_a_model_starts_its_kernel_columns_before_its_setup(monkeypatch):
    """Checks an EmissionModel with Doppler shifts and a deck launches its
    columns once per call, from the second call on before setup, and
    equals emission() bit for bit at each temperature; and that a cloud
    whose kappa follows the temperature gives emission()'s result too, with
    no early launch once the kappa has changed."""
    atm, opac = _atmosphere(), _table()
    events = []
    launch, setup = emission._ffi_fluxes, emission.setup

    def launch_spy(*args, **kwargs):
        events.append('launch')
        return launch(*args, **kwargs)

    def setup_spy(*args, **kwargs):
        events.append('setup')
        return setup(*args, **kwargs)

    def calls(kw, scales):
        """Each call's events, the model against emission()."""
        model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR,
                                      verbose=False, **kw)
        order = []
        for scale in scales:
            temperature = atm.temperature * scale
            want = spectra.emission(
                dataclasses.replace(atm, temperature=temperature), opac,
                ae.R_STAR, ae.T_STAR, verbose=False, **kw)
            monkeypatch.setattr(emission, '_ffi_fluxes', launch_spy)
            monkeypatch.setattr(emission, 'setup', setup_spy)
            events.clear()
            got = model(temperature)
            monkeypatch.undo()
            order.append(list(events))
            assert np.asarray(got.thermal_flux).tobytes() == np.asarray(
                want.thermal_flux).tobytes(), (kw, scale)
            assert np.asarray(got.fp_fs_ppm).tobytes() == np.asarray(
                want.fp_fs_ppm).tobytes(), (kw, scale)
        return order

    scales = (1.0, 0.8, 0.9)
    late, early = ['setup', 'launch'], ['launch', 'setup']
    assert calls(CASES['doppler and deck'], scales) == [late, early, early]
    assert calls(CASES['doppler'], scales) == [late, early, early]
    # The second call starts the first call's kappa, which the new
    # temperature changes: its columns are launched again, and later calls
    # start none.
    hot = dict(clouds=[clouds.Cloud(_hot_cloud, name='hot cloud')])
    assert calls(hot, scales) == [late, ['launch', 'setup', 'launch'], late]
