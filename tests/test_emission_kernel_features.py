"""Forward emission with Doppler shifts or clouds, on the CUDA kernels.

The kernels' features (column_cuda.flux_ffi for a disc with Doppler shifts
or gray absorbers, scatter_cuda.flux_ffi for one with clouds that scatter
or are not gray, limb_cuda.sums_ffi with a deck's surface or clouds for the
limb) against the same model in float64, which runs the 'point' kernel and
the XLA limb. Skipped without a GPU.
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
from striker.utils import log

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


def _between(low_pa, high_pa, kappa):
    """A cloud field: kappa [1/m] between two pressures [Pa]."""

    def field(temperature, pressure):
        del temperature
        return np.where((pressure > low_pa) & (pressure < high_pa), kappa, 0.0)

    return field


def _cold(temperature, pressure):
    """A cloud field: 8e-7 / m where the gas is colder than 1300 K."""
    del pressure
    return np.where(temperature < 1300.0, 8e-7, 0.0)


# Two clouds on different cells: one that scatters forward, with an
# extinction and an albedo that change with wavelength, and a gray one that
# scatters backward.
CLOUDS = [
    clouds.Cloud(_between(3e2, 3e4, 2e-6), lambda w: (w / 3.0)**-4,
                 name='layer', albedo=lambda w: 0.999 - 30.0 * (w - 3.0)**2,
                 asymmetry=0.7),
    clouds.Cloud(_cold, name='cold', albedo=0.6, asymmetry=-0.3),
]
# A thin cloud in the middle of the columns: clear layers above it, and the
# layers below it seen through it.
THIN = [clouds.Cloud(_between(3e2, 3e4, 2e-7), name='thin', albedo=0.9,
                     asymmetry=0.5)]
DOPPLER = dict(doppler=True, rotation_period_days=PERIOD_DAYS)
# Each case's arguments, and the kernel its disc takes.
CASES = {
    'doppler': (DOPPLER, 'gray'),
    'deck': (dict(clouds=[clouds.gray_deck(0.01)]), 'gray'),
    'doppler and deck': (dict(DOPPLER, clouds=[clouds.gray_deck(0.01)]),
                         'gray'),
    'clouds and starlight': (dict(clouds=CLOUDS, orbital_distance=ae.ORBIT),
                             'scatter'),
    'clouds, other options': (dict(clouds=CLOUDS,
                                   asymmetry_weighting='extinction',
                                   delta_eddington=False), 'scatter'),
    'doppler and clouds': (dict(DOPPLER, clouds=CLOUDS), 'scatter'),
    'a thin cloud and starlight': (dict(clouds=THIN,
                                        orbital_distance=ae.ORBIT),
                                   'scatter'),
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
    (result, limb, {'disc': 'gray' (column_cuda), 'scatter' (scatter_cuda)
    or None, 'limb': bool})."""
    columns, scatter = emission._kernel_columns, emission._scatter_columns
    limb_ffi = fast_transit.Transit3D._limb_ffi_sums
    limb_emission = fast_transit.Transit3D.limb_emission
    ran, limb = dict(disc=None, limb=False), []

    def disc_spy(st, dl):
        out = columns(st, dl)
        if out is not None:
            ran['disc'] = 'gray'
        return out

    def scatter_spy(st, dl):
        out = scatter(st, dl)
        if out is not None:
            ran['disc'] = 'scatter'
        return out

    def limb_spy(self, *args, **kwargs):
        out = limb_ffi(self, *args, **kwargs)
        ran['limb'] = out is not None
        return out

    def keep(self, *args, **kwargs):
        out = limb_emission(self, *args, **kwargs)
        # (With returned rays: the sums, the rays and their areas.)
        limb.append(np.array(out[0] if isinstance(out, tuple) else out))
        return out

    monkeypatch.setattr(emission, '_kernel_columns', disc_spy)
    monkeypatch.setattr(emission, '_scatter_columns', scatter_spy)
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
    """Checks the disc's thermal and reflected flux, the limb sums and Fp/Fs
    against the float64 model, at three phases and without slant sampling,
    and that the kernels ran in float32 and not in float64."""
    atm, opac = _atmosphere(), _table()
    arguments, disc = CASES[case]
    for phase, slant in ((0.0, True), (70.0, True), (180.0, True),
                         (70.0, False)):
        kw = dict(arguments, phase=phase, slant_sampling=slant)
        got, limb, ran = _run(monkeypatch, atm, opac, **kw)
        want, limb64, ran64 = _run(monkeypatch, atm, opac, dtype=np.float64,
                                   **kw)
        assert ran == dict(disc=disc, limb=True), (phase, slant)
        assert ran64 == dict(disc=None, limb=False)
        assert np.all(np.asarray(got.thermal_flux) > 0)
        assert _close(got.thermal_flux, want.thermal_flux), (phase, slant)
        assert _close(limb, limb64), (phase, slant)
        assert _close(got.fp_fs_ppm, want.fp_fs_ppm), (phase, slant)
        # Starlight only with an orbital distance, and then on the day side.
        lit = np.any(np.asarray(want.reflected_flux))
        assert lit <= ('orbital_distance' in arguments), (phase, slant)
        assert lit or not ('orbital_distance' in arguments and phase == 180.0)
        assert _close(got.reflected_flux, want.reflected_flux), (phase, slant)


RADII_CASES = {
    'clear': {},
    'clouds': dict(clouds=CLOUDS),
    'doppler and clouds': dict(clouds=CLOUDS, doppler_kw=dict(
        rotation_period_days=PERIOD_DAYS, wind=True, rotation=True)),
    # A deck high enough to bound the radii between the lines. Its top's
    # altitude changes from column to column, so rays above its top at the
    # limb's centre cross it elsewhere.
    'deck': dict(clouds=[clouds.gray_deck(1e-3)]),
    'deck, doppler and clouds': dict(
        clouds=CLOUDS + [clouds.gray_deck(1e-3)], doppler_kw=dict(
            rotation_period_days=PERIOD_DAYS, wind=True, rotation=True)),
    # The 'cold' cloud above lifts every radius over the deck. With the
    # 'layer' cloud alone, under the deck's top, the deck bounds the radii
    # in the kernels with clouds too.
    'deck, doppler and a cloud under it': dict(
        clouds=CLOUDS[:1] + [clouds.gray_deck(1e-3)], doppler_kw=dict(
            rotation_period_days=PERIOD_DAYS, wind=True, rotation=True)),
}


@pytest.mark.parametrize('method', ['limb', 'tau=2/3'])
@pytest.mark.parametrize('case', RADII_CASES)
def test_the_limb_walk_gives_the_radii_of_optical_depth_two_thirds(
        monkeypatch, case, method):
    """The 'tau=2/3' radii from the limb kernels' walk equal the
    transmission model's (tau_radius of Transit3D.tau), with clouds and
    with Doppler shifts, and the limb sums are those of a call without
    the radii. An opaque deck is a hard surface: it bounds the radii, and
    its depth is in the sums but not in the rays' kept depths."""
    atm, opac = _atmosphere(), _table()
    kw = dict(RADII_CASES[case])
    cloud_list = kw.pop('clouds', None)
    calls = []
    real = emission._radii_of_model

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    def geometry(**more):
        return emission._emitting_geometry(atm, opac, ae.R_STAR, ae.R0,
                                           [0.0, 70.0], cloud_list, method,
                                           **kw, **more)

    monkeypatch.setattr(emission, '_radii_of_model', spy)
    radii, limb = geometry()
    if method == 'limb':
        np.testing.assert_array_equal(limb, geometry(need_radii=False)[1])
    else:
        assert limb is None
    assert not calls
    monkeypatch.setattr(limb_cuda, 'ffi_supported', lambda *args: False)
    want = geometry()[0]
    assert calls
    # (Measured: 2e-9 here, 6e-9 on a production grid.)
    np.testing.assert_allclose(radii, want, rtol=1e-7)
    # The test can fail: the radii are inside the grid, the clear ones
    # follow the lines of the table, and the clouds and the deck lift them.
    assert want.min() > ae.R0 + 1e4 and want.max() < ae.R0 + atm.z.max() - 1e4
    clear = emission._emitting_geometry(atm, opac, ae.R_STAR, ae.R0,
                                        [0.0, 70.0], None, method)[0]
    assert np.ptp(clear, axis=1).min() > 1e5
    assert case == 'clear' or (want - clear).max() > 1e5


def test_a_walk_that_fails_is_counted_as_the_radii_not_the_limb(
        monkeypatch, caplog):
    """A radius walk the kernels cannot launch, or whose kept depths do not
    fit the budget, is counted and warned about as the radii's, the XLA
    pass gives the radii, and the limb's own count of XLA calls stays 0:
    with 'tau=2/3' no limb runs."""
    atm, opac = _atmosphere(), _table()
    models = []
    real = fast_transit.Transit3D.limb_emission

    def keep(self, *args, **kwargs):
        models.append((self, args, kwargs))
        return real(self, *args, **kwargs)

    def geometry():
        emission.clear_model_cache()
        return emission._emitting_geometry(atm, opac, ae.R_STAR, ae.R0,
                                           [0.0, 70.0], None, 'tau=2/3')[0]

    want = geometry()

    def no_rows(*args):
        raise limb_cuda.Unsupported('no table rows fit')

    monkeypatch.setattr(fast_transit.Transit3D, 'limb_emission', keep)
    monkeypatch.setattr(limb_cuda, 'row_limit', no_rows)
    log.reset_once()
    caplog.clear()
    got = geometry()
    np.testing.assert_allclose(got, want, rtol=1e-7)
    model, args, kwargs = models[-1]
    assert (model._radius_xla_calls, model._limb_xla_calls) == (1, 0)
    assert 'no table rows fit; the radii of optical depth 2/3' in caplog.text
    assert 'the limb ran' not in caplog.text
    # The budget: the kept depths fit the model's own, not one that leaves
    # half their size beside the layout and the table.
    monkeypatch.undo()
    kept = 4 * 2 * model.nlat * model.ntau * model.nw / 1e9
    used = fast_transit._FIXED_GB + model.xing_gb + model.table_gb
    assert isinstance(real(model, *args, **kwargs), tuple)
    caplog.clear()
    tight = dict(kwargs, max_memory_gb=used + 0.5 * kept)
    assert real(model, *args, **tight) is None
    assert (model._radius_xla_calls, model._limb_xla_calls) == (2, 0)
    assert 'max_memory_gb leaves' in caplog.text


def test_the_kernels_decline_what_they_cannot_do(monkeypatch, caplog):
    """Checks which calls keep the 'point' kernel in the disc: a cloud whose
    kappa float32 cannot hold, the full solve, returned columns, and Doppler
    shifts on a grid that is ln-uniform only to a file's rounding (with a
    warning), with clouds or without. The limb takes its kernels unless the
    rays are returned. A deck that scatters and a haze take the scattering
    kernel; a thin gray absorber takes the gray one, and is extinction on
    the limb."""
    atm, opac = _atmosphere(), _table()
    paths = {
        'white deck': (dict(clouds=[clouds.gray_deck(0.01, albedo=0.5)],
                            orbital_distance=ae.ORBIT), 'scatter', True),
        'haze': (dict(clouds=[clouds.power_law_haze(1e-30)]), 'scatter', True),
        'kappa beyond float32': (dict(clouds=[clouds.gray_deck(0.01,
                                                               kappa=1e39)]),
                                 None, True),
        'white kappa beyond float32': (dict(
            clouds=[clouds.gray_deck(0.01, kappa=1e39, albedo=0.5)]), None,
                                       True),
        'full solve': (dict(DOPPLER, full_solve=True), None, True),
        'full solve with clouds': (dict(clouds=CLOUDS, full_solve=True), None,
                                   True),
        'columns': (dict(DOPPLER, return_columns=True), None, False),
    }
    for name, (kw, disc, limb_kernels) in paths.items():
        res, _, ran = _run(monkeypatch, atm, opac, **kw)
        assert ran == dict(disc=disc, limb=limb_kernels), name
        assert np.all(np.isfinite(np.asarray(res.fp_fs_ppm))), name
    # The disc's kernels shift by the mean step, so they need a closer grid
    # than the limb, which is defined on the mean step.
    assert 'ln-uniform' not in caplog.text
    for kw in (DOPPLER, dict(DOPPLER, clouds=CLOUDS)):
        caplog.clear()
        log.reset_once()
        _, _, ran = _run(monkeypatch, atm, _table(off_grid=1e-3), **kw)
        assert ran == dict(disc=None, limb=True)
        assert 'ln-uniform' in caplog.text and "'point' kernel" in caplog.text
    # A thin gray absorber is a gray kappa in the disc's kernels and
    # extinction in the limb's.
    thin = dict(clouds=[clouds.gray_deck(0.05, kappa=3e-7)])
    got, limb, ran = _run(monkeypatch, atm, opac, **thin)
    want, limb64, _ = _run(monkeypatch, atm, opac, dtype=np.float64, **thin)
    assert ran == dict(disc='gray', limb=True)
    assert _close(got.thermal_flux, want.thermal_flux)
    assert _close(limb, limb64)


def test_more_table_rows_than_a_block_holds_fall_back(monkeypatch, caplog):
    """Checks a call whose cells use more table rows than fit a block's
    shared memory runs the slower paths, says so, and gives their result."""
    atm, opac = _atmosphere(), _table(temperature_step=2.0)
    kw = dict(DOPPLER, phase=70.0)
    before = emission._FALLBACKS['column_cuda.flux_ffi']
    got, limb, ran = _run(monkeypatch, atm, opac, **kw)
    assert ran == dict(disc=None, limb=False)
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
    """Checks an EmissionModel with Doppler shifts, a deck or a cloud that
    scatters launches its columns once per call, from the second call on
    before setup, and equals emission() bit for bit at each temperature;
    and that a cloud that follows the temperature gives emission()'s result
    too, with no early launch once the cloud has changed."""
    atm, opac = _atmosphere(), _table()
    events = []
    launches = {name: getattr(emission, name)
                for name in ('_ffi_fluxes', '_scatter_fluxes')}
    setup = emission.setup

    def launch_spy(name):

        def spy(*args, **kwargs):
            events.append('launch')
            return launches[name](*args, **kwargs)

        return spy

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
            for name in launches:
                monkeypatch.setattr(emission, name, launch_spy(name))
            monkeypatch.setattr(emission, 'setup', setup_spy)
            events.clear()
            got = model(temperature)
            monkeypatch.undo()
            order.append(list(events))
            for name in ('thermal_flux', 'reflected_flux', 'fp_fs_ppm'):
                assert np.asarray(getattr(got, name)).tobytes() == np.asarray(
                    getattr(want, name)).tobytes(), (kw, scale, name)
        return order

    scales = (1.0, 0.8, 0.9)
    late, early = ['setup', 'launch'], ['launch', 'setup']
    assert calls(CASES['doppler and deck'][0], scales) == [late, early, early]
    assert calls(CASES['doppler'][0], scales) == [late, early, early]
    thin = CASES['a thin cloud and starlight'][0]
    assert calls(thin, scales) == [late, early, early]
    assert calls(dict(DOPPLER, **thin), scales) == [late, early, early]
    # The second call starts the first call's clouds, which the new
    # temperature changes: its columns are launched again, and later calls
    # start none.
    again = [late, ['launch', 'setup', 'launch'], late]
    hot = dict(clouds=[clouds.Cloud(_hot_cloud, name='hot cloud')])
    assert calls(hot, scales) == again
    assert calls(CASES['clouds and starlight'][0], scales) == again


def test_the_scattering_kernel_without_cloud_or_wind_is_the_simpler_one():
    """Checks the scattering kernel on cells whose cloud fields are all 0
    against column_cuda's kernel (the same sum by other arithmetic), with
    Doppler shifts; and that with clouds, its shifted kernel at zero winds
    equals its kernel without shifts bit for bit."""
    st = emission.setup(_atmosphere(), _table(), ae.R_STAR, ae.T_STAR,
                        phase=70.0, clouds=CLOUDS, dtype=np.float32, **DOPPLER)
    tab, pad, dlnlam = emission._kernel_table(st)
    disc = emission._visible_disc(st)
    tables = emission._scatter_tables(st.clouds)
    spatial = [np.asarray(x) for x in (st.clouds.fields, st.clouds.bins,
                                       st.clouds.albedo_scale,
                                       st.clouds.asymmetry_scale)]

    def scatter(fields, v_los, table, pad):
        rows = emission.scatter_cuda.row_limit(table[3], pad)
        thermal, _ = emission._scatter_fluxes(
            st.T, st.P, st.dl, table, disc, (fields, *spatial[1:]),
            tables.optics, None, v_los, dlnlam, pad=pad, max_table_rows=rows,
            nbin=tables.nbin, opts=st.opts)
        return np.asarray(thermal)

    clear = np.asarray(emission._ffi_fluxes(
        st.T, st.P, st.dl, tab, disc, None, st.v_los, dlnlam, pad=pad,
        max_table_rows=emission.column_cuda.row_limit(tab[3], pad)))
    np.testing.assert_allclose(scatter(0 * spatial[0], st.v_los, tab, pad),
                               clear, rtol=RTOL)
    still = scatter(spatial[0], 0 * st.v_los, tab, pad)
    assert still.tobytes() == scatter(spatial[0], None, st.tab, 0).tobytes()
    assert np.abs(still / clear - 1).max() > 0.01  # the clouds matter here
