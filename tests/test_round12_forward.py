"""Round-12 bug-hunt regressions: transmission, geometry helpers, utilities."""
import dataclasses
import os
import stat
import types

import jax
import numpy as np
import pytest

import test_prt as tp
import test_round11_rt as r11
from striker import opacity, results, spectra
from striker.atmosphere import clouds
from striker.opacity import table as table_module
from striker.rt import fast_transit as ft
from striker.rt import emission
from striker.rt import flux
from striker.rt import raystrike
from striker.rt import transmission
from striker.utils import interp, spectral

# Thin gas (the default table is opaque to the top) so a deck at 1e-3 bar
# shows in the depth.
DECK_BAR = 1e-3


def _deck_depth(atm, tab):
    clear = spectra.transmission(atm, tab, r11.R_STAR, verbose=False,
                                 dtype=np.float64).depth_ppm[0]
    deck = spectra.transmission(atm, tab, r11.R_STAR,
                                clouds=[clouds.gray_deck(DECK_BAR)],
                                verbose=False, dtype=np.float64).depth_ppm[0]
    return clear, deck


def test_deck_with_one_longitude_column_is_not_dropped():
    """One column makes the deck's slope along the ray 0 / 0: NaN, and the
    deck was silently ignored (the depth of the clear atmosphere)."""
    tab = r11._line_table(nw=5, scale=1e-4)
    clear, deck_one = _deck_depth(r11._atm([0.0]), tab)
    _, deck_many = _deck_depth(r11._atm(np.arange(8) * 45.0), tab)
    assert (deck_many - clear).min() > 500.0
    np.testing.assert_allclose(deck_one, deck_many, rtol=1e-12)


def test_deck_at_a_pole_row_does_not_turn_longitude_noise_into_a_slope():
    """A row at latitude 90 has cos(lat) = 6e-17: a 1e-12 relative pressure
    noise between its columns gave the deck a huge slope, a wall along the
    whole row (+461 ppm)."""
    tab = r11._line_table(nw=5, scale=1e-4)
    lon = np.arange(8) * 45.0
    out = []
    for noise in (0.0, 1e-12):
        atm = r11._atm(lon, nlat=9, nz=30)
        atm.lat[:] = np.linspace(-90.0, 90.0, 9)
        for row in (0, -1):
            atm.pressure[row] *= (1 + noise * np.cos(np.radians(lon)))[:,
                                                                         None]
        out.append(_deck_depth(atm, tab)[1])
    np.testing.assert_allclose(out[1], out[0], rtol=1e-9)


def test_doppler_pad_holds_a_redshift_of_vmax():
    """A redshift of vmax is farther in ln(lambda) than a blueshift: at
    R = 1e5 and vmax = 2000 km/s the old padding was 3 pixels short, and the
    depths were NaN for speeds within vmax."""
    dln, vmax = 1e-5, 2000e3
    pad = ft.doppler_pad(vmax, dln)
    assert pad - ft.DOPPLER_PAD_MARGIN >= -np.log1p(-vmax / r11.C) / dln
    nw = 300
    lam = 1e-6 * np.exp(dln * (np.arange(nw) - nw // 2))
    tab_t, tab_p = np.arange(300.0, 3001.0, 100.0), np.logspace(-30, 8, 39)
    log_k = (-29.0 + np.log10(tab_p)[None, :, None] -
             np.log10(r11.K_B * tab_t)[:, None, None] + 0 * lam)
    table = opacity.OpacityTable(tab_t, tab_p, lam, log_k)
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, table, r11.R_STAR, doppler=True,
                                      rotation=False, vmax=vmax,
                                      dtype=np.float64).model
    for sign in (1.0, -1.0):
        wind = np.full_like(atm.vel_ew, sign * vmax)
        depth = model.depth(atm.temperature, atm.pressure, wind, atm.vel_ns)
        assert np.isfinite(np.asarray(depth)).all(), sign


def test_sky_transmittance_flags_a_speed_beyond_the_padding_when_traced():
    """depth() gives NaN when a traced speed overruns vmax; sky_transmittance
    returned clamped values instead."""
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, r11._line_table(nw=40), r11.R_STAR,
                                      doppler=True, rotation=False,
                                      vmax=1000.0, dtype=np.float64).model
    wind = np.full_like(atm.vel_ew, 5000.0)
    sky = jax.jit(model.sky_transmittance)(atm.temperature, atm.pressure,
                                           wind, atm.vel_ns)
    assert np.isnan(np.asarray(sky)).all()
    ok = jax.jit(model.sky_transmittance)(atm.temperature, atm.pressure,
                                          0.0 * wind, atm.vel_ns)
    assert np.isfinite(np.asarray(ok)).all()


def test_deck_inside_a_top_layer_at_zero_pressure_is_found():
    """A model top at P = 0 (read as P_FLOOR by prepare) made the deck's
    interpolation inf / inf: NaN altitude, and the deck was ignored."""
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, r11._line_table(nw=5),
                                      r11.R_STAR, dtype=np.float64).model
    pressure = atm.pressure.copy()
    pressure[..., 0] = 0.0
    z_deck = np.asarray(model.deck_top_altitude(pressure, np.array([1e-4])))
    assert np.isfinite(z_deck).all()
    assert (z_deck <= model.alt[0]).all() and (z_deck >= model.alt[1]).all()


@pytest.mark.parametrize('bad', ['descending', 'constant', 'nan', 'zero'])
def test_doppler_refuses_wavelengths_it_cannot_shift(bad):
    """Descending or constant wavelengths gave a negative padding or a
    ZeroDivisionError; NaN and 0 passed unnoticed."""
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    tab = r11._line_table(nw=40)
    model = spectra.TransmissionModel(atm, tab, r11.R_STAR, doppler=True,
                                      rotation=False).model
    wl = model.wl.copy()
    wl = {'descending': wl[::-1], 'constant': np.full(5, 1.0),
          'nan': np.r_[wl[:3], np.nan, wl[4:]],
          'zero': np.r_[0.0, wl[1:]]}[bad]
    with pytest.raises(ValueError, match='finite, positive and strictly'):
        ft.Transit3D(atm.lat, atm.lon, atm.z, r11.R0, r11.R_STAR, [0.0], wl,
                     model.opacity, doppler=True, rotation=False)


def test_doppler_model_without_winds_says_so():
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, r11._line_table(nw=40), r11.R_STAR,
                                      doppler=True, rotation=False).model
    with pytest.raises(ValueError, match='wind=False'):
        model.depth(atm.temperature, atm.pressure)


def test_model_refuses_an_atmosphere_with_another_bottom_radius():
    """The model keeps the radius it was built with; a reused model gave the
    old radius's spectrum (21695 ppm instead of 25815) with no warning."""
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, r11._line_table(nw=5), r11.R_STAR,
                                      dtype=np.float64)
    other = dataclasses.replace(
        atm, meta=dict(atm.meta, r_bottom=1.1 * atm.meta['r_bottom']))
    with pytest.raises(ValueError, match='r_bottom'):
        model(other)
    np.testing.assert_array_equal(model(atm).depth_ppm,
                                  model(atm).depth_ppm)


def test_a_model_with_an_explicit_radius_ignores_the_meta_radius():
    """With r_planet given, the atmosphere's meta radius is not used, so a
    later atmosphere with another or no meta radius is accepted (the check
    above refused it, and spectra.emission, which caches models, failed on
    its second atmosphere)."""
    atm = r11._atm(np.arange(8) * 45.0, nz=12)
    r0 = atm.meta['r_bottom']
    model = spectra.TransmissionModel(atm, r11._line_table(nw=5), r11.R_STAR,
                                      r_planet=r0, dtype=np.float64)
    want = model(atm).depth_ppm
    for meta in (dict(atm.meta, r_bottom=0.9 * r0), {}):
        other = dataclasses.replace(atm, meta=meta)
        np.testing.assert_array_equal(model(other).depth_ppm, want)


def test_interp_columns_gradient_is_finite_with_repeated_end_nodes():
    x = np.array([0.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 2.0])
    for xq in (0.5, 1.0, 2.0):
        grad = jax.grad(lambda y_, q=xq: interp.interp_columns(
            jax.numpy.asarray(x), np.array([q]), y_)[0].sum())(
                jax.numpy.asarray(y))
        assert np.isfinite(np.asarray(grad)).all(), xq
    got, = interp.interp_columns(x, [1.0], y)
    assert got[0] == np.interp(1.0, x, y)


@pytest.mark.parametrize('shape', [(1, 8, 5), (8, 5), (4, 8, 5)])
def test_interp_columns_broadcasts_per_column_queries(shape):
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(size=(4, 8, 10)), -1)
    y = rng.uniform(size=(4, 8, 10))
    xq = rng.uniform(size=shape)
    for conv in (np.asarray, jax.numpy.asarray):
        got, = interp.interp_columns(conv(x), conv(xq), conv(y))
        xq_full = np.broadcast_to(xq, (4, 8, 5))
        want = np.array([[np.interp(xq_full[i, j], x[i, j], y[i, j])
                          for j in range(8)] for i in range(4)])
        np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(ValueError, match='at least 1-D'):
        interp.interp_columns(x, 0.5, y)


@pytest.mark.parametrize('bad', [[0.0, 1.0, 2.0], [1.0, 2.0, np.inf],
                                 [-1.0, 1.0, 2.0], [1.0, np.nan, 2.0]])
def test_convolve_refuses_wavelengths_that_are_not_positive_and_finite(bad):
    """0 and inf passed and returned the spectrum unsmoothed; negative and
    NaN crashed on an integer conversion."""
    with pytest.raises(ValueError, match='finite and positive'):
        spectral.convolve_to_resolution(np.array(bad), np.ones(3), 100.0)


def test_band_refuses_a_zero_wavelength():
    """A 0 um entry made the Planck weights NaN, and band() then said the
    throughput was zero."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.array([0.0, 1.0, 2.0]),
                            np.ones((2, 3)), np.ones((2, 3)),
                            np.zeros((2, 3)), dict(t_star=5000.0))
    with pytest.raises(ValueError, match='positive'):
        pc.band(0.0, 2.0)


@pytest.mark.parametrize('shell', ['mid', 'c', 'linear'])
def test_raystrike_takes_pressure_products_in_float64(shell):
    """P0^2 / P1 ('mid') and the shells' sqrt(P_k P_k+1) underflowed
    float32 for P0 < 1e-19 Pa: NaN optical depths."""
    lat, lon = np.array([-45.0, 45.0]), np.arange(4) * 90.0
    alt = np.array([1e6, 5e5, 0.0])
    tab = r11._line_table(nw=4)
    shape = (2, 4, 3)
    pressure = np.broadcast_to(np.array([1e-20, 1e-18, 1e-10], np.float32),
                               shape).copy()
    temperature = np.full(shape, 1000.0, np.float32)
    wind = np.zeros(shape, np.float32)
    tau = raystrike.build_raystrike_tau(
        pressure, temperature, wind, wind, lat, lon, r11.R0,
        ft.ds_from_alt(alt), np.asarray(tab.wavelength_um) * 1e-6, tab,
        tab.log10_kappa, 90.0, 270.0, shell=shell)
    assert all(np.isfinite(np.asarray(t)).all() for t in tau)


def test_latitude_dphi_has_one_weight_per_latitude():
    """One latitude gave two weights (both ends were built), shape (2,)."""
    for lat in ([10.0], [-30.0, 30.0], [-60.0, 0.0, 60.0]):
        dphi = np.asarray(flux.latitude_dphi(np.array(lat)))
        assert dphi.shape == (len(lat),)
        np.testing.assert_allclose(dphi.sum(), np.pi, rtol=1e-12)


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_star_check_uses_the_outer_radius_of_the_top_shell(shell):
    """The disc weights of shell 'c' / 'mid' reach r_planet + sum(ds), above
    the top level: with r_planet + z.max() < r_star <= that radius the check
    passed and the weights and the depth were NaN."""
    r_planet, r_star = 7e7, 1.0e8
    atm = r11._atm([0.0, 90.0], nz=2, ztop=2.5e7)
    tab = r11._line_table(nw=5)
    assert r_planet + atm.z.max() < r_star <= r_planet + ft.ds_from_alt(
        atm.z).sum()
    with pytest.raises(ValueError, match='not smaller than the star'):
        spectra.TransmissionModel(atm, tab, r_star, r_planet=r_planet,
                                  shell=shell)
    with pytest.raises(ValueError, match='not smaller than the star'):
        spectra.transmission(atm, tab, r_star, r_planet=r_planet, shell=shell,
                             verbose=False)
    # So does the model built directly (its weights were NaN).
    provider = ft.TableOpacity(tab.log10_kappa, tab.temperatures,
                               tab.pressures_log10)
    with pytest.raises(ValueError, match='not smaller than the star'):
        ft.Transit3D(atm.lat, atm.lon, atm.z, r_planet, r_star, 0.0,
                     tab.wavelength_um, provider, shell=shell)
    # Shell 'linear' stops at the top level and is still accepted.
    model = spectra.TransmissionModel(atm, tab, r_star, r_planet=r_planet,
                                      shell='linear').model
    assert np.isfinite(np.asarray(model.core))


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_rotation_speed_bound_holds_for_a_thick_top_shell(shell):
    """In the observer convention (the default) the line-of-sight speed is
    omega times the impact parameter, at most omega (r_planet + z.max()):
    the default vmax needs no larger radius (a claimed crash for z = 3e7,
    1.5e7, 0 and a one-day rotation). The C convention needs the top
    shell's outer radius (test_c_shell_speed_bound_holds_away_from_phase_0).
    """
    atm = r11._atm([0.0, 90.0, 180.0, 270.0], nlat=1, nz=3, ztop=3e7)
    z = atm.z
    tab = r11._line_table(nw=121)
    omega = 2 * np.pi / 86400.0
    model = spectra.TransmissionModel(atm, tab, 7e8, r_planet=r11.R0,
                                      shell=shell, doppler=True,
                                      rotation_period_days=1.0,
                                      dtype=np.float64)
    assert model.vmax < omega * (r11.R0 + ft.ds_from_alt(z).sum())
    v_los = max(abs(float(x)) for x in model.model.velocity_range(
        atm.vel_ew, atm.vel_ns))
    assert v_los < omega * (r11.R0 + z.max()) * (1 + 1e-6)
    assert v_los < model.vmax
    assert np.isfinite(model(atm).depth_ppm).all()


@pytest.mark.parametrize('dtype', [np.float16, np.int32])
def test_prt_to_file_refuses_a_dtype_that_cannot_hold_log10_kappa(
        tmp_path, dtype):
    """prt_to_file wrote float16 (~0.01 dex) and integer (truncated) tables
    that OpacityTable.save refuses; nothing may be written."""
    files = dict(H2O=tp._write_line(tmp_path / 'h2o.h5', tp._sigma(1)))
    chem = tp._write_chem(tmp_path / 'chem.dat')
    out = tmp_path / 'out.h5'
    with pytest.raises(ValueError, match='float32 or float64'):
        opacity.prt_to_file(out, files, (1.9, 2.2), chem, dtype=dtype,
                            cia={}, rayleigh=False, verbose=False)
    assert not out.exists()


def _fine_line_table(nw=400, resolution=1e6):
    """A table fine enough that a few hundred m/s is a pixel."""
    lam = 2e-6 * np.exp(np.arange(nw) / resolution)
    Tg = np.arange(300.0, 3001.0, 100.0)
    Pg = np.logspace(-30, 8, 39)
    lk = (np.log10(1e-32) + np.log10(Pg)[None, :, None] -
          np.log10(r11.K_B * Tg)[:, None, None] + np.zeros(nw))
    return opacity.OpacityTable(Tg, Pg, lam, lk)


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_c_shell_speed_bound_holds_away_from_phase_0(shell):
    """In the C velocity convention the line-of-sight speed reaches omega
    (r_planet + sum(ds)) near phase arccos(b0 / (b0 + ds[0])). The bound
    stopped at the top level: 21.7 % short at phase 34.8 for z = 5e7, 3
    levels, so the fast backend refused valid input with its default vmax
    and raystrike left 6 edge pixels per side untrimmed."""
    atm = r11._atm(np.arange(0.0, 360.0, 15.0), nlat=5, nz=3, ztop=5e7)
    tab = _fine_line_table()
    b0 = r11.R0 + atm.z.max()
    r_top = r11.R0 + ft.ds_from_alt(atm.z).sum()
    phase = np.degrees(np.arccos(b0 / r_top))
    assert 20.0 < phase < 35.0
    v_true = 2 * np.pi * r_top / 86400.0
    kw = dict(shell=shell, doppler=True, wind=False, rotation_period_days=1.0,
              verbose=False, dtype=np.float64, phase=phase)
    fast = spectra.transmission(atm, tab, r11.R_STAR, backend='fast',
                                convention='c', **kw)
    assert fast.meta['vmax'] >= v_true
    ray = spectra.transmission(atm, tab, r11.R_STAR, backend='raystrike',
                               **kw)
    _, (n_low, n_high) = transmission._doppler_trim(tab.wavelength_um, v_true)
    assert ray.meta['doppler_edge_pixels_trimmed'] == [n_low, n_high]


def test_speed_bound_grows_only_where_the_speed_does():
    """Shell 'linear' ends at the top level, and the observer convention
    stays within it: only shells 'c' and 'mid' in the C convention (and
    raystrike) take the top shell's outer radius."""
    z = np.array([5e7, 2.5e7, 0.0])
    u = np.zeros(3)
    for shell, radius in (('linear', r11.R0 + z.max()),
                          ('c', r11.R0 + ft.ds_from_alt(z).sum()),
                          ('mid', r11.R0 + ft.ds_from_alt(z).sum())):
        assert ft.top_radius(r11.R0, z, shell) == radius
    assert ft.top_radius(r11.R0, z[:1], 'c') == r11.R0 + z[0]
    outer = r11.R0 + ft.ds_from_alt(z).sum()
    for backend, convention, radius in (('fast', 'obs', r11.R0 + z.max()),
                                        ('fast', 'c', outer),
                                        ('raystrike', 'obs', outer)):
        assert transmission._speed_radius(r11.R0, z, 'c', backend,
                                          convention) == radius
    assert transmission._speed_bound(u, u, r11.R0 + z.max(), 1.0, False,
                                     True) == (2 * np.pi *
                                               (r11.R0 + z.max()) / 86400.0)


@pytest.mark.parametrize('name', ['t.h5', 't.npz'])
def test_failed_table_save_keeps_the_old_file(tmp_path, name):
    """save opened the file before it encoded meta: meta that JSON cannot
    encode destroyed an existing good table (overwrite=True)."""
    tab = r11._line_table(nw=5)
    path = tmp_path / name
    tab.save(path)
    before = path.read_bytes()
    tab.meta = {(1, 2): 'a tuple key'}
    with pytest.raises(TypeError):
        tab.save(path, overwrite=True, strip_paths=False)
    assert path.read_bytes() == before
    np.testing.assert_allclose(opacity.OpacityTable.load(path).log10_kappa,
                               tab.log10_kappa, atol=1e-6)
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_failed_table_write_leaves_no_partial_file(tmp_path, monkeypatch):
    """An error during the write (after meta is encoded) must neither leave
    a temporary file nor touch the existing table."""
    tab = r11._line_table(nw=5)
    path = tmp_path / 't.npz'
    tab.save(path)
    before = path.read_bytes()

    def fail(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez_compressed', fail)
    with pytest.raises(OSError, match='disk full'):
        tab.save(path, overwrite=True)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ['t.npz']


def test_prt_to_file_failed_build_leaves_no_file(tmp_path, monkeypatch):
    """A failed block build left a partial table at the output path."""
    files = dict(H2O=tp._write_line(tmp_path / 'h2o.h5', tp._sigma(1)))
    chem = tp._write_chem(tmp_path / 'chem.dat')
    out = tmp_path / 'out.h5'

    def fail(self, verbose):
        raise RuntimeError('block failed')
        yield  # pylint: disable=unreachable

    monkeypatch.setattr(opacity.table._PRTBuild, 'blocks', fail)
    with pytest.raises(RuntimeError, match='block failed'):
        opacity.prt_to_file(out, files, (1.9, 2.2), chem, cia={},
                            rayleigh=False, verbose=False)
    assert not out.exists()
    assert not any(p.name.endswith('.tmp') for p in tmp_path.iterdir())


def test_opacity_table_accepts_list_grids():
    """Lists passed the checks and then failed at first use (.wavelength_um
    needs an array)."""
    k = np.full((2, 2, 2), -20.0)
    tab = opacity.OpacityTable([300.0, 600.0], [1.0, 10.0], [1e-6, 2e-6], k)
    np.testing.assert_allclose(tab.wavelength_um, [1.0, 2.0])
    assert isinstance(tab.temperatures, np.ndarray)
    assert tab.subset((0.5, 3.0)).lambdas.size == 2


@pytest.mark.parametrize('name', ['t.h5', 't.npz'])
def test_table_save_keeps_links_modes_and_the_no_overwrite_promise(
        tmp_path, monkeypatch, name):
    """The temporary-file save replaced a symbolic link by a file (leaving
    its target stale), dropped the old file's permission bits, replaced a
    read-only file, and with overwrite=False overwrote a file that appeared
    after the existence check; it now does as results.save."""
    tab = r11._line_table(nw=5)
    real, link = tmp_path / ('real' + name), tmp_path / name
    tab.save(real)
    os.chmod(real, 0o640)
    link.symlink_to(real)
    tab.meta = {'second': 1}
    tab.save(link, overwrite=True)
    assert link.is_symlink()
    assert opacity.OpacityTable.load(real).meta['second'] == 1
    assert stat.S_IMODE(os.stat(real).st_mode) == 0o640
    os.chmod(real, 0o440)
    with pytest.raises(PermissionError, match='read-only'):
        tab.save(real, overwrite=True)
    # A file that appears between the existence check and the rename.
    fresh = tmp_path / ('fresh' + name)
    monkeypatch.setattr(table_module, '_check_output_path',
                        lambda path, overwrite: fresh.write_bytes(b'theirs'))
    with pytest.raises(FileExistsError):
        tab.save(fresh)
    assert fresh.read_bytes() == b'theirs'
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [name, 'real' + name, 'fresh' + name])


def test_opacity_table_accepts_list_log10_kappa(tmp_path):
    """A list log10_kappa passed the checks, then save and subset failed."""
    tab = r11._line_table(nw=5)
    listed = opacity.OpacityTable(tab.temperatures, tab.pressures,
                                  tab.lambdas, tab.log10_kappa.tolist())
    listed.save(tmp_path / 't.npz')
    np.testing.assert_array_equal(listed.subset(stride=2).log10_kappa,
                                  tab.subset(stride=2).log10_kappa)


def test_emission_doppler_edge_holds_a_shift_of_v_max():
    """The emission edge trim took ln(1 + v_max / c), the redshift's: a
    lookup at lambda (1 - v_max / c) from the first kept pixel fell off the
    table (4 pixels short at R = 1e5 and 2000 km/s)."""
    dln, v_max = 1e-5, 2000e3
    lam = 1e-6 * np.exp(dln * np.arange(3000))
    table = types.SimpleNamespace(lambdas=lam)
    lo, hi = emission._doppler_edge(table, np.array([v_max]), np.zeros(1),
                                    r11.R0, 1.0, True, True, False)
    assert lam[lo] * (1 - v_max / r11.C) >= lam[0]
    assert lam[-1 - hi] * (1 + v_max / r11.C) <= lam[-1]
