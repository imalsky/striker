"""Tests for the round-3 fixes outside striker.rt (REDTEAM_ROUND3.md)."""
import logging
import os
import pickle
import subprocess
import sys

import jax
import numpy as np
import pytest

import striker
from striker import results
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds
from striker.opacity import chimera
from striker.opacity import table
from striker.plotting import limb_plots
from striker.utils import interp
from striker.utils import log
from striker.utils import spectral

R_PLANET = 7e7


def _table_rows(lat_dt=0.0, lon_dt=300.0):
    """A long-format T-P table on a 5 x 8 grid with 20 levels."""
    lat = np.linspace(-60.0, 60.0, 5)
    lon = np.arange(0.0, 360.0, 45.0)
    p_bar = np.logspace(-6, 1, 20)
    la, lo, p = np.meshgrid(lat, lon, p_bar, indexing='ij')
    T = (1200.0 + lon_dt * np.cos(np.radians(lo)) +
         lat_dt * np.cos(2 * np.radians(la)))
    return dict(lat=la.ravel(), lon=lo.ravel(), p_bar=p.ravel(), T=T.ravel())


# ------------------------------------------------------------- B4: stand-ins
def test_short_module_names_are_the_full_modules():
    """Checks striker.gcm etc. are the same objects as their full modules."""
    # pylint: disable=import-outside-toplevel
    import striker.gcm
    import striker.log
    import striker.constants
    import striker.clouds
    import striker.rm_clouds
    assert striker.gcm is gcm
    assert striker.clouds is clouds
    assert striker.rm_clouds is rm_clouds
    assert striker.log is log
    assert sys.modules['striker.gcm'] is gcm
    assert gcm.Atmosphere.__module__ == 'striker.atmosphere.gcm'


def test_importing_the_atmosphere_does_not_load_the_rt_code():
    """Checks the atmosphere and opacity layers don't import striker.rt."""
    code = (
        'import sys; import striker.atmosphere.gcm, striker.results, '
        'striker.opacity; '
        "print(sorted(m for m in sys.modules if m.startswith('striker.rt')))")
    env = dict(os.environ, JAX_PLATFORMS='cpu', STRIKER_COMPILATION_CACHE='0')
    out = subprocess.run([sys.executable, '-c', code],
                         capture_output=True,
                         text=True,
                         check=True,
                         env=env,
                         cwd=os.path.join(os.path.dirname(__file__), '..'))
    assert out.stdout.strip() == '[]'


# -------------------------------------------------------- A4: the JAX cache
@pytest.mark.parametrize('value', ['0', 'false', 'OFF', 'no'])
def test_cache_opt_out_values(monkeypatch, value):
    """Checks every off value leaves the cache alone."""
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', value)
    striker._cache_at_import()  # pylint: disable=protected-access
    assert not calls


def test_cache_respects_a_directory_the_user_set(monkeypatch):
    """Checks striker doesn't replace a cache directory set before import."""
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', '1')
    before = jax.config.jax_compilation_cache_dir
    jax.config.update('jax_compilation_cache_dir', '/tmp/users_own_cache')
    try:
        striker._cache_at_import()  # pylint: disable=protected-access
    finally:
        jax.config.update('jax_compilation_cache_dir', before)
    assert not calls
    if before is None:
        striker._cache_at_import()  # pylint: disable=protected-access
        assert len(calls) == 1


# ------------------------------------------------------------- A3: logging
def test_level_names_work_without_python_311_api(monkeypatch):
    """Checks set_level parses names without logging.getLevelNamesMapping."""
    monkeypatch.delattr(logging, 'getLevelNamesMapping', raising=False)
    previous = striker.set_log_level('warning')
    try:
        assert log.get_logger('striker').level == logging.WARNING
        with pytest.raises(ValueError, match='unknown log level'):
            striker.set_log_level('LOUD')
    finally:
        striker.set_log_level(previous)


# ------------------------------------------------------- A1: grid matching
def test_wavelength_grids_must_match_to_a_small_fraction_of_a_pixel():
    """Checks a 0.5% (many-pixel) shift no longer counts as the same grid."""
    lam = np.geomspace(1e-6, 2e-6, 1000)
    # pylint: disable=protected-access
    assert table._same_wavelengths(lam, lam.copy())
    assert not table._same_wavelengths(lam, lam * 1.005)
    assert not table._same_wavelengths(lam, lam[:-1])
    assert not table._same_values(np.array([100.0, 200.0]),
                                  np.array([100.0, 200.1]))


# ------------------------------------------------------ A2: hydrostatics
def test_rebuild_records_the_gas_constant_it_used(caplog):
    """Checks an R override is used, recorded, and not blamed on the user."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, gravity=10.0)
    r_gas = atm.meta['gas_constant']
    with caplog.at_level(logging.WARNING, logger='striker'):
        hot = atm.with_temperature(atm.temperature, gas_constant=2 * r_gas)
    assert hot.meta['gas_constant'] == 2 * r_gas
    assert hot.meta['gravity'] == 10.0
    assert 'hydrostatic' not in caplog.text and 'R / g' not in caplog.text
    # Twice the scale height: about twice as tall.
    assert hot.z[0] / atm.z[0] == pytest.approx(2.0, rel=0.05)
    # ... and the next rebuild keeps it.
    again = hot.with_temperature(hot.temperature)
    assert again.z[0] == pytest.approx(hot.z[0], rel=1e-9)


def test_rebuild_keeps_inverse_square_gravity_for_a_mass_atmosphere():
    """Checks a mass= atmosphere is rebuilt with g = GM / r^2, not median g."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, mass=1e27)
    same = atm.with_temperature(atm.temperature)
    assert 'gravity' not in same.meta and same.meta['mass'] == 1e27
    # The same temperatures give back the same altitude grid.
    assert same.z[0] == pytest.approx(atm.z[0], rel=1e-6)


def test_rebuild_refuses_half_known_scale_heights():
    """Checks a gas constant with no gravity (or the reverse) raises."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, gravity=10.0)
    atm.meta.pop('gravity')
    with pytest.raises(ValueError, match='gravity='):
        atm.with_temperature(atm.temperature)
    atm.meta.pop('gas_constant')
    # Neither known: measured from the columns, as before.
    assert atm.with_temperature(atm.temperature).z[0] == pytest.approx(atm.z[0],
                                                                       rel=1e-3)


def test_rebuild_drops_cloud_species_from_meta():
    """Checks the dropped clouds don't linger in meta."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, gravity=10.0)
    atm.meta['cloud_species'] = ['KCl']
    assert 'cloud_species' not in atm.with_temperature(atm.temperature).meta


# ------------------------------------------------- A5: whitespace headers
def test_whitespace_table_with_units_in_the_header(tmp_path):
    """Checks 'P (bar)' and 'T [K]' headers parse in a whitespace table."""
    rows = _table_rows()
    path = tmp_path / 'tp.txt'
    with open(path, 'w', encoding='utf-8') as f:
        f.write('lat lon P (bar) T [K]\n')
        for la, lo, p, t in zip(rows['lat'], rows['lon'], rows['p_bar'],
                                rows['T']):
            f.write(f'{la} {lo} {p} {t}\n')
    atm = gcm.read_tp_table(path, R_PLANET, gravity=10.0)
    ref = gcm.read_tp_table(rows, R_PLANET, gravity=10.0)
    np.testing.assert_allclose(atm.pressure, ref.pressure, rtol=1e-12)


# ------------------------------------------------------------ A6, A9: clouds
@pytest.mark.parametrize('kw, match', [
    (dict(reference_um=0.0), 'reference_um'),
    (dict(cross_section=float('nan')), 'cross_section'),
    (dict(cross_section=-1e-30), 'cross_section'),
    (dict(gamma=float('inf')), 'gamma'),
    (dict(p_min_bar=-1.0), 'p_min_bar'),
])
def test_power_law_haze_rejects_bad_inputs(kw, match):
    """Checks inputs that would silently void the haze raise up front."""
    args = dict(cross_section=1e-31)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        clouds.power_law_haze(**args)


def test_parametric_clouds_pickle():
    """Checks gray decks and hazes survive pickling (multiprocessing)."""
    T = np.full((2, 3, 4), 1000.0)
    P = np.broadcast_to(np.logspace(1, 6, 4), T.shape)
    w = np.linspace(0.5, 5.0, 7)
    for cloud in (clouds.gray_deck(1e-2, kappa=1e-3),
                  clouds.power_law_haze(1e-31, p_min_bar=1e-4, p_max_bar=1.0)):
        copy = pickle.loads(pickle.dumps(cloud))
        np.testing.assert_array_equal(copy.field_on(T, P), cloud.field_on(T, P))
        np.testing.assert_array_equal(copy.spectrum_on(w), cloud.spectrum_on(w))


def test_binned_cloud_needs_ascending_table_wavelengths():
    """Checks a descending table wavelength grid raises, not garbage."""
    cloud = clouds.BinnedCloud(np.zeros((1, 1, 2)), np.zeros((1, 1, 2), int),
                               np.ones((1, 3)), np.zeros((1, 3)),
                               np.zeros((1, 3)), np.array([3.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match='ascending'):
        cloud.tables_on(np.array([1.5]))


# ------------------------------------------- A7, A8: copies and equality
def test_result_classes_compare_by_identity_and_hash():
    """Checks == doesn't raise on numpy fields, and objects are hashable."""
    a = results.Spectrum(np.arange(3.0), np.arange(3.0))
    b = results.Spectrum(np.arange(3.0), np.arange(3.0))
    assert a == a and a != b  # pylint: disable=comparison-with-itself
    assert len({a, b}) == 2
    deck = clouds.gray_deck(1e-2)
    assert deck in [deck]


# ------------------------------------------------------------- A10, A11
def test_limb_velocities_need_r_bottom():
    """Checks a missing planet radius gives a clear error."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, gravity=10.0)
    atm.meta['r_bottom'] = None
    with pytest.raises(ValueError, match='r_bottom'):
        limb_plots.limb_velocities(atm, rotation=False)


def test_phase_curve_band_takes_t_star():
    """Checks band works without meta['t_star'] when given t_star=."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.linspace(1.0, 2.0, 5),
                            np.ones((2, 5)), np.ones((2, 5)), np.ones((2, 5)))
    with pytest.raises(ValueError, match='t_star'):
        pc.band(1.0, 2.0)
    np.testing.assert_allclose(pc.band(1.0, 2.0, t_star=5000.0), 1.0)
    assert pc.spectra is pc.spectra  # built once


# -------------------------------------------------------------- A12: save
def test_opacity_table_save_checks_suffix_and_overwrite(tmp_path):
    """Checks save refuses odd suffixes and existing files by default."""
    tab = table.OpacityTable(np.array([500.0, 1000.0]), np.array([1.0, 1e5]),
                             np.array([1e-6, 2e-6]), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match='npz'):
        tab.save(tmp_path / 'table.dat')
    tab.save(tmp_path / 'table.npz')
    with pytest.raises(FileExistsError):
        tab.save(tmp_path / 'table.npz')
    tab.save(tmp_path / 'table.npz', overwrite=True)


# ------------------------------------------------------- A13: fort.7
def test_fort7_reads_several_entries_per_line(tmp_path):
    """Checks `GA=6.03, GASCON=3523.` keeps both, and lists continue."""
    path = tmp_path / 'fort.7'
    path.write_text('&INPPL\n GA=6.03, GASCON=3523.  ! comment\n'
                    ' MOLEF = 1., 2*0.5,\n   3.\n T0 = 65*1700.\n /\n')
    p7 = gcm.read_fort7(path)
    assert p7['GA'] == 6.03 and p7['GASCON'] == 3523.0
    assert p7['T0'] == 1700.0
    assert gcm.read_fort7_list(path, 'molef') == [1.0, 0.5, 0.5, 3.0]


# ---------------------------------------------- A14: convolve_to_resolution
@pytest.mark.parametrize('resolution', [0, -100, float('nan')])
def test_convolve_rejects_bad_resolution(resolution):
    """Checks R <= 0 or NaN raises instead of passing the input through."""
    wl = np.geomspace(1.0, 2.0, 50)
    with pytest.raises(ValueError, match='resolution'):
        spectral.convolve_to_resolution(wl, np.ones(50), resolution)


def test_convolve_returns_a_new_float_array():
    """Checks the narrow-profile shortcut copies (and floats) the input."""
    wl = np.geomspace(1.0, 2.0, 50)
    spec = np.arange(50)
    out = spectral.convolve_to_resolution(wl, spec, 1e9)
    assert out is not spec and out.dtype == float


# ------------------------------------------------- P7: substellar heuristic
def test_check_substellar_quiet_without_east_west_contrast(caplog):
    """Checks a latitude-only temperature field has nothing to locate."""
    atm = gcm.read_tp_table(_table_rows(lat_dt=300.0, lon_dt=0.0),
                            R_PLANET,
                            gravity=10.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert gcm.check_substellar(atm) is None
    assert 'substellar' not in caplog.text


# ---------------------------------------- B1, B2: shared interpolation
def test_interp_columns_matches_np_interp():
    """Checks the vectorised interpolation equals np.interp to rounding."""
    rng = np.random.default_rng(1)
    x = np.sort(rng.normal(size=(4, 5, 9)), -1)
    y = rng.normal(size=x.shape)
    xq = np.concatenate([np.linspace(-3, 3, 31), x[0, 0, [0, 4, 8]]])
    for kw in (dict(), dict(left=0.0, right=0.0)):
        got, = interp.interp_columns(x, xq, y, **kw)
        ref = np.array(
            [[np.interp(xq, x[i, j], y[i, j], **kw)
              for j in range(5)]
             for i in range(4)])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-15)


def test_bracket_clamped_holds_at_the_edges():
    """Checks bracket_clamped clamps (unlike opacity.lookup.bracket)."""
    index, weight = interp.bracket_clamped([1.0, 2.0, 4.0], [0.0, 3.0, 9.0])
    np.testing.assert_array_equal(index, [0, 1, 1])
    np.testing.assert_allclose(weight, [0.0, 0.5, 1.0])


# --------------------------------------------- B8: renamed pressure names
def test_old_pressure_keyword_still_works_with_a_warning(caplog):
    """Checks regrid's p_bottom= still works, and says it was renamed."""
    z = np.linspace(2e5, 0.0, 12)[None, None, :]
    P = 1e5 * np.exp(-z / 3e4) * 10
    T = np.full(z.shape, 1000.0)
    args = (z, P, T, np.zeros(z.shape), np.zeros(z.shape), 8)
    kw = dict(gas_constant=3500.0, gravity=10.0)
    new, _ = gcm.regrid_uniform_altitude(*args, p_bottom_pa=1e5, **kw)
    with caplog.at_level(logging.WARNING, logger='striker'):
        old, _ = gcm.regrid_uniform_altitude(*args, p_bottom=1e5, **kw)
    assert 'p_bottom_pa' in caplog.text
    np.testing.assert_array_equal(old[1], new[1])
    with pytest.raises(TypeError):
        gcm.regrid_uniform_altitude(*args, p_bottom=1e5, p_bottom_pa=1e5, **kw)


# ----------------------------------------------- B11: species order
def test_chem_species_in_file_order(tmp_path):
    """Checks a chemistry table's species keep the file's column order."""
    pytest.importorskip('pandas')
    path = tmp_path / 'chem.dat'
    lines = ['T(k) #P(bar) mu H2O CO CH4 H2']
    for t in (500.0, 1000.0):
        for p in (1.0, 10.0):
            lines.append(f'{t} {p} 2.3 1e-4 1e-5 1e-6 0.8')
    path.write_text('\n'.join(lines) + '\n')
    chem = chimera.Chem(str(path))
    assert list(chem.abundance) == ['H2O', 'CO', 'CH4', 'H2']
