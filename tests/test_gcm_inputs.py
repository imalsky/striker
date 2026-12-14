"""Tests of the GCM readers and of rebuilding an atmosphere on new levels."""
import logging

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.plotting import limb_plots
from striker.utils import log

import analytic_3d
import test_input_checks_gcm as tic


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


def test_limb_velocities_need_r_bottom():
    """Checks a missing planet radius gives a clear error."""
    atm = gcm.read_tp_table(_table_rows(), R_PLANET, gravity=10.0)
    atm.meta['r_bottom'] = None
    with pytest.raises(ValueError, match='r_bottom'):
        limb_plots.limb_velocities(atm, rotation=False)


def test_fort7_reads_several_entries_per_line(tmp_path):
    """Checks `GA=6.03, GASCON=3523.` keeps both, and lists continue."""
    path = tmp_path / 'fort.7'
    path.write_text('&INPPL\n GA=6.03, GASCON=3523.  ! comment\n'
                    ' MOLEF = 1., 2*0.5,\n   3.\n T0 = 65*1700.\n /\n')
    p7 = gcm.read_fort7(path)
    assert p7['GA'] == 6.03 and p7['GASCON'] == 3523.0
    assert p7['T0'] == 1700.0
    assert gcm.read_fort7_list(path, 'molef') == [1.0, 0.5, 0.5, 3.0]


def test_check_substellar_quiet_without_east_west_contrast(caplog):
    """Checks a latitude-only temperature field has nothing to locate."""
    atm = gcm.read_tp_table(_table_rows(lat_dt=300.0, lon_dt=0.0),
                            R_PLANET,
                            gravity=10.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert gcm.check_substellar(atm) is None
    assert 'substellar' not in caplog.text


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


def _messages(caplog, level=logging.WARNING):
    return '\n'.join(
        r.getMessage() for r in caplog.records if r.levelno >= level)


def test_read_rm_reads_p0(tmp_path, caplog):
    """Checks every pressure scales with fort.7's P0 (surfp_bar=None)."""
    a = tic._read_rm(tic._rm_run(tmp_path / 'a', P0='1.0e7'))
    with caplog.at_level(logging.WARNING, logger='striker'):
        b = tic._read_rm(tic._rm_run(tmp_path / 'b', P0='1.0e8'))
    assert 'P0' not in _messages(caplog)
    assert a.meta['surfp_bar'] == 100.0 and b.meta['surfp_bar'] == 1000.0
    # sigma levels x P0: the top level (the highest column's top, at
    # sigma_0 P0) scales with P0.
    np.testing.assert_allclose(b.pressure.min() / a.pressure.min(),
                               10.0,
                               rtol=1e-9)


def test_read_rm_warns_on_a_surfp_bar_that_disagrees(tmp_path, caplog):
    """Checks a surfp_bar unlike fort.7's P0 is used, with a warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tic._read_rm(tic._rm_run(tmp_path / 'run', P0='1.0e8'),
                           surfp_bar=100.0)
    assert 'P0 = 1e+08 Pa' in _messages(caplog)
    assert atm.meta['surfp_bar'] == 100.0


def test_read_rm_without_p0_uses_100_bar(tmp_path, caplog):
    """Checks a fort.7 without P0 falls back to 100 bar, with a warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tic._read_rm(tic._rm_run(tmp_path / 'run', P0=None))
    assert 'has no P0' in _messages(caplog)
    assert atm.meta['surfp_bar'] == 100.0


def test_read_rm_matching_surfp_bar_is_quiet(tmp_path, caplog):
    """Checks passing the same value as P0 gives no P0 warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read_rm(tic._rm_run(tmp_path / 'run'), surfp_bar=100.0)
    assert 'P0' not in _messages(caplog)


def test_read_tp_table_mass_is_quiet_about_gravity(caplog):
    """Checks mass= (g = GM / r^2) gives no constant-gravity warning."""
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read(tic._table(), gravity=None, mass=4e26)
    assert 'constant gravity' not in _messages(caplog)


def test_extend_top_floors_cold_columns():
    """Checks a column whose extension would underflow P stays valid."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.pressure = atm.pressure * 1e-280  # tops near 1e-290 Pa
    ext = atm.extend_top(40.0)  # validate() inside: P > 0, increasing
    assert np.all(ext.pressure > 0)
    assert np.all(np.diff(ext.pressure, axis=-1) > 0)


def test_latitude_band_warns(caplog):
    """Checks a grid within 40 deg of the equator is flagged."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    atm.lat = np.array([-35.0, -12.0, 12.0, 35.0])
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    assert 'stretch the outermost rows to the poles' in _messages(caplog)


def test_radian_longitudes_get_a_radians_hint(caplog):
    """Checks longitudes in radians get the radians hint, not 'gap'."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    atm.lon = np.radians(atm.lon)
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    text = _messages(caplog)
    assert 'in radians' in text and 'gap' not in text


def test_rebuild_keeps_callable_clouds_and_copies_axes():
    """Checks gray_deck / haze survive a rebuild; lat / lon not shared."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.meta = dict(atm.meta,
                    gas_constant=analytic_3d.R_GAS,
                    gravity=analytic_3d.GRAVITY)
    deck = clouds.gray_deck(0.1)
    haze = clouds.power_law_haze(1e-31)
    atm.clouds = [deck, haze]
    hot = atm.with_temperature(lambda t: t + 100.0)
    assert hot.clouds == [deck, haze]
    assert not np.shares_memory(hot.lat, atm.lat)
    assert not np.shares_memory(hot.lon, atm.lon)
    ext = atm.extend_top(2.0)
    assert not np.shares_memory(ext.lat, atm.lat)


def test_rebuild_rejects_zero_levels():
    """Checks n_levels=0 is an error, not the default."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    with pytest.raises(ValueError, match='n_levels'):
        gcm.rebuild_hydrostatic(atm, atm.temperature, n_levels=0)


def test_rebuild_drops_stale_meta():
    """Checks extend_top's level count and surface_gravity are dropped."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.meta = dict(atm.meta,
                    gas_constant=analytic_3d.R_GAS,
                    gravity=analytic_3d.GRAVITY,
                    surface_gravity=99.0)
    ext = atm.extend_top(2.0)
    hot = ext.with_temperature(lambda t: t + 100.0)
    assert 'n_levels' not in hot.meta['extend_top']
    assert hot.meta['extend_top']['kind'] == 'isothermal'
    assert 'surface_gravity' not in hot.meta


@pytest.fixture
def _fresh_warnings():
    log.reset_once()
    yield
    log.reset_once()


def _radius_at(atm, p_pa):
    """(nlat, nlon) radius [m] of the p_pa isobar (ln P linear in z)."""
    r = atm.meta['r_bottom'] + np.asarray(atm.z, float)
    lnp = np.log(np.asarray(atm.pressure, float))
    out = np.empty(lnp.shape[:2])
    for i in range(lnp.shape[0]):
        for j in range(lnp.shape[1]):
            out[i, j] = np.interp(np.log(p_pa), lnp[i, j], r)
    return out


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize('vary_gravity', [False, True])
@pytest.mark.parametrize('dT', [300.0, -200.0])
def test_rebuild_matches_a_reread_gcm(tmp_path, vary_gravity, dT):
    """with_temperature(T + dT) puts the isobars where re-reading a GCM run
    with T + dT does (a grid bottom that stayed put put the tutorial's
    transit depths 240-470 ppm off)."""
    T = tic._rm_temperature()
    kw = dict(vary_gravity=vary_gravity, n_levels=40)
    base = tic._read_rm(tic._rm_run(tmp_path / 'a', T=T), **kw)
    again = tic._read_rm(tic._rm_run(tmp_path / 'b', T=T + dT), **kw)
    rebuilt = base.with_temperature(lambda t: t + dT)
    # Within the native levels (2 Pa - 45 bar on the fake run).
    for p in (1e1, 1e2, 1e4, 1e5):
        dr = _radius_at(rebuilt, p) - _radius_at(again, p)
        shift = _radius_at(again, p) - _radius_at(base, p)
        # What is left is the regrid's interpolation (0.1% at 40 levels,
        # 1% at 12), not the anchor.
        assert np.abs(dr).max() < 0.004 * np.abs(shift).min()


@pytest.mark.usefixtures('_fresh_warnings')
def test_rebuild_does_not_depend_on_the_grid_bottom(tmp_path):
    """The rebuilt depths do not move between p_bottom_bar 10 and 1 (a
    rebuild tied to the grid bottom moved them +232 / -150 ppm)."""
    run = tic._rm_run(tmp_path / 'a')
    deep = tic._read_rm(run, p_bottom_bar=10.0).with_temperature(
        lambda t: t + 300.0)
    shallow = tic._read_rm(run, p_bottom_bar=1.0).with_temperature(
        lambda t: t + 300.0)
    for p in (1e-1, 1e2, 1e4):
        dr = _radius_at(deep, p) - _radius_at(shallow, p)
        assert np.abs(dr).max() < 2e-3 * (deep.z[0] - deep.z[-1])


@pytest.mark.usefixtures('_fresh_warnings')
def test_rebuild_with_an_unchanged_temperature_is_nearly_the_same(tmp_path):
    atm = tic._read_rm(tic._rm_run(tmp_path / 'a'))
    same = atm.with_temperature(atm.temperature)
    assert same.meta['r_bottom'] == pytest.approx(atm.meta['r_bottom'],
                                                  abs=2e-4 * atm.z[0])
    for p in (1e-1, 1e2, 1e4):
        dr = _radius_at(same, p) - _radius_at(atm, p)
        assert np.abs(dr).max() < 2e-3 * atm.z[0]


@pytest.mark.usefixtures('_fresh_warnings')
def test_read_rm_keeps_the_anchor_and_deep_levels(tmp_path):
    atm = tic._read_rm(tic._rm_run(tmp_path / 'a'))
    assert atm.meta['p_ref_bar'] == pytest.approx(100.0)
    assert atm.meta['r_ref'] == pytest.approx(6.483e7)
    assert atm.meta['anchor_gcm_surface'] is True
    deep = atm.meta['deep_columns']
    # The levels below the grid's 10-bar bottom, plus the one above it.
    assert np.all(np.diff(deep['pressure']) > 0)
    assert deep['pressure'][1] > 1e6 >= deep['pressure'][0]
    assert deep['temperature'].shape[:2] == atm.shape[:2]
    assert deep['surface_temperature'] == 1500.0
    # Chained rebuilds carry the deep levels' new temperatures.
    hot = atm.with_temperature(lambda t: t + 100.0)
    np.testing.assert_allclose(hot.meta['deep_columns']['temperature'],
                               deep['temperature'] + 100.0)
    hotter = hot.with_temperature(lambda t: t + 100.0)
    both = atm.with_temperature(lambda t: t + 200.0)
    np.testing.assert_allclose(_radius_at(hotter, 1e2),
                               _radius_at(both, 1e2),
                               rtol=0,
                               atol=2e-3 * both.z[0])


@pytest.mark.usefixtures('_fresh_warnings')
def test_an_array_temperature_shifts_the_deep_levels_by_the_bottom_change(
        tmp_path):
    atm = tic._read_rm(tic._rm_run(tmp_path / 'a'))
    hot = atm.with_temperature(atm.temperature + 300.0)
    np.testing.assert_allclose(
        hot.meta['deep_columns']['temperature'],
        atm.meta['deep_columns']['temperature'] + 300.0)
    by_function = atm.with_temperature(lambda t: t + 300.0)
    np.testing.assert_allclose(hot.meta['r_bottom'],
                               by_function.meta['r_bottom'])


@pytest.mark.usefixtures('_fresh_warnings')
def test_explicit_reference_pressure_and_radius(tmp_path):
    """r(p_ref) = r_ref for every column; r_ref defaults to the mean
    radius of p_ref."""
    atm = tic._read_rm(tic._rm_run(tmp_path / 'a'))
    out = atm.with_temperature(lambda t: t + 100.0,
                               p_ref_bar=1e-1,
                               r_ref=7.0e7)
    # Exact on the columns; the regrid's interpolation moves it slightly.
    np.testing.assert_allclose(_radius_at(out, 1e4),
                               7.0e7,
                               rtol=0,
                               atol=2e-3 * out.z[0])
    assert out.meta['p_ref_bar'] == 0.1 and out.meta['r_ref'] == 7.0e7
    same = atm.with_temperature(atm.temperature, p_ref_bar=1e-1)
    assert same.meta['r_ref'] == pytest.approx(
        np.mean(_radius_at(atm, 1e4)), rel=1e-4)
    with pytest.raises(ValueError, match='r_ref'):
        atm.with_temperature(atm.temperature, r_ref=-1.0)
    with pytest.raises(ValueError, match='p_ref_bar'):
        atm.with_temperature(atm.temperature, p_ref_bar=0.0)


@pytest.mark.usefixtures('_fresh_warnings')
def test_table_anchor_is_its_reference_pressure():
    """A table anchored below the grid's bottom: the table's deeper levels
    respond to the new temperature too."""
    kw = dict(p_ref_bar=100.0, p_bottom_bar=10.0)
    atm = tic._read(tic._table(), **kw)
    assert atm.meta['p_ref_bar'] == 100.0
    assert atm.meta['r_ref'] == tic._PLANET['r_planet']
    assert atm.meta['deep_columns']['pressure'][..., -1].min() == 1e7
    hot = atm.with_temperature(lambda t: t + 300.0)
    # Re-reading the table with T + 300 puts the isobars at the same radii.
    table = tic._table()
    reread = tic._read(dict(table, T=table['T'] + 300.0), **kw)
    for p in (1e0, 1e3, 1e5, 1e6):
        dr = _radius_at(hot, p) - _radius_at(reread, p)
        assert np.abs(dr).max() < 2e-3 * reread.z[0]


@pytest.mark.usefixtures('_fresh_warnings')
def test_a_reference_below_the_data_is_isothermal_with_a_note(caplog):
    atm = tic._read(tic._table())
    with caplog.at_level(logging.INFO, logger='striker'):
        deep = atm.with_temperature(atm.temperature, p_ref_bar=1e3)
    assert any('isothermal' in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='striker'):
        atm.with_temperature(atm.temperature, p_ref_bar=1e3, verbose=False)
    assert not caplog.records
    # Isothermal below the deepest level: the radius of p_ref is r_ref.
    assert np.isfinite(deep.meta['r_bottom'])


@pytest.mark.usefixtures('_fresh_warnings')
def test_hand_built_atmosphere_keeps_its_bottom(tmp_path):
    """No anchor in meta: each column's bottom cell stays at r_bottom (the
    old behaviour)."""
    atm = tic._read_rm(tic._rm_run(tmp_path / 'a'))
    meta = {
        k: v for k, v in atm.meta.items()
        if k not in ('p_ref_bar', 'r_ref', 'anchor_gcm_surface',
                     'deep_columns')
    }
    import dataclasses
    bare = dataclasses.replace(atm, meta=meta)
    hot = bare.with_temperature(lambda t: t + 300.0)
    assert hot.meta['r_bottom'] == pytest.approx(atm.meta['r_bottom'])
    assert 'p_ref_bar' not in hot.meta


def _fort26(run, edit):
    path = run / 'fort.26'
    path.write_text(edit(path.read_text(encoding='utf-8')), encoding='utf-8')


@pytest.mark.usefixtures('_fresh_warnings')
def test_short_header_is_rejected(tmp_path):
    run = tic._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('   10\n', '    8\n', 1))
    with pytest.raises(ValueError, match='more numbers follow'):
        tic._read_rm(run)


@pytest.mark.usefixtures('_fresh_warnings')
def test_level_lists_of_fort7_are_cross_checked(tmp_path, caplog):
    run = tic._rm_run(tmp_path / 'a', T0='12*1700.')
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read_rm(run)
    assert any("T0 lists 12" in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures('_fresh_warnings')
def test_fortran_exponents_and_overflow_fields(tmp_path):
    run = tic._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('e+01', 'D+01'))
    plain = tic._read_rm(tic._rm_run(tmp_path / 'b'))
    np.testing.assert_allclose(tic._read_rm(run).vel_ew, plain.vel_ew)
    bad = tic._rm_run(tmp_path / 'c')
    _fort26(bad, lambda t: t.replace('1.0e+01', '*******', 1))
    with pytest.raises(ValueError, match='Fortran overflow'):
        tic._read_rm(bad)


@pytest.mark.usefixtures('_fresh_warnings')
def test_nan_and_bad_header_messages(tmp_path):
    run = tic._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('-5.0e+00', 'nan', 1))
    with pytest.raises(ValueError, match='non-finite'):
        tic._read_rm(run)
    extra = tic._rm_run(tmp_path / 'b')
    _fort26(extra, lambda t: '   2' + t)
    with pytest.raises(ValueError, match='three integers'):
        tic._read_rm(extra)


@pytest.mark.usefixtures('_fresh_warnings')
def test_fort7_lists_last_wins_and_indexed(tmp_path):
    path = tmp_path / 'fort.7'
    path.write_text(' &INPPL\n MOLEF = 1.0, 2.0, 3.0,\n'
                    ' MOLEF = 13*0.0,\n'
                    ' X(1) = 1.5, X(3) = 2.5,\n'
                    ' Y = 1.0, 2.0, Y(2) = 7.0,\n /\n',
                    encoding='utf-8')
    assert gcm.read_fort7_list(path, 'MOLEF') == [0.0] * 13
    assert gcm.read_fort7_list(path, 'X') == [1.5, 0.0, 2.5]
    assert gcm.read_fort7_list(path, 'Y') == [1.0, 7.0]


@pytest.mark.usefixtures('_fresh_warnings')
def test_missing_tgr_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tic._read_rm(tic._rm_run(tmp_path / 'a', TGR=None))
    assert any('no TGR' in r.getMessage() for r in caplog.records)
    assert atm.meta['t_ground'] == 1500.0


@pytest.mark.usefixtures('_fresh_warnings')
def test_dp_in_percent_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read_rm(tic._rm_run(tmp_path / 'a', dp=0.15))
    # Match the dp check's own text: the run path (pytest's tmp_path holds
    # 'percent') appears in other warnings.
    assert any('|dp| reaches' in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize('kw, match', [(dict(n_levels=0), 'n_levels'),
                                       (dict(n_levels=2.5), 'n_levels'),
                                       (dict(n_levels=True), 'n_levels'),
                                       (dict(clouds='yes'), 'clouds')])
def test_read_rm_arguments(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        tic._read_rm(tic._rm_run(tmp_path / 'a'), **kw)


@pytest.mark.usefixtures('_fresh_warnings')
def test_read_rm_info_respects_verbose(tmp_path, caplog):
    run = tic._rm_run(tmp_path / 'a', trailer=tic._trailer(lon=180.0))
    with caplog.at_level(logging.INFO, logger='striker'):
        tic._read_rm(run, verbose=False)
    assert not [r for r in caplog.records if r.levelno == logging.INFO]
    with caplog.at_level(logging.INFO, logger='striker'):
        tic._read_rm(run)
    assert any('shifted' in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures('_fresh_warnings')
def test_commented_header_names_the_columns(tmp_path):
    table = tic._table()
    order = ['lat', 'lon', 'p_bar', 'T', 'v', 'u']
    data = np.column_stack([table[k] for k in order])
    path = tmp_path / 't.txt'
    np.savetxt(path, data, header=' '.join(order))
    atm = gcm.read_tp_table(str(path), **tic._PLANET)
    ref = tic._read(table)
    np.testing.assert_allclose(atm.vel_ew, ref.vel_ew)
    np.testing.assert_allclose(atm.vel_ns, ref.vel_ns)


@pytest.mark.usefixtures('_fresh_warnings')
def test_inline_comments_are_ignored(tmp_path):
    table = tic._table()
    order = ['lat', 'lon', 'p_bar', 'T', 'u', 'v']
    lines = ['lat lon p_bar T u v   # written by hand']
    lines += [' '.join(f'{table[k][i]:.8g}' for k in order) + ' # row'
              for i in range(table['lat'].size)]
    path = tmp_path / 't.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atm = gcm.read_tp_table(str(path), **tic._PLANET)
    np.testing.assert_allclose(atm.temperature,
                               tic._read(table).temperature,
                               rtol=1e-6)


@pytest.mark.usefixtures('_fresh_warnings')
def test_shallow_mbar_table_warns(caplog):
    table = tic._table()
    keep = table['p_bar'] >= 1e-3
    mbar = tic._rows(table, keep)
    # Kept as 1e-3 ... 100 'bar' with no unit: what an mbar table looks like.
    with caplog.at_level(logging.WARNING, logger='striker'):
        gcm.read_tp_table(mbar, **tic._PLANET)
    assert any('mbar' in r.getMessage() for r in caplog.records)


def _warnings(caplog, text):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and text in r.getMessage()]


@pytest.mark.usefixtures('_fresh_warnings')
def test_read_rm_defaults_to_no_clouds():
    import inspect
    assert inspect.signature(gcm.read_rm).parameters['clouds'].default is False


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize('comment', [
    '# GCM output: lat lon p T u v (deg, deg, bar, K, m/s, m/s)',
    '# T and P and u and v and lat and lon from run 7',
])
def test_descriptive_comment_is_not_a_header(tmp_path, comment):
    table = tic._table()
    order = ['lat', 'lon', 'p_bar', 'T', 'u', 'v']
    lines = [comment]
    lines += [' '.join(f'{table[k][i]:.8g}' for k in order)
              for i in range(table['lat'].size)]
    path = tmp_path / 't.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atm = gcm.read_tp_table(str(path), **tic._PLANET)
    np.testing.assert_allclose(atm.temperature,
                               tic._read(table).temperature,
                               rtol=1e-6)


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize('n', [40.0, True, 2.5, 1])
def test_rebuild_rejects_non_integer_levels(n):
    atm = tic._read(tic._table())
    with pytest.raises(ValueError, match='n_levels'):
        gcm.rebuild_hydrostatic(atm, atm.temperature, n_levels=n)


@pytest.mark.usefixtures('_fresh_warnings')
def test_extended_warning_is_per_run(caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        for source in ('run_a', 'run_b', 'run_a'):
            gcm._warn_constant_gravity(1e7, 6.5e7, source,
                                       'pass vary_gravity=True')
    assert len(_warnings(caplog, 'extended')) == 2
