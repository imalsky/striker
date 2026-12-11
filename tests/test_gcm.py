"""Tests for reading GCM output (gcm, rm_clouds input checks)."""
import logging
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds


def _write_fort50(path, lon, lat, dp):
    """Writes a minimal fort.50: a header line, then (lon, lat, dp) rows."""
    with open(path, 'w', encoding='utf-8') as f:
        f.write('header\n')
        for i, la in enumerate(lat):
            for j, lo in enumerate(lon):
                f.write(f'{lo:.4f} {la:.4f} {dp[i, j]:.6e}\n')


def test_read_fort50_places_points_on_the_grid(tmp_path):
    """Checks read_fort50 puts each record in its own cell."""
    lat, lon = np.array([-45.0, 45.0]), np.array([0.0, 120.0, 240.0])
    dp = np.arange(6.0).reshape(2, 3)
    _write_fort50(tmp_path / 'fort.50', lon, lat, dp)
    assert np.array_equal(gcm.read_fort50(tmp_path / 'fort.50', lat, lon), dp)


def test_read_fort50_rejects_off_grid_points(tmp_path):
    """Checks read_fort50 fails on a point that isn't on the grid."""
    lat, lon = np.array([-45.0, 45.0]), np.array([0.0, 120.0, 240.0])
    _write_fort50(tmp_path / 'fort.50', lon + np.array([0.0, 0.5, 0.0]), lat,
                  np.ones((2, 3)))
    with pytest.raises(ValueError, match='longitude 120.5'):
        gcm.read_fort50(tmp_path / 'fort.50', lat, lon)


def test_binned_clouds_needs_native_pressures_for_qext_reference():
    """Checks binned_clouds asks for p_native when given qext_reference."""
    with pytest.raises(ValueError, match='p_native'):
        rm_clouds.binned_clouds(np.zeros((1, 1, 1, 3)),
                                np.zeros((1, 1, 3)),
                                np.zeros(3),
                                np.zeros((1, 1, 3)),
                                'unused',
                                qext_reference=10)


# ------------------------------------------------- a tiny synthetic RM run
_LAT, _LON, _NLEV = np.array([-30.0, 30.0]), np.array([0.0, 120.0, 240.0]), 10


def _write_run(run_dir, fort7_extra='', drop=()):
    """Writes a 2 x 3 x 10 RM run: fort.7, fort.26 and fort.50.

    The dayside (longitude 0) is hottest, so the substellar check is quiet.

    Args:
        run_dir: Directory to write into (a pathlib.Path).
        fort7_extra: Extra fort.7 lines (e.g. a MOLEF entry).
        drop: fort.7 keys to leave out.
    """
    run_dir.mkdir(exist_ok=True)
    keys = dict(GA='6.03',
                GASCON='3523.',
                RADEA='6.483e7',
                OOM_IN='7',
                MTLX='0.1',
                AERLAYERS='3',
                TGR='1500.0')
    with open(run_dir / 'fort.7', 'w', encoding='utf-8') as f:
        f.write(' &INPPL\n')
        for k, v in keys.items():
            if k not in drop:
                f.write(f' {k} = {v},\n')
        f.write(fort7_extra + ' /\n')
    with open(run_dir / 'fort.26', 'w', encoding='utf-8') as f:
        f.write(f'{_LAT.size} {_LON.size} {_NLEV}\n')
        for la in _LAT:
            for lo in _LON:
                for k in range(_NLEV):
                    t = 600.0 + 100.0 * np.cos(np.radians(lo)) + 20.0 * k
                    f.write(f'{lo:.4f} {la:.4f} {k + 1} 10.0 -5.0\n{t:.3f}\n')
    _write_fort50(run_dir / 'fort.50', _LON, _LAT, np.zeros((2, 3)))


def _write_mie_tables(cdir, species):
    """Writes tiny Mie tables (Q_ext = 1, pi0 = 0.5, g = 0.1) for species."""
    cdir.mkdir(exist_ok=True)
    p_tab = np.logspace(-1, 8, 20)
    np.savetxt(cdir / 'pressure_array_for_cloud_scattering_data_in_pascals.txt',
               p_tab)
    np.savetxt(
        cdir / 'wavelength_array_for_cloud_scattering_data_in_microns.txt',
        np.logspace(-1, np.log10(20.0), 15))
    for s in species:
        for q, v in (('qext', 1.0), ('pi0', 0.5), ('gg', 0.1)):
            np.savetxt(cdir / f'{s}_wav_{q}.txt', np.full((20, 15), v))


def test_read_rm_without_molef_has_no_clouds(tmp_path):
    """Checks a fort.7 without MOLEF reads clear under 'auto'."""
    _write_run(tmp_path / 'run')
    atm = gcm.read_rm(tmp_path / 'run', n_levels=10, clouds='auto')
    assert not atm.clouds and atm.shape == (2, 3, 10)
    assert not os.path.isabs(atm.meta['source'])
    with pytest.raises(ValueError, match='no MOLEF'):
        gcm.read_rm(tmp_path / 'run', n_levels=10, clouds=True)


def test_read_rm_is_cloud_free_by_default(tmp_path):
    """Checks read_rm attaches no clouds unless asked (user decision)."""
    _write_run(tmp_path / 'run', ' MOLEF = 1e-7, 4e-8,\n  0.0, 0.0,\n')
    cdir = tmp_path / 'mie'
    _write_mie_tables(cdir, ['KCl', 'ZnS'])
    atm = gcm.read_rm(tmp_path / 'run', n_levels=10, cloud_data_dir=cdir)
    assert atm.clouds == []
    cloudy = gcm.read_rm(tmp_path / 'run',
                         n_levels=10,
                         cloud_data_dir=cdir,
                         clouds=True)
    assert [c.name for c in cloudy.clouds] == ['KCl', 'ZnS']


def test_read_rm_skips_species_without_tables(tmp_path, caplog):
    """Checks 'auto' warns and skips a species whose Mie tables are missing.

    clouds=True raises instead, and a missing table directory is handled
    the same way.
    """
    molef = ' MOLEF = 1e-7, 4e-8,\n  0.0, 0.0,\n'
    _write_run(tmp_path / 'run', molef)
    cdir = tmp_path / 'mie'
    _write_mie_tables(cdir, ['KCl'])
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = gcm.read_rm(tmp_path / 'run',
                          n_levels=10,
                          cloud_data_dir=cdir,
                          clouds='auto')
    assert 'ZnS' in caplog.text
    assert all(c.name == 'KCl' for c in atm.clouds)
    with pytest.raises(FileNotFoundError, match='ZnS_wav_qext'):
        gcm.read_rm(tmp_path / 'run',
                    n_levels=10,
                    cloud_data_dir=cdir,
                    clouds=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = gcm.read_rm(tmp_path / 'run',
                          n_levels=10,
                          cloud_data_dir=tmp_path / 'nowhere',
                          clouds='auto')
    assert 'KCl, ZnS' in caplog.text
    assert not atm.clouds


def test_read_rm_names_missing_fort7_keys(tmp_path):
    """Checks a missing required fort.7 value names the file and key."""
    _write_run(tmp_path / 'run', drop=('GASCON',))
    with pytest.raises(ValueError, match=r'fort\.7: no GASCON'):
        gcm.read_rm(tmp_path / 'run')


def test_read_fort7_list_continuations_and_repeats(tmp_path):
    """Checks lists over several lines, repeat counts and name escaping."""
    path = tmp_path / 'fort.7'
    path.write_text(
        ' A.B = 9,\n MOLEF = 1.0, 2d-1,  ! comment\n'
        '   3*0.5, T,\n AERLAYERS = 4\n /\n',
        encoding='utf-8')
    assert gcm.read_fort7_list(path, 'molef') == [1.0, 0.2, 0.5, 0.5, 0.5]
    assert gcm.read_fort7_list(path, 'A.B') == [9.0]
    with pytest.raises(KeyError):
        gcm.read_fort7_list(path, 'A.')  # '.' is not a regex wildcard


# --------------------------------------------------------- read_tp_table
def _tp_rows():
    """The review's table: a hot column to 10 bar, a cold one to 1 bar."""
    rows = []
    for lon, T, pmax in [(0., 2000., 10.), (180., 500., 1.)]:
        for p in np.logspace(-5, np.log10(pmax), 20):
            rows.append((0., lon, p, T))
    a = np.array(rows)
    return dict(lat=a[:, 0], lon=a[:, 1], p_bar=a[:, 2], T=a[:, 3])


def test_read_tp_table_rejects_columns_that_stop_short():
    """Checks columns are never held at constant P below their bottom."""
    src = _tp_rows()
    with pytest.raises(ValueError, match='lon 180'):
        gcm.read_tp_table(src,
                          r_planet=7e7,
                          gravity=10.,
                          p_ref_bar=1e-3,
                          n_levels=30)
    with pytest.raises(ValueError, match='p_ref_bar=5'):
        gcm.read_tp_table(src, r_planet=7e7, gravity=10., p_ref_bar=5.)
    with pytest.raises(ValueError, match='p_bottom_bar=10'):
        gcm.read_tp_table(src, r_planet=7e7, gravity=10., p_bottom_bar=10.)
    # The default (p_ref = p_bottom = 1 bar) is fine: P keeps falling.
    atm = gcm.read_tp_table(src, r_planet=7e7, gravity=10., n_levels=30)
    assert np.all(np.diff(atm.pressure, axis=-1) > 0)


def test_read_tp_table_unit_checks(tmp_path):
    """Checks friendly errors for Pa, radians, |lat| > 90, nan and empty."""
    src = _tp_rows()
    with pytest.raises(ValueError, match='in Pa'):
        gcm.read_tp_table(dict(src, p_bar=src['p_bar'] * 1e5),
                          r_planet=7e7,
                          gravity=10.)
    lon = np.repeat(np.radians([0., 120., 240.]), 20)
    three = dict(lat=np.zeros(60),
                 lon=lon,
                 p_bar=np.tile(np.logspace(-5, 1, 20), 3),
                 T=np.full(60, 1e3))
    with pytest.raises(ValueError, match='radians'):
        gcm.read_tp_table(three, r_planet=7e7, gravity=10.)
    with pytest.raises(ValueError, match=r'\[-90, 90\]'):
        gcm.read_tp_table(dict(src, lat=src['lat'] + 100),
                          r_planet=7e7,
                          gravity=10.)
    path = tmp_path / 't.csv'
    path.write_text('0,0,1e-3,1000\n0,0,nan,1000\n', encoding='utf-8')
    with pytest.raises(ValueError, match='non-finite'):
        gcm.read_tp_table(path, r_planet=7e7, gravity=10.)
    (tmp_path / 'e.csv').write_text('# nothing\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no data'):
        gcm.read_tp_table(tmp_path / 'e.csv', r_planet=7e7, gravity=10.)


# ------------------------------------------- hydrostatics on JAX arrays
def test_hydrostatic_cores_agree_on_jax_and_numpy_input():
    """Checks hydrostatic_columns and columns_on_levels give the same numbers
    on JAX arrays (eager and under jit) as on NumPy arrays, and that an
    unbound column raises unless inv_radius_floor caps it."""
    mass, r_ref, gas = 1.7e27, 8.6e7, 3500.0
    p = np.logspace(-6, 1, 30) * 1e5
    t = 1200.0 + 300.0 * np.linspace(0.0, 1.0, 30) * np.ones((2, 3, 30))
    z, _ = gcm.hydrostatic_columns(t, p, gas, mass=mass, r_ref=r_ref)
    zq = np.linspace(float(z.max()) * 1.2, 0.0, 17)
    args = (np.log(np.broadcast_to(p, t.shape)), zq, t, 20.0 * t)
    kw = dict(gas_constant=gas, mass=mass, r_ref=r_ref)
    want = gcm.columns_on_levels(z, *args, **kw)
    z_jax, _ = gcm.hydrostatic_columns(jnp.asarray(t), jnp.asarray(p), gas,
                                       mass=mass, r_ref=r_ref)
    np.testing.assert_allclose(np.asarray(z_jax), z, rtol=1e-12)
    got = gcm.columns_on_levels(jnp.asarray(z), *map(jnp.asarray, args), **kw)
    traced = jax.jit(lambda m, *a: gcm.columns_on_levels(
        *a, gas_constant=gas, mass=m, r_ref=r_ref))(mass, jnp.asarray(z),
                                                    *map(jnp.asarray, args))
    for a, b, c in zip(want, got, traced):
        np.testing.assert_allclose(np.asarray(b), a, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(c), a, rtol=1e-12)
    hot = np.full(t.shape, 1e9)
    with pytest.raises(ValueError, match='not bound'):
        gcm.hydrostatic_columns(hot, p, gas, mass=mass, r_ref=r_ref)
    capped, _ = gcm.hydrostatic_columns(hot, p, gas, mass=mass, r_ref=r_ref,
                                        inv_radius_floor=0.05 / r_ref)
    assert float(capped.max()) <= 19.0 * r_ref * (1 + 1e-9)
