"""Input checks of the GCM readers and Atmosphere.validate.

One test per mistake from the input-fuzzing review (REDTEAM_FUZZ.md,
sections 1-4, the GCM / table rows), on tiny synthetic inputs: an analytic
8 lat x 16 lon x 25 level hot Jupiter for read_tp_table, and an 2 x 8 x 10
fake RM run directory for read_rm.
"""
import dataclasses
import logging

import numpy as np
import pytest

import test_gcm
from striker.atmosphere import clouds as clouds_lib
from striker.atmosphere import gcm
from striker.utils import log
from striker import opacity

# ----------------------------------------------- the analytic hot Jupiter
_LAT = np.linspace(-78.75, 78.75, 8)
_LON = np.arange(16) * 22.5  # substellar point at 0
_P_BAR = np.logspace(-6, 2, 25)
_PLANET = dict(r_planet=6.5e7, gravity=6.0, mu=2.3, n_levels=30)


@pytest.fixture(autouse=True)
def _fresh_warnings():
    """Lets every test see the warnings that warn_once already showed."""
    log.reset_once()
    yield
    log.reset_once()


def _table(**columns):
    """Returns the long-format table of the analytic hot Jupiter.

    Args:
        **columns: Columns to replace (same length).

    Returns:
        {name: (n,) array}: lat, lon, p_bar, T, u, v.
    """
    la, lo, p = np.meshgrid(np.radians(_LAT),
                            np.radians(_LON),
                            _P_BAR,
                            indexing='ij')
    day = np.clip(np.cos(lo - np.radians(30.0)) * np.cos(la), 0, None)
    deep = np.clip(np.log10(p) / 2 + 0.5, 0, 1)
    T = (700 + 700 * day**0.25) * (1 - deep) + 1500 * deep
    out = dict(lat=np.degrees(la).ravel(),
               lon=np.degrees(lo).ravel(),
               p_bar=p.ravel(),
               T=T.ravel(),
               u=(3000 * np.cos(la) * (1 - deep)).ravel(),
               v=np.zeros(T.size))
    out.update(columns)
    return out


def _rows(table, keep):
    """Returns the rows of table where keep is True."""
    return {k: v[keep] for k, v in table.items()}


def _read(table, **kw):
    """read_tp_table with the hot Jupiter's planet (overridable)."""
    return gcm.read_tp_table(table, **dict(_PLANET, **kw))


def _write(path, table, sep=',', header=None, fmt='%.8g', prefix=''):
    """Writes table as text (a header line unless header is False)."""
    names = list(table) if header is None else header
    data = np.column_stack(list(table.values()))
    lines = [] if header is False else [sep.join(names)]
    lines += [sep.join(fmt % x for x in row) for row in data]
    path.write_text(prefix + '\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _warnings(caplog):
    """The striker warnings captured so far, as one string.

    read_rm's note that an extended atmosphere is read with the GCM's
    constant gravity (as asked by default) is left out.
    """
    return '\n'.join(r.getMessage()
                     for r in caplog.records
                     if r.levelno >= logging.WARNING and
                     'constant gravity' not in r.getMessage())


def test_baseline_table_reads_quietly(caplog):
    """Checks the analytic hot Jupiter gives no warning but constant g's.

    Its grid is 24% of the radius deep, so constant gravity is flagged (as
    read_rm does), and nothing else.
    """
    log.reset_once()
    with caplog.at_level(logging.INFO, logger='striker'):
        atm = _read(_table())
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and 'constant gravity' in messages[0]
    assert 'pass mass=' in messages[0]
    assert atm.native_mask is not None and not atm.native_mask.all()


# -------------------------------------------- read_tp_table: planet values
@pytest.mark.parametrize('kw, match', [
    (dict(r_planet=-6.5e7), 'r_planet'),
    (dict(r_planet=0.0), 'r_planet'),
    (dict(r_planet=np.nan), 'r_planet'),
    (dict(gravity=0.0), 'gravity'),
    (dict(gravity=None, mass=-1.0), 'mass'),
    (dict(mu=0.0023), 'not kg/mol'),
    (dict(mu=2.3 * 1.6605e-27), 'not kg/mol'),
    (dict(mu=-2.3), 'mu'),
    (dict(gravity=None, mass=0.21), 'mass is in kg'),
    (dict(omega=np.inf), 'omega'),
])
def test_table_planet_values_rejected(kw, match):
    """Checks impossible planet values raise, naming the likely slip."""
    with pytest.raises(ValueError, match=match):
        _read(_table(), **kw)


@pytest.mark.parametrize('kw, match', [
    (dict(r_planet=0.91), 'in metres'),
    (dict(r_planet=6.5e4), 'in metres'),
    (dict(r_planet=6.5e9), 'in metres'),
    (dict(gravity=600.0), 'not cgs'),
    (dict(gravity=None, mass=0.21 * 1.898e27 * 1e3), 'in kg'),
    (dict(mu=150.0), 'in amu'),
    (dict(omega=3.21), 'a period'),
])
def test_table_planet_values_warned(caplog, kw, match):
    """Checks suspicious planet values log a warning with a unit hint."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read(_table(), **kw)
    assert match in _warnings(caplog)


# ----------------------------------------- read_tp_table: the table itself
def test_table_in_pa_or_mbar_warns(caplog):
    """Checks shallow tables in Pa / mbar, under the error threshold, warn."""
    base = _table()
    for scale, deepest in ((1e5, 0.05), (1e3, 1.0)):
        log.reset_once()
        caplog.clear()
        table = _rows(dict(base, p_bar=base['p_bar'] * scale), base['p_bar']
                      <= deepest)
        with caplog.at_level(logging.WARNING, logger='striker'):
            _read(table)
        assert 'looks like Pa or mbar' in _warnings(caplog)


def test_table_negative_temperature_rejected():
    """Checks T <= 0 raises with the Celsius hint."""
    base = _table()
    with pytest.raises(ValueError, match='Celsius'):
        _read(dict(base, T=base['T'] - 1000.0))


def test_table_coordinate_float_noise_rejected():
    """Checks 1e-6 deg jitter in latitude is named as float noise."""
    base = _table()
    jitter = 1e-6 * (np.arange(base['lat'].size) % 2)
    with pytest.raises(ValueError, match='float noise'):
        _read(dict(base, lat=base['lat'] + jitter))


def test_table_duplicate_rows_rejected():
    """Checks a file concatenated twice is named as duplicate rows."""
    twice = {k: np.concatenate([v, v]) for k, v in _table().items()}
    with pytest.raises(ValueError, match='duplicate rows'):
        _read(twice)


def test_table_swapped_t_and_p_rejected():
    """Checks swapped T and p columns get the swap hint."""
    base = _table()
    with pytest.raises(ValueError, match='T and p columns swapped'):
        _read(dict(base, T=base['p_bar'], p_bar=base['T']))


@pytest.mark.parametrize('write', [
    lambda p, t: _write(p, t, prefix='﻿'),
    lambda p, t: _write(p, t, sep=';'),
    lambda p, t: _write(p, t, header=False, sep=' ', fmt='%.10E'),
    lambda p, t: _write(
        p, t, header=['lat', 'lon', 'P (bar)', 'T [K]', 'u (m/s)', 'v']),
])
def test_table_text_formats_read(tmp_path, write):
    """Checks BOM, ';', Fortran D exponents and unit headers all read.

    Each gives the same atmosphere as the dict.
    """
    path = write(tmp_path / 't.csv', _table())
    if 'E' in path.read_text(encoding='utf-8')[:200]:
        path.write_text(path.read_text(encoding='utf-8').replace('E', 'D'),
                        encoding='utf-8')
    atm, ref = _read(path), _read(_table())
    np.testing.assert_allclose(atm.temperature, ref.temperature, rtol=1e-7)
    np.testing.assert_allclose(atm.z, ref.z, rtol=1e-7)


def test_table_header_in_other_units_rejected(tmp_path):
    """Checks a header giving P in Pa is an error, not stripped silently."""
    path = _write(tmp_path / 't.csv',
                  _table(),
                  header=['lat', 'lon', 'P (Pa)', 'T', 'u', 'v'])
    with pytest.raises(ValueError, match="in 'pa'"):
        _read(path)


def test_table_trailing_text_line_named(tmp_path):
    """Checks a trailing 'END' line is named, with its line number."""
    path = _write(tmp_path / 't.csv', _table())
    with open(path, 'a', encoding='utf-8') as f:
        f.write('END\n')
    with pytest.raises(ValueError, match=r"line 3202 \('END'\)"):
        _read(path)


# -------------------------------------- coverage (read_tp_table, validate)
@pytest.mark.parametrize('select, match', [
    (lambda t: dict(t, lat=np.radians(t['lat'])), 'radians'),
    (lambda t: _rows(t, t['lat'] > 0), 'one hemisphere'),
    (lambda t: _rows(dict(t, lon=(t['lon'] + 180) % 360 - 180),
                     np.abs((t['lon'] + 180) % 360 - 180) <= 90), 'gap'),
    (lambda t: _rows(t, t['lon'] == 0), 'single longitude'),
])
def test_table_coverage_warned(caplog, select, match):
    """Checks radian latitudes and partial planets log a warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read(select(_table()))
    assert match in _warnings(caplog)


# -------------------------------------------------------- validate itself
def test_validate_rejects_flipped_pressure():
    """Checks a pressure axis decreasing with depth raises."""
    atm = _read(_table())
    with pytest.raises(ValueError, match='flipped'):
        dataclasses.replace(atm, pressure=atm.pressure[..., ::-1]).validate()


def test_validate_rejects_negative_r_bottom():
    """Checks a non-positive meta['r_bottom'] raises."""
    atm = _read(_table())
    with pytest.raises(ValueError, match='r_bottom'):
        dataclasses.replace(atm, meta=dict(atm.meta,
                                           r_bottom=-6.5e7)).validate()


@pytest.mark.parametrize('change, match', [
    (lambda a: dict(pressure=a.pressure / 1e5), 'in bar'),
    (lambda a: dict(z=a.z / 1e3), '0.001 times'),
    (lambda a: dict(z=a.z * 100), '100 times'),
    (lambda a: dict(temperature=a.temperature * 2), '0.5 times'),
    (lambda a: dict(z=a.z * 100, meta={}), 'implausible'),
])
def test_validate_warns_hydrostatic_and_units(caplog, change, match):
    """Checks P in bar, z in km / cm and replace(temperature=) warn."""
    atm = _read(_table())
    with caplog.at_level(logging.WARNING, logger='striker'):
        dataclasses.replace(atm, **change(atm)).validate()
    assert match in _warnings(caplog)


def test_validate_warns_non_uniform_scale(caplog):
    """Checks T changed in half the columns, without meta, warns."""
    atm = _read(_table())
    T = atm.temperature.copy()
    T[:, :8] *= 5.0
    with caplog.at_level(logging.WARNING, logger='striker'):
        dataclasses.replace(atm, temperature=T,
                            meta={}).validate(check_substellar_point=False)
    assert 'factor 3' in _warnings(caplog)


def test_with_temperature_stays_quiet(caplog):
    """Checks a hydrostatic rebuild passes the hydrostatic check."""
    atm = _read(_table())
    with caplog.at_level(logging.WARNING, logger='striker'):
        hot = atm.with_temperature(lambda t: 1.5 * t)
        _read(_table(), gravity=None,
              mass=4e26).with_temperature(lambda t: t + 300)
    assert not _warnings(caplog)
    # The native region keeps its cells' pressures.
    np.testing.assert_allclose(
        [hot.pressure[hot.native_mask].min(),
         hot.pressure.min()],
        [atm.pressure[atm.native_mask].min(),
         atm.pressure.min()],
        rtol=0.05)


# ------------------------------------------------- native_mask / coverage
def _tiny_opacity(t_range=(260.0, 3000.0), p_range=(1e-4, 3e7)):
    """An OpacityTable with the tutorial table's T and P ranges."""
    T = np.linspace(*t_range, 4)
    P = np.geomspace(*p_range, 5)
    lam = np.linspace(1e-6, 2e-6, 3)
    return opacity.OpacityTable(T, P, lam, np.zeros((4, 5, 3)))


def test_native_mask_quiets_the_opacity_range_warning(caplog):
    """Checks only the isothermal extension was outside the table."""
    atm = _read(_table())
    op = _tiny_opacity()
    assert atm.pressure.min() < op.pressures[0]  # the extension is
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert op.check_covers(atm.temperature,
                               atm.pressure,
                               mask=atm.native_mask)
    assert not _warnings(caplog)
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert not op.check_covers(atm.temperature, atm.pressure)
    # (Unmasked, the extension's low pressures warn: extrapolated as P.)
    assert "below the opacity table's lowest pressure" in caplog.text


def test_native_mask_keeps_real_out_of_range_warnings(caplog):
    """Checks a too-hot atmosphere still warns with the mask."""
    base = _table()
    atm = _read(dict(base, T=3 * base['T']))
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert not _tiny_opacity().check_covers(
            atm.temperature, atm.pressure, mask=atm.native_mask)
    assert 'T:' in caplog.text and 'above 3000 K' in caplog.text


def test_native_mask_unknown_or_stale_is_none():
    """Checks hand-built and pressure-replaced atmospheres give None."""
    atm = _read(_table())
    assert dataclasses.replace(atm, native_top_z=None).native_mask is None
    assert dataclasses.replace(
        atm,
        native_top_z=atm.native_top_z[:, :3],
    ).native_mask is None
    # Pressures in bar: the mask still leaves out only the extension, so
    # the opacity check sees the native pressures, out of range.
    in_bar = dataclasses.replace(atm, pressure=atm.pressure / 1e5)
    np.testing.assert_array_equal(in_bar.native_mask, atm.native_mask)
    assert not _tiny_opacity().check_covers(
        in_bar.temperature, in_bar.pressure, mask=in_bar.native_mask)
    # A mask of the wrong shape is ignored by check_covers.
    assert _tiny_opacity().check_covers(np.full((2, 2), 1000.0),
                                        np.full((2, 2), 1e3),
                                        mask=np.ones(3, bool))


# ------------------------------------------------------- a fake RM run
_RM_LAT = np.array([-60.0, 60.0])
_RM_LON = np.arange(8) * 45.0
_RM_NLEV = 10
_FORT7 = dict(GA='6.03',
              GASCON='3523.',
              RADEA='6.483e7',
              OOM_IN='7',
              TGR='1500.0',
              WW='2.26e-5',
              P0='1.0e7')


def _rm_temperature(hot_lon=0.0):
    """(nlat, nlon, nlev) T, hottest at longitude hot_lon."""
    lon = np.radians(_RM_LON - hot_lon)[None, :, None]
    k = np.arange(_RM_NLEV)[None, None, :]
    return (600.0 + 300.0 * np.cos(lon) + 20.0 * k) * np.ones(
        (_RM_LAT.size, 1, 1))


def _trailer(lon=0.0, lat=0.0):
    """The RM GCM's fort.26 trailer line."""
    return (f'\n OUTPUTS FOR DAY   999.0110, SUBSTELLAR LON, LAT: '
            f'{lon:8.3f}{lat:8.3f}\n')


def _snapshot(T):
    """fort.26 data lines for T (and u = 10, v = -5 m/s)."""
    lines = []
    for j, lo in enumerate(_RM_LON):
        for i, la in enumerate(_RM_LAT):
            for k in range(_RM_NLEV):
                lines.append(f'{lo:.4e} {la:.4e} {k + 1} 1.0e+01 -5.0e+00')
                lines.append(f'{T[i, j, k]:.6e}')
    return '\n'.join(lines)


def _rm_run(run_dir, T=None, dp=0.0, trailer=None, append=None, **fort7):
    """Writes a 2 x 8 x 10 RM run directory.

    Args:
        run_dir: Directory (a pathlib.Path) to write into.
        T: (2, 8, 10) temperature; default hottest at longitude 0.
        dp: fort.50's dp, a scalar or (2, 8).
        trailer: Text after the snapshot; default the trailer with the
            substellar point at (0, 0).
        append: Text after the trailer (e.g. a second snapshot).
        **fort7: fort.7 values to replace (None leaves the key out).

    Returns:
        run_dir.
    """
    run_dir.mkdir(exist_ok=True)
    T = _rm_temperature() if T is None else T
    keys = {k: v for k, v in dict(_FORT7, **fort7).items() if v is not None}
    (run_dir / 'fort.7').write_text(
        ' &INPPL\n' + ''.join(f' {k} = {v},\n' for k, v in keys.items()) +
        ' /\n',
        encoding='utf-8')
    (run_dir / 'fort.26').write_text(
        f'{_RM_LAT.size:5d}{_RM_LON.size:5d}{_RM_NLEV:5d}\n' + _snapshot(T) +
        (_trailer() if trailer is None else trailer) + (append or ''),
        encoding='utf-8')
    dp = np.broadcast_to(dp, (_RM_LAT.size, _RM_LON.size))
    (run_dir /
     'fort.50').write_text(f'{_RM_LAT.size:5d}{_RM_LON.size:5d}\n' +
                           ''.join(f'{lo:.6e} {la:.6e} {dp[i, j]:.6e}\n'
                                   for j, lo in enumerate(_RM_LON)
                                   for i, la in enumerate(_RM_LAT)),
                           encoding='utf-8')
    return run_dir


def _read_rm(run_dir, **kw):
    """read_rm at 12 levels, 1 bar bottom (the fake run is shallow)."""
    return gcm.read_rm(run_dir, **dict(dict(n_levels=12), **kw))


def test_rm_baseline_reads_quietly(tmp_path, caplog):
    """Checks the fake run gives no message, and keeps lon (no shift).

    (Apart from the note that its extended atmosphere is read with the
    GCM's constant gravity.)
    """
    with caplog.at_level(logging.INFO, logger='striker'):
        atm = _read_rm(_rm_run(tmp_path / 'run'))
    assert not [
        r for r in caplog.records if 'constant gravity' not in r.getMessage()
    ]
    np.testing.assert_array_equal(atm.lon, _RM_LON)
    assert 'substellar_lon_file' not in atm.meta
    assert atm.native_mask is not None


@pytest.mark.parametrize('fort7, match', [
    (dict(GA='0.0'), 'GA = 0, but it must be a positive'),
    (dict(GASCON='-3523.'), 'GASCON'),
    (dict(OOM_IN='0'), 'OOM_IN = 0'),
    (dict(RADEA='-6.483e7'), 'RADEA'),
    (dict(TGR='-10.0'), 't_ground'),
])
def test_rm_fort7_values_rejected(tmp_path, fort7, match):
    """Checks non-positive fort.7 values raise, naming the key."""
    with pytest.raises(ValueError, match=match):
        _read_rm(_rm_run(tmp_path / 'run', **fort7))


@pytest.mark.parametrize('fort7, match', [
    (dict(GA='603.'), 'GA = 603'),
    (dict(GASCON='3.523e7'), 'not cgs'),
    (dict(RADEA='64830.0'), 'in metres'),
    (dict(WW='3.21'), 'a period'),
])
def test_rm_fort7_values_warned(tmp_path, caplog, fort7, match):
    """Checks suspicious fort.7 values log a warning with a unit hint."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read_rm(_rm_run(tmp_path / 'run', **fort7))
    assert match in _warnings(caplog)


def test_rm_negative_surface_pressure_rejected(tmp_path):
    """Checks fort.50 dp = -2 names the surface pressure."""
    with pytest.raises(ValueError, match=r'\(1 \+ dp\) \* surfp <= 0'):
        _read_rm(_rm_run(tmp_path / 'run', dp=-2.0))


def test_rm_large_dp_warned(tmp_path, caplog):
    """Checks a dp written as the surface pressure itself (~100) warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read_rm(_rm_run(tmp_path / 'run', dp=99.0))
    assert 'dp = p_surf / surfp - 1' in _warnings(caplog)


def test_rm_surfp_in_pa_warned(tmp_path, caplog):
    """Checks surfp_bar given in Pa warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read_rm(_rm_run(tmp_path / 'run'), surfp_bar=1e7, p_bottom_bar=1e5)
    assert 'is it in Pa' in _warnings(caplog)


def test_rm_negative_temperature_rejected(tmp_path):
    """Checks a fort.26 in Celsius with T <= 0 raises with the hint."""
    with pytest.raises(ValueError, match='Celsius'):
        _read_rm(_rm_run(tmp_path / 'run', T=_rm_temperature() - 900.0))


def test_rm_refuses_a_bottom_pressure_above_the_top_level(tmp_path):
    """Checks p_bottom_bar shallower than the run's top level is refused.

    The grid would start above every column: its pressures and altitudes
    were all extrapolation. The run's top level is 2.239e-5 bar.
    """
    run = _rm_run(tmp_path / 'run')
    with pytest.raises(ValueError, match=r'shallowest column top is 2\.239e-0'
                       r'5 bar.*p_bottom_bar >= 2\.239e-05'):
        _read_rm(run, p_bottom_bar=1e-9)
    atm = _read_rm(run, p_bottom_bar=2.3e-5)
    assert atm.pressure.min() > 0 and atm.z[-1].max() == 0.0
    _read_rm(run, p_bottom_bar=1.0)


def test_hydrostatic_columns_refuse_p_ref_outside_the_columns():
    """Checks a concrete p_ref outside the columns' pressures is refused.

    It was clamped to the nearest end level: z = 0 then sat at the column's
    end without a word. A traced call cannot be checked and keeps the clamp.
    """
    jax = pytest.importorskip('jax')
    P = np.broadcast_to(np.logspace(1, 7, 12), (2, 3, 12)).copy()
    T = np.full(P.shape, 1000.0)
    kw = dict(gravity=8.0)
    z = gcm.hydrostatic_columns(T, P, 3500.0, p_ref=1e5, **kw)[0]
    assert np.all(z[..., 0] > 0)
    for bad in (1e8, 1e-5):
        with pytest.raises(ValueError, match='p_ref=.*outside the pressure'):
            gcm.hydrostatic_columns(T, P, 3500.0, p_ref=bad, **kw)
    # A traced P has no values to check: it agrees inside, clamps outside.
    for p_ref in (1e5, 1e8):
        traced = jax.jit(lambda P_, p_ref=p_ref: gcm.hydrostatic_columns(
            T, P_, 3500.0, p_ref=p_ref, **kw)[0])(P)
        assert np.all(np.isfinite(traced))
    np.testing.assert_allclose(
        jax.jit(lambda P_: gcm.hydrostatic_columns(
            T, P_, 3500.0, p_ref=1e5, **kw)[0])(P), z)


def test_rm_run_dir_is_a_file(tmp_path):
    """Checks read_rm on fort.7 itself says what run_dir must be."""
    run = _rm_run(tmp_path / 'run')
    with pytest.raises(ValueError, match='must be the directory'):
        gcm.read_rm(run / 'fort.7')


def test_rm_substellar_point_shifted_to_zero(tmp_path, caplog):
    """Checks a trailer at lon 180 shifts the grid, and says so.

    The run is the baseline relabelled (substellar point at 180): reading
    it must give the baseline atmosphere back.
    """
    ref = _read_rm(_rm_run(tmp_path / 'ref'))
    with caplog.at_level(logging.INFO, logger='striker'):
        atm = _read_rm(
            _rm_run(tmp_path / 'run',
                    T=_rm_temperature(hot_lon=180.0),
                    trailer=_trailer(180.0)))
    assert 'shifted the longitudes' in caplog.text
    assert not _warnings(caplog)
    assert atm.meta['substellar_lon_file'] == 180.0
    np.testing.assert_allclose(atm.lon, ref.lon)
    np.testing.assert_allclose(atm.temperature, ref.temperature, rtol=1e-12)
    np.testing.assert_allclose(atm.z, ref.z, rtol=1e-12)


def test_rm_substellar_shift_keeps_the_grid_branch():
    """Checks a -180..180 grid stays on its own branch after a shift."""
    lon_pm = np.where(_RM_LON >= 180, _RM_LON - 360, _RM_LON)
    order = np.argsort(lon_pm)
    new, (field,) = gcm._shift_longitudes(  # pylint: disable=protected-access
        lon_pm[order], (np.arange(8.0)[None, order],), 90.0)
    assert new[0] >= lon_pm.min() and new[-1] < lon_pm.min() + 360
    assert np.all(np.diff(new) > 0)
    # The column first at longitude 90 is now at 0.
    np.testing.assert_array_equal(field[0, new == 0.0], [2.0])


def test_rm_substellar_latitude_warned(tmp_path, caplog):
    """Checks a trailer with the substellar point off the equator warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _read_rm(_rm_run(tmp_path / 'run', trailer=_trailer(0.0, 5.0)))
    assert 'latitude 5' in _warnings(caplog)


def test_rm_second_snapshot_warned(tmp_path, caplog):
    """Checks numbers after the first trailer (a 2nd snapshot) warn."""
    hot = _rm_temperature() + 500.0
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = _read_rm(
            _rm_run(tmp_path / 'run', append=_snapshot(hot) + _trailer()))
    assert 'more than one snapshot' in _warnings(caplog)
    # The first one was read.
    assert atm.temperature.max() <= _rm_temperature().max() + 1e-9


def test_coarse_vertical_grid_warns(caplog):
    """Checks fewer than 10 altitude levels get a warning."""
    atm = _coarse_atmosphere(nlev=5)
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    assert 'only 5 altitude levels' in caplog.text


def test_single_latitude_warns(caplog):
    """Checks a one-row grid gets a warning, like a one-column grid."""
    atm = _coarse_atmosphere(nlat=1)
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    assert 'single latitude' in caplog.text


def _coarse_atmosphere(nlat=4, nlev=20):
    """An isothermal hydrostatic Atmosphere on a small grid."""
    lat = np.linspace(-60.0, 60.0, nlat) if nlat > 1 else np.array([0.0])
    lon = np.arange(0.0, 360.0, 45.0)
    T0, R, g = 1000.0, 3600.0, 10.0
    z = np.linspace(R * T0 / g * 15, 0.0, nlev)
    P = 1e6 * np.exp(-z * g / (R * T0))
    shape = (lat.size, lon.size, nlev)
    return gcm.Atmosphere(lat, lon, z,
                          np.broadcast_to(P, shape).copy(), np.full(shape, T0),
                          np.zeros(shape), np.zeros(shape),
                          dict(gas_constant=R, gravity=g, r_bottom=7e7))


def test_rm_vary_gravity(tmp_path, caplog):
    """Checks read_rm(vary_gravity=True): GM / r^2, taller, no warning."""
    run = _rm_run(tmp_path / 'run')
    const = _read_rm(run)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        varied = _read_rm(run, vary_gravity=True)
    assert 'constant gravity' not in caplog.text
    assert varied.meta['mass'] > 0 and 'gravity' not in varied.meta
    assert varied.z[0] > const.z[0]


def test_very_cold_column_reads():
    """Checks a column falling to 1 K reads: P floored, not 0."""
    base = _table()
    T = base['T'].copy()
    T[base['lat'] < 0] = 1.0
    atm = _read(dict(base, T=T))
    assert np.all(atm.pressure > 0)
    assert np.all(np.diff(atm.pressure, axis=-1) > 0)


@pytest.mark.parametrize('bad, match', [(np.nan, 'non-finite'),
                                        (np.inf, 'non-finite'),
                                        (1e-30, 'scale height')])
def test_with_temperature_names_bad_temperatures(bad, match):
    """Checks with_temperature says what is wrong with T up front."""
    atm = _read(_table())
    T = atm.temperature.copy()
    T[0, 0, 0] = bad
    with pytest.raises(ValueError, match=match):
        atm.with_temperature(T)


def test_with_temperature_written_extension_is_checked():
    """Checks a T written into the extension leaves the native mask.

    A uniform change keeps each column's extension (still the isothermal
    continuation); a top written by hand is the caller's data, which the
    opacity-range check must see.
    """
    atm = _read(_table())
    hotter = atm.with_temperature(atm.temperature + 100.0)
    assert (~hotter.native_mask).any()
    T = atm.temperature.copy()
    T[~atm.native_mask] = 50.0
    cooled = atm.with_temperature(T)
    # (The rebuilt grid has a new extension of its own above the columns.)
    assert cooled.native_mask[cooled.temperature < 60].any()
    assert not hotter.native_mask[hotter.temperature < 60].any()


# ------------------------------------------- reference pressure, extension
def test_with_temperature_refuses_p_ref_above_the_top():
    """Checks a p_ref_bar above the columns' tops is refused, not clamped."""
    atm = _read(_table())
    top_bar = atm.pressure[..., 0].max() / 1e5
    with pytest.raises(ValueError, match='above the top') as err:
        atm.with_temperature(atm.temperature, p_ref_bar=top_bar / 100.0)
    assert 'lat index' in str(err.value) and 'Use p_ref_bar >=' in str(
        err.value)
    # At the deepest column top itself it is allowed.
    atm.with_temperature(atm.temperature, p_ref_bar=top_bar)


@pytest.mark.parametrize('scale_heights', [5.0, 20.0])
def test_extend_top_gains_the_scale_heights_with_varying_gravity(
        scale_heights):
    """Checks every column drops ln P by >= scale_heights with g = GM / r^2."""
    atm = _read(_table(), gravity=None, mass=4e26)
    ext = atm.extend_top(scale_heights)
    drop = np.log(atm.pressure[..., 0] / ext.pressure[..., 0])
    assert drop.min() >= scale_heights
    # ... and not more than one level's worth beyond the largest request.
    assert drop.min() < scale_heights + 0.5


def test_extend_top_refuses_more_scale_heights_than_a_column_holds():
    """Checks an extension that g = GM / r^2 cannot reach is refused."""
    atm = _read(_table(), gravity=None, mass=4e26)
    with pytest.raises(ValueError, match='cannot be reached'):
        atm.extend_top(500.0)


def test_validate_allows_an_empty_binned_cloud_without_extinction():
    """Checks a BinnedCloud with no table rows and no field passes validate."""
    atm = _read(_table())
    empty = clouds_lib.BinnedCloud(field=np.zeros(atm.shape),
                                   bin=np.zeros(atm.shape, int),
                                   ext=np.zeros((0, 3)),
                                   albedo=np.zeros((0, 3)),
                                   asymmetry=np.zeros((0, 3)),
                                   table_wavelength_um=[1.0, 2.0, 3.0])
    dataclasses.replace(atm, clouds=[empty]).validate(
        check_substellar_point=False)
    empty.field = np.ones(atm.shape)
    with pytest.raises(ValueError, match='table rows'):
        dataclasses.replace(atm, clouds=[empty]).validate(
            check_substellar_point=False)


@pytest.mark.parametrize('kw, match', [
    (dict(n_levels=0), 'n_levels'),
    (dict(n_levels=2.5), 'n_levels'),
    (dict(n_levels=True), 'n_levels'),
    (dict(p_bottom_bar=np.nan), 'p_bottom_bar'),
    (dict(p_bottom_bar=-1.0), 'p_bottom_bar'),
    (dict(p_ref_bar=np.nan), 'p_ref_bar'),
])
def test_table_levels_and_reference_pressures_are_checked(kw, match):
    """Checks read_tp_table names a bad n_levels, p_bottom_bar or p_ref_bar."""
    with pytest.raises(ValueError, match=match):
        _read(_table(), **kw)


@pytest.mark.parametrize('extra, match', [
    (' MTLX = -1,\n', 'MTLX'),
    (' MTLX = 0,\n', 'MTLX'),
    (' AERLAYERS = 0,\n', 'AERLAYERS'),
    (' AERLAYERS = 2.7,\n', 'whole number'),
    (" METALLICITY = 'abc',\n", 'METALLICITY'),
    (' METALLICITY = NaN,\n', 'METALLICITY'),
])
def test_rm_cloud_settings_in_fort7_are_checked(tmp_path, extra, match):
    """Checks read_rm refuses cloud settings that would give no clouds."""
    key = extra.split('=')[0].strip()
    run = tmp_path / 'run'
    test_gcm._write_run(run, ' MOLEF = 1e-7, 4e-8,\n  0.0, 0.0,\n' + extra,
                        drop=(key, ))
    test_gcm._write_mie_tables(tmp_path / 'mie', ['KCl', 'ZnS'])
    with pytest.raises(ValueError, match=match):
        gcm.read_rm(run,
                    n_levels=10,
                    cloud_data_dir=tmp_path / 'mie',
                    clouds=True)
