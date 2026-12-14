"""Tests of the isobar maps, the contribution plot and the style file."""
import dataclasses
import logging

import matplotlib

matplotlib.use('Agg')

# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt
import numpy as np
import pytest

from striker import plotting
from striker import results
from striker.atmosphere import gcm
from striker.utils import log
# pylint: enable=wrong-import-position

pytestmark = pytest.mark.usefixtures('_close_figures')


@pytest.fixture
def _close_figures():
    yield
    plt.close('all')


def _atm(nlat=4, lat=None, winds=0.0, p_top_bar=1e-4, p_bottom_bar=10.0):
    """A small Atmosphere whose columns span p_top_bar to p_bottom_bar."""
    lat = np.linspace(-60.0, 60.0, nlat) if lat is None else np.asarray(lat)
    lon = np.arange(0.0, 360.0, 45.0)
    z = np.linspace(4e6, 0.0, 6)
    shape = (lat.size, lon.size, z.size)
    pressure = np.broadcast_to(
        np.geomspace(p_top_bar, p_bottom_bar, z.size) * 1e5, shape).copy()
    temperature = 1000.0 + 200.0 * np.cos(np.radians(lon))[None, :, None] * \
        np.ones(shape)
    wind = winds * np.ones(shape)
    return gcm.Atmosphere(lat=lat,
                          lon=lon,
                          z=z,
                          pressure=pressure,
                          temperature=temperature,
                          vel_ew=wind,
                          vel_ns=np.zeros(shape),
                          meta=dict(r_bottom=7e7, omega=2e-5)).validate()


@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan, np.inf, [1e-3, 1e-2]])
def test_isobar_maps_reject_bad_pressures(bad):
    atm = _atm()
    with pytest.raises(ValueError, match='pressure_bar'):
        plotting.field_on_pressure(atm, 'temperature', bad)
    with pytest.raises(ValueError, match='pressure_bar'):
        plotting.map_at_pressure(atm, bad)


def test_isobar_outside_columns_is_blank_and_warned(caplog):
    atm = _atm()
    with caplog.at_level(logging.WARNING, logger='striker'):
        above = plotting.field_on_pressure(atm, 'temperature', 1e-6)
    assert np.isnan(above).all()
    assert '100%' in caplog.text and 'clamp' in caplog.text
    clamped = plotting.field_on_pressure(atm,
                                         'temperature',
                                         1e-6,
                                         outside='clamp')
    assert np.array_equal(clamped, atm.temperature[..., 0])
    # The grid's own top and bottom isobars are inside.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        top = plotting.field_on_pressure(atm, 'temperature', 1e-4)
        bottom = plotting.field_on_pressure(atm, 'temperature', 10.0)
    assert caplog.text == ''
    assert np.allclose(top, atm.temperature[..., 0])
    assert np.allclose(bottom, atm.temperature[..., -1])


def test_isobar_partially_covered_warns_with_fraction(caplog):
    atm = _atm()
    pressure = atm.pressure.copy()
    pressure[:2] *= 1e3  # the first two rows start 1000x deeper
    atm = dataclasses.replace(atm, pressure=pressure)
    with caplog.at_level(logging.WARNING, logger='striker'):
        values = plotting.field_on_pressure(atm, 'temperature', 1e-3)
    assert np.isnan(values[:2]).all() and np.isfinite(values[2:]).all()
    assert '50%' in caplog.text


def test_nan_column_keeps_diverging_scale():
    atm = _atm(winds=3000.0)
    u = atm.vel_ew.copy()
    u[0, 0] = np.nan
    u[1, 1] = -3106.0
    atm = dataclasses.replace(atm, vel_ew=u)
    _, ax = plotting.map_at_pressure(atm, 1e-2, field='vel_ew')
    clim = ax.collections[0].get_clim()
    assert clim == pytest.approx((-3106.0, 3106.0))


def test_map_without_winds_or_on_missing_isobar_is_quiet():
    import warnings  # pylint: disable=import-outside-toplevel
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        plotting.map_at_pressure(_atm(), 1e-2)
        with log.at_level('ERROR'):
            plotting.map_at_pressure(_atm(winds=100.0), 1e-7)


def test_single_latitude_and_array_phase():
    one = _atm(lat=[0.0])
    plotting.map_at_pressure(one, 1e-2)
    plotting.limb_velocity(one)
    east, west = plotting.limb_velocities(one)
    assert east.shape == (1, 6) and west.shape == (1, 6)
    with pytest.raises(ValueError, match='phase'):
        plotting.map_at_pressure(_atm(), 1e-2, phase=np.array([0.0, 10.0]))
    with pytest.raises(ValueError, match='phase'):
        plotting.limb_velocity(_atm(), np.array([0.0, 10.0]))


def _contribution(by, coordinate, nphase=None, pressure=None):
    g, nw = len(coordinate), 5
    shape = (g, nw) if nphase is None else (g, nphase, nw)
    meta = dict(by=by)
    if nphase:
        meta['phase'] = list(np.linspace(0.0, 90.0, nphase))
    return results.Contribution(
        np.linspace(1, 2, nw), np.asarray(coordinate, float),
        np.full(g, np.nan) if pressure is None else np.asarray(pressure),
        np.arange(np.prod(shape), dtype=float).reshape(shape) + 1.0,
        np.ones(nw), meta)


def test_contribution_lon_axis_is_centred_on_substellar():
    c = _contribution('lon', np.arange(0.0, 360.0, 45.0))
    _, ax = plotting.contribution(c)
    lo, hi = ax.get_ylim()
    assert lo < -100 and hi < 200 and 'substellar' in ax.get_ylabel()


def test_contribution_errors_and_title():
    with pytest.raises(ValueError, match='no groups'):
        plotting.contribution(_contribution('lat', []))
    with pytest.raises(ValueError, match='phase_index 5'):
        plotting.contribution(_contribution('lat', [0.0, 10.0], nphase=2),
                              phase_index=5)
    _, ax = plotting.contribution(_contribution('lat', [0.0, 10.0], nphase=2),
                                  phase_index=1)
    assert ax.get_title() == 'phase 90 deg'
    # Levels with no pressure are left out instead of crashing.
    c = _contribution('level', [3.0, 2.0, 1.0],
                      pressure=[np.nan, 1e-3, 1e-1])
    plotting.contribution(c)
    with pytest.raises(ValueError, match='finite'):
        plotting.contribution(
            _contribution('level', [1.0, 2.0], pressure=[np.nan, np.nan]))


def test_style_file_turns_some_settings_on():
    params = matplotlib.rc_params_from_file(plotting.STYLE,
                                            use_default_template=False)
    assert params['savefig.bbox'] == 'tight'
