"""The fast backend's per-crossing engine: log-kappa blend, contributions.

The engine's linear blend is checked against the dense path matrix in
test_geometry.py; here, the default log blend against the analytic brute
force, its ordering against the linear blend, and the leave-one-out shares.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_3d as a3
from striker.opacity import table
from striker.rt import fast_transit as ft
from striker.rt import transmission

_KW = dict(dt=700.0, lat_dt=100.0)


@pytest.fixture(scope='module')
def coarse():
    """A 16 x 32 x 40 day-night analytic atmosphere (coarse in longitude)."""
    return a3.atmosphere(16, 32, 40, **_KW)


def _depth(atm, tab, **kw):
    model = transmission.TransmissionModel(atm,
                                           tab,
                                           a3.R_STAR,
                                           phase=0.0,
                                           dtype=np.float64,
                                           **kw)
    return model, float(np.ravel(model(atm).depth_ppm)[0])


def test_log_blend_beats_the_linear_blend(coarse):
    """On coarse columns the geometric mean is far closer to the truth."""
    ref = a3.depth_ppm(phase=0.0, **_KW)
    tab = a3.opacity_table()
    model, log = _depth(coarse, tab, kappa_blend='log')
    _, lin = _depth(coarse, tab, kappa_blend='linear')
    assert model.model.kappa_blend == 'log'
    assert model.meta['kappa_blend'] == 'log'
    assert abs(log - ref) < abs(lin - ref) / 3
    # The linear blend overweights the denser column: too deep.
    assert lin > ref


def test_log_blend_is_never_deeper(coarse):
    """Geometric <= arithmetic mean, crossing by crossing (AM-GM)."""
    tab = a3.opacity_table()
    T, P = (jnp.asarray(np.asarray(x, float))
            for x in (coarse.temperature, coarse.pressure))
    taus = {}
    for blend in ('log', 'linear'):
        m = ft.Transit3D(coarse.lat,
                         coarse.lon,
                         coarse.z,
                         a3.R0,
                         a3.R_STAR, [0.0, 40.0],
                         tab.wavelength_um,
                         ft.TableOpacity(tab.log10_kappa,
                                         tab.temperatures,
                                         tab.pressures_log10,
                                         dtype=np.float64),
                         dtype=np.float64,
                         kappa_blend=blend)
        taus[blend] = np.asarray(m.tau(T, P))
    assert np.all(taus['log'] <= taus['linear'] * (1 + 1e-12))
    assert (taus['log'] < taus['linear'] * (1 - 1e-4)).any()


def _thin_table(scale):
    """The analytic gray table with kappa scaled by `scale`."""
    tab = a3.opacity_table()
    return table.OpacityTable(tab.temperatures, tab.pressures, tab.lambdas,
                              tab.log10_kappa + np.log10(scale))


@pytest.mark.parametrize('blend', ['log', 'linear'])
@pytest.mark.parametrize('by', ['level', 'lat', 'lon'])
def test_leave_one_out_shares_add_up(blend, by):
    """Optically thin, depth is linear in tau: the deltas sum to the gas.

    Each group loses its share of every crossing (its cells' terms, or with
    the log blend its cells' bilinear weight of the geometric mean), so the
    shares add up to each crossing's whole optical depth.
    """
    atm = a3.atmosphere(8, 16, 20, **_KW)
    tab = _thin_table(1e-11)
    model = transmission.TransmissionModel(atm,
                                           tab,
                                           a3.R_STAR,
                                           phase=0.0,
                                           dtype=np.float64,
                                           kappa_blend=blend)
    c = model.contribution(atm, by=by)
    core = 1e6 * model.model.core
    gas = np.asarray(c.baseline) - core
    assert np.all(gas > 0)
    np.testing.assert_allclose(np.asarray(c.delta).sum(axis=0), gas,
                               rtol=1e-6)


def test_unknown_kappa_blend_raises(coarse):
    with pytest.raises(ValueError, match='kappa_blend'):
        _depth(coarse, a3.opacity_table(), kappa_blend='geometric')
