"""Tests for the transmission geometry and the ray-crossing layout."""
import dataclasses
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import reference_geometry
from striker.rt import fast_transit as ft
from striker.rt import geometry
from striker.rt import raystrike


@pytest.mark.parametrize('shell, phases, drift',
                         [('linear', [0.0], False), ('c', [0.0], False),
                          ('mid', [0.0], False), ('linear', [0.0], True),
                          ('c', [0.0], True),
                          ('linear', [-10.0, 0.0, 10.0], True)])
def test_crossings_match_the_dense_path_matrix(atm, low, shell, phases,
                                               drift):
    """Checks the per-crossing optical depths against the dense W.

    With kappa_blend='linear' each ray's optical depth must be the dense
    path matrix (tests/reference_geometry.py: every (source row, column,
    level) cell spelled out) times kappa, and the used pairs exactly the
    dense W's nonzero columns, with and without the latitude drift.
    """
    # Every 6th latitude row: the dense reference has a source-row axis
    # (nlat^2 x nlon x ntau^2 values per limb and phase); with several
    # phases, every other level too (keeping z = 0), so each case peaks
    # below ~1.5 GB.
    z = atm.z if len(phases) == 1 else atm.z[::-2][::-1]
    lat = atm.lat[::6]
    m = ft.Transit3D(lat,
                     atm.lon,
                     z,
                     atm.meta['r_bottom'],
                     4.88e8,
                     phases,
                     low.wavelength_um[:3],
                     ft.TableOpacity(low.log10_kappa[..., :3],
                                     low.temperatures,
                                     low.pressures_log10,
                                     dtype=np.float64),
                     shell=shell,
                     dtype=np.float64,
                     latitude_drift=drift,
                     kappa_blend='linear')
    # A random kappa field on the columns (well inside the table).
    rng = np.random.default_rng(1)
    shape = (lat.size, atm.lon.size, z.size)
    T = jnp.asarray(rng.uniform(800.0, 1500.0, shape))
    P = jnp.asarray(10.0**rng.uniform(-2.0, 5.0, shape))
    tau = np.asarray(m.tau(T, P))
    K = np.asarray(
        reference_geometry.kappa_on_pairs(m, m.prepare(T, P), m.arrs, 0))
    full = np.zeros(shape + K.shape[-1:])
    full[:, m.pm, m.pk] = K
    for q, phase in enumerate(m.phases):
        if shell == 'linear':
            Wf = reference_geometry.path_weights_levels(m.alt,
                                                        m.r_planet,
                                                        m.lat,
                                                        m.lon,
                                                        phase,
                                                        latitude_drift=drift)
        else:
            Wf = reference_geometry.path_weights(m.ds,
                                                 m.r_planet,
                                                 m.lat,
                                                 m.lon,
                                                 phase,
                                                 latitude_drift=drift)
        # Wf: (limb, l, j, s, m, k).
        Wf = np.asarray(Wf)
        if q == 0:
            used = np.zeros(Wf.shape[-2:], bool)
        used |= Wf.any(axis=(0, 1, 2, 3))
        ref = np.einsum('aljsmk,smkn->lajn', Wf, full).reshape(
            m.nlat, 2 * m.ntau, -1)
        np.testing.assert_allclose(tau[q], ref, rtol=1e-13, atol=0)
    pm, pk = np.nonzero(used)
    assert np.array_equal(pm, m.pm) and np.array_equal(pk, m.pk)


def test_fast_geometry_matches_geometry_module(atm):
    """Checks fast_transit's ray geometry against geometry.py's.

    fast_transit.ray_geometry / level_geometry duplicate
    geometry.transmission_path_length / transmission_ray_strike_phi /
    transmission_level_weights (which raystrike.py uses); they must agree.
    """
    r_planet = atm.meta['r_bottom']
    ds = ft.ds_from_alt(atm.z)
    dl, phi = ft.ray_geometry(ds, r_planet, atm.lat)
    _, dl_ref = geometry.transmission_path_length(ds, r_planet)
    phi_ref = geometry.transmission_ray_strike_phi(ds, r_planet, atm.lat)
    np.testing.assert_allclose(dl, dl_ref, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(phi, phi_ref, rtol=1e-12, atol=1e-9)
    w, phi = ft.level_geometry(atm.z, r_planet, atm.lat)
    w_ref, phi_ref = geometry.transmission_level_weights(
        r_planet + np.asarray(atm.z), atm.lat)
    # Weights [m] of order 1e6-1e7; the two are algebraically equal but
    # rounded differently (absolute vs radius-relative antiderivatives).
    np.testing.assert_allclose(w, w_ref, rtol=1e-9, atol=1e-3)
    np.testing.assert_allclose(phi, phi_ref, rtol=1e-12, atol=1e-9)


def test_grid_order_is_checked():
    """Checks geometry.check_lat_lon refuses grids the geometry mis-reads."""
    lat, lon = np.array([-60.0, 0.0, 60.0]), np.arange(0.0, 360.0, 30.0)
    geometry.check_lat_lon(lat, lon)
    geometry.check_lat_lon(lat, lon - 180.0)
    for bad_lat, bad_lon in ((lat[::-1], lon), (lat, np.roll(lon, 3)),
                             (lat, np.arange(0.0, 390.0,
                                             30.0)), (np.array([-100.0,
                                                                0.0]), lon)):
        with pytest.raises(ValueError):
            geometry.check_lat_lon(bad_lat, bad_lon)


def test_fine_lon_warns_when_rounded(caplog):
    """Checks fine_lon warns only when the spacing moves by over 1%."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert np.allclose(np.diff(ft.fine_lon(1.25)), 1.25)
        assert not caplog.records
        lon = ft.fine_lon(50.0)
    assert 'does not divide 360' in caplog.text
    assert lon.size == 7


def test_raystrike_window_bucket():
    """Checks the Doppler bracket window rounds up to a power of 2."""
    # pylint: disable-next=protected-access
    assert [raystrike._bucket(w) for w in (0, 1, 4, 5, 33, 64)
           ] == [0, 4, 4, 8, 64, 64]


def test_geometry_gradients_are_finite():
    """Checks d(geometry)/d(radii) is finite, tangent points included."""
    ds = jnp.full(20, 1e5)
    lat = jnp.linspace(-80.0, 80.0, 5)
    r = 7e7 + jnp.linspace(2e6, 0.0, 20)
    grads = [
        jax.grad(lambda d: geometry.transmission_path_length(d, 7e7)[1].sum())(
            ds),
        jax.grad(lambda d: geometry.transmission_ray_strike_phi(d, 7e7, lat).
                 sum())(ds),
        jax.grad(
            lambda x: geometry.transmission_level_weights(x, lat)[0].sum())(r),
        jax.grad(lambda x: geometry.transmission_level_weights(x, lat)[1].sum())
        (r),
    ]
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))


def test_models_sharing_a_table_do_not_interfere(atm, high):
    """Checks a Doppler model built later leaves an earlier one unchanged.

    Transit3D must not pad the shared TableOpacity in place: that would shift
    the first model's spectrum by the second's padding.
    """
    tab = ft.TableOpacity(high.log10_kappa, high.temperatures,
                          high.pressures_log10)
    kw = dict(dtype=np.float64)
    args = (atm.lat, atm.lon, atm.z, atm.meta['r_bottom'], 4.88e8, [0.0],
            high.wavelength_um, tab)
    m1 = ft.Transit3D(*args, **kw)
    T, P = jnp.asarray(atm.temperature), jnp.asarray(atm.pressure)
    before = np.asarray(m1.depth(T, P))
    ft.Transit3D(*args, doppler=True, rotation=False, vmax=5e3, **kw)
    assert np.array_equal(np.asarray(m1.depth(T, P)), before)


def test_fast_shell_c_float32_survives_tiny_pressures(atm, low):
    """Checks shell='c' / 'mid' in float32 stay finite at P ~ 1e-28 Pa."""
    P = np.array(atm.pressure, float)
    P[..., 0] = 1e-28
    P[..., 1] = 1e-27
    thin = dataclasses.replace(atm, pressure=P)
    for shell in ('c', 'mid'):
        m = ft.Transit3D(atm.lat,
                         atm.lon,
                         atm.z,
                         atm.meta['r_bottom'],
                         4.88e8, [0.0],
                         low.wavelength_um,
                         ft.TableOpacity(low.log10_kappa, low.temperatures,
                                         low.pressures_log10),
                         shell=shell)
        d = m.depth(jnp.asarray(thin.temperature, jnp.float32),
                    jnp.asarray(thin.pressure, jnp.float32))
        assert np.all(np.isfinite(np.asarray(d)))
