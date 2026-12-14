"""Tests of gray decks, the planet radius and the limb depths in transmission."""
import dataclasses

import numpy as np
import pytest

from striker import results
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import fast_transit as ft

import conftest
import test_transmission_doppler as td


@pytest.mark.parametrize('kw', [
    dict(dtype=np.float64),
    dict(dtype=np.float64, phase=[-5.0, 0.0, 5.0]),
    dict(backend='raystrike'),
    dict(dtype=np.float64, clouds=clouds.gray_deck(1e-2)),
])
def test_limb_depths_average_to_the_depth(atm, low, kw):
    """Checks depth = (evening + morning) / 2, and each is a real depth."""
    s = spectra.transmission(atm, low, conftest.R_STAR, verbose=False, **kw)
    e, m = s.depth_evening_ppm, s.depth_morning_ppm
    assert e.shape == m.shape == s.depth_ppm.shape
    np.testing.assert_allclose((e + m) / 2, s.depth_ppm, rtol=1e-12)
    # Different limbs, not a copy.
    assert np.abs(e - m).max() > 1.0


def test_limb_depths_round_trip(atm, low, tmp_path):
    """Checks the limb depths are saved and loaded."""
    s = spectra.transmission(atm, low, conftest.R_STAR, verbose=False)
    back = results.load(s.save(tmp_path / 's.h5'))
    np.testing.assert_array_equal(back.depth_evening_ppm, s.depth_evening_ppm)
    np.testing.assert_array_equal(back.depth_morning_ppm, s.depth_morning_ppm)


def test_limb_map_reproduces_the_depth(atm, low):
    """Checks LimbMap.depth_ppm() is the model's depth, deck included."""
    deck = [clouds.gray_deck(1e-2)]
    m = spectra.TransmissionModel(atm,
                                  low,
                                  conftest.R_STAR,
                                  phase=[-5.0, 5.0],
                                  dtype=np.float64)
    for cl in (None, deck):
        lm = m.limb_map(atm, clouds=cl)
        nq, nlimb, nlat, nt, nw = lm.transmittance.shape
        assert (nq, nlimb, nlat, nw) == (2, 2, atm.lat.size, low.lambdas.size)
        assert lm.radius_m.shape == (nt,) and lm.area_m2.shape == (nlat, nt)
        np.testing.assert_allclose(lm.depth_ppm(),
                                   m(atm, clouds=cl).depth_ppm,
                                   rtol=1e-12)
    # The morning (west) limb leads at ingress: position angle = latitude.
    np.testing.assert_allclose(lm.position_angle_rad[1], np.radians(atm.lat))


# Thin gas (the default table is opaque to the top) so a deck at 1e-3 bar
# shows in the depth.
DECK_BAR = 1e-3


def _deck_depth(atm, tab):
    clear = spectra.transmission(atm, tab, td.R_STAR, verbose=False,
                                 dtype=np.float64).depth_ppm[0]
    deck = spectra.transmission(atm, tab, td.R_STAR,
                                clouds=[clouds.gray_deck(DECK_BAR)],
                                verbose=False, dtype=np.float64).depth_ppm[0]
    return clear, deck


def test_deck_with_one_longitude_column_is_not_dropped():
    """One column makes the deck's slope along the ray 0 / 0: NaN, and the
    deck was silently ignored (the depth of the clear atmosphere)."""
    tab = td._line_table(nw=5, scale=1e-4)
    clear, deck_one = _deck_depth(td._atm([0.0]), tab)
    _, deck_many = _deck_depth(td._atm(np.arange(8) * 45.0), tab)
    assert (deck_many - clear).min() > 500.0
    np.testing.assert_allclose(deck_one, deck_many, rtol=1e-12)


def test_deck_at_a_pole_row_does_not_turn_longitude_noise_into_a_slope():
    """A row at latitude 90 has cos(lat) = 6e-17: a 1e-12 relative pressure
    noise between its columns gave the deck a huge slope, a wall along the
    whole row (+461 ppm)."""
    tab = td._line_table(nw=5, scale=1e-4)
    lon = np.arange(8) * 45.0
    out = []
    for noise in (0.0, 1e-12):
        atm = td._atm(lon, nlat=9, nz=30)
        atm.lat[:] = np.linspace(-90.0, 90.0, 9)
        for row in (0, -1):
            atm.pressure[row] *= (1 + noise * np.cos(np.radians(lon)))[:,
                                                                         None]
        out.append(_deck_depth(atm, tab)[1])
    np.testing.assert_allclose(out[1], out[0], rtol=1e-9)


def test_deck_inside_a_top_layer_at_zero_pressure_is_found():
    """A model top at P = 0 (read as P_FLOOR by prepare) made the deck's
    interpolation inf / inf: NaN altitude, and the deck was ignored."""
    atm = td._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, td._line_table(nw=5),
                                      td.R_STAR, dtype=np.float64).model
    pressure = atm.pressure.copy()
    pressure[..., 0] = 0.0
    z_deck = np.asarray(model.deck_top_altitude(pressure, np.array([1e-4])))
    assert np.isfinite(z_deck).all()
    assert (z_deck <= model.alt[0]).all() and (z_deck >= model.alt[1]).all()


def test_model_refuses_an_atmosphere_with_another_bottom_radius():
    """The model keeps the radius it was built with; a reused model gave the
    old radius's spectrum (21695 ppm instead of 25815) with no warning."""
    atm = td._atm(np.arange(8) * 45.0, nz=12)
    model = spectra.TransmissionModel(atm, td._line_table(nw=5), td.R_STAR,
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
    atm = td._atm(np.arange(8) * 45.0, nz=12)
    r0 = atm.meta['r_bottom']
    model = spectra.TransmissionModel(atm, td._line_table(nw=5), td.R_STAR,
                                      r_planet=r0, dtype=np.float64)
    want = model(atm).depth_ppm
    for meta in (dict(atm.meta, r_bottom=0.9 * r0), {}):
        other = dataclasses.replace(atm, meta=meta)
        np.testing.assert_array_equal(model(other).depth_ppm, want)


@pytest.mark.parametrize('shell', ['c', 'mid'])
def test_star_check_uses_the_outer_radius_of_the_top_shell(shell):
    """The disc weights of shell 'c' / 'mid' reach r_planet + sum(ds), above
    the top level: with r_planet + z.max() < r_star <= that radius the check
    passed and the weights and the depth were NaN."""
    r_planet, r_star = 7e7, 1.0e8
    atm = td._atm([0.0, 90.0], nz=2, ztop=2.5e7)
    tab = td._line_table(nw=5)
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
