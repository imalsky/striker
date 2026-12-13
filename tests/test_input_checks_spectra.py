"""Tests for the argument and output checks of the spectra functions.

One test per mistake found by the input-fuzzing review (REDTEAM_FUZZ.md,
sections 1-3) on the spectrum side: impossible arguments and results raise
ValueError, suspicious ones log a warning with a unit hint. Everything runs
on a tiny synthetic atmosphere and opacity table (no tutorial data).
"""
import dataclasses
import logging

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.rt import emission
from striker.rt import fast_transit
from striker.rt import flux
from striker.atmosphere import gcm
from striker import opacity
from striker.rt import raystrike
from striker import spectra
from striker.rt import transmission

R_STAR = 0.701 * 6.957e8  # [m]
T_STAR = 4650.0  # [K]
A_ORBIT = 0.0384 * 1.496e11  # [m]
R_PLANET = 7e7  # [m]
GAS_CONSTANT, GRAVITY, T_GAS = 3500.0, 10.0, 1000.0
SCALE_HEIGHT = GAS_CONSTANT * T_GAS / GRAVITY  # [m]
SPEED_OF_LIGHT = 299792458.0  # [m/s]


def _atm(wind=0.0, **meta):
    """An isothermal hydrostatic 4 x 8 x 20 atmosphere, 1e7 to 0.1 Pa.

    Args:
        wind: Uniform eastward wind [m/s].
        **meta: Entries to add to (or replace in) meta.

    Returns:
        A gcm.Atmosphere.
    """
    lat = np.array([-67.5, -22.5, 22.5, 67.5])
    lon = np.arange(0.0, 360.0, 45.0)
    z = np.linspace(SCALE_HEIGHT * np.log(1e8), 0.0, 20)
    shape = (lat.size, lon.size, z.size)
    p = np.broadcast_to(1e7 * np.exp(-z / SCALE_HEIGHT), shape).copy()
    meta = dict(
        dict(r_bottom=R_PLANET,
             gravity=GRAVITY,
             gas_constant=GAS_CONSTANT,
             omega=2 * np.pi / (3.0 * 86400.0)), **meta)
    return gcm.Atmosphere(lat,
                          lon,
                          z,
                          p,
                          np.full(shape, T_GAS),
                          np.full(shape, float(wind)),
                          np.zeros(shape),
                          meta=meta)


@pytest.fixture(name='atm')
def _atm_fixture():
    """The synthetic atmosphere, without winds."""
    return _atm()


@pytest.fixture(name='opac', scope='module')
def _opac_fixture():
    """A 3 T x 4 P x 20 wavelength table, ln-uniform from 1 to 2 um.

    kappa = 1e-8 P [1/m, P in Pa] with a small wavelength ripple, so the
    atmosphere turns opaque partway down.
    """
    T = np.array([500.0, 1000.0, 1500.0])
    P = np.array([1e-2, 1e1, 1e4, 1e8])
    lam = 1e-6 * np.exp(np.linspace(0.0, np.log(2.0), 20))
    log10_kappa = (np.log10(P)[None, :, None] - 8.0 +
                   0.3 * np.sin(np.arange(lam.size))[None, None, :] + np.zeros(
                       (T.size, 1, 1)))
    return opacity.OpacityTable(T, P, lam, log10_kappa)


def _transmission(atm, opac, r_star=R_STAR, **kw):
    """transmission() on the synthetic inputs, quietly."""
    return spectra.transmission(atm, opac, r_star, verbose=False, **kw)


def _emission(atm, opac, r_star=R_STAR, t_star=T_STAR, **kw):
    """emission() on the synthetic inputs, quietly."""
    return spectra.emission(atm, opac, r_star, t_star, verbose=False, **kw)


# ------------------------------------------------------------- baselines


@pytest.mark.parametrize('phase', ['10', True, [0.0, '10'], None])
def test_a_phase_that_is_not_a_number_raises(atm, opac, phase):
    """Checks a string or bool phase is refused (float() read '10' as 10.0
    and True as 1.0)."""
    with pytest.raises(ValueError, match='phase must be a number'):
        _transmission(atm, opac, phase=phase)


def test_valid_inputs_run_quietly(atm, opac, caplog):
    """Checks good inputs give finite spectra and no warnings."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        for backend in ('fast', 'raystrike'):
            for doppler in (False, True):
                d = _transmission(atm, opac, backend=backend,
                                  doppler=doppler).depth_ppm
                assert np.all(np.isfinite(d)) and np.all(d > 0)
        e = _emission(atm,
                      opac,
                      orbital_distance=A_ORBIT,
                      clouds=clouds.gray_deck(1e-2, kappa=1e-2, albedo=0.9))
        assert np.all(np.isfinite(e.fp_fs_ppm))
        assert np.all(e.reflected_flux > 0)
        pc = spectra.phase_curve(atm,
                                 opac,
                                 R_STAR,
                                 T_STAR,
                                 phases=[0.0, 90.0, 180.0],
                                 verbose=False)
        assert np.all(np.isfinite(pc.fp_fs_ppm))
    assert not caplog.records, caplog.text


# --------------------------------------------- section 1: impossible results


@pytest.mark.parametrize(
    'r_star',
    [
        0.701,  # in R_sun
        R_STAR / 1e3,  # in km
        5e7,  # smaller than the planet
    ])
def test_star_smaller_than_planet_raises(atm, opac, r_star):
    """Checks r_star in R_sun or km, or below the planet's radius, raises."""
    with pytest.raises(ValueError, match='not smaller than the star'):
        _transmission(atm, opac, r_star=r_star)
    with pytest.raises(ValueError, match='not smaller than the star'):
        _emission(atm, opac, r_star=r_star)


def test_r_star_in_r_sun_also_warns(atm, opac, caplog):
    """Checks r_star = 0.701 (R_sun) gets the unit hint."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        with pytest.raises(ValueError):
            _transmission(atm, opac, r_star=0.701)
    assert 'R_sun = 6.957e8 m' in caplog.text


@pytest.mark.parametrize('r_star', [0.0, -R_STAR, np.nan, np.inf])
def test_r_star_must_be_positive_and_finite(atm, opac, r_star):
    """Checks r_star <= 0 or non-finite raises."""
    with pytest.raises(ValueError, match='r_star must be a finite, positive'):
        _transmission(atm, opac, r_star=r_star)


def test_negative_r_planet_raises(atm, opac):
    """Checks the r_planet=-6.5e7 override raises (was 14336 ppm)."""
    with pytest.raises(ValueError, match='r_planet must be a finite'):
        _transmission(atm, opac, r_planet=-6.5e7)
    with pytest.raises(ValueError, match='r_planet must be a finite'):
        spectra.TransmissionModel(atm, opac, R_STAR, r_planet=-6.5e7)


@pytest.mark.parametrize('r_planet, hint', [(0.91, 'R_Jup'), (7e9, 'not cm')])
def test_r_planet_in_wrong_units_warns(atm, opac, caplog, r_planet, hint):
    """Checks r_planet in R_J (0.91) or cm gets a unit hint."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(atm, opac, r_star=1e10, r_planet=r_planet)
    assert 'r_planet' in caplog.text and hint in caplog.text


def test_nan_phase_raises(atm, opac):
    """Checks transmission / emission with phase=nan raise (was NaN)."""
    with pytest.raises(ValueError, match='phase must be finite'):
        _transmission(atm, opac, phase=np.nan)
    with pytest.raises(ValueError, match='phase must be finite'):
        _transmission(atm, opac, phase=[0.0, np.nan])
    with pytest.raises(ValueError, match='phase must be finite'):
        _emission(atm, opac, phase=np.nan)


@pytest.mark.parametrize('backend', ['fast', 'raystrike'])
def test_winds_faster_than_light_raise(opac, backend):
    """Checks Doppler with winds above c raises (was a NaN spectrum)."""
    with pytest.raises(ValueError, match='line-of-sight speeds'):
        _transmission(_atm(wind=4e8),
                      opac,
                      backend=backend,
                      doppler=True,
                      rotation=False)


def test_emission_winds_faster_than_light_raise(opac):
    """Checks emission with Doppler and winds above c raises."""
    with pytest.raises(ValueError, match='line-of-sight speeds'):
        _emission(_atm(wind=4e8), opac, doppler=True, rotation=False)


def test_raystrike_checks_its_own_speeds(opac):
    """Checks raystrike's own guard on the line-of-sight speeds."""
    atm = _atm(wind=4e8)
    with pytest.raises(ValueError, match='line-of-sight speeds'):
        raystrike.build_raystrike_tau(atm.pressure,
                                      atm.temperature,
                                      atm.vel_ew,
                                      atm.vel_ns,
                                      atm.lat,
                                      atm.lon,
                                      R_PLANET,
                                      fast_transit.ds_from_alt(atm.z),
                                      opac.lambdas,
                                      opac,
                                      opac.log10_kappa,
                                      90.0,
                                      270.0,
                                      doppler=True,
                                      rotation=False,
                                      shell='linear')


def test_model_checks_new_winds_on_each_call(atm, opac):
    """Checks a TransmissionModel call with faster-than-light winds raises."""
    model = spectra.TransmissionModel(atm, opac, R_STAR, doppler=True)
    with pytest.raises(ValueError, match='line-of-sight speeds'):
        model(_atm(wind=4e8))


@pytest.mark.parametrize('t_star', [0.0, -4650.0, np.nan])
def test_emission_needs_a_positive_t_star(atm, opac, t_star):
    """Checks emission with t_star <= 0 raises (was inf)."""
    with pytest.raises(ValueError, match='t_star must be'):
        _emission(atm, opac, t_star=t_star)


@pytest.mark.parametrize(
    'distance',
    [
        0.0384,  # in AU (was Fp/Fs 4.6e23 ppm)
        1e8,  # inside the star (was 67,000 ppm)
        np.nan,
    ])
def test_orbital_distance_inside_the_star_raises(atm, opac, distance):
    """Checks orbital_distance <= r_star (e.g. in AU) raises."""
    with pytest.raises(ValueError, match='1 AU = 1.496e11 m'):
        _emission(atm,
                  opac,
                  orbital_distance=distance,
                  clouds=clouds.gray_deck(1e-2, albedo=0.9))


def test_small_orbital_distance_warns(atm, opac, caplog):
    """Checks an orbital_distance just above r_star gets a unit hint."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        emission.setup(atm,
                       opac,
                       R_STAR,
                       T_STAR,
                       orbital_distance=6e8,
                       clouds=clouds.gray_deck(1e-2, albedo=0.9))
    assert 'orbital_distance=6e+08 m' in caplog.text


def test_omega_given_as_a_period_raises_and_warns(opac, caplog):
    """Checks meta['omega'] = 3.21 (a period in days) with Doppler.

    It was v_rot ~ 0.7 c and a silently wrong depth; now the speed raises,
    after a warning naming the likely mistake.
    """
    atm = _atm(omega=3.21)
    with caplog.at_level(logging.WARNING, logger='striker'):
        with pytest.raises(ValueError, match='line-of-sight speeds'):
            _transmission(atm, opac, doppler=True)
    assert 'is it a period' in caplog.text


@pytest.mark.parametrize('omega', [0.0, -1e-5, np.nan])
def test_omega_must_be_positive(opac, omega):
    """Checks a meta['omega'] <= 0 or NaN raises when it is used."""
    with pytest.raises(ValueError, match='omega'):
        _transmission(_atm(omega=omega), opac, doppler=True)


def test_very_short_rotation_period_raises(atm, opac):
    """Checks rotation_period_days=1e-4 (v_rot ~ 5e7 m/s) raises."""
    for backend in ('fast', 'raystrike'):
        with pytest.raises(ValueError, match='line-of-sight speeds'):
            _transmission(atm,
                          opac,
                          backend=backend,
                          doppler=True,
                          rotation_period_days=1e-4)
    with pytest.raises(ValueError, match='line-of-sight speeds'):
        _emission(atm, opac, doppler=True, rotation_period_days=1e-4)


def test_impossible_depths_raise():
    """Checks the output check on non-finite or > 1e6 ppm depths."""
    # pylint: disable=protected-access
    check_depth = transmission._check_depth
    with pytest.raises(ValueError, match='not finite'):
        check_depth(np.array([100.0, np.nan]))
    with pytest.raises(ValueError, match='not finite'):
        check_depth(np.ones(3), np.array([[0.0, np.inf, 0.0]]))
    with pytest.raises(ValueError, match='more than the whole star'):
        check_depth(np.array([100.0, 2e6]))
    with pytest.raises(ValueError, match='t_star'):
        emission._check_output('emission', np.array([1.0, np.inf]))


# ------------------------------- section 2: possible but probably wrong


@pytest.mark.parametrize('p_top_bar', [-1e-2, 0.0, np.nan])
def test_gray_deck_needs_a_positive_top_pressure(p_top_bar):
    """Checks gray_deck(-1e-2) raises (made the atmosphere opaque)."""
    with pytest.raises(ValueError, match='p_top_bar'):
        clouds.gray_deck(p_top_bar)


@pytest.mark.parametrize('kappa', [0.0, -1.0, np.inf])
def test_gray_deck_needs_a_positive_kappa(kappa):
    """Checks gray_deck with kappa <= 0 or inf raises."""
    with pytest.raises(ValueError, match='kappa'):
        clouds.gray_deck(1e-2, kappa=kappa)


def test_haze_cross_section_in_cm2_warns(caplog):
    """Checks power_law_haze warns for a cross section that looks like cm^2."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        clouds.power_law_haze(1e-30)
        assert not caplog.records
        clouds.power_law_haze(1e-18)
    assert 'cm^2' in caplog.text


@pytest.mark.parametrize('phase', [0.5, 1.0, np.pi])
def test_emission_phase_not_in_degrees_warns(atm, opac, caplog, phase):
    """Checks emission phase=0.5 (fraction) or pi (radians) warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        emission.setup(atm, opac, R_STAR, T_STAR, phase=phase)
    assert 'emission phases are in degrees' in caplog.text


@pytest.mark.parametrize('phase', [0.25, np.pi / 2, np.pi])
def test_transmission_phase_not_in_degrees_warns(atm, opac, caplog, phase):
    """Checks transmission phase=0.25 or pi/2 warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(atm, opac, phase=phase)
    assert 'transmission phases are in degrees' in caplog.text


def test_transit_phase_scan_does_not_warn(atm, opac, caplog):
    """Checks small in-transit phases [deg] (a scan through 0) don't warn."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(atm, opac, phase=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
        _transmission(atm, opac, phase=0.2)
    assert 'transmission phases are in degrees' not in caplog.text


def test_transmission_phases_all_fractions_warn(atm, opac, caplog):
    """Checks several phases all in (0, 1] (orbit fractions) warn."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(atm, opac, phase=np.array([0.1, 0.2, 0.3]))
    assert 'transmission phases are in degrees' in caplog.text


@pytest.mark.parametrize('frac', [30.0, -0.3, 1.5, np.nan])
def test_incident_frac_must_be_a_fraction(atm, opac, frac):
    """Checks incident_frac=30 (percent) or -0.3 raises.

    -0.3 used to give the same reflected light as +0.3 (two_stream took
    abs() of the upward flux).
    """
    with pytest.raises(ValueError, match='incident_frac'):
        _emission(atm,
                  opac,
                  orbital_distance=A_ORBIT,
                  incident_frac=frac,
                  clouds=clouds.gray_deck(1e-2, albedo=0.9))


def test_fast_winds_warn(opac, caplog):
    """Checks 30 km/s winds (km/s for m/s?) warn with Doppler on."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(_atm(wind=3e4), opac, doppler=True, rotation=False)
    assert 'line-of-sight speeds reach 30000 m/s' in caplog.text


def test_long_rotation_period_warns(atm, opac, caplog):
    """Checks a rotation period over 1000 days (in seconds?) warns."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transmission(atm, opac, doppler=True, rotation_period_days=2.8e5)
    assert 'is it in days' in caplog.text


# ---------------------------------- section 3: clearer messages


@pytest.mark.parametrize('period', [0.0, -3.0, np.inf])
@pytest.mark.parametrize('backend', ['fast', 'raystrike'])
def test_rotation_period_must_be_positive(atm, opac, backend, period):
    """Checks rotation_period_days <= 0 raises a clear ValueError.

    The fast backend gave an OverflowError for 0 and a confusing vmax
    message for negative periods.
    """
    with pytest.raises(ValueError, match='rotation_period_days must be'):
        _transmission(atm,
                      opac,
                      backend=backend,
                      doppler=True,
                      rotation_period_days=period)


def test_transit3d_checks_its_rotation_period(atm, opac):
    """Checks fast_transit.Transit3D rejects p_rot <= 0 itself."""
    tab = fast_transit.TableOpacity(opac.log10_kappa, opac.temperatures,
                                    opac.pressures_log10)
    with pytest.raises(ValueError, match='rotation_period_days must be'):
        fast_transit.Transit3D(atm.lat,
                               atm.lon,
                               atm.z,
                               R_PLANET,
                               R_STAR,
                               0.0,
                               opac.wavelength_um,
                               tab,
                               doppler=True,
                               p_rot=0.0)


def test_check_covers_gets_the_native_mask(atm, opac, monkeypatch):
    """Checks the spectra pass atmosphere.native_mask to check_covers."""
    seen = []

    def check_covers(self, temperature, pressure, mask=None, verbose=True):
        del self, temperature, pressure, verbose
        seen.append(mask)
        return True

    monkeypatch.setattr(opacity.OpacityTable, 'check_covers', check_covers)
    # Each column's native data ends half way up.
    top = np.full(atm.pressure.shape[:2], atm.z[atm.z.size // 2])
    a = dataclasses.replace(atm, native_top_z=top)
    assert a.native_mask is not None and not a.native_mask.all()
    _transmission(a, opac)
    spectra.TransmissionModel(a, opac, R_STAR)(a)
    emission.setup(a, opac, R_STAR, T_STAR)
    assert len(seen) == 3
    for mask in seen:
        assert np.array_equal(mask, a.native_mask)


def test_r_star_in_cm_warns(caplog):
    """Checks a stellar radius in cm (4.9e10) warns about the disc ratio."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        flux.check_star_and_planet(4.88e10, 6.6e7, 6.9e7)
    assert 'is r_star in cm?' in caplog.text


def test_earth_around_the_sun_does_not_warn(caplog):
    """Checks a small but real planet/star ratio stays quiet."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        flux.check_star_and_planet(6.957e8, 6.371e6, 6.45e6)
    assert 'r_star in cm' not in caplog.text
