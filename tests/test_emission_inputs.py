"""Input handling of the emission forward model: emitting_radius given as
radii (tuple, list or array), a mistyped method, a single-longitude grid,
and a Doppler trim that leaves no wavelength.
"""
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.rt import flux

LAM = np.array([2e-6, 3e-6, 4.5e-6])
RADII = [6.6e7, 6.7e7, 6.8e7]


def _warm(lat, lon, z):
    del lat
    return 900.0 + 900.0 * np.exp(-z / 2e6) + 100.0 * np.cos(np.radians(lon))


@pytest.fixture(scope='module')
def atm():
    return ae.atmosphere(6, 12, 16, _warm, 1.2e7)


@pytest.fixture(scope='module')
def opac():
    return ae.opacity_table(8.7e-30, LAM)


def _emission(atm_, opac, **kw):
    return spectra.emission(atm_, opac, ae.R_STAR, ae.T_STAR, verbose=False,
                            **kw)


def _phase_curve(atm_, opac, **kw):
    return spectra.phase_curve(atm_, opac, ae.R_STAR, ae.T_STAR,
                               phases=[90.0, 180.0], verbose=False, **kw)


def test_radii_as_tuple_list_and_array_agree(atm, opac):
    """A tuple of radii is radii, not a precomputed geometry."""
    ref = _emission(atm, opac, emitting_radius=np.array(RADII))
    for radii in (RADII, tuple(RADII)):
        got = _emission(atm, opac, emitting_radius=radii)
        np.testing.assert_array_equal(got.fp_fs_ppm, ref.fp_fs_ppm)
        np.testing.assert_array_equal(got.emitting_radius_m, RADII)


@pytest.mark.parametrize('slant_sampling', [True, False])
def test_phase_curve_radii_match_emission(atm, opac, slant_sampling):
    pc = _phase_curve(atm, opac, emitting_radius=tuple(RADII),
                      slant_sampling=slant_sampling)
    for k, phase in enumerate(pc.phase_deg):
        one = _emission(atm, opac, phase=phase, emitting_radius=RADII,
                        slant_sampling=slant_sampling)
        np.testing.assert_allclose(pc.fp_fs_ppm[k], one.fp_fs_ppm, rtol=1e-5)


def test_phase_curve_refuses_a_mistyped_method(atm, opac):
    with pytest.raises(ValueError, match="'limbs'"):
        _phase_curve(atm, opac, emitting_radius='limbs')


@pytest.mark.parametrize('bad', [-6.6e7, 0.0, np.nan, np.inf])
@pytest.mark.parametrize('slant_sampling', [True, False])
def test_phase_curve_refuses_bad_radii(atm, opac, bad, slant_sampling):
    with pytest.raises(ValueError, match='finite and positive'):
        _phase_curve(atm, opac, emitting_radius=np.full(3, bad),
                     slant_sampling=slant_sampling)


def test_phase_curve_refuses_radii_of_the_wrong_shape(atm, opac):
    with pytest.raises(ValueError, match=r'broadcast to \(nphase, nw\)'):
        _phase_curve(atm, opac, emitting_radius=np.full(5, 6.6e7))


def test_emission_names_the_bad_radius(atm, opac):
    with pytest.raises(ValueError, match='-66000000'):
        _emission(atm, opac, emitting_radius=np.full(3, -6.6e7))
    with pytest.raises(ValueError, match=r'shape \(3,\).*not \(2,\)'):
        _emission(atm, opac, emitting_radius=np.full(2, 6.6e7))


@pytest.mark.parametrize('phase', [0.0, 60.0, 180.0, 270.0])
def test_one_longitude_column_is_always_visible(phase):
    """A single column spans every longitude: a uniform intensity gives its
    flux pi at any phase (it had no weight on the nightside)."""
    weight, solid = flux.projected_area_weights([-30.0, 30.0], [0.0], phase)
    assert float(solid) > 0.0
    uniform = flux.disc_flux(np.ones(weight.shape), weight, solid)
    np.testing.assert_allclose(float(uniform), np.pi, rtol=1e-12)


def test_longitude_gaps_over_180_degrees_are_refused():
    """Checks projected_area_weights refuses a grid with a gap over 180 deg
    (across the wrap too): its weights missed part of the visible hemisphere
    (a sum of 0 at phase 0 for 0, 10, 20 deg). A gap of exactly 180 deg is
    exact: the weights sum to pi at every phase."""
    for lon in ([0.0, 90.0], [0.0, 10.0, 20.0], [0.0, 181.0]):
        with pytest.raises(ValueError, match='deg gap'):
            flux.projected_area_weights([-30.0, 30.0], lon, 0.0)
    for lon in ([0.0, 180.0], [10.0, 100.0, 190.0]):
        for phase in (0.0, 37.0, 90.0, 250.0):
            _, solid = flux.projected_area_weights([-30.0, 30.0], lon, phase)
            np.testing.assert_allclose(float(solid), np.pi, rtol=1e-12)


def test_one_longitude_emission_runs_on_the_nightside(opac):
    """A grid with one longitude is the same seen from the opposite side (it
    raised 'no longitude column is visible' at phase 0)."""
    one = ae.atmosphere(4, 1, 16, _warm, 1.2e7)
    night, day = (
        _emission(one, opac, phase=phase, emitting_radius='top').thermal_flux
        for phase in (0.0, 180.0))
    np.testing.assert_allclose(night, day, rtol=1e-6)


def test_contribution_refuses_when_the_doppler_trim_leaves_nothing(atm, opac):
    with pytest.raises(ValueError, match='no wavelength is left'):
        spectra.emission_contribution(atm, opac, ae.R_STAR, ae.T_STAR, 180.0,
                                      by='lat', wavelength_stride=10,
                                      doppler=True,
                                      rotation_period_days=3.0,
                                      verbose=False)
