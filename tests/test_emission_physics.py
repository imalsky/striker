"""Emission against known answers: analytic atmospheres, exact gray opacity.

The references are exact: a blackbody, the silhouette of an isothermal
planet, the geometric albedo of a semi-infinite isotropic scatterer
(Chandrasekhar's H-function) and the Lambert phase function.
"""
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import two_stream


def _emission(atm, opac, **kw):
    """spectra.emission on the analytic star, quietly, in float64."""
    return spectra.emission(atm,
                            opac,
                            ae.R_STAR,
                            ae.T_STAR,
                            verbose=False,
                            dtype=np.float64,
                            **kw)


def _hot_bottom(lat, lon, z):
    """1800 K at the bottom, ~900 K at the top."""
    del lat, lon
    return 900.0 + 900.0 * np.exp(-z / 2e6)


@pytest.mark.parametrize('log_sigma', [-32, -34, -36, -40])
def test_thin_bottom_stays_within_the_column(log_sigma):
    """Checks T_b stays between the column's coldest and hottest T.

    The bottom boundary's diffusion term mu dB/dtau used to diverge as the
    bottom layer turned transparent (T_b of millions of K).
    """
    lam = np.array([4.5e-6, 4.50001e-6])
    atm = ae.atmosphere(8, 16, 40, _hot_bottom, 1.2e7)
    e = _emission(atm, ae.opacity_table(10.0**log_sigma, lam))
    tb = ae.brightness_temperature(lam[0],
                                   np.asarray(e.thermal_flux)[0] / np.pi)
    assert atm.temperature.min() - 1.0 <= tb <= atm.temperature.max() + 1.0


def test_isothermal_flux_matches_the_silhouette():
    """Checks an isothermal planet's Fp/Fs against B(T) pi R_transit^2.

    'transit' is exact; 'limb' (the limb rays' own emission) to ~1e-3;
    'tau=2/3' is within 1%; 'top' (the top of a grid that reaches far above
    the photosphere) is >10% too bright.
    """
    atm = ae.atmosphere(8, 16, 60, lambda la, lo, z: 1500.0 + 0 * z, 1.6e7)
    lam = np.array([2.0e-6, 2.00001e-6])
    opac = ae.opacity_table(8.7e-30, lam)
    depth = np.asarray(
        spectra.transmission(atm,
                             opac,
                             ae.R_STAR,
                             phase=180.0,
                             dtype=np.float64,
                             verbose=False).depth_ppm)
    exact = (1e6 * ae.planck(lam, 1500.0) / ae.planck(lam, ae.T_STAR) * 1e-6 *
             depth)
    ratio = {
        m: np.asarray(_emission(atm, opac, emitting_radius=m).fp_fs_ppm) / exact
        for m in ('transit', 'limb', 'tau=2/3', 'top')
    }
    np.testing.assert_allclose(ratio['transit'], 1.0, rtol=1e-6)
    np.testing.assert_allclose(ratio['limb'], 1.0, rtol=2e-3)
    np.testing.assert_allclose(ratio['tau=2/3'], 1.0, rtol=0.01)
    assert np.all(ratio['top'] > 1.1)


def _deck_albedo(albedo, stellar_angle='local', phase=180.0):
    """Ag of an opaque deck at 0.1 bar under transparent gas, at 0.5 um."""
    lam = np.array([0.5e-6, 0.50001e-6])
    atm = ae.atmosphere(16, 32, 60, _hot_bottom, 1.2e7)
    e = _emission(atm,
                  ae.opacity_table(1e-45, lam),
                  phase=phase,
                  clouds=[clouds.gray_deck(0.1, albedo=albedo)],
                  orbital_distance=ae.ORBIT,
                  stellar_angle=stellar_angle)
    return (np.asarray(e.reflected_flux)[0] /
            (np.pi * ae.planck(lam[0], ae.T_STAR)) * (ae.ORBIT / ae.R_STAR)**2)


@pytest.mark.parametrize('albedo, exact, tol', [(1.0, 0.689, 0.10),
                                                (0.9, 0.310, 0.06)])
def test_geometric_albedo_of_a_white_deck(albedo, exact, tol):
    """Checks Ag of a semi-infinite isotropic scatterer (H-function values).

    Each column reflects isotropically (two-stream's hemispheric mean):
    a few % low for a conservative scatterer, ~+5% at w0 = 0.9.
    """
    assert _deck_albedo(albedo) == pytest.approx(exact, rel=tol)


def test_reflected_phase_curve_is_lambert_like():
    """Checks reflected light at quadrature against a Lambert sphere.

    With the star's angle per column, a conservative deck at phase 90 gives
    ~1/pi of its eclipse value; with the C code's single angle for the
    whole disc it gave nothing.
    """
    full = _deck_albedo(1.0)
    lambert = 1.0 / np.pi
    assert _deck_albedo(1.0, phase=90.0) / full == pytest.approx(lambert,
                                                                 rel=0.05)
    assert _deck_albedo(1.0, stellar_angle='phase', phase=90.0) < 1e-6 * full


def test_opaque_white_deck_hides_the_interior():
    """Checks a conservative opaque deck lets no interior light through.

    With every layer capped at dtau = 30, the hot interior's light used to
    diffuse through (T_b 1277 K at 0.5 um over a 975 K deck).
    """
    lam = np.array([0.5e-6, 0.50001e-6])
    atm = ae.atmosphere(16, 32, 60, _hot_bottom, 1.2e7)
    e = _emission(atm,
                  ae.opacity_table(1e-45, lam),
                  clouds=[clouds.gray_deck(0.1, albedo=1.0)])
    tb = ae.brightness_temperature(lam[0],
                                   np.asarray(e.thermal_flux)[0] / np.pi)
    assert tb < 975.0


def test_planck_takes_float32():
    """Checks planck_nu stays finite for float32 frequencies.

    A float32 temperature selects a float32 result, which cannot hold B ~
    1e-75 at this h nu / k T = 160: it is 0 there, and must stay finite.
    """
    nu = np.float32(ae.C / 0.3e-6)
    b = two_stream.planck_nu(nu, 300.0)
    assert np.isfinite(float(b)) and float(b) > 0
    assert np.isfinite(float(two_stream.planck_nu(nu, np.float32(300.0))))


def _plane_albedo(dtau, w0, g0, mu_0):
    """A column's plane albedo from two_stream (reflected flux / mu_0 F)."""
    star, a, lam = 5000.0, 7e9, 0.5e-6
    f_inc = np.pi * ae.planck(lam, star) * (7e8 / a)**2
    _, rf = two_stream.two_stream(np.atleast_2d(dtau),
                                  w0,
                                  g0,
                                  20.0,
                                  lam,
                                  180.0,
                                  1.0,
                                  star,
                                  7e8,
                                  a,
                                  mu_0=np.atleast_1d(mu_0))
    return np.pi * np.asarray(rf) / (np.atleast_1d(mu_0) * f_inc)


def test_plane_albedo_conserves_energy():
    """Checks no column reflects more starlight than it receives.

    The emergent reflected flux used the flux at the bottom of the top
    layer (plane albedos up to 1.29).
    """
    mus = np.array([0.05, 0.5, 1.0])
    worst = 0.0
    for w0 in (1 - 1e-6, 0.9):
        for g0 in (0.0, 0.8, -0.5):
            for top in (1e-6, 1.0, 1e4):
                for rest in (1e-6, 1.0, 1e3):
                    dtau = np.r_[top, np.full(29, rest)][None].repeat(3, 0)
                    worst = max(worst,
                                float(_plane_albedo(dtau, w0, g0, mus).max()))
    assert worst <= 1.0


def test_thin_slab_reflects_little():
    """Checks a slab of tau = 1e-4 reflects ~w0 tau, not a fake source.

    The bottom boundary dropped the direct beam's term (albedo 0.067 here,
    670x too high).
    """
    dtau = np.full(60, 1e-4 / 60)
    assert _plane_albedo(dtau, 0.5, 0.0, 0.5)[0] < 2e-4


def test_thin_scattering_cloud_stays_within_the_column():
    """Checks a thin scattering cloud can't brighten T_b above T_max.

    The bottom layer's undamped gradient came back through the scattering
    source terms (T_b up to 2278 K over an 1800 K column).
    """
    lam = np.array([1e-6, 4.5e-6])
    atm = ae.atmosphere(8, 16, 40, _hot_bottom, 1.2e7)
    cloud = clouds.Cloud(np.full(atm.temperature.shape, 1e-11), None, 'thin',
                         0.99, 0.0)
    e = _emission(atm, ae.opacity_table(1e-40, lam), clouds=[cloud])
    tb = ae.brightness_temperature(lam, np.asarray(e.thermal_flux) / np.pi)
    assert np.all(tb <= atm.temperature.max() + 1.0)


def test_thick_scattering_top_is_not_a_blackbody():
    """Checks an isothermal haze thick at the top is not a blackbody.

    The top boundary added light from an imaginary slab above the grid
    (F = pi B for any albedo). The exact disc flux of a semi-infinite
    isotropic scatterer with w0 = 0.9 is 0.522 pi B; the column solves
    lack limb darkening, so ~0.58 here.
    """
    lam = np.array([2e-6, 2.00001e-6])
    atm = ae.atmosphere(16, 32, 60, lambda la, lo, z: 1500.0 + 0 * z, 1.6e7)

    def haze(temp, pres):
        """sigma P / (k T): thick at the grid's top."""
        return 1e-22 * pres / (ae.K_B * temp)

    e = _emission(atm,
                  ae.opacity_table(1e-45, lam),
                  clouds=[clouds.Cloud(haze, None, 'haze', 0.9, 0.0)])
    f = np.asarray(e.thermal_flux)[0] / (np.pi * ae.planck(lam[0], 1500.0))
    assert 0.5 < f < 0.6


def test_columns_and_limb_rays_add_up_to_the_flux():
    """Checks return_columns' pieces reproduce fp_fs_ppm (thermal only)."""
    lam = np.array([2e-6, 4.5e-6])
    atm = ae.atmosphere(8, 16, 30, _hot_bottom, 1.2e7)
    e = _emission(atm, ae.opacity_table(8.7e-30, lam), return_columns=True)
    disc = np.einsum('wlm,lm->w', e.column_thermal, e.column_area_m2)
    limb = np.einsum('klzw,lz->w', e.limb_intensity, e.limb_area_m2)
    # The star's intensity integrated over its disc: B pi R*^2.
    star = ae.planck(lam, ae.T_STAR) * np.pi * ae.R_STAR**2
    np.testing.assert_allclose(1e6 * (disc + limb) / star, e.fp_fs_ppm,
                               rtol=1e-6)
    np.testing.assert_allclose(e.column_area_m2.sum(), np.pi * ae.R0**2,
                               rtol=1e-12)
