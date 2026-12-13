"""Delta-Eddington scaling in the two-stream solve, against its predictions.

Each test states what the scaling should do before checking it:
  - nothing at all without scattering (w0 = 0) or for isotropic scattering
    (g = 0): bit-identical;
  - a thin forward-scattering haze reflects close to the exact
    single-scattering answer (Henyey-Greenstein phase function), where the
    unscaled two-stream reflects negative light (clipped to 0) or up to ~2x;
  - no reflectance <= 0 anywhere on a grid where the unscaled solve has many;
  - thick, nearly conservative clouds barely change (the similarity
    parameter sqrt((1 - w0) / (1 - w0 g)) is invariant under the scaling);
  - forward-scattering clouds become more transparent to thermal emission,
    increasingly so with g;
  - an infinite layer has the gradients of a huge finite one, not NaN.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import two_stream

STAR, ORBIT, RSTAR, LAM = 5000.0, 7e9, 7e8, 0.5e-6


def _plane_albedo(tau, w0, g0, mu_0, delta_eddington, n=40):
    """Plane albedo (reflected flux / mu_0 F) of a uniform slab."""
    f_inc = np.pi * ae.planck(LAM, STAR) * (RSTAR / ORBIT)**2
    _, rf = two_stream.two_stream(np.full((1, n), tau / n),
                                  w0,
                                  g0,
                                  20.0,
                                  LAM,
                                  180.0,
                                  1.0,
                                  STAR,
                                  RSTAR,
                                  ORBIT,
                                  mu_0=np.atleast_1d(mu_0),
                                  delta_eddington=delta_eddington)
    return float(np.pi * np.asarray(rf)[0] / (mu_0 * f_inc))


def _hg_backscatter(g, mu_0, n=400):
    """Fraction of light single-scattered into the upper hemisphere from a
    beam going down at mu_0 (Henyey-Greenstein), by midpoint quadrature."""
    mu = (np.arange(n) + 0.5) / n
    phi = (np.arange(n) + 0.5) / n * 2 * np.pi
    m, p = np.meshgrid(mu, phi, indexing='ij')
    cos_t = -m * mu_0 + np.sqrt(1 - m**2) * np.sqrt(1 - mu_0**2) * np.cos(p)
    phase = (1 - g * g) / (1 + g * g - 2 * g * cos_t)**1.5
    return phase.sum() / n * (2 * np.pi / n) / (4 * np.pi)


def test_scaling_formulas():
    """Checks the scaled values against the formulas and the invariants:
    absorption (1 - w0) dtau and (1 - w0 g) dtau are unchanged."""
    dtau, w0, g = 2.0, 0.9, 0.8
    d2, w2, g2 = (float(x) for x in two_stream.delta_eddington_scale(
        dtau, w0, g))
    f = g * g
    assert d2 == pytest.approx((1 - w0 * f) * dtau)
    assert w2 == pytest.approx((1 - f) * w0 / (1 - w0 * f))
    assert g2 == pytest.approx(g / (1 + g))
    assert (1 - w2) * d2 == pytest.approx((1 - w0) * dtau)
    assert (1 - w2 * g2) * d2 == pytest.approx((1 - w0 * g) * dtau)
    # Back-scattering has no forward peak: unscaled.
    assert [float(x) for x in two_stream.delta_eddington_scale(
        dtau, w0, -0.5)] == [dtau, w0, -0.5]


@pytest.mark.parametrize('dtype, huge', [(np.float32, 3e38),
                                         (np.float64, 1e300)])
def test_the_gradient_at_an_infinite_layer_is_finite(dtype, huge):
    """Checks the gradients of both outputs with an infinite layer against
    those with a huge finite one: both clip to the same depths, so every
    output is the same function of (dtau, w0, g0, T) and the gradients are
    equal. (Scaling inf as a product made d/dw0 and d/dg0 NaN.)"""
    temperature = jnp.asarray(np.linspace(800.0, 1600.0, 6), dtype)
    w0 = jnp.full(6, 0.5, dtype)
    g0 = jnp.full(6, 0.6, dtype)

    def gradients(top):
        dtau = jnp.asarray([top, 1.0, 2.0, 0.5, 4.0, 1.5], dtype)
        out = []
        for k in (0, 1):

            def intensity(*args, k=k):
                return two_stream.two_stream(*args, 2e-6, 150.0, 1.0, STAR,
                                             RSTAR, ORBIT)[k][()]

            out += jax.grad(intensity, argnums=(0, 1, 2, 3))(dtau, w0, g0,
                                                             temperature)
        return out

    for at_inf, at_huge in zip(gradients(np.inf), gradients(huge)):
        assert np.all(np.isfinite(at_inf))
        np.testing.assert_array_equal(at_inf, at_huge)


@pytest.mark.parametrize('w0, g0', [(0.0, 0.8), (0.9, 0.0)])
def test_no_effect_without_forward_scattering(w0, g0):
    """Checks w0 = 0 or g = 0 gives bit-identical thermal and reflected."""
    rng = np.random.default_rng(0)
    dtau = 10**rng.uniform(-4, 1, (3, 30))
    temperature = np.linspace(700.0, 1500.0, 30)

    def run(de):
        return two_stream.two_stream(dtau,
                                     w0,
                                     g0,
                                     temperature,
                                     2e-6,
                                     180.0,
                                     1.0,
                                     STAR,
                                     RSTAR,
                                     ORBIT,
                                     mu_0=np.array([0.3, 0.7, 1.0]),
                                     delta_eddington=de)

    for a, b in zip(run(True), run(False)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize('g, mu_0', [(0.5, 0.5), (0.5, 1.0), (0.8, 0.5),
                                     (0.8, 1.0), (0.9, 0.5), (0.9, 1.0)])
def test_thin_haze_reflects_like_single_scattering(g, mu_0):
    """Checks a tau = 1e-3 haze against exact single scattering,
    w0 tau b(mu_0) / mu_0 with b the HG backscattered fraction.

    Scaled: 0.74-1.05x of exact. Unscaled: 0 (negative, clipped) at
    mu_0 = 1 for g >= 0.8, and up to 2.1x at mu_0 = 0.5.
    """
    exact = 0.9 * 1e-3 * _hg_backscatter(g, mu_0) / mu_0
    assert _plane_albedo(1e-3, 0.9, g, mu_0, True) / exact == pytest.approx(
        1.0, abs=0.3)


def test_unscaled_thin_haze_is_wrong():
    """Documents what the scaling fixes: unscaled, a thin g = 0.8 haze
    lit from overhead reflects nothing (negative, clipped), and lit at
    mu_0 = 0.5 reflects >1.3x the exact answer."""
    assert _plane_albedo(1e-3, 0.9, 0.8, 1.0, False) == 0.0
    exact = 0.9 * 1e-3 * _hg_backscatter(0.8, 0.5) / 0.5
    assert _plane_albedo(1e-3, 0.9, 0.8, 0.5, False) > 1.3 * exact


def test_reflectance_never_vanishes_with_scaling():
    """Checks every case on a forward-scattering grid reflects (> 0).

    Unscaled, 38 of these 180 come out <= 0.
    """
    scaled, unscaled = [], []
    for g in (0.5, 0.7, 0.8, 0.9):
        for mu_0 in (0.3, 0.6, 1.0):
            for tau in (1e-3, 1e-2, 0.1, 1.0, 10.0):
                for w0 in (0.5, 0.9, 0.99):
                    scaled.append(_plane_albedo(tau, w0, g, mu_0, True))
                    unscaled.append(_plane_albedo(tau, w0, g, mu_0, False))
    assert min(scaled) > 0
    assert sum(a <= 0 for a in unscaled) > 20
    assert max(scaled) <= 1.0


@pytest.mark.parametrize('g', [0.3, 0.5, 0.8])
def test_thick_cloud_barely_changes(g):
    """Checks a thick w0 = 0.99 cloud's albedo moves < 1% (0.15% measured):
    it depends on the similarity parameter, which the scaling keeps."""
    a = _plane_albedo(1e3, 0.99, g, 0.6, True)
    b = _plane_albedo(1e3, 0.99, g, 0.6, False)
    assert a == pytest.approx(b, rel=0.01)


def test_forward_scattering_cloud_is_more_transparent_to_thermal():
    """Checks thermal intensity through a scattering cloud (tau = 3,
    w0 = 0.9) over a hot interior: unchanged at g = 0, brighter with the
    scaling for g > 0, and increasingly so with g."""
    temperature = np.linspace(800.0, 1600.0, 40)[None]
    dtau = np.full((1, 40), 3.0 / 40)

    def thermal(g, de):
        th, _ = two_stream.two_stream(dtau,
                                      0.9,
                                      g,
                                      temperature,
                                      4.5e-6,
                                      180.0,
                                      1.0,
                                      STAR,
                                      RSTAR,
                                      ORBIT,
                                      mu_0=np.array([1.0]),
                                      delta_eddington=de)
        return float(np.asarray(th)[0])

    gs = (0.0, 0.3, 0.6, 0.8, 0.9)
    ratio = [thermal(g, True) / thermal(g, False) for g in gs]
    assert ratio[0] == 1.0
    assert all(b > a for a, b in zip(ratio, ratio[1:]))
    assert ratio[-1] == pytest.approx(1.10, abs=0.03)


def _cloudy_emission(g, **kw):
    lam = np.array([1e-6, 4.5e-6])
    atm = ae.atmosphere(6, 12, 30, lambda lat, lon, z: 1000.0 + 0 * z, 1.2e7)
    cloud = clouds.Cloud(np.full(atm.temperature.shape, 1e-9), None, 'c',
                         0.9, g)
    return spectra.emission(atm,
                            ae.opacity_table(1e-34, lam),
                            ae.R_STAR,
                            ae.T_STAR,
                            orbital_distance=ORBIT,
                            clouds=[cloud],
                            verbose=False,
                            dtype=np.float64,
                            **kw)


def test_emission_option_and_meta():
    """Checks emission() takes delta_eddington, records it in meta, and
    that it changes nothing for an isotropic cloud but does for g = 0.8."""
    on, off = _cloudy_emission(0.0), _cloudy_emission(0.0,
                                                      delta_eddington=False)
    assert on.meta['delta_eddington'] is True
    assert off.meta['delta_eddington'] is False
    np.testing.assert_array_equal(np.asarray(on.thermal_flux),
                                  np.asarray(off.thermal_flux))
    on, off = _cloudy_emission(0.8), _cloudy_emission(0.8,
                                                      delta_eddington=False)
    assert not np.allclose(np.asarray(on.reflected_flux),
                           np.asarray(off.reflected_flux),
                           rtol=1e-3,
                           atol=0.0)
