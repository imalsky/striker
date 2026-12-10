"""Tests for the two-stream solver (two_stream), on toy columns."""
import jax
import numpy as np

from striker.utils import constants
from striker.rt import two_stream

NTAU = 40
WAVELENGTH = 5e-6  # [m]
TEMPERATURE = np.linspace(800.0, 1500.0, NTAU)  # top first, warming down


def _thermal(dtau, w0=0.0, g0=0.0):
    """The full two-stream thermal intensity, without a star."""
    return float(
        two_stream.two_stream(dtau,
                              w0,
                              g0,
                              TEMPERATURE,
                              WAVELENGTH,
                              180.0,
                              0.3,
                              5000.0,
                              7e8,
                              1e30,
                              reflected=False)[0])


def test_lambda_mu_equal_to_one_is_finite():
    """Checks the 0 / 0 at lambda mu = 1 (w0 = 0.75, g0 = 0) is resolved.

    The result must be finite and continuous with a nearby albedo.
    """
    dtau = np.full(NTAU, 0.1)
    exact = _thermal(dtau, w0=0.75)
    near = _thermal(dtau, w0=0.75 * (1 + 1e-10))
    assert np.isfinite(exact)
    assert abs(exact / near - 1) < 1e-8


def test_removed_bottom_layer_keeps_the_seed_bounded():
    """Checks a bottom layer at dtau = 0 doesn't blow up the boundary seed.

    The bottom layer of an opaque column is invisible, so making it
    transparent must barely change the emergent intensity (it used to
    multiply it by ~1e7, through the seed's Delta B / dtau term).
    """
    dtau = np.full(NTAU, 5.0)
    removed = dtau.copy()
    removed[-1] = 0.0
    nu = constants.C / WAVELENGTH
    base = float(two_stream.thermal_pure_absorption(dtau, TEMPERATURE, nu))
    cut = float(two_stream.thermal_pure_absorption(removed, TEMPERATURE, nu))
    assert abs(cut / base - 1) < 1e-6
    for w0 in (0.0, 0.5):
        assert abs(_thermal(removed, w0=w0) / _thermal(dtau, w0=w0) - 1) < 1e-6


def test_removed_bottom_layer_of_a_thin_column_is_bounded():
    """Checks a transparent bottom layer in a thin column stays sensible.

    In a window (total tau ~ 0.5) the boundary is seen: removing the bottom
    layer leaves the boundary at the bottom layer's B, so the intensity
    stays between the coldest and hottest Planck functions.
    """
    dtau = np.full(NTAU, 0.5 / NTAU)
    dtau[-1] = 0.0
    nu = constants.C / WAVELENGTH
    cut = float(two_stream.thermal_pure_absorption(dtau, TEMPERATURE, nu))
    b = np.asarray(two_stream.planck_nu(nu, TEMPERATURE))
    assert b.min() <= cut <= b.max()
    assert abs(_thermal(dtau) / cut - 1) < 1e-8


def test_float32_solve_matches_float64_in_thin_layers():
    """Checks the float32 solve against float64 on a column of thin layers.

    A thin layer's source terms, 1 - exp(-dtau) and 1 - (1 + dtau)
    exp(-dtau), cancel when written out directly: in float32 that put this
    column 2e-3 off. Layers from 1e-6 to 0.1 thick, as a GCM's upper layers
    are in a spectral window.
    """
    dtau = np.geomspace(1e-6, 0.1, NTAU)
    nu = constants.C / WAVELENGTH
    ref = float(two_stream.thermal_pure_absorption(dtau, TEMPERATURE, nu))
    out = two_stream.thermal_pure_absorption(dtau.astype(np.float32),
                                             TEMPERATURE.astype(np.float32),
                                             nu)
    assert out.dtype == np.float32
    assert abs(float(out) / ref - 1) < 1e-5


def test_planck_gradient_is_finite_where_float32_underflows():
    """Checks B and dB/dT stay finite where exp(h nu / k T) overflows float32.

    At 0.5 um and 140 K, h nu / k T = 206; 1 / expm1() of that gave B = 0
    with a NaN gradient.
    """
    nu = constants.C / 0.5e-6
    value, grad = jax.value_and_grad(
        lambda t: two_stream.planck_nu(nu, t))(np.float32(140.0))
    assert value.dtype == np.float32
    assert np.isfinite(float(value)) and np.isfinite(float(grad))
