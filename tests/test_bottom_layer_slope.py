"""The bottom layer's Planck slope in the scattering solve (two_stream).

The flux system damps the bottom layer's slope b1 by (1 - exp(-dtau))^2, as the boundary seed does, so a thin bottom
layer does not blow up. The upward intensity's scattered source then uses that damped slope, the flux system's, and its
own emission the real one: alpha_1 = 2 pi (B_top + b1_damped (1 / (y1 + y2) - mu_1)),
alpha_2 = 2 pi (w0 b1_damped + (1 - w0) b1). Checked against three known answers: a vanishing bottom layer does not
matter, w0 -> 0 is thermal_pure_absorption, and an independent integration of the two-stream flux equations.
That integration builds in the same source (damped profile in the fluxes, real slope in the emission), so it checks
the implementation of that source; the source itself follows from the flux system's particular solution.
"""
import numpy as np
import pytest

from striker.rt import two_stream
from striker.utils import constants

WAVELENGTH = 4.5e-6  # [m]
NU = constants.C / WAVELENGTH


def _thermal(dtau, w0, g0, temperature):
    """two_stream's thermal intensity, unscaled (no delta-Eddington), without a star."""
    shape = np.shape(dtau)
    return float(
        two_stream.two_stream(np.asarray(dtau)[None], np.broadcast_to(w0, shape)[None],
                              np.broadcast_to(g0, shape)[None], np.asarray(temperature)[None], WAVELENGTH, 180.0,
                              0.0, 5000.0, 7e8, 1e30, reflected=False, delta_eddington=False)[0][0])


TEMPERATURE = np.array([900.0, 1100.0, 1400.0, 1800.0])  # [K]; the bottom layer's Delta B is 0.23 B


@pytest.mark.parametrize('asymmetry', [0.5, 0.9])
def test_a_vanishing_bottom_layer_does_not_matter(asymmetry):
    """Checks a bottom layer of dtau 1e-8: its albedo and asymmetry must not change the intensity. (With the undamped
    slope in the scattered source, 8.8e-3 and 4.6e-2.)"""
    dtau = [0.4, 1.0, 2.0, 1e-8]
    clear = _thermal(dtau, [0.5, 0.8, 0.7, 0.0], [0.3, 0.5, 0.4, 0.0], TEMPERATURE)
    cloudy = _thermal(dtau, [0.5, 0.8, 0.7, 0.9], [0.3, 0.5, 0.4, asymmetry], TEMPERATURE)
    assert abs(cloudy / clear - 1) < 1e-8


@pytest.mark.parametrize('bottom', [0.1, 1.0, 3.0])
def test_no_scattering_is_the_pure_absorption_solve(bottom):
    """Checks w0 = 1e-9 against thermal_pure_absorption. (With the damped slope also in the layer's own emission,
    -6e-4 to -3.7e-3.)"""
    dtau = np.array([0.4, 1.0, 2.0, bottom])
    pure = float(two_stream.thermal_pure_absorption(dtau, TEMPERATURE, NU))
    assert abs(_thermal(dtau, 1e-9, 0.5, TEMPERATURE) / pure - 1) < 1e-9


def _rk4(rhs, y, t0, t1, steps):
    """y(t1) of y' = rhs(t, y) from y(t0), by classical Runge-Kutta."""
    h = (t1 - t0) / steps
    for i in range(steps):
        t = t0 + i * h
        k1 = rhs(t, y)
        k2 = rhs(t + h / 2, y + h / 2 * k1)
        k3 = rhs(t + h / 2, y + h / 2 * k2)
        k4 = rhs(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def _integrated_intensity(dtau, w0, g0, b0):
    """The upward intensity at mu = 1 from the hemispheric-mean flux equations (Toon et al. 1989, mu_1 = 1/2),
    integrated layer by layer, as I = (seed e^-tau_bottom + int_0^tau_bottom S e^-tau dtau) / 2 pi, with
    S = w0 (1 + g) F+ + w0 (1 - g) F- + 2 pi (1 - w0) B. The fluxes take the bottom layer's damped slope (with the
    solve's lower boundary) and S's emission the real one. F-(0) = 0; F+(0) is found by shooting."""
    slope = np.diff(b0) / dtau
    damped = slope.copy()
    damped[-1] *= np.expm1(-dtau[-1])**2
    edges = np.concatenate([[0.0], np.cumsum(dtau)])

    def shoot(top_up, source):
        y = np.array([top_up, 0.0, 0.0])
        for k in range(len(dtau)):
            g1, g2 = 2.0 - w0[k] * (1 + g0[k]), w0[k] * (1 - g0[k])
            emit = 2 * np.pi * (1 - w0[k]) * source

            def rhs(tau, y, k=k, g1=g1, g2=g2, emit=emit):
                b_flux = b0[k] + damped[k] * (tau - edges[k])
                s = (w0[k] * (1 + g0[k]) * y[0] + w0[k] * (1 - g0[k]) * y[1] + emit *
                     (b0[k] + slope[k] * (tau - edges[k])))
                return np.array([g1 * y[0] - g2 * y[1] - emit * b_flux, g2 * y[0] - g1 * y[1] + emit * b_flux,
                                 s * np.exp(-tau)])

            y = _rk4(rhs, y, edges[k], edges[k + 1], int(np.ceil(4000 * dtau[k])))
        return y

    with_source, homogeneous = shoot(0.0, 1.0), shoot(1.0, 0.0)
    # The solve's lower boundary: F+ at the bottom is its particular solution, C+ = pi (B + b1 dtau + b1 / (y1 + y2)).
    k = len(dtau) - 1
    bottom_up = np.pi * (b0[k] + damped[k] * dtau[k] + damped[k] / (2.0 - 2.0 * w0[k] * g0[k]))
    top_up = (bottom_up - with_source[0]) / homogeneous[0]
    integral = with_source[2] + top_up * homogeneous[2]
    seed = 2 * np.pi * (b0[-1] + damped[-1])
    return (seed * np.exp(-edges[-1]) + integral) / (2 * np.pi)


def test_against_the_integrated_flux_equations():
    """Checks a scattering column with a thin bottom layer against _integrated_intensity. (The undamped slope gave
    +5.2e-2, the damped slope in both terms -1.5e-3.) The reference's own error, with the bottom slope 0, is 1e-14."""
    dtau = np.array([0.4, 1.0, 0.5])
    w0 = np.array([0.5, 0.8, 0.9])
    g0 = np.array([0.3, 0.5, 0.6])
    temperature = np.array([900.0, 1200.0, 1500.0])
    b0 = np.asarray(two_stream.planck_nu(NU, two_stream.interface_temperatures(temperature)))
    exact = _integrated_intensity(dtau, w0, g0, b0)
    assert abs(_thermal(dtau, w0, g0, temperature) / exact - 1) < 1e-10
