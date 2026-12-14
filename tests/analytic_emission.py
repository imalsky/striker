"""Analytic atmospheres with exact gray opacities, for emission tests.

Each column is hydrostatic for its own temperature profile, and the opacity
is gray, kappa = sigma P / (k T) (an exact OpacityTable).
"""
import numpy as np

from striker.atmosphere import gcm
from striker.opacity import table

K_B, M_H, H_P, C = 1.380649e-23, 1.6735575e-27, 6.62607015e-34, 2.99792458e8
R0, GRAVITY, MU = 6.5e7, 6.0, 2.3
R_GAS = K_B / (MU * M_H)
R_STAR, T_STAR = 0.701 * 6.957e8, 4650.0
ORBIT = 0.0384 * 1.496e11


def planck(lam, temp):
    """B_nu [W m^-2 Hz^-1 sr^-1] at wavelength lam [m]."""
    nu = C / lam
    return 2 * H_P * nu**3 / C**2 / np.expm1(H_P * nu / (K_B * temp))


def brightness_temperature(lam, intensity):
    """Inverts planck for the temperature [K]."""
    nu = C / lam
    return H_P * nu / (K_B * np.log1p(2 * H_P * nu**3 / (C**2 * intensity)))


def opacity_table(sigma, lam):
    """The exact gray table kappa = sigma P / (k T) at wavelengths lam [m]."""
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    lk = (np.log10(sigma) + np.log10(pressures)[None, :, None] -
          np.log10(K_B * temps)[:, None, None]) + 0 * np.asarray(lam)
    return table.OpacityTable(temps, pressures, np.asarray(lam, float), lk)


def atmosphere(nlat, nlon, nz, temperature, z_top, p_bottom=1e7):
    """Returns an atmosphere with T = temperature(lat, lon, z) [K].

    P comes from integrating each column hydrostatically up from p_bottom
    [Pa] at z = 0, with the layer-mean temperature.
    """
    lat = np.linspace(-90 + 90 / nlat, 90 - 90 / nlat, nlat)
    lon = np.arange(nlon) * 360.0 / nlon
    z = np.linspace(z_top, 0, nz)
    la, lo, zz = np.meshgrid(lat, lon, z, indexing='ij')
    temp = np.broadcast_to(temperature(la, lo, zz), la.shape).astype(float)
    ln_p = np.empty_like(temp)
    ln_p[..., -1] = np.log(p_bottom)
    for k in range(nz - 2, -1, -1):
        t_mean = 0.5 * (temp[..., k] + temp[..., k + 1])
        ln_p[...,
             k] = ln_p[...,
                       k + 1] - GRAVITY / (R_GAS * t_mean) * (z[k] - z[k + 1])
    zero = np.zeros_like(temp)
    return gcm.Atmosphere(lat,
                          lon,
                          z,
                          np.exp(ln_p),
                          temp.copy(),
                          zero,
                          zero.copy(),
                          meta=dict(r_bottom=R0,
                                    gravity=GRAVITY,
                                    gas_constant=R_GAS))
