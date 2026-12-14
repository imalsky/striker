"""An analytic 3D atmosphere and a brute-force transit depth for it.

The atmosphere: T(lat, lon) with a day-night term (amplitude dt, hot spot at
hot_lon) and a pole-equator term (lat_dt), constant gravity, and
P = P_bottom exp(-z / H(lat, lon)); the opacity is gray, kappa = sigma P /
(k T), stored as an exact OpacityTable. The reference shares no geometry
code with striker: it integrates kappa along straight lines of sight
through the analytic field (no grid, no latitude bands), with the
sub-observer longitude at 180 - phase.
"""
import numpy as np

from striker.atmosphere import gcm
from striker.opacity import table

K_B, M_H = 1.380649e-23, 1.6735575e-27
R0, GRAVITY, MU, P_BOTTOM = 6.5e7, 6.0, 2.3, 10e5
R_GAS = K_B / (MU * M_H)
SIGMA = 8.7e-30
R_STAR = 0.701 * 6.957e8
Z_TOP = 1.6e7


def temperature(lat, lon, dt=0.0, lat_dt=0.0, hot_lon=30.0):
    """Returns T [K] at (lat, lon) [deg]."""
    la, lo = np.radians(lat), np.radians(lon)
    return (1000.0 + dt * np.cos(la) * np.cos(lo - np.radians(hot_lon)) +
            lat_dt * (np.cos(la)**2 - 0.5))


def opacity_table():
    """Returns the exact gray OpacityTable (two wavelengths)."""
    temps = np.arange(400.0, 1801.0, 2.0)
    pressures = np.logspace(-25, 7, 65)
    lam = np.array([1.0e-6, 1.1e-6])
    lk = (np.log10(SIGMA) + np.log10(pressures)[None, :, None] -
          np.log10(K_B * temps)[:, None, None]) + 0 * lam
    return table.OpacityTable(temps, pressures, lam, lk)


def atmosphere(nlat, nlon, nz, **t_kw):
    """Returns the atmosphere on an (nlat, nlon, nz) grid."""
    lat = np.linspace(-90 + 90 / nlat, 90 - 90 / nlat, nlat)
    lon = np.arange(nlon) * 360.0 / nlon
    z = np.linspace(Z_TOP, 0, nz)
    la, lo, zz = np.meshgrid(lat, lon, z, indexing='ij')
    temp = temperature(la, lo, **t_kw)
    pres = P_BOTTOM * np.exp(-zz / (R_GAS * temp / GRAVITY))
    zero = np.zeros_like(temp)
    return gcm.Atmosphere(lat,
                          lon,
                          z,
                          pres,
                          temp,
                          zero,
                          zero.copy(),
                          meta=dict(r_bottom=R0,
                                    gravity=GRAVITY,
                                    gas_constant=R_GAS))


def depth_ppm(phase=0.0, nb=200, nth=64, ns=200, **t_kw):
    """Returns the brute-force transit depth [ppm].

    At the default sampling it is within ~2e-3 ppm of a 500 x 256 x 500
    run.
    """
    lam_obs = 180.0 - phase
    zb = np.linspace(0, Z_TOP, nb + 1)
    b = R0 + 0.5 * (zb[1:] + zb[:-1])
    db = np.diff(zb)
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    area = 0.0
    for bi, dbi in zip(b, db):
        half = np.sqrt((R0 + Z_TOP)**2 - bi**2)
        # Samples along the ray, dense near the tangent point.
        u = np.linspace(-np.arcsinh(half / 3e5), np.arcsinh(half / 3e5), ns)
        s = 3e5 * np.sinh(u)
        x, y = bi * np.cos(th)[:, None], bi * np.sin(th)[:, None]
        r = np.sqrt(bi**2 + s[None, :]**2)
        lat = np.degrees(np.arcsin(y / r))
        lon = lam_obs + np.degrees(np.arctan2(x, s[None, :]))
        temp = temperature(lat, lon, **t_kw)
        kappa = SIGMA * P_BOTTOM * np.exp(
            -(r - R0) / (R_GAS * temp / GRAVITY)) / (K_B * temp)
        tau = np.trapezoid(kappa * 3e5 * np.cosh(u)[None, :], u, axis=1)
        area += np.sum(1 - np.exp(-tau)) * (2 * np.pi / nth) * bi * dbi
    return 1e6 * (np.pi * R0**2 + area) / (np.pi * R_STAR**2)


def deck_depth_ppm(p_top, phase=0.0, nth=360, **t_kw):
    """Returns the exact depth [ppm] of an opaque deck with transparent gas.

    The deck top lies where P = p_top: at altitude
    R T ln(P_bottom / p_top) / g. For each angle around the limb, the
    silhouette radius is the largest impact parameter whose straight line
    of sight reaches below the deck somewhere (bisection on dense samples
    along the ray).
    """

    def z_deck(lat, lon):
        return R_GAS * temperature(lat, lon, **t_kw) / GRAVITY * np.log(
            P_BOTTOM / p_top)

    lam_obs = 180.0 - phase
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    s = np.concatenate(
        [-np.logspace(7.5, 3, 3000), [0.0],
         np.logspace(3, 7.5, 3000)])
    b_star = np.empty(nth)
    for i, t in enumerate(th):
        lo, hi = R0, R0 + Z_TOP
        for _ in range(40):
            b = 0.5 * (lo + hi)
            r = np.sqrt(b * b + s * s)
            lat = np.degrees(np.arcsin(b * np.sin(t) / r))
            lon = lam_obs + np.degrees(np.arctan2(b * np.cos(t), s))
            if np.any(r < R0 + z_deck(lat, lon)):
                lo = b
            else:
                hi = b
        b_star[i] = 0.5 * (lo + hi)
    return 1e6 * np.sum(
        0.5 * b_star**2) * (2 * np.pi / nth) / (np.pi * R_STAR**2)
