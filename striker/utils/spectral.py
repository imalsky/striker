"""Spectral helpers: instrument smoothing and the Planck function (NumPy)."""
import numpy as np

from striker.utils import constants
from striker.utils import log

_logger = log.get_logger(__name__)


def planck_nu(nu, temperature):
    """The Planck function B_nu, in NumPy (rt.two_stream has the JAX one).

    Args:
        nu: Frequency [Hz].
        temperature: Temperature [K]; floored at 1 K, as in the JAX version.

    Returns:
        Spectral radiance [W/m^2/sr/Hz], nu and temperature broadcast.
    """
    temperature = np.maximum(temperature, 1.0)
    nu = np.asarray(nu, float)
    x = constants.H * nu / (constants.K_B * temperature)
    # Far in the Wien tail expm1 overflows to inf and B is 0, which is right.
    with np.errstate(over='ignore'):
        return (2.0 * constants.H * nu**3 / constants.C**2) / np.expm1(x)


def convolve_to_resolution(wavelength_um, spectrum, resolution):
    """Convolves a spectrum with a Gaussian instrument profile.

    The profile has FWHM lambda / resolution and is applied on an
    ln-uniform grid. A grid that isn't ln-uniform (to 1% in d ln lambda) is
    resampled onto one at its finest spacing (linear interpolation), smoothed
    there and interpolated back. Meant for quick-look plots.

    Args:
        wavelength_um: (nw,) ascending wavelengths [um].
        spectrum: (nw,) or (..., nw) spectrum to smooth (transit depth,
            Fp/Fs, ...); each row is smoothed along the last axis.
        resolution: Resolving power lambda / FWHM.

    Returns:
        The smoothed spectrum, shaped as spectrum: a new float array (a copy
        of the input if the profile is narrower than 0.3 pixel).

    The ends are padded with the edge values, so within about one FWHM of
    either end the result is biased toward them; a profile wider than about
    a quarter of the grid gets a warning, and one wider than the whole grid
    is refused.

    Raises:
        ValueError: If resolution is not a finite positive number (a bool or
            an array is refused too), there are fewer than 2 wavelengths or
            any is not finite and positive, spectrum's last axis has a
            different length, the grid is not strictly ascending, it is so
            uneven that resampling would need over 50 times as many points,
            or the profile's half-width (4 sigma) is longer than the grid.
    """
    r = np.asarray(resolution)
    if (isinstance(resolution, (bool, np.bool_)) or r.ndim != 0 or
            r.dtype.kind not in 'iuf' or not np.isfinite(r) or r <= 0):
        raise ValueError('resolution (lambda / FWHM) must be a finite, '
                         f'positive number, not {resolution!r}')
    resolution = float(r)
    wl = np.asarray(wavelength_um, float)
    if wl.ndim != 1 or wl.size < 2:
        raise ValueError('need a 1-D grid of at least 2 wavelengths, got '
                         f'shape {wl.shape}')
    bad = ~(np.isfinite(wl) & (wl > 0))
    if bad.any():
        raise ValueError('the wavelengths [um] must be finite and positive; '
                         f'got {wl[bad][:3]} (drop those entries)')
    lnw = np.log(wl)
    d = np.asarray(spectrum, float)
    if d.ndim == 0 or d.shape[-1] != lnw.size:
        raise ValueError(f'spectrum has shape {np.shape(spectrum)}; its last '
                         f'axis must match the wavelengths, {lnw.shape}')
    dln = np.diff(lnw)
    if np.any(dln <= 0):
        raise ValueError('the wavelength grid must be strictly ascending')
    step = (lnw[-1] - lnw[0]) / (lnw.size - 1)
    uniform = (dln.max() - dln.min()) <= 0.01 * step
    if not uniform:
        n_fine = int(np.ceil((lnw[-1] - lnw[0]) / dln.min())) + 1
        if n_fine > 50 * lnw.size:
            raise ValueError(
                'the wavelength grid is very uneven (its mean step in ln '
                f'lambda is {step / dln.min():.0f}x its finest): resample the '
                'spectrum onto an ln-uniform grid first')
        grid = np.linspace(lnw[0], lnw[-1], n_fine)
        step = grid[1] - grid[0]
    sigma_pix = (1.0 / resolution) / (2 * np.sqrt(2 * np.log(2))) / step
    if sigma_pix < 0.3:
        return np.array(d, float)
    n_grid = lnw.size if uniform else grid.size
    if 4 * sigma_pix > n_grid:
        raise ValueError(
            f'resolution {resolution:g} is too low for this grid: the '
            f'profile (FWHM lambda / {resolution:g}) is wider than the whole '
            f'spectrum ({4 * sigma_pix:.3g} vs {n_grid} pixels for its '
            '4-sigma half-width)')
    half = int(np.ceil(4 * sigma_pix))
    if half > n_grid / 4:
        _logger.warning(
            'convolve_to_resolution: at R = %g the profile spans %.0f%% of '
            'the grid, so the edge padding dominates much of the result',
            resolution, 100 * 2 * half / n_grid)
    x = np.arange(-half, half + 1)
    k = np.exp(-0.5 * (x / sigma_pix)**2)
    k /= k.sum()
    out = np.empty_like(d)
    for row in np.ndindex(d.shape[:-1]):
        y = d[row] if uniform else np.interp(grid, lnw, d[row])
        padded = np.concatenate([np.full(half, y[0]), y, np.full(half, y[-1])])
        smooth = np.convolve(padded, k, mode='valid')
        out[row] = smooth if uniform else np.interp(lnw, grid, smooth)
    return out
