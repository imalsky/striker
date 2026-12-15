"""Doppler arithmetic shared by Transmission3D and Emission3D.

The models read the opacity at a shifted wavelength: gas moving at a
line-of-sight speed v sees kappa(lambda (1 + v / c)), a step of
ln(1 + v / c) in ln lambda. These helpers turn that into pixels of the
ln-uniform wavelength grid. See docs/retrievals.rst.
"""
import numpy as np

from striker.rt.doppler import pixel_shift

__all__ = ['log_wavelength_step', 'pixel_shift']


def log_wavelength_step(wavelength_um):
    """Returns the step of an ln-uniform wavelength grid.

    Args:
      wavelength_um: (nw,) wavelengths [um], ascending.

    Returns:
      The mean step in ln wavelength, a float.
    """
    return float(np.diff(np.log(wavelength_um)).mean())
