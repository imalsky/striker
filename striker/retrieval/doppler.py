"""Doppler arithmetic shared by Transmission3D and Emission3D.

The models read the opacity at a shifted wavelength: gas moving at a
line-of-sight speed v sees kappa(lambda (1 + v / c)), a step of
ln(1 + v / c) in ln lambda. These helpers turn that into pixels of the
ln-uniform wavelength grid. See docs/retrievals.rst.
"""
import jax.numpy as jnp
import numpy as np

from striker.utils import constants

__all__ = ['log_wavelength_step', 'pixel_shift']


def log_wavelength_step(wavelength_um):
    """Returns the step of an ln-uniform wavelength grid.

    Args:
      wavelength_um: (nw,) wavelengths [um], ascending.

    Returns:
      The mean step in ln wavelength, a float.
    """
    return float(np.diff(np.log(wavelength_um)).mean())


def pixel_shift(speed, dlnlam):
    """Returns the shift of the opacity, in pixels, of gas moving at speed.

    Args:
      speed: Line-of-sight speeds [m/s], any shape, positive toward the
        observer.
      dlnlam: The wavelength grid's ln-uniform step.

    Returns:
      Shifts [pixels], the shape of speed.
    """
    return jnp.log1p(speed / constants.C_M_S) / dlnlam

