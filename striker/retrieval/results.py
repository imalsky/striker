"""Results of the retrieval models, as NamedTuples of arrays (JAX pytrees).

A result can be returned from jit, vmap and lax.map: every field gains the
sample axes. See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax.numpy as jnp

__all__ = ['Diagnostics', 'TransmissionResult', 'EmissionResult', 'depth_ppm']


class Diagnostics(NamedTuple):
    """Counts of clamps that cannot raise inside jitted code.

    Check them after a run: a nonzero count means the sample was computed
    outside the range the model was built for.

    Attributes:
      doppler_over_vmax: int32, the (phase, latitude, pair) line-of-sight
        speeds above the model's vmax (their shifts read past the padded
        wavelength edge).
      top_above_zmax: int32, 1 if the state's top radius is above
        (1 + zmax_ratio) times its bottom radius, r_planet + altitude (for a
        bottom at 0: a top above zmax_ratio * r_planet; the pair superset
        may miss pairs), else 0.
      temperature_outside_range: int32, the cells whose temperature is
        outside Emission3D's temperature_range, or NaN. Its kernel path
        sizes the table-row budget for that range, and a call over the
        budget gives NaN; the count can be nonzero without a NaN. 0 without
        a range and in Transmission3D.
    """
    doppler_over_vmax: jnp.ndarray
    top_above_zmax: jnp.ndarray
    temperature_outside_range: jnp.ndarray


class TransmissionResult(NamedTuple):
    """Output of Transmission3D.model.

    Areas are in units of the stellar disc.

    Attributes:
      sector_area: (nphase, 2, nlat, nw) absorbing area of each limb sector
        (east = evening, west = morning; latitude band) at each phase.
      level_area: (2, nlat, nlev) wavelength-mean absorbing area per tangent
        level at the phase nearest 0, to weight the sectors' on-star
        fractions over radius in ingress and egress.
      core_area: Scalar, (r_bottom / r_star)^2 with r_bottom = r_planet +
        the lowest level's altitude (r_planet for a last level at 0): the
        opaque core below the lowest level.
      diagnostics: Clamp counts.
    """
    sector_area: jnp.ndarray
    level_area: jnp.ndarray
    core_area: jnp.ndarray
    diagnostics: Diagnostics


class EmissionResult(NamedTuple):
    """Output of Emission3D.model.

    Attributes:
      fp_fs_ppm: (nphase, nw) planet-to-star flux ratio [ppm]: the sum of
        disc_ppm, limb_ppm and reflected_ppm.
      disc_ppm: (nphase, nw) thermal emission of the disc columns [ppm].
      limb_ppm: (nphase, nw) the part from the limb rays [ppm].
      reflected_ppm: (nphase, nw) reflected starlight of the disc [ppm]. It
        is exactly 0 when the model has no reflected light (no clouds or no
        orbital_distance).
      diagnostics: Clamp counts.
    """
    fp_fs_ppm: jnp.ndarray
    disc_ppm: jnp.ndarray
    limb_ppm: jnp.ndarray
    reflected_ppm: jnp.ndarray
    diagnostics: Diagnostics


PPM = 1e6  # parts per million per unit fraction


def depth_ppm(result):
    """Computes the transit depth [ppm] at each phase.

    Args:
      result: A TransmissionResult, possibly with leading sample axes.

    Returns:
      (..., nphase, nw) depth: PPM times the opaque core plus the sector
      areas summed over limbs and latitudes.
    """
    sectors = jnp.sum(result.sector_area, axis=(-3, -2))
    return PPM * (jnp.asarray(result.core_area)[..., None, None] + sectors)
