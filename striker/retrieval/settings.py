"""Settings and input checks shared by the retrieval models.

DopplerSettings groups the Doppler options of Transmission3D and Emission3D
and checks them when it is built. check_opacity checks an opacity provider
against a model's precision and wavelength grid. See docs/retrievals.rst.
"""
import dataclasses

import numpy as np

from striker.rt import doppler as doppler_lib

__all__ = ['DopplerSettings', 'DOPPLER_MODES', 'check_opacity']

DOPPLER_MODES = ('off', 'exact', 'first', 'second')
DEFAULT_VMAX_M_S = 30e3  # fastest line-of-sight speed of hot-Jupiter winds
_PROVIDER_MEMBERS = ('dtype', 'nw', 'pad')


@dataclasses.dataclass(frozen=True)
class DopplerSettings:
    """Doppler options of a retrieval model, checked when built.

    The line-of-sight velocity is the winds' plus the solid-body rotation's.
    Modes: 'off'; 'exact' (every phase shifted at its own velocities);
    'first' (shifted exactly at the nearest reference phase, the
    phase-dependent part of the shift to first order); 'second' (+ second
    order).

    Attributes:
      mode: One of DOPPLER_MODES.
      rotation_period_days: Rotation period [days]; needed with a mode other
        than 'off' and rotation=True.
      vmax: Largest line-of-sight speed [m/s]. It sets the wavelength
        padding, and a larger speed in a call is counted in the diagnostics.
      ref_phases_deg: Reference phases [deg] of 'first' and 'second' (make
        them phase nodes, about 15 deg apart).
      wind: Include the winds in the line-of-sight velocity.
      rotation: Include the rotation in it.
    """
    mode: str = 'off'
    rotation_period_days: float | None = None
    vmax: float = DEFAULT_VMAX_M_S
    ref_phases_deg: tuple = (0.0,)
    wind: bool = True
    rotation: bool = True

    def __post_init__(self):
        if self.mode not in DOPPLER_MODES:
            raise ValueError(f'mode must be one of {DOPPLER_MODES}, not '
                             f'{self.mode!r}')
        if self.rotation_period_days is not None:
            doppler_lib.check_rotation_period(self.rotation_period_days)
        elif self.mode != 'off' and self.rotation:
            raise ValueError('the rotation term needs rotation_period_days '
                             "[days]; pass it, or rotation=False, or "
                             "mode='off'")
        if not self.vmax > 0:
            raise ValueError(f'vmax [m/s] must be positive, not {self.vmax!r}')
        doppler_lib.check_line_of_sight_speed(self.vmax, warn=False)
        phases = np.asarray(self.ref_phases_deg, float)
        if phases.ndim > 1 or phases.size == 0 or not np.all(
                np.isfinite(phases)):
            raise ValueError(
                'ref_phases_deg must be a non-empty list of finite phases '
                f'[deg], not {self.ref_phases_deg!r}')


def check_opacity(opacity, dtype, wavelength_um):
    """Checks an opacity provider against a model's precision and wavelengths.

    Args:
      opacity: A provider: (temperature, pressure_pa, start, n, abundances=,
        arrs=) -> ln kappa [1/m], with pad(lo, total) and the attributes
        dtype and nw (PCAOpacity, GridOpacity or fast_transit.TableOpacity).
      dtype: The model's precision, a floating dtype.
      wavelength_um: (nw,) the model's wavelengths [um].

    Raises:
      TypeError: If the provider lacks dtype, nw or pad.
      ValueError: If dtype is not floating or differs from the provider's,
        or the provider has a different number of wavelengths.
    """
    missing = [name for name in _PROVIDER_MEMBERS if not hasattr(opacity, name)]
    if missing:
        raise TypeError(
            f'the opacity provider {type(opacity).__name__} lacks '
            f'{", ".join(missing)}: use PCAOpacity, GridOpacity or '
            'fast_transit.TableOpacity, or give yours these members')
    if np.dtype(dtype).kind != 'f' or np.dtype(opacity.dtype) != np.dtype(
            dtype):
        raise ValueError(
            f'dtype {dtype} must be a float type equal to the opacity '
            f'provider\'s dtype ({opacity.dtype}); build the provider with '
            'the same dtype')
    if opacity.nw != np.size(wavelength_um):
        raise ValueError(
            f'wavelength_um has {np.size(wavelength_um)} values but the '
            f'opacity provider has {opacity.nw} wavelengths: pass the '
            "provider's own wavelength grid")
