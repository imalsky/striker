"""Settings and input checks shared by the retrieval models.

DopplerSettings groups the Doppler options of Transmission3D and Emission3D,
and Starlight the reflected starlight of Emission3D; each checks its values
when it is built. check_doppler checks Doppler settings against a model's
wavelengths, check_opacity an opacity provider and check_x64 JAX's float64
mode. check_count and check_positive check the scalar arguments the models
share. See docs/retrievals.rst.
"""
import dataclasses

import jax
import numpy as np

from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit

__all__ = [
    'DopplerSettings', 'DOPPLER_MODES', 'STELLAR_ANGLES', 'Starlight',
    'check_doppler', 'check_opacity', 'check_x64', 'check_count',
    'check_positive'
]

DOPPLER_MODES = ('off', 'exact', 'first', 'second')
DEFAULT_VMAX_M_S = 30e3  # fastest line-of-sight speed of hot-Jupiter winds
STELLAR_ANGLES = ('local', 'phase')
_PROVIDER_MEMBERS = ('dtype', 'nw', 'pad')
_PROVIDER_DTYPES = (np.float32, np.float64)
# float() takes these, but they are not a number where a setting wants one.
_NOT_A_NUMBER = (str, bytes, bool, np.bool_)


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
        if isinstance(self.vmax, _NOT_A_NUMBER) or not self.vmax > 0:
            raise ValueError('vmax [m/s] must be positive (a number, not a '
                             f'string or bool), not {self.vmax!r}')
        doppler_lib.check_line_of_sight_speed(self.vmax, warn=False)
        phases = np.asarray(self.ref_phases_deg, float)
        if phases.ndim > 1 or phases.size == 0 or not np.all(
                np.isfinite(phases)):
            raise ValueError(
                'ref_phases_deg must be a non-empty list of finite phases '
                f'[deg], not {self.ref_phases_deg!r}')


# eq=False: incident_frac may be an array, whose == is elementwise.
@dataclasses.dataclass(frozen=True, eq=False)
class Starlight:
    """The starlight Emission3D reflects, checked when built.

    The reflected light is spectra.emission's with orbital_distance: only
    clouds scatter, so a clear atmosphere reflects nothing.

    Attributes:
      orbital_distance: Star-planet separation [m], finite and positive
        (the model also needs it above r_star).
      incident_frac: Factor the starlight is scaled by, in [0, 1]: a number
        or an (nlat, nlon) array (stored as a read-only float64 copy).
      stellar_angle: The star's zenith angle in the reflected-light boundary
        condition: 'local' (each column's own) or 'phase' (the C code's
        single one), as emission's.
    """
    orbital_distance: float
    incident_frac: float | np.ndarray = 1.0
    stellar_angle: str = 'local'

    def __post_init__(self):
        check_positive('orbital_distance [m]', self.orbital_distance)
        distance = float(self.orbital_distance)
        frac = np.array(self.incident_frac, float)
        if not np.all((frac >= 0) & (frac <= 1)):
            raise ValueError('incident_frac must be in [0, 1] (a fraction, '
                             f'not a percentage), not {self.incident_frac!r}')
        if self.stellar_angle not in STELLAR_ANGLES:
            raise ValueError(f'stellar_angle must be one of {STELLAR_ANGLES}, '
                             f'not {self.stellar_angle!r}')
        frac.setflags(write=False)
        object.__setattr__(self, 'orbital_distance', distance)
        object.__setattr__(self, 'incident_frac', frac)


def check_doppler(doppler, wavelength_um):
    """Checks a model's Doppler settings against its wavelength grid.

    Args:
      doppler: The model's doppler argument.
      wavelength_um: (nw,) the model's wavelengths [um].

    Raises:
      TypeError: If doppler is not a DopplerSettings.
      ValueError: If, with a mode other than 'off', the grid has fewer than
        2 wavelengths (a separate message) or is not ln-uniform to the
        forward code's tolerance (fast_transit.LN_UNIFORM_TOLERANCE): a shift
        is a whole number of pixels plus a fraction only on such a grid.
    """
    if not isinstance(doppler, DopplerSettings):
        raise TypeError('doppler must be a DopplerSettings, e.g. '
                        "DopplerSettings(mode='exact', "
                        f'rotation_period_days=2.0), not {doppler!r}')
    if doppler.mode == 'off':
        return
    if np.size(wavelength_um) < 2:
        raise ValueError(
            'Doppler shifts need at least 2 wavelengths (a shift is a '
            f'fraction of the pixel step), not {np.size(wavelength_um)}: use '
            "mode 'off' or a longer wavelength grid")
    deviation = fast_transit.ln_uniform_deviation(wavelength_um)
    if deviation > fast_transit.LN_UNIFORM_TOLERANCE:
        raise ValueError(
            'Doppler shifts need an ln-uniform wavelength grid: this one '
            f'deviates by {deviation:.2g} pixels, more than '
            f'{fast_transit.LN_UNIFORM_TOLERANCE}. Resample it '
            "(opacity.OpacityTable.to_ln_uniform) or use mode 'off'")


def check_opacity(opacity, wavelength_um):
    """Checks an opacity provider against a model's wavelengths.

    The model computes in the provider's dtype.

    Args:
      opacity: A provider: (temperature, pressure_pa, start, n, abundances=,
        arrs=) -> ln kappa [1/m], with pad(lo, total) and the attributes
        dtype and nw (PCAOpacity, GridOpacity or fast_transit.TableOpacity).
      wavelength_um: (nw,) the model's wavelengths [um].

    Raises:
      TypeError: If the provider lacks dtype, nw or pad.
      ValueError: If the provider's dtype is not float32 or float64, or it
        has a different number of wavelengths.
    """
    missing = [name for name in _PROVIDER_MEMBERS if not hasattr(opacity, name)]
    if missing:
        raise TypeError(
            f'the opacity provider {type(opacity).__name__} lacks '
            f'{", ".join(missing)}: use PCAOpacity, GridOpacity or '
            'fast_transit.TableOpacity, or give yours these members')
    if np.dtype(opacity.dtype) not in _PROVIDER_DTYPES:
        raise ValueError(
            f"the opacity provider's dtype is {opacity.dtype}: the models run "
            'in float32 or float64; build the provider with one of them')
    if opacity.nw != np.size(wavelength_um):
        raise ValueError(
            f'wavelength_um has {np.size(wavelength_um)} values but the '
            f'opacity provider has {opacity.nw} wavelengths: pass the '
            "provider's own wavelength grid")


def check_x64(model):
    """Raises RuntimeError if JAX's float64 mode is off.

    Both models need it whatever the provider's dtype: their geometry is
    float64 (a chord is a difference of nearly equal radii), and with the
    mode off JAX would silently run it, and a float64 provider, in float32.

    Args:
      model: The model's name, for the message.

    Raises:
      RuntimeError: If jax_enable_x64 is off (importing striker turns it on).
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            f'{model} needs float64 for its geometry: jax_enable_x64 was '
            'turned off after importing striker; turn it back on with '
            "jax.config.update('jax_enable_x64', True) before building the "
            'model')


def check_count(name, value, minimum=1):
    """Raises ValueError unless value is an integer of at least minimum.

    An integral float (8.0) passes; a bool, NaN, infinity, a string or a
    fraction does not.

    Args:
      name: The argument's name, for the message.
      value: The value to check.
      minimum: The smallest allowed value.

    Raises:
      ValueError: If value is not an integer >= minimum.
    """
    # A 0-d array (np.array(32), jnp.asarray(32)) counts as its number.
    number = value.item() if np.ndim(value) == 0 and hasattr(
        value, 'item') else value
    ok = (isinstance(number, (int, float)) and
          not isinstance(number, bool) and np.isfinite(float(number)) and
          int(number) == number and number >= minimum)
    if not ok:
        want = ('a positive integer' if minimum == 1 else
                f'an integer >= {minimum}')
        raise ValueError(f'{name} must be {want}, not {value!r}')


def check_positive(name, value):
    """Raises ValueError unless value is a finite, positive number.

    Args:
      name: The argument's name with its unit, for the message.
      value: The value to check.

    Raises:
      ValueError: If value is not a finite number above 0, or is an array
        with a shape (pass a scalar, e.g. value.item()).
    """
    if np.ndim(value) > 0:
        raise ValueError(f'{name} must be finite and positive: pass a scalar '
                         f'(for one element, its .item()), not an array of '
                         f'shape {np.shape(value)}')
    try:
        number = np.nan if isinstance(value, _NOT_A_NUMBER) else float(value)
    except (TypeError, ValueError):
        number = np.nan
    if not (np.isfinite(number) and number > 0):
        raise ValueError(f'{name} must be finite and positive, not {value!r}')
