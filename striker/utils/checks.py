"""Plausibility checks shared by the readers and the spectra."""
import numpy as np

from striker.utils import log

_logger = log.get_logger(__name__)

# Rotation rates above this [rad/s] (periods under ~1.7 hours) get a
# warning: a period passed as a rate?
PLAUSIBLE_OMEGA = 1e-3


def warn_if_omega_implausible(omega):
    """Warns (once) if a rotation rate looks like a period.

    The readers (at read time) and the spectra (when Doppler uses it) both
    call this; the shared message is shown once.

    Args:
      omega: Rotation rate [rad/s].
    """
    if not np.isfinite(omega):
        log.warn_once(_logger, 'rotation rate omega = %s rad/s is not finite',
                      omega)
        return
    if abs(omega) > PLAUSIBLE_OMEGA:
        log.warn_once(
            _logger, 'rotation rate omega = %.4g rad/s is a rotation period '
            'of %.3g hours: is it a period (in days?) rather than the rate '
            '2 pi / period [rad/s]?', omega, 2 * np.pi / abs(omega) / 3600.0)


def check_ascending(name, values, strict=True):
    """Raises unless values is a 1-D, finite, ascending array.

    np.interp and the bracketing helpers silently return garbage for a
    descending grid, so readers check their grids with this.

    Args:
        name: What the values are, for the message.
        values: The array.
        strict: Require strictly ascending (else non-decreasing).

    Returns:
        values as a float array.

    Raises:
        ValueError: If it is not 1-D, is empty, has non-finite values or is
            not ascending.
    """
    values = np.asarray(values, float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f'{name} must be a 1-D array of finite numbers')
    if values.size == 0:
        raise ValueError(f'{name} is empty')
    step = np.diff(values)
    if np.any(step <= 0) if strict else np.any(step < 0):
        raise ValueError(f'{name} must be ascending')
    return values


def check_positive_int(name, value):
    """Raises ValueError unless value is an integer of at least 1.

    A bool, a float, a string and a NumPy bool are refused.

    Args:
        name: The argument's name, for the message.
        value: The value to check.

    Raises:
        ValueError: If value is not a positive integer.
    """
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, np.integer)) or value < 1):
        raise ValueError(f'{name} must be a positive integer, not {value!r}')


def renamed_argument(func_name, old_name, old_value, new_name, new_value):
    """Resolves an argument that was renamed (e.g. to carry its unit).

    The old keyword still works, with a one-time deprecation warning.

    Args:
        func_name: The function, for messages.
        old_name: The old keyword.
        old_value: What was passed as it (None if not passed).
        new_name: The new keyword.
        new_value: What was passed as it (None if not passed).

    Returns:
        The value to use (None if neither was passed).

    Raises:
        TypeError: If both were passed.
    """
    if old_value is None:
        return new_value
    if new_value is not None:
        raise TypeError(f'{func_name}: pass {new_name}= only ({old_name}= is '
                        'its old name)')
    log.warn_once(_logger, '%s: %s= is deprecated; it is now %s= (same units)',
                  func_name, old_name, new_name)
    return old_value
