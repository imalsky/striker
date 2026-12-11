"""Transmission and emission spectra through 3D exoplanet atmospheres, in JAX.

striker computes spectra through 3D exoplanet atmospheres (GCM output):

    from striker import gcm, opacity, spectra, clouds, plotting

See README.md and the notebooks in tutorials/.

Messages: everything striker tells you (warnings, and the informational
messages of verbose=True) is logged on the 'striker' logger and shown on
stderr as '[striker] ...' (see striker.utils.log). To see warnings only:

    striker.set_log_level('WARNING')

or, for a single block, `with striker.log.at_level('WARNING'): ...`.
Errors are raised as exceptions.

Importing striker turns on JAX's float64 mode (jax_enable_x64) for the whole
process, overriding JAX_ENABLE_X64=0: the opacity tables need it. The
plotting subpackage (which imports matplotlib) is not part of
`from striker import *`; use `from striker import plotting`.
"""
import importlib
import importlib.metadata
import os
import re

import jax

# The JAX release line striker is written and tested for (pyproject pins it;
# a source tree on sys.path bypasses the pin, and the failure would come
# deep inside a model).
MIN_JAX = (0, 12, 1)


def _check_jax_version(version):
    """Raises ImportError if a JAX version string is older than MIN_JAX."""
    nums = []
    for part in str(version).split('.')[:3]:
        digits = re.match(r'\d+', part)
        nums.append(int(digits.group()) if digits else 0)
    if tuple(nums) < MIN_JAX:
        raise ImportError(
            f'striker needs JAX >= {".".join(map(str, MIN_JAX))}; this is JAX '
            f'{version}. Upgrade it: pip install -U "jax>='
            f'{".".join(map(str, MIN_JAX))}"')


_check_jax_version(jax.__version__)

# The opacity tables span ~30 decades, so striker runs JAX in float64 (the
# fast backend and the opacity lookups then choose float32 where it is safe).
# This must happen before any striker module creates a JAX array. On Apple
# GPUs use JAX_PLATFORMS=cpu: Metal has no float64.
jax.config.update('jax_enable_x64', True)

# pylint: disable=wrong-import-position
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds
from striker.utils import constants
from striker.utils import log
from striker._logo import logo
# pylint: enable=wrong-import-position



def _version():
    """Returns striker's version, which is set once, in pyproject.toml.

    From the installed package's metadata, or, when run from a source tree
    that isn't installed, from pyproject.toml itself.
    """
    try:
        return importlib.metadata.version('striker')
    except importlib.metadata.PackageNotFoundError:
        pass
    pyproject = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             'pyproject.toml')
    try:
        with open(pyproject, encoding='utf-8') as f:
            found = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
    except OSError:
        found = None
    return found.group(1) if found else '0+unknown'


__version__ = _version()

# 'plotting' is left out so that `from striker import *` doesn't import
# matplotlib; striker.plotting still works (lazily, below).
__all__ = [
    'clouds', 'constants', 'enable_compilation_cache', 'gcm', 'log', 'logo',
    'opacity', 'results', 'retrieval', 'rm_clouds', 'rt', 'set_log_level',
    'spectra'
]

# Imported on first use (PEP 562), so `import striker` stays light and
# `striker.spectra` works without importing it first.
_LAZY = ('spectra', 'opacity', 'plotting', 'results', 'retrieval', 'rt')


def __getattr__(name):
    if name in _LAZY:
        return importlib.import_module(f'striker.{name}')
    raise AttributeError(f"module 'striker' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))

set_log_level = log.set_level

# The atmosphere and utility modules keep their short top-level names: `from
# striker import gcm` (bound above) and `import striker.gcm` (striker/gcm.py
# and friends, which hand back these same module objects).

# Compiled programs smaller or faster to build than this are not worth a disk
# write; the cap bounds the cache directory [bytes].
CACHE_MIN_COMPILE_SECONDS = 0.1
CACHE_MAX_BYTES = 2 * 1024**3
# STRIKER_COMPILATION_CACHE values that turn the cache off (any case); unset
# or anything else leaves it on.
_OFF_VALUES = ('0', 'false', 'off', 'no', '', 'none', 'disable', 'disabled')
# JAX's own defaults for those two settings: striker changes a setting only
# while it still has its default (and no JAX_* environment variable set it),
# so a value the user chose is kept.
_JAX_CACHE_DEFAULTS = {
    'jax_persistent_cache_min_compile_time_secs': (CACHE_MIN_COMPILE_SECONDS,
                                                   1.0),
    'jax_compilation_cache_max_size': (CACHE_MAX_BYTES, -1),
}


def enable_compilation_cache(cache_dir=None):
    """Keeps JAX's compiled programs on disk and reuses them.

    This turns on JAX's persistent compilation cache: a later call on the same
    grid, opacity table and options (in this process or a new one) skips
    compilation. striker turns it on at import unless you have already set
    JAX's cache directory yourself or set STRIKER_COMPILATION_CACHE=0 (or
    false / off / no / none / disable(d), or empty). Only programs that took
    over CACHE_MIN_COMPILE_SECONDS to compile are stored, and the directory
    is capped at CACHE_MAX_BYTES (oldest entries are evicted); either is left
    as it is if you have changed it from JAX's default. (striker can only
    tell from the value: if you set
    jax_persistent_cache_min_compile_time_secs to exactly JAX's default,
    1.0, it is still changed to CACHE_MIN_COMPILE_SECONDS; set it after
    importing striker, or via the environment, to keep 1.0.)

    Args:
        cache_dir: Directory for the cache. Defaults to ~/.cache/striker_jax.

    Returns:
        The expanded cache directory path.
    """
    cache_dir = os.path.expanduser(cache_dir or '~/.cache/striker_jax')
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', cache_dir)
    for name, (value, jax_default) in _JAX_CACHE_DEFAULTS.items():
        user_set = (name.upper() in os.environ or
                    getattr(jax.config, name, jax_default) != jax_default)
        if not user_set:
            jax.config.update(name, value)
    return cache_dir


def _cache_at_import():
    """Turns the compilation cache on at import, unless the user opted out.

    It is left alone when STRIKER_COMPILATION_CACHE is one of _OFF_VALUES,
    or when JAX's cache directory is already set (by the user, or by
    JAX_COMPILATION_CACHE_DIR), so striker never overrides a user's choice.
    """
    logger = log.get_logger(__name__)
    setting = os.environ.get('STRIKER_COMPILATION_CACHE', '1').strip().lower()
    if setting in _OFF_VALUES:
        logger.debug(
            'JAX compilation cache left off '
            '(STRIKER_COMPILATION_CACHE=%s).', setting)
        return
    existing = jax.config.jax_compilation_cache_dir
    if existing:
        logger.debug(
            'JAX compilation cache already set to %s; striker '
            'leaves it as is.', existing)
        return
    try:
        cache_dir = enable_compilation_cache(
            os.environ.get('STRIKER_COMPILATION_CACHE_DIR'))
    except OSError:
        # E.g. a read-only home directory: run without the cache.
        return
    logger.debug(
        'JAX compilation cache on, at %s (it applies to all JAX code in this '
        'process; JAX float64 mode is also on globally). Turn it off with '
        'STRIKER_COMPILATION_CACHE=0, or move it with '
        'STRIKER_COMPILATION_CACHE_DIR.', cache_dir)


_cache_at_import()
