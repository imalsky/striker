"""Tests of the package: imports, the compile-cache settings, the version and
logo, the shared helpers for convolution and interpolation, and the constants
that two files each hold a copy of."""
import importlib
import logging
import os
import re
import subprocess
import sys

import jax
import numpy as np
import pytest

import striker
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds
from striker.rt import _cuda
from striker.rt import column_cuda
from striker.rt import limb_cuda
from striker.rt import two_stream
from striker.utils import checks
from striker.utils import constants
from striker.utils import interp
from striker.utils import log
from striker.utils import spectral

from test_plotting_maps import _close_figures


def test_short_module_names_are_the_full_modules():
    """Checks striker.gcm etc. are the same objects as their full modules."""
    # pylint: disable=import-outside-toplevel
    import striker.gcm
    import striker.log
    import striker.constants
    import striker.clouds
    import striker.rm_clouds
    assert striker.gcm is gcm
    assert striker.clouds is clouds
    assert striker.rm_clouds is rm_clouds
    assert striker.log is log
    assert sys.modules['striker.gcm'] is gcm
    assert gcm.Atmosphere.__module__ == 'striker.atmosphere.gcm'


def test_importing_the_atmosphere_does_not_load_the_rt_code():
    """Checks the atmosphere and opacity layers don't import striker.rt."""
    code = (
        'import sys; import striker.atmosphere.gcm, striker.results, '
        'striker.opacity; '
        "print(sorted(m for m in sys.modules if m.startswith('striker.rt')))")
    env = dict(os.environ, JAX_PLATFORMS='cpu', STRIKER_COMPILATION_CACHE='0')
    out = subprocess.run([sys.executable, '-c', code],
                         capture_output=True,
                         text=True,
                         check=True,
                         env=env,
                         cwd=os.path.join(os.path.dirname(__file__), '..'))
    assert out.stdout.strip() == '[]'


@pytest.mark.parametrize('value', ['0', 'false', 'OFF', 'no'])
def test_cache_opt_out_values(monkeypatch, value):
    """Checks every off value leaves the cache alone."""
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', value)
    striker._cache_at_import()  # pylint: disable=protected-access
    assert not calls


def test_cache_respects_a_directory_the_user_set(monkeypatch):
    """Checks striker doesn't replace a cache directory set before import."""
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', '1')
    before = jax.config.jax_compilation_cache_dir
    jax.config.update('jax_compilation_cache_dir', '/tmp/users_own_cache')
    try:
        striker._cache_at_import()  # pylint: disable=protected-access
    finally:
        jax.config.update('jax_compilation_cache_dir', before)
    assert not calls
    if before is None:
        striker._cache_at_import()  # pylint: disable=protected-access
        assert len(calls) == 1


@pytest.mark.parametrize('resolution', [0, -100, float('nan')])
def test_convolve_rejects_a_bad_resolution_value(resolution):
    """Checks R <= 0 or NaN raises instead of passing the input through."""
    wl = np.geomspace(1.0, 2.0, 50)
    with pytest.raises(ValueError, match='resolution'):
        spectral.convolve_to_resolution(wl, np.ones(50), resolution)


def test_convolve_returns_a_new_float_array():
    """Checks the narrow-profile shortcut copies (and floats) the input."""
    wl = np.geomspace(1.0, 2.0, 50)
    spec = np.arange(50)
    out = spectral.convolve_to_resolution(wl, spec, 1e9)
    assert out is not spec and out.dtype == float


def test_interp_columns_matches_np_interp():
    """Checks the vectorised interpolation equals np.interp to rounding."""
    rng = np.random.default_rng(1)
    x = np.sort(rng.normal(size=(4, 5, 9)), -1)
    y = rng.normal(size=x.shape)
    xq = np.concatenate([np.linspace(-3, 3, 31), x[0, 0, [0, 4, 8]]])
    for kw in (dict(), dict(left=0.0, right=0.0)):
        got, = interp.interp_columns(x, xq, y, **kw)
        ref = np.array(
            [[np.interp(xq, x[i, j], y[i, j], **kw)
              for j in range(5)]
             for i in range(4)])
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-15)


def test_bracket_clamped_holds_at_the_edges():
    """Checks bracket_clamped clamps (unlike opacity.lookup.bracket)."""
    index, weight = interp.bracket_clamped([1.0, 2.0, 4.0], [0.0, 3.0, 9.0])
    np.testing.assert_array_equal(index, [0, 1, 1])
    np.testing.assert_allclose(weight, [0.0, 0.5, 1.0])


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(code, env_extra=None):
    env = dict(os.environ, JAX_PLATFORMS='cpu', **(env_extra or {}))
    env.pop('STRIKER_COMPILATION_CACHE', None)
    out = subprocess.run([sys.executable, '-c', code],
                         cwd=REPO,
                         env=env,
                         capture_output=True,
                         text=True,
                         check=True,
                         timeout=120)
    return out.stdout.strip()


@pytest.mark.usefixtures('_close_figures')
def test_import_keeps_user_cache_settings(tmp_path):
    code = ('import jax\n'
            "jax.config.update('jax_persistent_cache_min_compile_time_secs', "
            '5.0)\n'
            "jax.config.update('jax_compilation_cache_max_size', 123)\n"
            'import striker\n'
            'print(jax.config.jax_persistent_cache_min_compile_time_secs, '
            'jax.config.jax_compilation_cache_max_size)\n')
    assert _run(code,
                dict(STRIKER_COMPILATION_CACHE_DIR=str(tmp_path))) == '5.0 123'


@pytest.mark.usefixtures('_close_figures')
def test_lazy_submodules_and_exports():
    out = _run('import striker\n'
               "print(type(striker.spectra).__name__, "
               "'LimbMap' in striker.spectra.__all__, "
               'hasattr(striker.plotting, "map_at_pressure"), '
               'hasattr(striker.opacity, "OpacityTable"))\n',
               dict(STRIKER_COMPILATION_CACHE='0'))
    assert out == 'module True True True'
    with pytest.raises(AttributeError, match='nope'):
        getattr(striker, 'nope')


@pytest.mark.usefixtures('_close_figures')
def test_version_matches_pyproject():
    with open(os.path.join(REPO, 'pyproject.toml'), encoding='utf-8') as f:
        assert f'version = "{striker.__version__}"' in f.read()


@pytest.mark.usefixtures('_close_figures')
def test_interp_helpers_reject_descending():
    with pytest.raises(ValueError, match='ascending'):
        interp.interp_columns(np.array([[3.0, 2.0, 1.0]]), [1.5],
                              np.ones((1, 3)))
    with pytest.raises(ValueError, match='ascending'):
        interp.bracket_clamped(np.array([3.0, 2.0, 1.0]), [1.5])
    with pytest.raises(ValueError, match='empty'):
        checks.check_ascending('x', [])


@pytest.mark.usefixtures('_close_figures')
def test_convolve_uneven_grid_and_rows():
    wl_u = np.geomspace(1.0, 2.0, 2000)
    line = 1.0 - 0.5 * np.exp(-0.5 * ((wl_u - 1.5) / 2e-3)**2)
    ref = spectral.convolve_to_resolution(wl_u, line, 300.0)
    # The same spectrum on an uneven grid gives the same smoothed curve.
    x = np.linspace(0.0, 1.0, 1800)
    wl_n = 1.0 + x + 0.05 * np.sin(2 * np.pi * x)
    line_n = np.interp(wl_n, wl_u, line)
    out = spectral.convolve_to_resolution(wl_n, line_n, 300.0)
    # (1% of the smoothed line's depth: the line is sampled coarsely here.)
    assert np.max(np.abs(out - np.interp(wl_n, wl_u, ref))) < 4e-3
    rows = spectral.convolve_to_resolution(wl_u, np.vstack([line, line]),
                                           300.0)
    assert rows.shape == (2, 2000) and np.array_equal(rows[1], ref)


@pytest.mark.usefixtures('_close_figures')
def test_spectra_module_reload_keeps_all():
    spectra = importlib.import_module('striker.spectra')
    for name in spectra.__all__:
        assert hasattr(spectra, name), name


@pytest.mark.parametrize('resolution', [True, [100.0], 'R', 0.0, np.inf])
def test_convolve_rejects_a_bad_resolution_type(resolution):
    wl = np.linspace(1.0, 2.0, 50)
    with pytest.raises(ValueError, match='resolution'):
        spectral.convolve_to_resolution(wl, np.ones(50), resolution)


def test_convolve_refuses_profile_wider_than_grid():
    wl = np.exp(np.linspace(0.0, 0.1, 11215))
    with pytest.raises(ValueError, match='too low'):
        spectral.convolve_to_resolution(wl, np.ones(wl.size), 1e-3)
    with pytest.raises(ValueError, match='too low'):
        spectral.convolve_to_resolution(wl, np.ones(wl.size), 1e-6)


def test_convolve_warns_when_edges_dominate(caplog):
    wl = np.exp(np.linspace(0.0, 1.0, 200))
    with caplog.at_level(logging.WARNING, logger='striker'):
        out = spectral.convolve_to_resolution(wl, np.ones(200), 3.0)
    assert 'edge padding' in caplog.text
    np.testing.assert_allclose(out, 1.0)


def test_all_lists_lazy_modules_but_not_plotting():
    assert 'plotting' not in striker.__all__
    assert {'results', 'rt', 'spectra', 'opacity'} <= set(striker.__all__)
    assert striker.plotting.__name__ == 'striker.plotting'


def test_star_import_does_not_import_matplotlib():
    code = ('from striker import *; import sys; '
            "print('matplotlib' in sys.modules, results.__name__, "
            'rt.__name__)')
    env = dict(os.environ, JAX_PLATFORMS='cpu', STRIKER_COMPILATION_CACHE='0',
               PYTHONPATH=REPO)
    out = subprocess.run([sys.executable, '-c', code],
                         capture_output=True,
                         text=True,
                         env=env,
                         cwd=REPO,
                         check=True).stdout.split()
    assert out == ['False', 'striker.results', 'striker.rt']


@pytest.mark.parametrize('value', ['', 'none', 'Disable', 'disabled'])
def test_more_cache_off_values(monkeypatch, value):
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', value)
    striker._cache_at_import()  # pylint: disable=protected-access
    assert not calls


def test_logo_prints_on_request_only(capsys):
    """striker.logo() prints the logo; importing striker prints nothing."""
    import subprocess
    import sys
    import striker
    striker.logo()
    assert 's   t   r   i   k   e   r' in capsys.readouterr().out
    out = subprocess.run([sys.executable, '-c', 'import striker'],
                         capture_output=True, text=True, check=True,
                         env={**__import__('os').environ,
                              'JAX_PLATFORMS': 'cpu'})
    assert out.stdout == ''


def test_old_jax_is_refused_clearly():
    with pytest.raises(ImportError, match='0.12.1'):
        striker._check_jax_version('0.4.31')  # pylint: disable=protected-access
    striker._check_jax_version('0.12.1')  # pylint: disable=protected-access
    striker._check_jax_version('0.12.2rc1')  # pylint: disable=protected-access


def test_interp_columns_gradient_is_finite_with_repeated_end_nodes():
    x = np.array([0.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 2.0])
    for xq in (0.5, 1.0, 2.0):
        grad = jax.grad(lambda y_, q=xq: interp.interp_columns(
            jax.numpy.asarray(x), np.array([q]), y_)[0].sum())(
                jax.numpy.asarray(y))
        assert np.isfinite(np.asarray(grad)).all(), xq
    got, = interp.interp_columns(x, [1.0], y)
    assert got[0] == np.interp(1.0, x, y)


@pytest.mark.parametrize('shape', [(1, 8, 5), (8, 5), (4, 8, 5)])
def test_interp_columns_broadcasts_per_column_queries(shape):
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(size=(4, 8, 10)), -1)
    y = rng.uniform(size=(4, 8, 10))
    xq = rng.uniform(size=shape)
    for conv in (np.asarray, jax.numpy.asarray):
        got, = interp.interp_columns(conv(x), conv(xq), conv(y))
        xq_full = np.broadcast_to(xq, (4, 8, 5))
        want = np.array([[np.interp(xq_full[i, j], x[i, j], y[i, j])
                          for j in range(8)] for i in range(4)])
        np.testing.assert_allclose(got, want, rtol=1e-12)
    with pytest.raises(ValueError, match='at least 1-D'):
        interp.interp_columns(x, 0.5, y)


@pytest.mark.parametrize('bad', [[0.0, 1.0, 2.0], [1.0, 2.0, np.inf],
                                 [-1.0, 1.0, 2.0], [1.0, np.nan, 2.0]])
def test_convolve_refuses_wavelengths_that_are_not_positive_and_finite(bad):
    """0 and inf passed and returned the spectrum unsmoothed; negative and
    NaN crashed on an integer conversion."""
    with pytest.raises(ValueError, match='finite and positive'):
        spectral.convolve_to_resolution(np.array(bad), np.ones(3), 100.0)


def _kernel_constants(name):
    """The int, float and double constexpr values of a kernel file, by name."""
    values = {}
    declared = re.findall(r'^constexpr (?:int|float|double) (k\w+) = ([^;]+);',
                          (_cuda.KERNELS / name).read_text(), re.M)
    for key, expression in declared:
        # Drop the float suffix; earlier constants may appear by name.
        expression = re.sub(r'(?<=\d)f\b', '', expression)
        # pylint: disable-next=eval-used
        values[key] = eval(expression, {'__builtins__': {}}, values)
    return values


def test_python_copies_of_the_kernel_constants_agree():
    """The drivers size buffers and bounds from their own copies of the
    kernel files' constants, and the column kernel clips as two_stream does."""
    limb = _kernel_constants('limb_emission.cu')
    column = _kernel_constants('column_emission.cu')
    # pylint: disable=protected-access
    assert (limb['kWidth'], limb['kSlots'], limb['kMaxSlots'], limb['kWave'],
            limb['kTempFloor'], limb['kHeadRows'], 1 << limb['kRefShift']) == (
                limb_cuda._WIDTH, limb_cuda._SLOTS, limb_cuda._MAX_SLOTS,
                limb_cuda._WAVE, limb_cuda._T_FLOOR, limb_cuda._HEAD_ROWS,
                limb_cuda._NODE_KEYS)
    assert column['kWave'] == column_cuda._WAVE
    for kernel in (limb, column):
        assert kernel['kWarp'] == _cuda._WARP
    # (The staged rows' stride, kWave + 2 pad + 1 floats, is not a constant
    # of the kernel files: the GPU tests fail if tile_row_bytes differs.)
    assert (column['kDtauMin'], column['kDtauMax'],
            column['kDtauSlopeMax']) == (two_stream.DTAU_MIN,
                                         two_stream.DTAU_MAX,
                                         two_stream.DTAU_SLOPE_MAX)


def test_numpy_and_jax_planck_functions_agree():
    """utils.spectral.planck_nu and rt.two_stream.planck_nu are two forms of
    one function; they differ only where B underflows."""
    nu = (constants.C / (np.geomspace(0.3, 30.0, 40) * 1e-6))[:, None]
    # 0.5 K is under the 1 K floor both apply.
    temperature = np.array([0.5, 1.0, 40.0, 300.0, 1500.0, 5000.0])
    want = spectral.planck_nu(nu, temperature)
    assert np.all(want[:, 0] == want[:, 1]) and want[-1, 0] > 0
    np.testing.assert_allclose(two_stream.planck_nu(nu, temperature), want,
                               rtol=1e-12, atol=1e-300)
    # In float32 B is 0 above h nu / k T = 88.7; atol covers the tail's
    # last digits.
    single = np.asarray(two_stream.planck_nu(nu, temperature.astype(np.float32)))
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, want, rtol=1e-5, atol=1e-30)
