"""Tests for the round-3 fixes outside striker.rt (REDTEAM_ROUND3.md)."""
import logging
import os
import subprocess
import sys

import jax
import numpy as np
import pytest

import striker
from striker import results
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds
from striker.opacity import chimera
from striker.opacity import table
from striker.utils import interp
from striker.utils import log
from striker.utils import spectral


# ------------------------------------------------------------- B4: stand-ins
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


# -------------------------------------------------------- A4: the JAX cache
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


# ------------------------------------------------------------- A3: logging
def test_level_names_work_without_python_311_api(monkeypatch):
    """Checks set_level parses names without logging.getLevelNamesMapping."""
    monkeypatch.delattr(logging, 'getLevelNamesMapping', raising=False)
    previous = striker.set_log_level('warning')
    try:
        assert log.get_logger('striker').level == logging.WARNING
        with pytest.raises(ValueError, match='unknown log level'):
            striker.set_log_level('LOUD')
    finally:
        striker.set_log_level(previous)


# ------------------------------------------------------- A1: grid matching
def test_wavelength_grids_must_match_to_a_small_fraction_of_a_pixel():
    """Checks a 0.5% (many-pixel) shift no longer counts as the same grid."""
    lam = np.geomspace(1e-6, 2e-6, 1000)
    # pylint: disable=protected-access
    assert table._same_wavelengths(lam, lam.copy())
    assert not table._same_wavelengths(lam, lam * 1.005)
    assert not table._same_wavelengths(lam, lam[:-1])
    assert not table._same_values(np.array([100.0, 200.0]),
                                  np.array([100.0, 200.1]))


# ------------------------------------------- A7, A8: copies and equality
def test_result_classes_compare_by_identity_and_hash():
    """Checks == doesn't raise on numpy fields, and objects are hashable."""
    a = results.Spectrum(np.arange(3.0), np.arange(3.0))
    b = results.Spectrum(np.arange(3.0), np.arange(3.0))
    assert a == a and a != b  # pylint: disable=comparison-with-itself
    assert len({a, b}) == 2
    deck = clouds.gray_deck(1e-2)
    assert deck in [deck]


def test_phase_curve_band_takes_t_star():
    """Checks band works without meta['t_star'] when given t_star=."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.linspace(1.0, 2.0, 5),
                            np.ones((2, 5)), np.ones((2, 5)), np.ones((2, 5)))
    with pytest.raises(ValueError, match='t_star'):
        pc.band(1.0, 2.0)
    np.testing.assert_allclose(pc.band(1.0, 2.0, t_star=5000.0), 1.0)
    assert pc.spectra is pc.spectra  # built once


# -------------------------------------------------------------- A12: save
def test_opacity_table_save_checks_suffix_and_overwrite(tmp_path):
    """Checks save refuses odd suffixes and existing files by default."""
    tab = table.OpacityTable(np.array([500.0, 1000.0]), np.array([1.0, 1e5]),
                             np.array([1e-6, 2e-6]), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match='npz'):
        tab.save(tmp_path / 'table.dat')
    tab.save(tmp_path / 'table.npz')
    with pytest.raises(FileExistsError):
        tab.save(tmp_path / 'table.npz')
    tab.save(tmp_path / 'table.npz', overwrite=True)


# ---------------------------------------------- A14: convolve_to_resolution
@pytest.mark.parametrize('resolution', [0, -100, float('nan')])
def test_convolve_rejects_bad_resolution(resolution):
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


# ---------------------------------------- B1, B2: shared interpolation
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


# ----------------------------------------------- B11: species order
def test_chem_species_in_file_order(tmp_path):
    """Checks a chemistry table's species keep the file's column order."""
    pytest.importorskip('pandas')
    path = tmp_path / 'chem.dat'
    lines = ['T(k) #P(bar) mu H2O CO CH4 H2']
    for t in (500.0, 1000.0):
        for p in (1.0, 10.0):
            lines.append(f'{t} {p} 2.3 1e-4 1e-5 1e-6 0.8')
    path.write_text('\n'.join(lines) + '\n')
    chem = chimera.Chem(str(path))
    assert list(chem.abundance) == ['H2O', 'CO', 'CH4', 'H2']
