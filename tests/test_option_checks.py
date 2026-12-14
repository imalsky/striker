"""Tests of the option and number checks of the transmission and emission
front ends, and of the opacity below the lowest table pressure."""
import logging

import jax
import numpy as np
import pytest

from striker import spectra
from striker.opacity import lookup
from striker.opacity import table as table_mod
from striker.rt import doppler as doppler_lib
from striker.rt import fast_transit as ft
from striker.rt import transmission as trm
from striker.utils import checks
from striker.utils import log

import analytic_3d as a3
from test_emission_model_cache import _fresh_cache
from test_plotting_maps import _close_figures


@pytest.mark.usefixtures('_close_figures')
def test_nan_rotation_rate_warns(caplog):
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        checks.warn_if_omega_implausible(float('nan'))
    assert 'not finite' in caplog.text


@pytest.fixture(scope='module')
def gray():
    """The exact gray table (kappa = sigma P / k T: slope 1 in log P)."""
    return a3.opacity_table()


@pytest.fixture(scope='module')
def cut(gray):
    """The gray table without its nodes below 1e-2 Pa."""
    keep = gray.pressures >= 1e-2
    return table_mod.OpacityTable(gray.temperatures, gray.pressures[keep],
                                  gray.lambdas, gray.log10_kappa[:, keep])


@pytest.fixture(scope='module')
def small():
    """A small analytic atmosphere reaching ~1e-6 Pa at its top."""
    return a3.atmosphere(8, 16, 24, dt=300.0)


def test_lookup_extrapolates_as_p_below_the_table(cut):
    """Checks kappa(P) = kappa(P_min) P / P_min below the lowest node."""
    args = (cut.temperatures, cut.pressures_log10, cut.lambdas,
            cut.log10_kappa)
    wl = cut.lambdas[0]
    p0 = cut.pressures[0]
    k0 = float(lookup.lookup_kappa(*args, 1000.0, p0, wl))
    assert k0 == pytest.approx(a3.SIGMA * p0 / (a3.K_B * 1000.0), rel=1e-12)
    for f in (0.5, 1e-3, 1e-12):
        k = float(lookup.lookup_kappa(*args, 1000.0, f * p0, wl))
        assert k == pytest.approx(k0 * f, rel=1e-9)
    # Above the top node, still clamped.
    top = float(lookup.lookup_kappa(*args, 1000.0, cut.pressures[-1], wl))
    assert float(lookup.lookup_kappa(*args, 1000.0, 1e3 * cut.pressures[-1],
                                     wl)) == pytest.approx(top, rel=1e-13)


def test_low_pressure_gradient_is_finite(cut):
    """Checks d kappa / d P is finite and right below and above P_min."""
    args = (cut.temperatures, cut.pressures_log10, cut.lambdas,
            cut.log10_kappa)

    def f(p):
        return lookup.lookup_kappa(*args, 1000.0, p, cut.lambdas[0])

    p0 = float(cut.pressures[0])
    for p in (0.3 * p0, 3.0 * p0):
        g = float(jax.grad(f)(p))
        assert np.isfinite(g)
        assert g == pytest.approx(float(f(p)) / p, rel=1e-6)


@pytest.mark.parametrize('backend, shell', [('fast', 'linear'), ('fast', 'c'),
                                            ('raystrike', 'c')])
def test_every_backend_matches_a_table_extended_as_p(gray, cut, small, backend,
                                                     shell):
    """Checks the cut table gives the full gray table's depth.

    The gray table continues with slope 1 in log P, exactly what the
    extrapolation assumes, so cutting its low-pressure nodes must not
    change the depth (it did by up to ~1e3 ppm when the lookup clamped).
    """
    assert small.pressure.min() < 1e-2 * 1e-3
    kw = dict(backend=backend, shell=shell, dtype=np.float64, verbose=False)
    full = spectra.transmission(small, gray, a3.R_STAR, **kw).depth_ppm
    trunc = spectra.transmission(small, cut, a3.R_STAR, **kw).depth_ppm
    np.testing.assert_allclose(trunc, full, rtol=0, atol=1e-6)


def test_check_covers_low_pressure_wording(cut, small, caplog):
    """Checks native low-P cells warn (units?) and say 'extrapolated'."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert not cut.check_covers(small.temperature, small.pressure)
    assert "below the opacity table's lowest pressure" in caplog.text
    assert 'extrapolated as kappa(P_min) * P / P_min' in caplog.text
    assert 'clamped' not in caplog.text


@pytest.mark.parametrize('shell', ['Linear', 'LINEAR', 'C', 'Mid', 'lin', '',
                                   'bogus', None])
def test_unknown_shell_raises(gray, small, shell):
    """Checks a shell that isn't exactly 'linear', 'c' or 'mid' raises."""
    for backend in ('fast', 'raystrike'):
        with pytest.raises(ValueError, match='shell must be'):
            spectra.transmission(small,
                                 gray,
                                 a3.R_STAR,
                                 backend=backend,
                                 shell=shell,
                                 verbose=False)
    with pytest.raises(ValueError, match='shell must be'):
        trm.TransmissionModel(small, gray, a3.R_STAR, shell=shell)
    with pytest.raises(ValueError, match='shell must be'):
        ft.level_average(small.temperature, small.pressure, shell)


@pytest.mark.parametrize('convention', ['OBS', 'Obs', 'observer', 'C', None])
def test_unknown_convention_raises(gray, small, convention):
    """Checks a convention that isn't exactly 'obs' or 'c' raises."""
    with pytest.raises(ValueError, match='convention must be'):
        spectra.transmission(small,
                             gray,
                             a3.R_STAR,
                             convention=convention,
                             verbose=False)
    with pytest.raises(ValueError, match='convention must be'):
        ft.los_velocity(0.0, 0.0, 0.0, 0.0, 0.0, 1e7, None, 0.0, convention,
                        rotation=False)


def test_result_meta_is_not_shared(gray, small):
    """Checks editing one result's meta changes nothing else."""
    model = trm.TransmissionModel(small, gray, a3.R_STAR, phase=[0.0, 1.0])
    a, b = model(small), model(small)
    a.meta['phase'][0] = 45.0
    a.meta['opacity']['edited'] = True
    assert b.meta['phase'] == [0.0, 1.0]
    assert model.meta['phase'] == [0.0, 1.0]
    assert model(small).meta['phase'] == [0.0, 1.0]
    assert 'edited' not in gray.meta and 'edited' not in b.meta['opacity']
    s = spectra.transmission(small, gray, a3.R_STAR, verbose=False)
    s.meta['opacity']['edited'] = True
    assert 'edited' not in gray.meta
    lm = model.limb_map(small)
    lm.meta['phase'][0] = 45.0
    assert model.meta['phase'] == [0.0, 1.0]


@pytest.mark.parametrize('kw, match', [
    (dict(phase=[]), 'phase must be'),
    (dict(phase=[[0.0, 1.0]]), 'phase must be'),
    (dict(phase='x'), 'phase must be'),
    (dict(r_star=[a3.R_STAR]), 'r_star must be a single number'),
    (dict(chunk=0), 'chunk must be'),
    (dict(chunk=-3), 'chunk must be'),
    (dict(chunk=2.5), 'chunk must be'),
    (dict(chunk=True), 'chunk must be'),
    (dict(max_memory_gb=float('nan')), 'max_memory_gb must be'),
    (dict(max_memory_gb=-1.0), 'max_memory_gb must be'),
    (dict(lon_step=0), 'lon_step must be'),
    (dict(lon_step=-5), 'lon_step must be'),
    (dict(lon_step=400), 'lon_step must be'),
    (dict(dtype=np.float16), 'dtype must be float32 or float64'),
    (dict(dtype=np.int32), 'dtype must be float32 or float64'),
    (dict(dtype=np.complex64), 'dtype must be float32 or float64'),
])
def test_bad_options_raise_clearly(gray, small, kw, match):
    """Checks bad options raise a clear ValueError before any work."""
    args = dict(r_star=a3.R_STAR)
    args.update(kw)
    r_star = args.pop('r_star')
    with pytest.raises(ValueError, match=match):
        spectra.transmission(small, gray, r_star, verbose=False, **args)
    with pytest.raises(ValueError, match=match):
        trm.TransmissionModel(small, gray, r_star, **args)


def test_contribution_names_unknown_keywords(gray, small):
    """Checks an unknown keyword is reported against the right function."""
    with pytest.raises(TypeError, match="transmission_contribution.*'bogus'"):
        spectra.transmission_contribution(small, gray, a3.R_STAR, bogus=1)


def test_rotation_error_mentions_omega():
    """Checks the missing-period error points to meta['omega']."""
    with pytest.raises(ValueError, match="meta\\['omega'\\]"):
        doppler_lib.resolve_rotation_period(None, {}, True)


def test_no_duplicate_constants():
    """Checks the speed of light comes from constants (no G_NEWTON)."""
    from striker.utils import constants
    assert constants.C_M_S == float(constants.C)
    assert not hasattr(ft, 'C_M_S') and not hasattr(trm, 'C_LIGHT')
    assert not hasattr(ft, 'G_NEWTON')


@pytest.mark.usefixtures('_fresh_cache')
@pytest.mark.parametrize('bad', ['3', [3.0], np.array([1.0, 2.0]), True])
def test_rotation_period_must_be_a_number(bad):
    with pytest.raises(ValueError, match='rotation_period_days'):
        doppler_lib.resolve_rotation_period(bad, {}, True)


@pytest.mark.usefixtures('_fresh_cache')
@pytest.mark.parametrize('bad', ['2e-5', [2e-5], True])
def test_meta_omega_must_be_a_number(bad):
    with pytest.raises(ValueError, match='omega'):
        doppler_lib.resolve_rotation_period(None, {'omega': bad}, True)


@pytest.mark.usefixtures('_fresh_cache')
def test_numpy_scalars_still_work():
    assert doppler_lib.resolve_rotation_period(np.float32(3.0), {}, True) == 3.0
    assert np.isclose(
        doppler_lib.resolve_rotation_period(None, {'omega': np.array(2e-5)},
                                            True), 2 * np.pi / 2e-5 / 86400)
