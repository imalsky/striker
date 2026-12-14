"""Round-12 bug-hunt regressions: transmission, geometry helpers, utilities."""

import jax
import numpy as np
import pytest

from striker import results
from striker.utils import interp, spectral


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


def test_band_refuses_a_zero_wavelength():
    """A 0 um entry made the Planck weights NaN, and band() then said the
    throughput was zero."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.array([0.0, 1.0, 2.0]),
                            np.ones((2, 3)), np.ones((2, 3)),
                            np.zeros((2, 3)), dict(t_star=5000.0))
    with pytest.raises(ValueError, match='positive'):
        pc.band(0.0, 2.0)
