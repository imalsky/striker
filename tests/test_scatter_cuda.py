"""The CUDA scattering kernels (scatter_cuda) against known answers, on a GPU.

The kernels solve two_stream's equations in float32 by another arithmetic (one sweep up the column that adds
positive terms). Their known answer is two_stream's own system solved in 400 digits (toon_reference), on columns
where float64 two_stream is exact and on columns where it is not. Skipped without a GPU.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import toon_reference
from striker.rt import scatter_cuda
from striker.rt import two_stream

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu',
                                reason='the scattering kernels run on a GPU')

NT = 60
C_LIGHT = 2.99792458e8
KINDS = ('smooth', 'random', 'jagged', 'resonance', 'thin', 'white', 'deep')
# Of the 400-digit value, on the columns below (over 2000 columns a kind: 6.3e-6 at most).
THERMAL_RTOL = 2e-5
# The starlight over the incident flux, at most 1: an absolute error (over 2000 columns a kind: 1.5e-6 at most).
STAR_ATOL = 5e-6


def _columns(rng, n, kind):
    """(T, dtau, co-albedo, g), each (n, NT), top first, rounded to float32 so that every solver gets the same
    numbers. 'random' draws each layer alone: dtau from 1e-8 to 1e3, co-albedo from 1e-7 to 1 (three layers in
    ten do not scatter), g from -1 to 1, under temperatures that rise downward. The other kinds change one
    thing."""
    T = np.sort(rng.uniform(500, 2500, (n, NT)), axis=-1)
    dtau = 10.0**rng.uniform(-8, 3, (n, NT))
    c = 10.0**rng.uniform(-7, 0, (n, NT))
    c[rng.random((n, NT)) < 0.3] = 1.0
    g = rng.uniform(-1, 1, (n, NT))
    if kind == 'jagged':  # temperatures in no order
        T = rng.uniform(500, 2500, (n, NT))
    elif kind == 'resonance':  # lambda mu = 1, where two_stream takes a series
        c[:], g[:] = 0.249999, 0.0
        dtau = 10.0**rng.uniform(-3, 2, (n, NT))
    elif kind == 'thin':
        dtau[:], c[:] = 1e-6, 0.01
    elif kind == 'white':  # conservative scattering
        c[:], g, dtau = 1e-6, rng.uniform(0, 0.95, (n, NT)), 10.0**rng.uniform(-2, 4, (n, NT))
    elif kind == 'deep':
        dtau = 10.0**rng.uniform(-2, 6, (n, NT))
    elif kind == 'smooth':  # one cloud through a column whose depth grows downward
        dtau = np.exp(np.linspace(np.log(1e-4), np.log(50.0), NT))[None] * rng.uniform(0.3, 3, (n, 1))
        c = np.clip(10.0**rng.uniform(-4, 0, (n, 1)) * np.ones((n, NT)), 0, 1)
        g = rng.uniform(0, 0.9, (n, 1)) * np.ones((n, NT))
    return tuple(a.astype(np.float32).astype(float) for a in (T, dtau, c, g))


def _planck(T, wavelength):
    """The interfaces' Planck function over the column's largest, (n, NT + 1): B_nu underflows float32 at 0.5 um
    and 500 K, and the intensity is linear in it."""
    b0 = np.asarray(two_stream.planck_nu(C_LIGHT / wavelength, two_stream.interface_temperatures(jnp.asarray(T))))
    return b0 / b0.max(axis=-1, keepdims=True)


@pytest.mark.parametrize('kind', KINDS)
def test_layers_match_a_400_digit_solve(kind):
    """Checks the thermal intensity and the reflected starlight of columns given layer by layer against
    two_stream's system solved in 400 digits, with and without the delta-Eddington scaling."""
    rng = np.random.default_rng(KINDS.index(kind))
    n = 6
    for wavelength in (0.5e-6, 10e-6):
        for scaled in (True, False):
            T, dtau, c, g = _columns(rng, n, kind)
            mu_0 = rng.uniform(0.02, 1.0, n)
            thermal, star = scatter_cuda.layers(dtau, 1.0 - c, c, g, _planck(T, wavelength), mu_0,
                                                delta_eddington=scaled)
            for i in range(n):
                want, b_max = toon_reference.thermal(dtau[i], c[i], g[i], T[i], wavelength, scaled, exact=True)
                want_star = max(toon_reference.reflected(dtau[i], c[i], g[i], mu_0[i], scaled), 0)
                where = (kind, wavelength, scaled, i)
                assert float(thermal[i]) == pytest.approx(float(want / b_max), rel=THERMAL_RTOL), where
                assert float(star[i]) == pytest.approx(float(want_star), abs=STAR_ATOL), where


def test_layers_that_do_not_scatter_are_the_clear_solve():
    """Checks columns without scattering against two_stream's pure-absorption intensity in float64, and that a
    night-side column (mu_0 <= 0) reflects nothing."""
    rng = np.random.default_rng(7)
    T, dtau, _, g = _columns(rng, 40, 'random')
    b0 = _planck(T, 3e-6)
    thermal, star = scatter_cuda.layers(dtau, 0 * dtau, 1 + 0 * dtau, g, b0, np.linspace(-1, 0, 40))
    want = two_stream.thermal_pure_absorption(jnp.asarray(dtau), jnp.asarray(T), C_LIGHT / 3e-6, jnp.asarray(b0))
    np.testing.assert_allclose(np.asarray(thermal), np.asarray(want), rtol=2e-6)
    assert not np.any(np.asarray(star))


def test_a_grazing_star_reflects_a_finite_light():
    """Checks columns under a star at the horizon, down to cosines whose inverse overflows float32, against the
    400-digit solve: the starlight is finite and within the same bound."""
    rng = np.random.default_rng(11)
    mu_0 = np.array([1e-42, 1e-38, 1e-33, 1e-25, 1e-12, 1e-4], np.float32).astype(float)
    T, dtau, c, g = _columns(rng, mu_0.size, 'random')
    _, star = scatter_cuda.layers(dtau, 1.0 - c, c, g, _planck(T, 2e-6), mu_0)
    for i, mu in enumerate(mu_0):
        want = max(toon_reference.reflected(dtau[i], c[i], g[i], mu, True), 0)
        assert float(star[i]) == pytest.approx(float(want), abs=STAR_ATOL), mu


def test_a_nan_layer_gives_nan_and_the_result_repeats():
    """Checks a NaN in any input of a column reaches its results and no other column's, and that two launches
    agree bit for bit."""
    rng = np.random.default_rng(3)
    T, dtau, c, g = _columns(rng, 8, 'random')
    c[:, 30] = 0.5  # a layer that scatters reads all four
    b0, mu_0 = _planck(T, 2e-6), np.full(8, 0.5)
    clean = [np.asarray(x) for x in scatter_cuda.layers(dtau, 1.0 - c, c, g, b0, mu_0)]
    again = [np.asarray(x) for x in scatter_cuda.layers(dtau, 1.0 - c, c, g, b0, mu_0)]
    assert all(a.tobytes() == b.tobytes() for a, b in zip(clean, again))
    for column in range(4):  # the column whose input `column` is NaN: dtau, w0, 1 - w0, g
        cells = [dtau.copy(), 1.0 - c, c.copy(), g.copy()]
        cells[column][column, 30] = np.nan
        thermal, star = (np.asarray(x) for x in scatter_cuda.layers(*cells, b0, mu_0))
        other = np.arange(8) != column
        assert np.isnan(thermal[column]) and np.isnan(star[column]), column
        assert thermal[other].tobytes() == clean[0][other].tobytes(), column
        assert star[other].tobytes() == clean[1][other].tobytes(), column
    cells = [dtau, 1.0 - c, c, g]
    hot = b0.copy()
    hot[5, 12] = np.nan
    thermal, _ = scatter_cuda.layers(*cells, hot, mu_0)
    assert np.isnan(thermal[5]) and np.sum(np.isnan(np.asarray(thermal))) == 1
