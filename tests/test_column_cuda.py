"""The CUDA column kernels (column_cuda) against the float64 XLA column solve, on a GPU.

The kernels evaluate the same solve in float32 with other formulas for the thin-layer terms, so the disc fluxes agree
with the float64 path to float32 rounding, and the kernels' own result repeats bit for bit. Skipped without a GPU.
"""
import jax
import numpy as np
import pytest

import analytic_emission as ae
from striker.opacity import table
from striker.rt import column_cuda, emission

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu',
                                reason='the column kernels run on a GPU')

# float32 rounding, with margin. The reference also has float64 inputs (T, table): the kernels are 1.0e-6 from it here,
# and column_kernel 1.2e-6. (From the same float32 inputs, on the production grid, the kernels are within 5.5e-8 of a
# float64 solve.)
RTOL = 2e-6


def _opacity():
    """A table whose log10 kappa varies with T, P and wavelength, so that the layers range from thin to opaque."""
    lam = np.geomspace(1e-6, 1.2e-5, 300)
    temps = np.linspace(300.0, 3000.0, 28)
    pressures = np.logspace(-4, 8, 49)
    lk = (np.log10(8.7e-30) + np.log10(pressures)[None, :, None] -
          np.log10(ae.K_B * temps)[:, None, None] +
          2.0 * np.sin(lam / 7e-7)[None, None, :] +
          1e-3 * (temps[:, None, None] - 1500.0) * np.cos(lam / 3e-6))
    return table.OpacityTable(temps, pressures, lam, lk)


def _day_night(lat, lon, z):
    return (1100.0 + 500.0 * np.cos(np.radians(lon - 180.0)) *
            np.cos(np.radians(lat)) + 300.0 * np.exp(-z / 2e6))


@pytest.mark.parametrize('phase', [180.0, 60.0])
def test_kernels_match_the_float64_solve(phase):
    """Checks the disc flux against emission's XLA column solve in float64,
    and that the kernels' result repeats bit for bit."""
    opac = _opacity()
    atm = ae.atmosphere(12, 24, 30, _day_night, z_top=1.2e7)
    st = emission.setup(atm, opac, ae.R_STAR, ae.T_STAR, phase=phase,
                        dtype=np.float32)
    st64 = emission.setup(atm, opac, ae.R_STAR, ae.T_STAR, phase=phase,
                          dtype=np.float64)
    flux = emission._start_columns(st.T, st.T_solve, st.P, st.dl, st.tab,
                                      emission._visible_disc(st)).result()
    again = emission._start_columns(st.T, st.T_solve, st.P, st.dl, st.tab,
                                      emission._visible_disc(st)).result()
    ref = emission._solve(st64, np.arange(st64.wl.size))[0]
    assert flux.tobytes() == again.tobytes()
    assert np.all(flux > 0)
    np.testing.assert_allclose(flux, ref, rtol=RTOL)
