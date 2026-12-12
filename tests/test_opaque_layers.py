"""Opaque layers: the source slope takes the layer's own optical depth.

The solve clips each layer's optical depth for its exponentials (two_stream.DTAU_MAX), but the Planck slope
b1 = Delta B / dtau must use the layer's own dtau: from the clipped one, an opaque layer emitted B_top + Delta B / 30
instead of B_top + Delta B / dtau. Checked on the JAX solves, and on a GPU on the CUDA and Pallas column kernels.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
from striker.opacity import table
from striker.rt import column_cuda, emission, two_stream
from striker.utils import constants

NTAU = 30
TEMPERATURE = np.linspace(800.0, 1600.0, NTAU)  # [K], top first
WAVELENGTH = 2e-6  # [m]
NU = constants.C / WAVELENGTH
# Round-off of the float64 solves on these columns is ~1e-14; the old slope was 2e-4 to 5e-3 off.
RTOL = 1e-12
on_gpu = pytest.mark.skipif(jax.default_backend() != 'gpu', reason='the column kernels run on a GPU')


def _full_solve(dtau, w0):
    """The thermal intensity of two_stream, without a star."""
    return float(
        two_stream.two_stream(dtau, w0, 0.0, TEMPERATURE, WAVELENGTH, 180.0, 0.0, 5000.0, 7e8, 1e30,
                              reflected=False)[0])


@pytest.mark.parametrize('dtau', [31.0, 100.0, 1e3, 1e8, np.inf])
def test_an_opaque_top_layer_emits_the_analytic_intensity(dtau):
    """Checks a column of layers with optical depth dtau against int_0^inf (B_0 + b1 tau) e^-tau dtau
    = B_0 + Delta B / dtau, the layers below being behind e^-dtau."""
    b0 = np.asarray(two_stream.planck_nu(NU, two_stream.interface_temperatures(TEMPERATURE)))
    exact = b0[0] + (b0[1] - b0[0]) / dtau
    column = np.full(NTAU, dtau)
    pure = float(two_stream.thermal_pure_absorption(column, TEMPERATURE, NU))
    assert abs(pure / exact - 1) < RTOL
    assert abs(_full_solve(column, 0.0) / exact - 1) < RTOL


@pytest.mark.parametrize('dtau', [100.0, 1e3])
def test_a_tiny_albedo_changes_nothing(dtau):
    """Checks an albedo of 1e-9 against 0 on opaque layers. (The clip is 30 without scattering and 1e6 with it, so
    the old slope made them differ by 4e-3 to 5e-3.) Measured 1.7e-10, the albedo's own effect."""
    column = np.full(NTAU, dtau)
    assert abs(_full_solve(column, 1e-9) / _full_solve(column, 0.0) - 1) < 1e-9


def test_splitting_an_opaque_layer_changes_nothing():
    """Checks a layer of dtau 100, with B linear in tau, against the same layer as 10 layers of 10: the source is the
    same function of tau, so the intensity is too. (With the old slope the first was 5.9e-3 off.)"""
    b0 = np.asarray(two_stream.planck_nu(NU, two_stream.interface_temperatures(TEMPERATURE[:6])))
    one = np.array([0.3, 100.0, 0.5, 2.0, 1.0, 60.0])
    piece = b0[1] + (b0[2] - b0[1]) * np.linspace(0.0, 1.0, 11)
    split = np.concatenate([one[:1], np.full(10, 10.0), one[2:]])
    b0_split = np.concatenate([b0[:1], piece, b0[3:]])
    whole = float(two_stream.thermal_pure_absorption(one, None, NU, b0=b0))
    parts = float(two_stream.thermal_pure_absorption(split, None, NU, b0=b0_split))
    assert abs(whole / parts - 1) < RTOL


def _opaque_setup(log10_kappa):
    """A float32 Setup whose every cell has the opacity 10^log10_kappa [1/m], and a temperature gradient at the
    top (30 K a level) so that the old slope was ~1e-3 off."""
    lam = np.geomspace(1e-6, 1e-5, 40)
    temps = np.linspace(300.0, 3000.0, 28)
    pressures = np.logspace(-6, 8, 15)
    opac = table.OpacityTable(temps, pressures, lam, np.full((temps.size, pressures.size, lam.size), log10_kappa))

    def temperature(lat, lon, z):
        return 700.0 + 900.0 * z / 1.2e7 + 200.0 * np.cos(np.radians(lon)) * np.cos(np.radians(lat))

    atm = ae.atmosphere(12, 24, 30, temperature, z_top=1.2e7)
    st = emission.setup(atm, opac, ae.R_STAR, ae.T_STAR, phase=180.0, dtype=np.float32)
    disc = emission._visible_disc(st)
    # Every column emits B of its top layer's temperature (its top interface).
    nu = constants.C / jnp.asarray(st.wl, jnp.float64)
    top = jnp.asarray(st.T_solve[..., 0], jnp.float64)
    exact = np.asarray(emission.visible_flux(two_stream.planck_nu(nu[:, None, None], top[None]), *disc))
    return st, disc, exact


@on_gpu
@pytest.mark.parametrize('log10_kappa', [15.0, 40.0])
def test_the_column_kernels_emit_the_analytic_intensity(log10_kappa):
    """Checks the CUDA and Pallas column kernels on a fully opaque disc against B of each column's top layer.
    log10 kappa = 40 overflows float32 to an infinite dtau, which the slope's cap keeps finite."""
    st, disc, exact = _opaque_setup(log10_kappa)
    assert column_cuda.supported(st.T_solve, st.tab[3])
    cuda = emission._start_columns(st.T, st.T_solve, st.P, st.dl, st.tab, disc).result()
    pallas = np.asarray(emission._kernel_fluxes(st.T, st.T_solve, st.P, st.dl, st.tab, disc))
    # float32 rounding, as test_column_cuda's RTOL; the old slope was ~1e-3 off.
    np.testing.assert_allclose(cuda, exact, rtol=2e-6)
    np.testing.assert_allclose(pallas, exact, rtol=2e-6)
