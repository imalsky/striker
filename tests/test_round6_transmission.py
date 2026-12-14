"""Round-6 transmission checks: clamped lookups, limbs, limb maps, memory."""
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import conftest
from striker import spectra
from striker.opacity import lookup
from striker.rt import fast_transit


def test_lookup_clamps_outside_the_table(low):
    """Checks a lookup beyond the table's T, P or wavelength takes the edge.

    The C code extrapolated linearly (up to +40 dex at 10000 K).
    """
    args = (low.temperatures, low.pressures_log10, low.lambdas, low.log10_kappa)
    p = 1e3
    wl = low.lambdas[5]
    edge_hot = lookup.lookup_kappa(*args, low.temperatures[-1], p, wl)
    edge_cold = lookup.lookup_kappa(*args, low.temperatures[0], p, wl)
    for t in (5000.0, 2e4):
        assert float(lookup.lookup_kappa(*args, t, p, wl)) == float(edge_hot)
    assert float(lookup.lookup_kappa(*args, 1.0, p, wl)) == float(edge_cold)
    p_edge = lookup.lookup_kappa(*args, 1000.0, low.pressures[0], wl)
    assert float(lookup.lookup_kappa(*args, 1000.0, 1e-30,
                                     wl)) == pytest.approx(float(p_edge),
                                                           rel=1e-12)
    # The fast backend's provider too.
    tab = fast_transit.TableOpacity(low.log10_kappa,
                                    low.temperatures,
                                    low.pressures_log10,
                                    dtype=np.float64)
    arrs = tab.pad(0, low.lambdas.size)
    tav = jnp.array([[low.temperatures[-1], 1e4, 3e4]])
    ln_k = np.asarray(tab(tav, jnp.full(tav.shape, p), 0, 4, arrs=arrs))
    np.testing.assert_array_equal(ln_k[0, 1], ln_k[0, 0])
    np.testing.assert_array_equal(ln_k[0, 2], ln_k[0, 0])


def test_cold_columns_stay_finite_in_float32(atm, low):
    """Checks pressures below float32's range (1e-43 Pa) don't break it."""
    P = np.array(atm.pressure, float)
    P[..., :3] = np.array([3e-43, 1e-40, 1e-37])
    cold = dataclasses.replace(atm, pressure=P)
    d = spectra.transmission(cold,
                             low,
                             conftest.R_STAR,
                             check_opacity_range=False,
                             verbose=False).depth_ppm
    assert np.all(np.isfinite(d))


def test_memory_budget_counts_construction(atm, low):
    """Checks a budget too small to build the crossing layout raises."""
    with pytest.raises(ValueError, match='the crossing layout needs'):
        spectra.TransmissionModel(atm, low, conftest.R_STAR, max_memory_gb=0.1)
