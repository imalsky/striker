"""Round-6 transmission checks: clamped lookups, limbs, limb maps, memory."""

import jax.numpy as jnp
import numpy as np
import pytest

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
