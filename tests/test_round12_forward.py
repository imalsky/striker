"""Round-12 bug-hunt regressions: transmission, geometry helpers, utilities."""

import numpy as np
import pytest

from striker import results


def test_band_refuses_a_zero_wavelength():
    """A 0 um entry made the Planck weights NaN, and band() then said the
    throughput was zero."""
    pc = results.PhaseCurve(np.array([0.0, 90.0]), np.array([0.0, 1.0, 2.0]),
                            np.ones((2, 3)), np.ones((2, 3)),
                            np.zeros((2, 3)), dict(t_star=5000.0))
    with pytest.raises(ValueError, match='positive'):
        pc.band(0.0, 2.0)
