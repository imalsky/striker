"""Tests for the round-3 fixes outside striker.rt (REDTEAM_ROUND3.md)."""

import numpy as np
import pytest

from striker import results
from striker.atmosphere import clouds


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
