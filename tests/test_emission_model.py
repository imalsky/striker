"""EmissionModel: emission() on a snapshot of its inputs, called per temperature."""
import dataclasses

import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.rt import emission


def _day_night(lat, lon, z):
    return (1100.0 + 500.0 * np.cos(np.radians(lon - 180.0)) *
            np.cos(np.radians(lat)) + 300.0 * np.exp(-z / 2e6))


def _fields(res):
    return {
        f.name: np.asarray(getattr(res, f.name))
        for f in dataclasses.fields(res)
        if isinstance(getattr(res, f.name), np.ndarray)
    }


def test_matches_emission_on_its_snapshot():
    """Checks a call equals emission() bit for bit, at two temperatures, and
    that editing the table, the grid's pressures or the keywords' arrays
    after the build leaves the model's results unchanged."""
    lam = np.geomspace(1e-6, 1e-5, 40)
    opac = ae.opacity_table(8.7e-30, lam)
    atm = ae.atmosphere(6, 12, 16, _day_night, z_top=1.0e7)
    frac = np.full((6, 12), 0.5)
    kw = dict(phase=150.0, incident_frac=frac, verbose=False)
    model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR, **kw)
    for scale in (1.0, 0.8):
        T = atm.temperature * scale
        want = _fields(
            spectra.emission(dataclasses.replace(atm, temperature=T), opac,
                             ae.R_STAR, ae.T_STAR, **kw))
        got = _fields(model(T))
        assert want.keys() == got.keys() and want
        for name, value in want.items():
            assert value.tobytes() == got[name].tobytes(), name
    before = _fields(model(atm.temperature))
    opac.log10_kappa[...] += 1.0
    atm.pressure[...] *= 1.1
    frac[...] = 1.0
    emission.clear_model_cache()
    after = _fields(model(atm.temperature))
    for name, value in before.items():
        assert value.tobytes() == after[name].tobytes(), name


def test_refuses_another_grid_and_unknown_keywords():
    """Checks the temperature's shape and the keywords are checked."""
    opac = ae.opacity_table(8.7e-30, np.geomspace(1e-6, 1e-5, 8))
    atm = ae.atmosphere(4, 8, 12, _day_night, z_top=1.0e7)
    with pytest.raises(TypeError, match='phse'):
        spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR, phse=180.0)
    model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR,
                                  verbose=False)
    with pytest.raises(ValueError, match='grid'):
        model(atm.temperature[:, :, 1:])


def test_a_refused_temperature_leaves_later_calls_exact():
    """Checks that a temperature the checks refuse, between two calls, does
    not change the next call: it still equals emission() bit for bit (each
    call starts its GPU work from the last one's setup)."""
    opac = ae.opacity_table(8.7e-30, np.geomspace(1e-6, 1e-5, 24))
    atm = ae.atmosphere(4, 8, 12, _day_night, z_top=1.0e7)
    model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR,
                                  verbose=False)
    model(atm.temperature)
    bad = atm.temperature.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        model(bad)
    T = atm.temperature * 0.9
    want = _fields(
        spectra.emission(dataclasses.replace(atm, temperature=T), opac,
                         ae.R_STAR, ae.T_STAR, verbose=False))
    got = _fields(model(T))
    for name, value in want.items():
        assert value.tobytes() == got[name].tobytes(), name
