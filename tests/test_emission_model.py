"""EmissionModel: emission() on a snapshot of its inputs, called per temperature."""
import dataclasses
import logging
import time

import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import emission
from striker.utils import log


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


def test_winds_kept_between_calls_follow_the_atmosphere():
    """Checks emission() with Doppler shifts and an opaque deck equals its
    result with every cache cleared, bit for bit, when the winds change
    between calls and change back; and that a model called at two
    temperatures equals emission()."""
    lam = np.geomspace(1e-6, 1.02e-6, 60)
    lines = 1 + 30.0 * np.exp(-0.5 * ((np.arange(60) - 25) / 3.0)**2)
    opac = ae.opacity_table(8.7e-30, lam)
    opac.log10_kappa[...] += np.log10(lines)
    still = ae.atmosphere(6, 12, 16, _day_night, z_top=1.0e7)
    lat, lon, z = np.meshgrid(np.radians(still.lat), np.radians(still.lon),
                              still.z, indexing='ij')
    atm = dataclasses.replace(
        still, vel_ew=3e3 * np.cos(lat) * (0.5 + z / 1.0e7),
        vel_ns=1e3 * np.sin(2 * lat) * np.cos(lon))
    faster = dataclasses.replace(atm, vel_ew=2.0 * atm.vel_ew)
    kw = dict(phase=150.0, doppler=True, rotation_period_days=3.0,
              clouds=[clouds.gray_deck(0.01)], verbose=False)

    def spectrum(atmosphere, clear):
        if clear:
            emission.clear_model_cache()
        return _fields(
            spectra.emission(atmosphere, opac, ae.R_STAR, ae.T_STAR, **kw))

    emission.clear_model_cache()
    kept = [spectrum(a, clear=False) for a in (atm, faster, atm)]
    fresh = [spectrum(a, clear=True) for a in (atm, faster, atm)]
    for got, want in zip(kept, fresh):
        assert want.keys() == got.keys() and want
        for name, value in want.items():
            assert value.tobytes() == got[name].tobytes(), name
    assert not np.array_equal(fresh[0]['fp_fs_ppm'], fresh[1]['fp_fs_ppm'])
    model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR, **kw)
    for scale in (1.0, 0.8, 1.0):
        T = atm.temperature * scale
        want = spectrum(dataclasses.replace(atm, temperature=T), clear=True)
        got = _fields(model(T))
        for name, value in want.items():
            assert value.tobytes() == got[name].tobytes(), name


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


def test_a_call_solves_its_columns_while_its_limb_runs(monkeypatch, caplog):
    """Checks that a model solves its columns with the limb's result still
    pending (Setup.pending: from the second call on the limb runs
    meanwhile), and that such a call equals emission() bit for bit and
    warns of a thick top; that it raises the limb's error; that the
    call after a setup that failed waits for that call's limb, which was
    still running; and that a solve that fails waits for its limb, whose
    error then comes first (as when the setup raised it), but does not
    replace an interrupt."""
    opac = ae.opacity_table(8.7e-30, np.geomspace(1e-6, 1e-5, 24))
    # A low top: the atmosphere above it is not transparent.
    atm = ae.atmosphere(4, 8, 12, _day_night, z_top=2.0e6)
    scales = {1.0: None, 0.9: None, 0.8: 'the limb fails',
              0.7: None, 0.6: 'the setup fails', 0.5: None,
              0.45: 'the solve fails', 0.4: 'both fail',
              0.35: 'an interrupt', 0.3: None}
    solve_errors = {'the solve fails': RuntimeError, 'both fail': RuntimeError,
                    'an interrupt': KeyboardInterrupt}
    raised = {'the limb fails': ValueError, 'the setup fails': ValueError,
              'the solve fails': RuntimeError, 'both fail': ValueError,
              'an interrupt': KeyboardInterrupt}
    wants = {
        scale: _fields(
            spectra.emission(
                dataclasses.replace(atm, temperature=atm.temperature * scale),
                opac, ae.R_STAR, ae.T_STAR, verbose=False))
        for scale, fails in scales.items() if fails is None
    }
    model = spectra.EmissionModel(atm, opac, ae.R_STAR, ae.T_STAR,
                                  verbose=False)
    solve, r_emit, edge = (emission._solve, emission._r_emit,
                           emission._doppler_edge)
    pending, limbs, fails = [], dict(running=0, most=0), [None]

    def solve_spy(st, *args, **kwargs):
        pending.append(st.pending is not None)
        if fails[0] in solve_errors:
            raise solve_errors[fails[0]](fails[0])
        return solve(st, *args, **kwargs)

    def limb_spy(*args, **kwargs):
        limbs['running'] += 1
        limbs['most'] = max(limbs['most'], limbs['running'])
        try:
            if fails[0] == 'the limb fails':
                raise ValueError(fails[0])
            if fails[0] in ('the setup fails', *solve_errors):
                time.sleep(0.3)  # still running when the call has failed
            if fails[0] in ('both fail', 'an interrupt'):
                raise ValueError(fails[0])
            return r_emit(*args, **kwargs)
        finally:
            limbs['running'] -= 1

    def edge_spy(*args, **kwargs):
        if fails[0] == 'the setup fails':
            raise ValueError(fails[0])
        return edge(*args, **kwargs)

    monkeypatch.setattr(emission, '_solve', solve_spy)
    monkeypatch.setattr(emission, '_r_emit', limb_spy)
    monkeypatch.setattr(emission, '_doppler_edge', edge_spy)
    for scale, fails[0] in scales.items():
        if fails[0] is not None:
            with pytest.raises(raised[fails[0]], match=fails[0]):
                model(atm.temperature * scale)
            # A solve that failed has waited for its limb.
            assert limbs['running'] == (fails[0] == 'the setup fails')
            continue
        log.reset_once()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='striker'):
            got = _fields(model(atm.temperature * scale))
        assert 'above the grid' in caplog.text, scale
        for name, value in wants[scale].items():
            assert value.tobytes() == got[name].tobytes(), (scale, name)
    # (The setup that failed never reached its solve.)
    assert pending == [True] * 9
    assert limbs == dict(running=0, most=1)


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
