"""Tests of the cloud inputs: parametric decks and hazes, RM clouds and their checks."""
import dataclasses
import logging
import pickle

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.atmosphere import rm_clouds
from striker.utils import log

import analytic_3d
from test_gcm_inputs import _messages


@pytest.mark.parametrize('kw, match', [
    (dict(reference_um=0.0), 'reference_um'),
    (dict(cross_section=float('nan')), 'cross_section'),
    (dict(cross_section=-1e-30), 'cross_section'),
    (dict(gamma=float('inf')), 'gamma'),
    (dict(p_min_bar=-1.0), 'p_min_bar'),
])
def test_power_law_haze_rejects_bad_inputs(kw, match):
    """Checks inputs that would silently void the haze raise up front."""
    args = dict(cross_section=1e-31)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        clouds.power_law_haze(**args)


def test_parametric_clouds_pickle():
    """Checks gray decks and hazes survive pickling (multiprocessing)."""
    T = np.full((2, 3, 4), 1000.0)
    P = np.broadcast_to(np.logspace(1, 6, 4), T.shape)
    w = np.linspace(0.5, 5.0, 7)
    for cloud in (clouds.gray_deck(1e-2, kappa=1e-3),
                  clouds.power_law_haze(1e-31, p_min_bar=1e-4, p_max_bar=1.0)):
        copy = pickle.loads(pickle.dumps(cloud))
        np.testing.assert_array_equal(copy.field_on(T, P), cloud.field_on(T, P))
        np.testing.assert_array_equal(copy.spectrum_on(w), cloud.spectrum_on(w))


def test_binned_cloud_needs_ascending_table_wavelengths():
    """Checks a descending table wavelength grid raises, not garbage."""
    cloud = clouds.BinnedCloud(np.zeros((1, 1, 2)), np.zeros((1, 1, 2), int),
                               np.ones((1, 3)), np.zeros((1, 3)),
                               np.zeros((1, 3)), np.array([3.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match='ascending'):
        cloud.tables_on(np.array([1.5]))


def test_duplicate_cloud_warns(caplog):
    """Checks the same cloud given twice warns."""
    deck = clouds.gray_deck(1e-2)
    with caplog.at_level(logging.WARNING, logger='striker'):
        clouds.as_list([deck, deck])
    assert 'more than once' in caplog.text


def test_cloud_remap_conserves_column_tau():
    """Checks the conservative remap keeps each column's optical depth."""
    rng = np.random.default_rng(1)
    nlev = 20
    z_nat = np.sort(rng.uniform(0, 1e6, (2, 3, nlev)), axis=-1)[..., ::-1]
    z_nat = z_nat + np.arange(nlev)[::-1] * 1e3  # strictly descending
    dz = np.empty_like(z_nat)
    dz[..., 1:] = z_nat[..., :-1] - z_nat[..., 1:]
    dz[..., 0] = 0.5 * (z_nat[..., 0] - z_nat[..., 1])
    tau = rng.uniform(0, 1, z_nat.shape)
    tau[..., :3] = 0.0
    zq = np.linspace(z_nat[..., 0].max() + 1e4, z_nat[..., -1].min() - 1e4, 7)
    # pylint: disable-next=protected-access
    kap = rm_clouds._conservative_remap(tau, z_nat, dz, zq)
    h = zq[0] - zq[1]
    np.testing.assert_allclose(kap.sum(-1) * h, tau.sum(-1), rtol=1e-12)


def test_rm_cloud_tau_takes_per_level_gravity():
    """Checks tau = dp / g per level: an array g, and 1 / g scaling."""
    T = np.full((1, 2, 8), 600.0)
    T[..., 3:] = 400.0  # condensing below
    p = np.geomspace(1e-4, 10.0, 8)
    kw = dict(gas_constant=3523.0,
              molef=[1e-6],
              mtlx=1.0,
              aerosol_layers=4,
              met_x_solar=1.0)
    tau = rm_clouds.rm_cloud_tau(T, p, gravity=6.0, **kw)
    assert tau.sum() > 0
    flat = rm_clouds.rm_cloud_tau(T, p, gravity=np.full((1, 2, 8), 6.0), **kw)
    np.testing.assert_array_equal(tau, flat)
    g = np.linspace(6.0, 3.0, 8)[None, None, :] * np.ones((1, 2, 1))
    varied = rm_clouds.rm_cloud_tau(T, p, gravity=g, **kw)
    np.testing.assert_allclose(varied, tau * 6.0 / g, rtol=1e-12)


def test_rm_cloud_tau_taper_is_at_the_cloud_top():
    """Checks the docstring: the taper hits the cloud's top three levels."""
    T = np.full((1, 1, 12), 300.0)  # condensing everywhere
    p = np.geomspace(1e-4, 10.0, 12)
    g = 6.0
    kw = dict(gas_constant=3523.0,
              molef=[1e-6],
              mtlx=1.0,
              aerosol_layers=5,
              met_x_solar=1.0)
    tau = rm_clouds.rm_cloud_tau(T, p, gravity=g, **kw)[0, 0, 0]
    # The deepest condensing level is the bottom (11); the cloud spans
    # levels 7-11, with 7, 8, 9 tapered by 0.03, 0.1, 0.3.
    assert np.all(tau[:7] == 0) and np.all(tau[7:] > 0)
    untapered = rm_clouds.rm_cloud_tau(T, p, gravity=g,
                                       **dict(kw, aerosol_layers=12))[0, 0, 0]
    np.testing.assert_allclose(tau[7:] / untapered[7:],
                               [0.03, 0.1, 0.3, 1.0, 1.0],
                               rtol=1e-12)


def test_binned_clouds_use_the_deepest_mie_row(tmp_path):
    """Checks P beyond the table's deepest pressure takes its last row."""
    cdir = tmp_path / 'mie'
    cdir.mkdir()
    p_tab = np.logspace(-1, 5, 7)
    np.savetxt(cdir / 'pressure_array_for_cloud_scattering_data_in_pascals.txt',
               p_tab)
    np.savetxt(
        cdir / 'wavelength_array_for_cloud_scattering_data_in_microns.txt',
        np.logspace(-1, 1, 5))
    rows = np.arange(7.0)[:, None] * np.ones((1, 5))
    for q in ('qext', 'pi0', 'gg'):
        np.savetxt(cdir / f'KCl_wav_{q}.txt', 0.1 + 0.1 * rows)
    tau = np.zeros((len(rm_clouds.CLOUD_SPECIES), 1, 1, 4))
    tau[0] = 1.0
    z_nat = np.array([300.0, 200.0, 100.0, 0.0])[None, None]
    P = np.array([1e3, 3e5, 1e6])[None, None]  # the last two beyond 1e5
    out = rm_clouds.binned_clouds(tau, z_nat, np.array([250., 150., 50.]), P,
                                  str(cdir))
    c = out[0]
    ext = c.ext[c.bin[0, 0]][:, 0]
    np.testing.assert_allclose(ext, [0.1 + 0.1 * 4, 0.7, 0.7])


def test_gray_deck_in_pa_warns(caplog):
    """Checks gray_deck(1e3) (Pa given as bar) warns at once."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        clouds.gray_deck(1e3)
    assert 'is it in Pa' in _messages(caplog)


def test_empty_cloud_warns(caplog):
    """Checks a cloud with no cloudy cell on the atmosphere warns."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    deck = clouds.gray_deck(1e6)
    with caplog.at_level(logging.WARNING, logger='striker'):
        f = deck.field_on(atm.temperature, atm.pressure)
    assert not f.any()
    assert 'no cloudy cell' in _messages(caplog)


def test_reversed_haze_bounds_raise():
    """Checks p_min_bar >= p_max_bar is an error, not an empty haze."""
    with pytest.raises(ValueError, match='must be below'):
        clouds.power_law_haze(1e-31, p_min_bar=1.0, p_max_bar=1e-4)


def test_prepare_keeps_the_tables_of_two_sets_of_clouds():
    """Checks two sets of clouds prepared in turn each keep their tables.

    An emission call with an opaque deck prepares two: the deck is a cloud
    in the disc's columns and a hard surface, not a cloud, on the limb rays.
    """
    shape = (2, 3, 4)
    T, P = np.full(shape, 1000.0), np.full(shape, 1e5)
    rng = np.random.default_rng(1)
    w = np.linspace(1.0, 3.0, 50)
    binned = clouds.BinnedCloud(field=np.ones(shape),
                                bin=rng.integers(0, 5, shape),
                                ext=rng.uniform(0.5, 2.0, (5, 7)),
                                albedo=rng.uniform(0, 1, (5, 7)),
                                asymmetry=rng.uniform(-1, 1, (5, 7)),
                                table_wavelength_um=np.linspace(0.9, 3.1, 7))
    deck = clouds.gray_deck(1e-2)
    clouds.clear_cache()
    disc = clouds.prepare([binned, deck], T, P, w)
    limb = clouds.prepare([binned], T, P, w)
    for _ in range(2):
        for first, cloud_list in ((disc, [binned, deck]), (limb, [binned])):
            again = clouds.prepare(cloud_list, T, P, w)
            for name in ('ext', 'albedo', 'asymmetry'):
                assert getattr(again, name) is getattr(first, name)
    assert disc.ext.shape[0] == 2 and limb.ext.shape[0] == 1


def test_prepare_reuses_its_tables_and_sees_a_changed_one():
    """Checks prepare() gives the same read-only tables for the same clouds
    and wavelengths, and new ones, equal to a fresh computation, once one
    value of a table or of the wavelengths has changed in place."""
    shape = (2, 3, 4)
    T, P = np.full(shape, 1000.0), np.full(shape, 1e5)
    rng = np.random.default_rng(0)
    w = np.linspace(1.0, 3.0, 50)
    binned = clouds.BinnedCloud(field=np.ones(shape),
                                bin=rng.integers(0, 5, shape),
                                ext=rng.uniform(0.5, 2.0, (5, 7)),
                                albedo=rng.uniform(0, 1, (5, 7)),
                                asymmetry=rng.uniform(-1, 1, (5, 7)),
                                table_wavelength_um=np.linspace(0.9, 3.1, 7))
    haze = clouds.power_law_haze(1e-30)
    first = clouds.prepare([binned, haze], T, P, w)
    again = clouds.prepare([binned, haze], T, P, w)
    for name in ('ext', 'albedo', 'asymmetry'):
        assert getattr(again, name) is getattr(first, name)
        assert not getattr(first, name).flags.writeable
    assert first.ext_peak == np.abs(first.ext).max()
    kept = first.ext.copy()
    binned.ext[2, 3] *= 3.0
    changed = clouds.prepare([binned, haze], T, P, w)
    want = np.stack([np.interp(w, binned.table_wavelength_um, row)
                     for row in binned.ext])
    np.testing.assert_array_equal(changed.ext[0], want)
    assert changed.ext_peak == np.abs(changed.ext).max() > first.ext_peak
    np.testing.assert_array_equal(first.ext, kept)
    w[10] += 1e-3
    moved = clouds.prepare([binned, haze], T, P, w)
    assert moved.ext[0, 0, 10] == np.interp(w[10], binned.table_wavelength_um,
                                            binned.ext[0])
    assert moved.ext[1, 0, 10] != changed.ext[1, 0, 10]
    # A spectrum that returns its own array, changed in place between calls.
    spectrum = np.ones(w.size)
    own = clouds.Cloud(lambda t, p: np.full(np.shape(p), 1e-7),
                       lambda wavelength: spectrum, name='own')
    before = clouds.prepare([own], T, P, w).ext.copy()
    spectrum *= 5.0
    np.testing.assert_array_equal(clouds.prepare([own], T, P, w).ext,
                                  5.0 * before)
    # As many clouds as the RM GCM has species are all kept.
    many = [dataclasses.replace(binned, ext=binned.ext * (i + 1))
            for i in range(13)]
    kept = [c.tables_on(w) for c in many]
    assert all(c.tables_on(w)[0] is t[0] for c, t in zip(many, kept))
