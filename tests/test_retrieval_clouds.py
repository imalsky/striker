"""Tests for the traceable Roman & Rauscher clouds (rm_clouds, RMClouds).

The reference values in data/rm_clouds_columns.npz are float64 outputs of the
NumPy implementation of rm_cloud_tau, binned_clouds and clouds.prepare on a
small set of hot and cold columns that condense six species (each with its
Mie tables), for three samples whose temperatures and altitudes differ.
"""
import inspect
import os
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker.atmosphere import rm_clouds
from striker.opacity import providers
from striker.retrieval import clouds as rclouds

REF = os.path.join(os.path.dirname(__file__), 'data', 'rm_clouds_columns.npz')
SPECIES = ['KCl', 'ZnS', 'MnS', 'Mg2SiO4', 'Fe', 'Al2O3']
GAS_CONSTANT = 3523.0
MTLX, LAYERS, MET = 0.7, 6, 1.0
QEXT_REFERENCE = 2
# jit may fuse a multiply-add that NumPy does not: rounding, not physics.
RTOL = 1e-12


@pytest.fixture(scope='module')
def ref():
    """The frozen NumPy-implementation outputs."""
    return dict(np.load(REF))


@pytest.fixture(scope='module')
def mie_dir(ref, tmp_path_factory):
    """Writes the reference's Mie tables as the files read_mie_tables reads."""
    d = tmp_path_factory.mktemp('mie')
    np.savetxt(d / 'pressure_array_for_cloud_scattering_data_in_pascals.txt',
               ref['p_tab'])
    np.savetxt(
        d / 'wavelength_array_for_cloud_scattering_data_in_microns.txt',
        ref['w_tab'])
    for s in SPECIES:
        for q in ('qext', 'pi0', 'gg'):
            np.savetxt(d / f'{s}_wav_{q}.txt', ref[f'mie_{s}_{q}'])
    return str(d)


def _clouds(ref, mie_dir, **kw):
    return rclouds.RMClouds(mie_dir,
                            ref['p_bar'][::-1] * 1e5,
                            ref['molef'],
                            MTLX,
                            LAYERS,
                            MET,
                            GAS_CONSTANT,
                            ref['wl'],
                            qext_reference=QEXT_REFERENCE,
                            **kw)


def _samples(ref):
    """The three samples in the retrieval layout (deepest native level first).

    Returns:
        (temperature, altitude_native, altitude), each with a leading
        sample axis.
    """
    ks = range(3)
    return (np.stack([ref['T'] + d for d in (0.0, 120.0, -150.0)])[..., ::-1],
            np.stack([ref[f'z_{k}'] for k in ks])[..., ::-1],
            np.stack([ref[f'zq_{k}'] for k in ks]))


def test_cloud_tau_equals_numpy_under_jit_and_vmap(ref):
    """Checks rm_cloud_tau against the NumPy results: eager, jit and vmap.

    Three samples (warmer, cooler) with per-level gravity, then one with
    another metallicity bin, scalar gravity and a longer cloud. Several
    species condense on the hot and cold columns.
    """
    molef = list(ref['molef'])
    p_bar = ref['p_bar']
    temps = np.stack([ref['T'], ref['T'] + 120.0, ref['T'] - 150.0])

    def run(t):
        return rm_clouds.rm_cloud_tau(t, p_bar, ref['g_lev'], GAS_CONSTANT,
                                      molef, MTLX, LAYERS, MET)

    expected = np.stack([ref[f'tau_{k}'] for k in range(3)])
    assert (expected > 0).any(axis=(1, 2, 3, 4)).all()
    assert np.count_nonzero((expected[0] > 0).any(axis=(1, 2, 3))) == 6
    np.testing.assert_allclose(run(temps[0]), expected[0], rtol=RTOL)
    np.testing.assert_allclose(jax.jit(run)(temps[1]), expected[1], rtol=RTOL)
    np.testing.assert_allclose(jax.vmap(run)(temps), expected, rtol=RTOL)
    met = jax.jit(lambda t: rm_clouds.rm_cloud_tau(
        t, p_bar, 5.0, 3000.0, molef, 1.0, 12, 100.0))(ref['T'])
    np.testing.assert_allclose(met, ref['tau_met'], rtol=RTOL)


def test_remap_conserves_column_tau(ref):
    """Checks the remap keeps each column's optical depth, traced or not."""
    tau = jnp.asarray(ref['tau_0'])[:6]
    z_nat, zq = ref['z_0'], ref['zq_0']
    h = zq[0] - zq[1]
    kap = rm_clouds.remap_species(tau, z_nat, zq)
    np.testing.assert_allclose(np.asarray(kap).sum(-1) * h,
                               np.asarray(tau).sum(-1),
                               rtol=RTOL,
                               atol=1e-300)
    traced = jax.jit(rm_clouds.remap_species)(tau, z_nat, zq)
    np.testing.assert_allclose(traced, kap, rtol=RTOL)
    # Samples with their own altitude levels.
    zs = jnp.asarray(np.stack([ref[f'z_{k}'] for k in range(3)]))
    zqs = jnp.asarray(np.stack([ref[f'zq_{k}'] for k in range(3)]))
    taus = jnp.asarray(np.stack([ref[f'tau_{k}'][:6] for k in range(3)]))
    kaps = jax.vmap(rm_clouds.remap_species)(taus, zs, zqs)
    hs = np.asarray(zqs[:, 0] - zqs[:, 1])[:, None, None, None]
    np.testing.assert_allclose(np.asarray(kaps).sum(-1) * hs,
                               np.asarray(taus).sum(-1),
                               rtol=RTOL,
                               atol=1e-300)


def test_state_extinction_equals_numpy_per_sample(ref, mie_dir):
    """Checks RMClouds.state (tau, Q_ext scaling, remap) against the NumPy
    binned_clouds fields, for samples vmapped with their own levels."""
    model = _clouds(ref, mie_dir)
    assert model.species == SPECIES
    temps, z_native, zq = _samples(ref)

    def one(t, z, zl):
        return model.state(t, z, zl, ref['P_lev'], ref['g_lev'][..., ::-1])

    states = jax.jit(jax.vmap(one))(temps, z_native, zq)
    expected = np.stack([ref[f'field_{k}'] for k in range(3)])
    assert states.extinction.shape == expected.shape
    assert (expected > 0).any(axis=(2, 3, 4)).all()
    np.testing.assert_allclose(states.extinction, expected, rtol=RTOL)
    assert states.row.shape == (3,) + ref['P_lev'].shape


def _reference_optics(ref, weighting, lo, hi):
    """Cloud optics straight from the NumPy CloudArrays, wavelengths lo:hi."""
    fields, bins = ref['ca_fields'], ref['ca_bins']
    k_c, k_sca_c, g_c = [], [], []
    for c in range(fields.shape[0]):
        k = fields[c][..., None] * ref['ca_ext'][c][bins[c]][..., lo:hi]
        k_c.append(k)
        k_sca_c.append(k * ref['ca_albedo'][c][bins[c]][..., lo:hi])
        g_c.append(ref['ca_asymmetry'][c][bins[c]][..., lo:hi])
    k_c, k_sca_c, g_c = (np.stack(a) for a in (k_c, k_sca_c, g_c))
    k_ext, k_sca = k_c.sum(0), k_sca_c.sum(0)
    w = k_sca_c if weighting == 'scattering' else k_c
    denom = k_sca if weighting == 'scattering' else k_ext
    albedo = k_sca / np.where(k_ext > 0, k_ext, 1.0)
    g = (w * g_c).sum(0) / np.where(denom > 0, denom, 1.0)
    return k_ext, albedo, g


@pytest.mark.parametrize('weighting', ['scattering', 'extinction'])
def test_cloud_optics_equal_binned_clouds_and_prepare(ref, mie_dir, weighting):
    """Checks the provider's extinction, albedo and asymmetry against what
    binned_clouds and clouds.prepare gave, on a padded wavelength batch
    (in float64, the precision of those references)."""
    model = _clouds(ref, mie_dir, asymmetry_weighting=weighting,
                    dtype=np.float64)
    state = model.state(ref['T'][..., ::-1], ref['z_0'][..., ::-1],
                        ref['zq_0'], ref['P_lev'], ref['g_lev'][..., ::-1])
    lo, total = 2, 12
    arrs = model.pad(lo, total)
    # Wavelengths 1..4 of the model sit at padded pixels lo + 1 .. lo + 4.
    start, n = lo + 1, 4
    call = jax.jit(model, static_argnums=2)
    got = call(state, start, n, arrs)
    k_ext, albedo, g = _reference_optics(ref, weighting, 1, 1 + n)
    assert (k_ext > 0).any() and (albedo > 0).any() and (np.abs(g) > 0).any()
    assert got[0].shape == k_ext.shape == ref['P_lev'].shape + (n,)
    for value, expected in zip(got, (k_ext, albedo, g)):
        np.testing.assert_allclose(value, expected, rtol=RTOL)
    # The padding holds the edge wavelengths' values.
    first = call(state, 0, 1, arrs)
    edge = _reference_optics(ref, weighting, 0, 1)
    for value, expected in zip(first, edge):
        np.testing.assert_allclose(value, expected, rtol=RTOL)


def test_construction_checks(ref, mie_dir):
    """Checks the constructor refuses bad pressures, mole fractions and
    weightings."""
    kw = dict(cloud_dir=mie_dir,
              pressure_native_pa=ref['p_bar'][::-1] * 1e5,
              molef=ref['molef'],
              mtlx=MTLX,
              aerosol_layers=LAYERS,
              met_x_solar=MET,
              gas_constant=GAS_CONSTANT,
              wavelength_um=ref['wl'])
    with pytest.raises(ValueError, match='descending'):
        rclouds.RMClouds(**dict(kw, pressure_native_pa=ref['p_bar'] * 1e5))
    with pytest.raises(ValueError, match='every species'):
        rclouds.RMClouds(**dict(kw, molef=[0.0] * 13))
    # An empty list is 0 for every species, and a NaN passes "< 0".
    with pytest.raises(ValueError, match=r'molef is \[\]: 0 for every'):
        rclouds.RMClouds(**dict(kw, molef=[]))
    with pytest.raises(ValueError, match='finite, non-negative'):
        rclouds.RMClouds(**dict(kw, molef=[1e-4, float('nan')]))
    with pytest.raises(ValueError, match='asymmetry_weighting'):
        rclouds.RMClouds(**dict(kw, asymmetry_weighting='mean'))


def test_cell_sums_run_in_the_clouds_dtype_on_a_float64_state(ref, mie_dir):
    """Float32 clouds look up in float32 although the state's extinction is
    float64: the traced lookup has no float64 operation (the state is cast
    first), and its result agrees with the float64 clouds' to float32
    rounding."""
    sums = {}
    for dtype in (np.float32, np.float64):
        model = _clouds(ref, mie_dir, dtype=dtype)
        state = model.state(ref['T'][..., ::-1], ref['z_0'][..., ::-1],
                            ref['zq_0'], ref['P_lev'],
                            ref['g_lev'][..., ::-1])
        assert state.extinction.dtype == np.float64
        arrs = model.pad(2, 12)
        jaxpr = str(jax.make_jaxpr(lambda s: model.cell_sums(s, 3, 4, arrs))(
            state))
        f64_ops = set(re.findall(r':f64\[[^\]]*\] = (\w+)', jaxpr))
        sums[dtype] = model.cell_sums(state, 3, 4, arrs)
        assert sums[dtype][0].dtype == dtype
        # (the float64 clouds show that the pattern finds the operations)
        assert (not f64_ops) == (dtype == np.float32)
        assert ('mul' in f64_ops) == (dtype == np.float64)
    assert (np.asarray(sums[np.float64][0]) > 0).any()
    for lo, hi in zip(sums[np.float32], sums[np.float64]):
        np.testing.assert_allclose(lo, hi, rtol=1e-5,
                                   atol=1e-5 * np.abs(hi).max())


def test_check_clouds_refuses_another_dtype_or_wavelength_count(ref, mie_dir):
    """check_clouds names both dtypes and the fix, in either direction, and
    accepts clouds in the provider's dtype (and no clouds)."""
    clouds = _clouds(ref, mie_dir, dtype=np.float32)
    nw = clouds.nw
    rclouds.check_clouds(clouds, np.float32, nw)
    rclouds.check_clouds(None, np.float64, nw)
    with pytest.raises(ValueError, match='clouds are in float32 .* float64: '
                       'build the RMClouds with dtype=np.float64'):
        rclouds.check_clouds(clouds, np.float64, nw)
    with pytest.raises(ValueError, match=f'the clouds have {nw}'):
        rclouds.check_clouds(clouds, np.float32, nw + 1)


def test_cell_sums_before_pad_raise_a_runtime_error_naming_the_fix(ref,
                                                                   mie_dir):
    """Checks a call of the clouds before pad() raises RuntimeError, as the
    providers do (it was a TypeError from indexing None), and that passing
    arrs= works without pad()."""
    model = _clouds(ref, mie_dir)
    state = model.state(ref['T'][..., ::-1], ref['z_0'][..., ::-1],
                        ref['zq_0'], ref['P_lev'], ref['g_lev'][..., ::-1])
    for call in (model, model.cell_sums):
        with pytest.raises(RuntimeError, match=r'pad\(lo, total\)'):
            call(state, 0, 2)
    arrs = _clouds(ref, mie_dir).pad(0, 4)
    assert model(state, 0, 2, arrs)[0].shape[-1] == 2


def test_default_clouds_and_provider_share_a_dtype():
    """The models refuse clouds of another dtype than the provider, and the
    defaults differed (float64 clouds, float32 PCAOpacity), so a model built
    from both defaults was refused."""
    default = {
        cls: inspect.signature(cls).parameters['dtype'].default
        for cls in (rclouds.RMClouds, providers.PCAOpacity)
    }
    assert len(set(default.values())) == 1, default
