"""The CUDA limb kernels (limb_cuda) against the XLA limb path, on a GPU.

The kernels reorder the limb sums, which changes float32 rounding only, so
the spectra agree to a few 1e-7 and the kernels' own result repeats bit for
bit. Skipped without a GPU.
"""
import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.opacity import table
from striker.rt import fast_transit, limb_cuda

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu',
                                reason='the limb kernels run on a GPU')

# float32 rounding of the reordered sums, with margin: 3.7e-7 at most on the
# production grid at six temperature fields and three phases.
RTOL = 2e-6
OPAQUE_RTOL = 3e-6


def _opacity():
    """A table whose log10 kappa varies with T, P and wavelength."""
    lam = np.geomspace(1e-6, 1.2e-5, 300)
    temps = np.linspace(300.0, 3000.0, 28)
    pressures = np.logspace(-4, 8, 49)
    lk = (np.log10(8.7e-30) + np.log10(pressures)[None, :, None] -
          np.log10(ae.K_B * temps)[:, None, None] +
          np.sin(lam / 7e-7)[None, None, :] +
          1e-3 * (temps[:, None, None] - 1500.0) * np.cos(lam / 3e-6))
    return table.OpacityTable(temps, pressures, lam, lk)


def _day_night(lat, lon, z):
    return (1100.0 + 500.0 * np.cos(np.radians(lon - 180.0)) *
            np.cos(np.radians(lat)) + 300.0 * np.exp(-z / 2e6))


def _limb_sums(monkeypatch, cuda, atm, opac, phase):
    """emission()'s result and Transit3D.limb_emission's, with the limb
    kernels on or off."""
    if not cuda:
        monkeypatch.setattr(limb_cuda, 'supported', lambda *_: False)
    real = fast_transit.Transit3D.limb_emission
    real_sums = limb_cuda.LimbKernel.sums
    got, launched = [], []

    def count(self, *args, **kw):
        out = real_sums(self, *args, **kw)
        launched.append(1)
        return out

    def spy(self, *args, **kw):
        out = real(self, *args, **kw)
        got.append(np.array(out, float))
        return out

    monkeypatch.setattr(fast_transit.Transit3D, 'limb_emission', spy)
    monkeypatch.setattr(limb_cuda.LimbKernel, 'sums', count)
    res = spectra.emission(atm, opac, ae.R_STAR, ae.T_STAR, phase=phase,
                           verbose=False)
    monkeypatch.undo()
    assert bool(launched) == cuda
    return res, got[-1]


@pytest.mark.parametrize('phase', [180.0, 60.0])
def test_kernels_match_the_xla_path(monkeypatch, phase):
    """Checks the limb sums and the spectrum against the XLA path, at two
    temperature fields, and that the kernels' result repeats bit for bit."""
    opac = _opacity()
    atm = ae.atmosphere(12, 24, 30, _day_night, z_top=1.2e7)
    for scale in (1.0, 0.6):
        at = dataclasses.replace(atm, temperature=atm.temperature * scale)
        res, sums = _limb_sums(monkeypatch, True, at, opac, phase)
        again, sums_again = _limb_sums(monkeypatch, True, at, opac, phase)
        ref, sums_ref = _limb_sums(monkeypatch, False, at, opac, phase)
        assert sums.tobytes() == sums_again.tobytes()
        assert res.fp_fs_ppm.tobytes() == again.fp_fs_ppm.tobytes()
        assert np.all(sums > 0)
        np.testing.assert_allclose(sums, sums_ref, rtol=RTOL)
        np.testing.assert_allclose(res.fp_fs_ppm, ref.fp_fs_ppm, rtol=RTOL)


@pytest.mark.parametrize('width', [4, 2])
def test_kernels_match_limb_kernel_through_opaque_crossings(width):
    """Checks LimbKernel.sums against fast_transit._limb_kernel on a layout
    whose rays start, nearest the observer, with a cold (400 K) crossing of
    optical depth ~20, followed by hot (3000 K) ones of ~0.5: at short
    wavelengths the hot ones dominate even through exp(-20). (In float32,
    1 + expm1(-20) is exactly 0 and exp(-20) is not.) Width 2: two cells
    per crossing, as without latitude drift."""
    rng = np.random.default_rng(5)
    nl, nt, nw = 2, 5, 48
    nf, p = -(-nt // 2), nt + 1
    n_t, n_p = 3, 4
    n_rows = nl * 2 * nf * 2 * p
    # The layout's rows are (nl, limb, nf, side, p); the near side of limb
    # l is side l, its crossings top-down. Each ray starts with a cold one.
    near_top = np.zeros((nl, 2, nf, 2, p), bool)
    for limb in (0, 1):
        near_top[:, limb, :, limb, 0] = True
    cold = near_top.reshape(-1)
    # One cell per crossing (in each of its slots), so each crossing's T and
    # optical depth are set directly; a tenth of the hot ones empty.
    n_cells = n_rows
    idx = np.repeat(np.arange(n_rows, dtype=np.int32)[:, None], width, 1)
    wts = rng.uniform(0.5, 1.5, (n_rows, width)).astype(np.float32)
    wts[(rng.random(n_rows) < 0.1) & np.logical_not(cold)] = 0.0
    table = rng.uniform(-0.05, 0.05, (n_t, n_p, nw)).astype(np.float32)
    m = rng.integers(0, n_t - 1, n_cells).astype(np.int32)
    q = rng.integers(0, n_p - 1, n_cells).astype(np.int32)
    w_t, w_p = rng.random((2, n_cells)).astype(np.float32)
    # dtau = path length (~4) x kappa.
    shift = np.where(cold, np.log(5.0), np.log(0.125)).astype(np.float32)
    tav = np.where(cold, 400.0, 3000.0).astype(np.float32)
    lam = np.geomspace(0.5e-6, 1.2e-5, nw)
    nu = 2.99792458e8 / lam
    pref = (2 * 6.62607015e-34 * nu**3 / 2.99792458e8**2).astype(np.float32)
    x0 = (6.62607015e-34 * nu / 1.380649e-23).astype(np.float32)
    first = np.ones((nf, p), bool)  # every crossing on the first ray
    area2 = rng.uniform(0.1, 1.0, (nl, 2, nf, 2))
    # The table's ln kappa of each cell, as TableOpacity's bilinear blend.
    rows = m * n_p + q
    flat = table.reshape(n_t * n_p, nw).astype(np.float64)
    a, b = w_t[:, None], w_p[:, None]
    lnk = (math.log(10.0) *
           ((1 - a) * ((1 - b) * flat[rows] + b * flat[rows + 1]) + a *
            ((1 - b) * flat[rows + n_p] + b * flat[rows + n_p + 1])) +
           shift[:, None]).astype(np.float32)
    # The reference in float64, from the same float32 inputs.
    f64 = functools.partial(jnp.asarray, dtype=jnp.float64)
    ref = fast_transit._limb_kernel(f64(lnk), None, jnp.asarray(idx),
                                    f64(wts), f64(tav), f64(pref), f64(x0),
                                    jnp.asarray(first), jnp.asarray(area2),
                                    None, nl=nl, nt=nt, n=nw, nb=1, sub=nw,
                                    return_rays=False)
    kernel = limb_cuda.LimbKernel(idx, wts, first, area2, nl, nt, n_t * n_p,
                                  jax.devices()[0])
    try:
        got = kernel.sums(jnp.asarray(table),
                          tuple(jnp.asarray(x) for x in (m, w_t, q, w_p,
                                                         shift)),
                          jnp.asarray(tav), jnp.asarray(pref),
                          jnp.asarray(x0), nw)
    finally:
        kernel.close()
    assert np.all(np.asarray(ref) > 0)
    # Behind an optical depth tau, float32 rounding of tau moves exp(-tau)
    # by about tau x 2^-24 relative: 1.5e-6 at tau = 25 (XLA's float32 path
    # is off by 2.1e-6 here, the kernels by 1.2e-6).
    np.testing.assert_allclose(got, np.asarray(ref), rtol=OPAQUE_RTOL)
