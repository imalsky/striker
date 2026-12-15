"""Reverse mode of the emission kernels' FFI entry points (their adjoint kernels), on a GPU.

column_cuda.flux_ffi's gradients are compared with jax.grad of the float64 XLA solve on the same float32 inputs:
for a random cotangent of the flux, every float input's cotangent agrees to float32 rounding, relative to the
input's largest entry. Skipped without a GPU.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import test_ffi_emission_kernels as kernels
from striker.rt import _cuda, column_cuda, emission

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu' or not _cuda.nvrtc_available(),
                                reason='the emission kernels run on a GPU')

PAD = 2
# Largest difference of a cotangent over its largest entry. The adjoint kernel takes what lies below a layer as a
# difference of float32 sums (kernels/column_emission.cu): measured 2.4e-5 at most on these cases.
COLUMN_RTOL = 1e-4
COLUMN_INPUTS = ('w_temp', 'w_pres', 'shift', 'path', 'temperature', 'weight', 'gray', 'blend')
# The cells' log10 kappa shift is drawn from this range, on a table near 1e-5 / m and paths of 1e4 to 1e6 m.
# 'thin to opaque' spans the dtau floor (1e-8), the series branch (dtau < 1) and the clip of the exponentials (30).
COLUMN_CASES = {'moderate': (-1.0, 0.0, False), 'thin to opaque': (-12.0, 6.0, False),
                'moderate, shifted': (-1.0, 0.0, True), 'thin to opaque, shifted': (-12.0, 6.0, True)}


def _column_case(low, high, shifted, seed=3):
    """A column sample with the cells' shift in [low, high], a gray kappa and a blend weight per cell and, with
    shifted, a padded table and whole-pixel shifts (some past the padding), and a cotangent of the flux."""
    rng = np.random.default_rng(seed)
    c = kernels._column_sample(rng)
    shape = c['ts'].shape
    c['bracket'] = (*c['bracket'][:4], jnp.asarray(rng.uniform(low, high, shape + (1,)), jnp.float32))
    c['gray'] = jnp.asarray(10.0**rng.uniform(-8.0, -4.0, shape), jnp.float32)
    c['pixel'] = None
    if shifted:
        c['tab'] = (*c['tab'][:3], jnp.pad(c['tab'][3], ((0, 0), (0, 0), (PAD, PAD)), mode='edge'))
        c['pixel'] = jnp.asarray(rng.integers(-PAD - 1, PAD + 2, shape), jnp.int32)
    c['blend'] = jnp.asarray(rng.random(shape), jnp.float32)
    c['cot'] = jnp.asarray(rng.normal(size=kernels.NW))
    return c


def _column_inputs(c):
    """The float inputs of a case, in COLUMN_INPUTS' order (blend only with shifts)."""
    inputs = (*c['bracket'][2:], c['dl'], c['ts'], c['weight'], c['gray'])
    return inputs if c['pixel'] is None else inputs + (c['blend'],)


def _column_kernel(c, max_table_rows=None):
    """sum(cot x flux_ffi) as a function of _column_inputs."""
    m, q = c['bracket'][:2]

    def loss(wt, wp, shift, dl, ts, weight, gray, blend=None):
        doppler = None if blend is None else (c['pixel'], blend, PAD)
        return jnp.sum(c['cot'] * column_cuda.flux_ffi((m, q, wt, wp, shift), dl, ts, c['tab'], weight, c['real'],
                                                       c['solid'], gray=gray, shift=doppler,
                                                       max_table_rows=max_table_rows))

    return loss


def _column_reference(c):
    """The same function on the XLA path, in the precision of its arguments: emission._block_kappa's lookup (with
    the shifted read of fast_transit.doppler_rows), the gray kappa added, two_stream's solve and the disc sum."""
    m, q = c['bracket'][:2]
    table, wavelength = (jnp.asarray(x, jnp.float64) for x in (c['tab'][3], c['tab'][2]))
    nw = wavelength.size

    def loss(wt, wp, shift, dl, ts, weight, gray, blend=None):
        c0 = table[m, q] * (1 - wp) + table[m, q + 1] * wp
        c1 = table[m + 1, q] * (1 - wp) + table[m + 1, q + 1] * wp
        log_kappa = c0 * (1 - wt) + c1 * wt
        if blend is not None:
            first = PAD + jnp.clip(c['pixel'], -PAD, PAD - 1)[..., None] + jnp.arange(nw)
            here, there = (jnp.take_along_axis(log_kappa, first + e, -1) for e in (0, 1))
            log_kappa = here * (1 - blend[..., None]) + there * blend[..., None]
        kappa = jnp.moveaxis(10.0**(log_kappa + shift) + gray[..., None], -1, 0)
        intensity = emission.thermal_intensity(kappa * dl, wavelength, ts, nw)
        return jnp.sum(c['cot'] * emission.visible_flux(intensity, weight, c['real'], c['solid']))

    return loss


def _gradients(loss, inputs):
    return jax.jit(jax.grad(loss, argnums=tuple(range(len(inputs)))))(*inputs)


@pytest.mark.parametrize('name', COLUMN_CASES)
def test_column_gradient_equals_the_float64_solves(name):
    """Checks every cotangent of flux_ffi against the float64 XLA solve: thin, thick and clipped layers in one
    column, a gray kappa, and Doppler shifts."""
    c = _column_case(*COLUMN_CASES[name])
    inputs = _column_inputs(c)
    got = _gradients(_column_kernel(c), inputs)
    want = _gradients(_column_reference(c), tuple(jnp.asarray(x, jnp.float64) for x in inputs))
    for label, g, w in zip(COLUMN_INPUTS, got, want):
        g, w = np.asarray(g, float), np.asarray(w, float)
        assert g.shape == w.shape and np.abs(w).max() > 0, label
        assert np.abs(g - w).max() < COLUMN_RTOL * np.abs(w).max(), label


def test_column_gradient_past_the_clips_is_finite():
    """Checks layers whose dtau is far past the clips (1e20 and more): the flux does not depend on their opacity
    there, and the opacity inputs' cotangents are finite and negligible beside the temperature's."""
    c = _column_case(26.0, 36.0, False)
    got = _gradients(_column_kernel(c), _column_inputs(c))
    assert all(np.all(np.isfinite(g)) for g in got)
    by = dict(zip(COLUMN_INPUTS, (np.abs(np.asarray(g)).max() for g in got)))
    assert by['temperature'] > 0
    for label in ('w_temp', 'w_pres', 'shift', 'path', 'gray'):
        assert by[label] < 1e-12 * by['temperature'], label


def test_column_gradient_runs_the_adjoint_kernels_and_repeats(monkeypatch):
    """Checks that reverse mode launches the adjoint kernels (a fallback would pass every value test), that it
    repeats bit for bit, and that vmap and lax.map over samples give the single calls' gradients."""
    launched = []
    launch = column_cuda._ffi.launch
    monkeypatch.setattr(column_cuda._ffi, 'launch',
                        lambda kernel, *args, **kw: launched.append(kernel) or launch(kernel, *args, **kw))
    c = _column_case(*COLUMN_CASES['thin to opaque'])
    inputs = _column_inputs(c)
    gradient = jax.jit(jax.grad(_column_kernel(c), argnums=tuple(range(len(inputs)))))
    first = gradient(*inputs)
    mod = _cuda.module(column_cuda._SOURCE, column_cuda._NAMES, jax.devices()[0].local_hardware_id)
    assert [k for k in launched if k in (mod.fn['column_adjoint'], mod.fn['column_adjoint_reduce'])] == [
        mod.fn['column_adjoint'], mod.fn['column_adjoint_reduce']]
    assert all(kernels._same(a, b) for a, b in zip(gradient(*inputs), first))
    factors = [1.0, 0.9, 1.1, 0.8]
    batched = list(inputs)
    batched[3], batched[4] = kernels._samples(inputs[3], factors), kernels._samples(inputs[4], factors)
    in_axes = tuple(0 if i in (3, 4) else None for i in range(len(inputs)))
    singles = [gradient(*inputs[:3], d, t, *inputs[5:]) for d, t in zip(batched[3], batched[4])]
    assert not kernels._same(singles[1][4], singles[0][4])
    mapped = jax.jit(jax.vmap(jax.grad(_column_kernel(c), argnums=tuple(range(len(inputs)))), in_axes))(*batched)
    looped = jax.jit(lambda d, t: jax.lax.map(lambda x: gradient(*inputs[:3], *x, *inputs[5:]), (d, t)))(
        batched[3], batched[4])
    for out in (mapped, looped):
        for i, got in enumerate(out):
            np.testing.assert_allclose(got, np.stack([np.asarray(s[i]) for s in singles]), rtol=1e-6, atol=0.0)


def test_column_gradient_refuses_the_table_and_is_nan_over_the_budget():
    """Checks what reverse mode cannot give: a gradient with respect to the table raises (it is not zero), as does
    forward mode, and a call that uses more table rows than its budget has NaN gradients, as its flux is NaN."""
    c = _column_case(*COLUMN_CASES['moderate'])
    inputs = _column_inputs(c)
    args = (c['bracket'], c['dl'], c['ts'])
    flux = lambda table: jnp.sum(column_cuda.flux_ffi(*args, (*c['tab'][:3], table), c['weight'], c['real'],
                                                      c['solid']))
    with pytest.raises(TypeError, match='no gradient with respect to the opacity table'):
        jax.grad(flux)(c['tab'][3])
    with pytest.raises(TypeError, match='(?i)jvp'):
        jax.jvp(_column_kernel(c), inputs, inputs)
    got = _gradients(_column_kernel(c, max_table_rows=1), inputs)
    assert all(np.all(np.isnan(g)) for g in got[:5])
