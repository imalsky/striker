"""Reverse mode of the emission kernels' FFI entry points (their adjoint kernels), on a GPU.

column_cuda.flux_ffi's and limb_cuda.sums_ffi's gradients are compared with jax.grad of the float64 XLA code on the
same float32 inputs: for a random cotangent of the result, every float input's cotangent agrees to float32
rounding, relative to the input's largest entry. Skipped without a GPU.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import test_ffi_emission_kernels as kernels
from striker.rt import _cuda, column_cuda, emission, fast_transit, limb_cuda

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


# As COLUMN_RTOL, for what lies behind a crossing (kernels/limb_emission.cu): measured 4.0e-5 at most. With each
# slot's sum taken whole, not against its pixel's first slot, the smooth cases are at 6.4e-4 and 1.5e-4.
LIMB_RTOL = 1e-4
LIMB_INPUTS = ('w_temp', 'w_pres', 'shift', 'temperature', 'weights', 'areas', 'gray', 'fraction')
# The cells' ln kappa shift is drawn from this range, on a table of kappa near 1 / m and paths near 4 m: 'thin to
# opaque' has crossings from 1e-10 to 1e6 in optical depth, so most rays stop early at some wavelengths. With
# 'still', every Doppler shift is 0: each cell's second pixel has weight 0, and its fraction's cotangent is not 0.
# 'smooth' has a table that changes by SMOOTH_STEP between neighbouring T and P nodes and by about 1 between
# wavelengths, as a real table does where kappa is smooth in T and P: the bracket weights' cotangents are then
# small differences of the nodes' sums.
LIMB_CASES = {'moderate': (-2.0, 0.0, False, False), 'thin to opaque': (-25.0, 12.0, False, False),
              'moderate, shifted': (-2.0, 0.0, True, False), 'thin to opaque, shifted': (-25.0, 12.0, True, False),
              'moderate, shifted, still': (-2.0, 0.0, True, True), 'smooth': (-2.0, 0.0, False, False, True),
              'smooth, shifted': (-2.0, 0.0, True, False, True)}
SMOOTH_STEP = 1e-4


def _limb_case(low, high, shifted, still, smooth=False, seed=3):
    """A limb sample (kernels._limb_sample: some crossings empty, some cells of weight 0) with the cells' shift in
    [low, high], a third of the cells on a table node in T and in P, a gray kappa per cell and, with shifted, a
    padded table and a pixel (some past the padding) and a fraction (a fifth of them 0; all 0 with still) per
    crossing cell, and a cotangent of the sums."""
    rng = np.random.default_rng(seed)
    c = kernels._limb_sample(rng)
    if smooth:
        t, p, lam = np.meshgrid(*(np.arange(n) for n in c['tab'].shape), indexing='ij')
        spectrum = rng.uniform(-1.0, 1.0, c['tab'].shape[2])
        c['tab'] = jnp.asarray(spectrum[lam] + SMOOTH_STEP * (2.0 * t + 3.0 * p + np.sin(0.7 * lam + t)),
                               jnp.float32)
    n_cells = kernels.LIMB_CELLS
    m, w_temp, q, w_pres, _ = (np.array(x) for x in c['prep'])
    for weight in (w_temp, w_pres):
        weight[rng.random(n_cells) < 0.2] = 0.0
        weight[rng.random(n_cells) < 0.1] = 1.0
    shift = rng.uniform(low, high, n_cells).astype(np.float32)
    c['prep'] = tuple(jnp.asarray(x) for x in (m, w_temp, q, w_pres, shift))
    c['gray'] = jnp.asarray(10.0**rng.uniform(-3.0, 0.5, n_cells), jnp.float32)
    c['tab'], c['pixel'] = c['tab'][..., :kernels.NW], None
    if shifted:
        c['tab'] = jnp.pad(c['tab'], ((0, 0), (0, 0), (PAD, PAD)), mode='edge')
        pixel = rng.integers(-PAD - 1, PAD + 2, c['idx'].shape)
        fraction = rng.random(c['idx'].shape).astype(np.float32)
        fraction[rng.random(fraction.shape) < 0.2] = 0.0
        c['pixel'] = jnp.asarray(0 * pixel if still else pixel, jnp.int32)
        c['fraction'] = jnp.asarray(0 * fraction if still else fraction)
    c['cot'] = jnp.asarray(rng.normal(size=kernels.NW))
    return c


def _limb_inputs(c):
    """The float inputs of a case, in LIMB_INPUTS' order (fraction only with shifts)."""
    inputs = (c['prep'][1], c['prep'][3], c['prep'][4], c['tav'], c['wts'], c['area2'], c['gray'])
    return inputs if c['pixel'] is None else inputs + (c['fraction'],)


def _limb_kernel(c, table=None, max_table_rows=None):
    """sum(cot x sums_ffi) as a function of _limb_inputs."""
    m, q = c['prep'][0], c['prep'][2]

    def loss(w_temp, w_pres, shift, tav, wts, area2, gray, fraction=None):
        doppler = None if fraction is None else (c['pixel'], fraction, PAD)
        return jnp.sum(c['cot'] * limb_cuda.sums_ffi(c['tab'] if table is None else table,
                                                     (m, w_temp, q, w_pres, shift), tav, c['pref'], c['x0'],
                                                     c['idx'], wts, area2, c['first'], gray=gray, shift=doppler,
                                                     max_table_rows=max_table_rows))

    return loss


def _limb_reference(c):
    """The same function on the XLA path, in the precision of its arguments: TableOpacity's bilinear ln kappa of
    each cell, then fast_transit._limb_kernel with the gray kappa as its linear term."""
    m, q = c['prep'][0], c['prep'][2]
    table, pref, x0 = (jnp.asarray(x, jnp.float64) for x in (c['tab'], c['pref'], c['x0']))
    nw = kernels.NW

    def loss(w_temp, w_pres, shift, tav, wts, area2, gray, fraction=None):
        a, b = w_temp[:, None], w_pres[:, None]
        ln_kappa = math.log(10.0) * ((1 - a) * ((1 - b) * table[m, q] + b * table[m, q + 1]) + a *
                                     ((1 - b) * table[m + 1, q] + b * table[m + 1, q + 1])) + shift[:, None]
        doppler = None if fraction is None else c['pixel'] + fraction
        sums = fast_transit._limb_kernel(ln_kappa, gray[:, None] * jnp.ones(nw), c['idx'], wts, tav, pref, x0,
                                         jnp.asarray(c['first']), area2, None, None, doppler, nl=kernels.LIMB_NL,
                                         nt=kernels.LIMB_NT, n=nw, nb=1, sub=nw, return_rays=False,
                                         pad=0 if fraction is None else PAD)
        return jnp.sum(c['cot'] * sums)

    return loss


def _gradients(loss, inputs):
    return jax.jit(jax.grad(loss, argnums=tuple(range(len(inputs)))))(*inputs)


def _reference_gradients(loss, inputs):
    return _gradients(loss, tuple(jnp.asarray(x, jnp.float64) for x in inputs))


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
    """Checks layers whose dtau is far past the clips (1e20 and more, then past float32's largest: inf): the flux
    does not depend on their opacity there, and the opacity inputs' cotangents are finite and negligible beside
    the temperature's."""
    for low, high in ((26.0, 36.0), (40.0, 46.0)):
        c = _column_case(low, high, False)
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


@pytest.mark.parametrize('name', LIMB_CASES)
def test_limb_gradient_equals_the_float64_kernel(name):
    """Checks every cotangent of sums_ffi against the float64 _limb_kernel: thin, thick and opaque crossings on
    one ray, empty crossings, cells on table nodes, a gray kappa, Doppler shifts down to none, and a table that is
    smooth in T and P."""
    c = _limb_case(*LIMB_CASES[name])
    inputs = _limb_inputs(c)
    got = _gradients(_limb_kernel(c), inputs)
    want = _reference_gradients(_limb_reference(c), inputs)
    for label, g, w in zip(LIMB_INPUTS, got, want):
        g, w = np.asarray(g, float), np.asarray(w, float)
        assert g.shape == w.shape and np.abs(w).max() > 0, label
        assert np.abs(g - w).max() < LIMB_RTOL * np.abs(w).max(), label
    # A weight of 0 is not a gradient of 0: on a table node, and for a Doppler shift of whole pixels.
    for i in (0, 1):
        assert np.any(np.asarray(got[i])[np.asarray(inputs[i]) == 0] != 0)
    if c['pixel'] is not None:
        used = (np.asarray(c['wts']) > 0) & (np.asarray(c['fraction']) == 0)
        assert np.any(np.asarray(got[7])[used] != 0)


def test_limb_gradient_past_the_clip_is_zero():
    """Checks crossings whose optical depth is past the clip (1e30): the sums do not depend on their opacity, so
    those cotangents are exactly 0, as the float64 kernel's are, and the others still agree."""
    c = _limb_case(60.0, 80.0, False, False)
    inputs = _limb_inputs(c)
    by = dict(zip(LIMB_INPUTS, zip(_gradients(_limb_kernel(c), inputs),
                                   _reference_gradients(_limb_reference(c), inputs))))
    for label in ('w_temp', 'w_pres', 'shift', 'gray'):
        assert not np.any(by[label][0]) and not np.any(by[label][1]), label
    for label in ('temperature', 'weights', 'areas'):
        g, w = (np.asarray(x, float) for x in by[label])
        assert np.abs(w).max() > 0 and np.abs(g - w).max() < LIMB_RTOL * np.abs(w).max(), label


def test_limb_gradient_runs_the_adjoint_kernels_and_repeats(monkeypatch):
    """Checks that reverse mode launches the adjoint kernels (a fallback would pass every value test), that it
    repeats bit for bit (the cells' sums over their crossings are XLA scatters in float64, whose order is not fixed:
    rounded to float32 they repeat here), and that vmap and lax.map over samples give the single calls'
    gradients."""
    launched = []
    launch = limb_cuda._ffi.launch
    monkeypatch.setattr(limb_cuda._ffi, 'launch',
                        lambda kernel, *args, **kw: launched.append(kernel) or launch(kernel, *args, **kw))
    c = _limb_case(*LIMB_CASES['thin to opaque, shifted'])
    inputs = _limb_inputs(c)
    argnums = tuple(range(len(inputs)))
    gradient = jax.jit(jax.grad(_limb_kernel(c), argnums=argnums))
    first = gradient(*inputs)
    fn = _cuda.module(limb_cuda._SOURCE, limb_cuda._NAMES, jax.devices()[0].local_hardware_id).fn
    adjoint = (fn['limb_adjoint'], fn['limb_adjoint_cells'])
    assert [k for k in launched if k in adjoint] == list(adjoint)
    assert all(kernels._same(a, b) for a, b in zip(gradient(*inputs), first))
    factors = [1.0, 0.9, 1.1, 0.8]
    tav, wts = kernels._samples(inputs[3], factors), kernels._samples(inputs[4], factors)
    singles = [gradient(*inputs[:3], t, w, *inputs[5:]) for t, w in zip(tav, wts)]
    assert not kernels._same(singles[1][3], singles[0][3])
    in_axes = tuple(0 if i in (3, 4) else None for i in argnums)
    mapped = jax.jit(jax.vmap(jax.grad(_limb_kernel(c), argnums=argnums), in_axes))(*inputs[:3], tav, wts,
                                                                                   *inputs[5:])
    looped = jax.jit(lambda t, w: jax.lax.map(lambda x: gradient(*inputs[:3], *x, *inputs[5:]), (t, w)))(tav, wts)
    for out in (mapped, looped):
        for i, got in enumerate(out):
            np.testing.assert_allclose(got, np.stack([np.asarray(s[i]) for s in singles]), rtol=1e-6, atol=0.0)


def test_limb_gradient_refuses_the_table_and_is_nan_over_the_budget():
    """As the column's: the table has no gradient here (TypeError, not zeros), forward mode is refused, and a call
    over its row budget has NaN gradients."""
    c = _limb_case(*LIMB_CASES['moderate'])
    inputs = _limb_inputs(c)
    with pytest.raises(TypeError, match='no gradient with respect to the opacity table'):
        jax.grad(lambda table: _limb_kernel(c, table=table)(*inputs))(c['tab'])
    with pytest.raises(TypeError, match='(?i)jvp'):
        jax.jvp(_limb_kernel(c), inputs, inputs)
    got = _gradients(_limb_kernel(c, max_table_rows=1), inputs)
    assert all(np.all(np.isnan(g)) for g in got)


def test_limb_gradient_with_clouds_is_refused():
    """Checks a call with clouds has no reverse mode: a gradient in the temperatures, or in the cloud field alone,
    raises TypeError. (The kernels read each cloud weight's bits as an integer, so the field's gradient would be a
    silent 0.)"""
    c = _limb_case(*LIMB_CASES['moderate'])
    rng = np.random.default_rng(5)
    field = jnp.asarray(rng.uniform(0.0, 1.0, (2, kernels.LIMB_CELLS)), jnp.float32)
    row = jnp.asarray(rng.integers(0, 3, (2, kernels.LIMB_CELLS)))
    table = jnp.asarray(rng.uniform(0.5, 2.0, (3, kernels.NW)), jnp.float32)

    def loss(tav, field):
        return jnp.sum(c['cot'] * limb_cuda.sums_ffi(c['tab'], c['prep'], tav, c['pref'], c['x0'], c['idx'],
                                                     c['wts'], c['area2'], c['first'], clouds=(field, row, table)))

    assert np.all(np.isfinite(loss(c['tav'], field)))
    assert loss(c['tav'], field) != loss(c['tav'], 2.0 * field)
    for argnum in (0, 1):
        with pytest.raises(TypeError, match='no gradient for a call with clouds'):
            jax.grad(loss, argnums=argnum)(c['tav'], field)


def test_limb_gradient_reads_no_table_row_for_a_crossing_with_no_path():
    """Checks the table rows that reverse mode counts against the budget: a cell that only crossings with no path
    name adds none, though reverse mode keeps the other crossings' nodes of weight 0."""
    c = _limb_case(*LIMB_CASES['moderate'])
    idx, empty = np.array(c['idx']), np.all(np.asarray(c['wts']) <= 0, axis=1)
    assert np.any(empty)
    m, w_temp, q, w_pres, shift = (np.array(x) for x in c['prep'])
    far = 1  # (the layout's padding crossings name cell 0)
    m[:], q[:] = 3, 4
    m[far], q[far] = 7, 1
    idx[idx == far] = 2
    idx[empty] = far
    c['prep'], c['idx'] = tuple(jnp.asarray(x) for x in (m, w_temp, q, w_pres, shift)), jnp.asarray(idx)
    inputs = _limb_inputs(c)
    rows = 4  # one bracket's
    got = _gradients(_limb_kernel(c, max_table_rows=rows), inputs)
    assert all(np.all(np.isfinite(g)) and np.any(g) for g in got)
    # (One row fewer is over the budget. The cell of the crossings with no path keeps cotangents of 0.)
    assert all(np.any(np.isnan(g)) for g in _gradients(_limb_kernel(c, max_table_rows=rows - 1), inputs))


def test_gradients_do_not_depend_on_the_tiles_per_group(monkeypatch):
    """Checks the adjoint kernels' sums over several groups of wavelength tiles, which the cases above (40
    wavelengths, 3 tiles) keep in one group: with one tile per group the gradients still equal the float64 ones."""
    monkeypatch.setattr(column_cuda, '_GROUP_TILES', 1)
    monkeypatch.setattr(limb_cuda, '_GROUP_TILES', 1)
    column, limb = _column_case(*COLUMN_CASES['thin to opaque, shifted']), _limb_case(
        *LIMB_CASES['thin to opaque, shifted'])
    for inputs, kernel, reference, rtol in (
        (_column_inputs(column), _column_kernel(column), _column_reference(column), COLUMN_RTOL),
        (_limb_inputs(limb), _limb_kernel(limb), _limb_reference(limb), LIMB_RTOL)):
        for g, w in zip(_gradients(kernel, inputs), _reference_gradients(reference, inputs)):
            g, w = np.asarray(g, float), np.asarray(w, float)
            assert np.abs(w).max() > 0 and np.abs(g - w).max() < rtol * np.abs(w).max()
