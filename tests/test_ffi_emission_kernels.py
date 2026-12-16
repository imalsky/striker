"""The emission kernels as XLA custom calls (limb_cuda.sums_ffi, column_cuda.flux_ffi), on a GPU.

They launch the same kernels as the eager LimbKernel.sums and column_cuda.start, so the results equal those bit
for bit (the column flux under jit to a float64 rounding: XLA turns the division by the constant solid angle into a
multiplication), and equal under jit, vmap and lax.map over vmap. The supported() checks decide from the arrays'
device. Skipped without a GPU.
"""
import ctypes
import gc
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker.rt import _cuda, column_cuda, column_kernel, emission, fast_transit, limb_cuda

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu' or not _cuda.nvrtc_available(),
                                reason='the emission kernels run on a GPU')

NT_NODES, NP_NODES = 30, 30  # table rows: 900 x 17 x 4 bytes is over a block's 48 KiB of free shared memory
NW, NW_PAD = 40, 48
N_SAMPLES = 4
LIMB_NL, LIMB_NT, LIMB_CELLS = 3, 6, 40
COL_NLAT, COL_NCOL, COL_NTAU = 2, 5, 7
C, H, K_B = 2.99792458e8, 6.62607015e-34, 1.380649e-23  # SI
# The jit program divides by the constant solid angle as a multiplication by its inverse: a few float64 ulp.
JIT_FLUX_RTOL = 1e-15


def _cpu():
    try:
        return jax.devices('cpu')[0]
    except RuntimeError:
        pytest.skip('JAX has no CPU backend here (JAX_PLATFORMS)')


def _same(got, want):
    return np.asarray(got).tobytes() == np.asarray(want).tobytes()


def _table(rng, shape):
    return rng.uniform(-1.0, 1.0, shape).astype(np.float32)


def _cycle(pairs, n_cells):
    """The T and P bracket indices of n_cells cells that take the brackets in pairs in turn, and how many table
    rows (nodes) those brackets touch."""
    assert n_cells >= len(pairs)
    it, ip = np.asarray(pairs, np.int32)[np.arange(n_cells) % len(pairs)].T
    return it, ip, len({(t + a, p + b) for t, p in pairs for a in (0, 1) for b in (0, 1)})


# Brackets that touch a set number of the 900 table rows. 'least': 4 rows, under the 512 bytes a block's sums need.
# 'window': 722 rows, whose 49096 bytes fit in 48 KiB only without the kernels' static arrays. 'all': every row.
ROW_CASES = {
    'least': [(3, 4)],
    'window': [(t, p) for t in range(23) for p in range(NP_NODES - 1)] + [(23, 0)],
    'all': [(t, p) for t in range(NT_NODES - 1) for p in range(NP_NODES - 1)],
}
ROW_COUNTS = {'least': 4, 'window': 722, 'all': NT_NODES * NP_NODES}
ROW_CELLS = (NT_NODES - 1) * (NP_NODES - 1)  # cells of the limb case below: one per bracket of the table


def _limb_sample(rng, tab=None, nt=LIMB_NT):
    """A small limb layout: random crossings of 4 cells, some empty, in the (latitude, limb, row, side, crossing)
    order of Transit3D, with a table (unless given) and the call's own brackets, temperatures and weights."""
    nl = LIMB_NL
    nf, p = -(-nt // 2), nt + 1
    n_rows = nl * 2 * nf * 2 * p
    wts = rng.uniform(0.5, 1.5, (n_rows, 4)).astype(np.float32)
    wts[rng.random(n_rows) < 0.1] = 0.0
    wts[:, 3] *= rng.random(n_rows) < 0.5
    nu = C / np.geomspace(1e-6, 1.2e-5, NW)
    prep = (rng.integers(0, NT_NODES - 1, LIMB_CELLS).astype(np.int32), rng.random(LIMB_CELLS).astype(np.float32),
            rng.integers(0, NP_NODES - 1, LIMB_CELLS).astype(np.int32), rng.random(LIMB_CELLS).astype(np.float32),
            rng.uniform(-2.0, 0.0, LIMB_CELLS).astype(np.float32))
    return dict(tab=jnp.asarray(_table(rng, (NT_NODES, NP_NODES, NW_PAD))) if tab is None else tab,
                prep=tuple(jnp.asarray(x) for x in prep),
                tav=jnp.asarray(rng.uniform(300.0, 3000.0, LIMB_CELLS), jnp.float32),
                pref=jnp.asarray(2.0 * H * nu**3 / C**2, jnp.float32),
                x0=jnp.asarray(H * nu / K_B, jnp.float32),
                idx=jnp.asarray(rng.integers(0, LIMB_CELLS, (n_rows, 4)), jnp.int32),
                wts=jnp.asarray(wts),
                area2=jnp.asarray(rng.uniform(0.1, 1.0, (nl, 2, nf, 2))),
                first=fast_transit.limb_fold(nt)[1])


@pytest.fixture(name='limb_case', scope='module')
def _limb_case():
    return _limb_sample(np.random.default_rng(0))


def _eager_limb(c):
    kernel = limb_cuda.LimbKernel(c['idx'], c['wts'], c['first'], c['area2'], LIMB_NL, LIMB_NT,
                                  NT_NODES * NP_NODES, jax.devices()[0])
    try:
        return kernel.sums(c['tab'], c['prep'], c['tav'], c['pref'], c['x0'], NW)
    finally:
        kernel.close()


def _limb_ffi(case, tav, wts, **kwargs):
    return limb_cuda.sums_ffi(case['tab'], case['prep'], tav, case['pref'], case['x0'], case['idx'], wts,
                              case['area2'], case['first'], **kwargs)


def _column_sample(rng, tab=None, n_col=COL_NCOL):
    """Small visible columns with layers from thin to opaque, with a table (unless given) and the call's own
    brackets, path lengths, temperatures and disc weights."""
    shape = (COL_NLAT, n_col, COL_NTAU)
    bracket = (rng.integers(0, NT_NODES - 1, shape).astype(np.int32),
               rng.integers(0, NP_NODES - 1, shape).astype(np.int32),
               *(rng.random(shape + (1,)).astype(np.float32) for _ in range(2)),
               rng.uniform(-1.0, 0.0, shape + (1,)).astype(np.float32))
    weight = rng.random((COL_NLAT, n_col))
    real = np.ones(n_col, bool)
    real[-1] = False
    if tab is None:
        tab = (jnp.asarray(np.linspace(300.0, 3000.0, NT_NODES), jnp.float32),
               jnp.asarray(np.linspace(-4.0, 8.0, NP_NODES), jnp.float32),
               jnp.asarray(np.geomspace(1e-6, 1.2e-5, NW), jnp.float32),
               jnp.asarray(_table(rng, (NT_NODES, NP_NODES, NW)) - 5.0))
    return dict(bracket=tuple(jnp.asarray(b) for b in bracket),
                dl=jnp.asarray(rng.uniform(1e4, 1e6, shape), jnp.float32),
                ts=jnp.asarray(rng.uniform(300.0, 3000.0, shape), jnp.float32),
                tab=tab, weight=jnp.asarray(weight), real=jnp.asarray(real), solid=float(weight[:, real].sum()))


@pytest.fixture(name='column_case', scope='module')
def _column_case():
    return _column_sample(np.random.default_rng(1))


def _column_ffi(case, dl, ts, **kwargs):
    return column_cuda.flux_ffi(case['bracket'], dl, ts, case['tab'], case['weight'], case['real'],
                                case['solid'], **kwargs)


def _samples(x, factors):
    return x[None] * jnp.asarray(factors, jnp.float32).reshape((-1,) + (1,) * x.ndim)


def _map_over_vmap(fn, *batched):
    """lax.map over groups of two samples, each group one vmap."""
    grouped = tuple(x.reshape((2, 2) + x.shape[1:]) for x in batched)
    out = jax.lax.map(lambda args: jax.vmap(fn)(*args), grouped)
    return out.reshape((-1,) + out.shape[2:])


def test_limb_ffi_equals_the_eager_kernel(limb_case):
    """Checks sums_ffi bit for bit against LimbKernel.sums, eagerly and under jit, with every row of the table
    allowed (the default) and with a smaller budget."""
    c = limb_case
    want = _eager_limb(c)
    assert np.all(want > 0)
    assert _same(_limb_ffi(c, c['tav'], c['wts']), want)
    assert _same(jax.jit(lambda t, w: _limb_ffi(c, t, w))(c['tav'], c['wts']), want)
    assert _same(jax.jit(lambda t, w: _limb_ffi(c, t, w, max_table_rows=400))(c['tav'], c['wts']), want)


def test_limb_ffi_vmap_and_lax_map_equal_single_calls(limb_case):
    c = limb_case
    tavs = _samples(c['tav'], [1.0, 0.9, 1.1, 0.8])
    wtss = _samples(c['wts'], [1.0, 1.2, 0.9, 1.1])
    one = jax.jit(lambda t, w: _limb_ffi(c, t, w))
    want = np.stack([np.asarray(one(t, w)) for t, w in zip(tavs, wtss)])
    assert len({row.tobytes() for row in want}) == N_SAMPLES
    run = lambda fn, *args: np.asarray(jax.jit(fn)(*args))
    both = lambda t, w: _limb_ffi(c, t, w)
    assert _same(run(jax.vmap(both), tavs, wtss), want)
    # Only the temperatures batched: the layout is shared.
    shared = run(jax.vmap(lambda t: _limb_ffi(c, t, c['wts'])), tavs)
    assert _same(shared[0], one(tavs[0], c['wts']))
    assert _same(run(lambda t, w: _map_over_vmap(both, t, w), tavs, wtss), want)


def test_limb_ffi_row_budget_overflow_gives_nan(limb_case):
    """Checks that a call using more table rows than max_table_rows returns NaN, not a wrong sum."""
    c = limb_case
    out = np.asarray(jax.jit(lambda t, w: _limb_ffi(c, t, w, max_table_rows=1))(c['tav'], c['wts']))
    assert np.all(np.isnan(out))


def test_column_ffi_equals_the_eager_kernel(column_case):
    """Checks flux_ffi against column_cuda.start: bit for bit eagerly, and under jit to a float64 rounding."""
    c = column_case
    want = column_cuda.start(c['bracket'], c['dl'], c['ts'], c['tab'], c['weight'], c['real'],
                             c['solid']).result()
    assert np.all(want > 0)
    assert _same(_column_ffi(c, c['dl'], c['ts']), want)
    for rows in (None, 400):
        got = jax.jit(lambda d, t: _column_ffi(c, d, t, max_table_rows=rows))(c['dl'], c['ts'])
        np.testing.assert_allclose(got, want, rtol=JIT_FLUX_RTOL, atol=0.0)


def test_column_ffi_vmap_and_lax_map_equal_single_calls(column_case):
    c = column_case
    dls = _samples(c['dl'], [1.0, 1.3, 0.8, 1.1])
    tss = _samples(c['ts'], [1.0, 0.9, 1.1, 0.8])
    one = jax.jit(lambda d, t: _column_ffi(c, d, t))
    want = np.stack([np.asarray(one(d, t)) for d, t in zip(dls, tss)])
    assert len({row.tobytes() for row in want}) == N_SAMPLES
    run = lambda fn, *args: np.asarray(jax.jit(fn)(*args))
    both = lambda d, t: _column_ffi(c, d, t)
    assert _same(run(jax.vmap(both), dls, tss), want)
    assert _same(run(lambda d, t: _map_over_vmap(both, d, t), dls, tss), want)


def test_column_ffi_row_budget_overflow_gives_nan(column_case):
    c = column_case
    out = np.asarray(jax.jit(lambda d, t: _column_ffi(c, d, t, max_table_rows=1))(c['dl'], c['ts']))
    assert np.all(np.isnan(out))


def test_a_gray_kappa_of_zero_gives_the_bits_of_a_call_without_one(limb_case, column_case):
    """Checks the kernels' gray-cloud terms at their neutral value, and that they are read: a gray kappa in every
    cell changes the limb's sums and the columns' flux. A gray kappa of another shape is refused. (Emission3D's
    tests compare a deck with plain JAX.)"""
    lc, cc = limb_case, column_case
    zero = jnp.zeros_like(lc['tav'])
    with pytest.raises(ValueError, match='gray'):
        _limb_ffi(lc, lc['tav'], lc['wts'], gray=zero.reshape(-1)[:3])
    with pytest.raises(ValueError, match='gray'):
        _column_ffi(cc, cc['dl'], cc['ts'], gray=jnp.zeros_like(cc['ts'])[..., :-1])
    clear = _limb_ffi(lc, lc['tav'], lc['wts'])
    assert _same(_limb_ffi(lc, lc['tav'], lc['wts'], gray=zero), clear)
    assert _same(jax.jit(lambda g: _limb_ffi(lc, lc['tav'], lc['wts'], gray=g))(zero), clear)
    assert not _same(_limb_ffi(lc, lc['tav'], lc['wts'], gray=zero + 1e-6), clear)
    zero = jnp.zeros_like(cc['ts'])
    clear = _column_ffi(cc, cc['dl'], cc['ts'])
    assert _same(_column_ffi(cc, cc['dl'], cc['ts'], gray=zero), clear)
    assert _same(jax.jit(lambda g: _column_ffi(cc, cc['dl'], cc['ts'], gray=g))(zero),
                 jax.jit(lambda: _column_ffi(cc, cc['dl'], cc['ts']))())
    assert not _same(_column_ffi(cc, cc['dl'], cc['ts'], gray=zero + 1e-6), clear)


def test_a_gray_kappa_equals_a_table_of_that_kappa(limb_case, column_case):
    """Checks the value of the kernels' gray terms at optical depths of order 1: a gray kappa per cell, on a table
    of negligible kappa, gives the result of a table with the same kappa in every row and wavelength (each cell's
    is then its low-pressure shift). On the limb every crossing has one cell, so the gas's geometric mean over the
    crossing and the gray term's sum are the same."""
    rtol = 1e-5  # float32: 10^ and exp in the kernels against jnp's
    lc, cc = limb_case, column_case
    wts = lc['wts'].at[:, 1:].set(0.0)
    flat = jnp.zeros_like(lc['tab'])  # kappa = exp(shift), 0.14 to 1 per unit weight
    gray = jnp.exp(lc['prep'][4])
    want = _limb_ffi({**lc, 'tab': flat}, lc['tav'], wts)
    thin = {**lc, 'tab': flat - 30.0}
    np.testing.assert_allclose(_limb_ffi(thin, lc['tav'], wts, gray=gray), want, rtol=rtol)
    # The test can fail: twice the kappa moves the sums by far more than the tolerance.
    assert np.abs(_limb_ffi(thin, lc['tav'], wts, gray=2.0 * gray) / want - 1).max() > 1e3 * rtol

    level = -5.0  # log10 kappa [1/m]: optical depths of 0.01 to 10 with the paths and shifts of the case
    flat = jnp.full_like(cc['tab'][3], level)
    gray = 10.0**(level + cc['bracket'][4][..., 0])
    want = _column_ffi({**cc, 'tab': (*cc['tab'][:3], flat)}, cc['dl'], cc['ts'])
    thin = {**cc, 'tab': (*cc['tab'][:3], flat - 30.0)}
    np.testing.assert_allclose(_column_ffi(thin, cc['dl'], cc['ts'], gray=gray), want, rtol=rtol)
    assert np.abs(_column_ffi(thin, cc['dl'], cc['ts'], gray=2.0 * gray) / want - 1).max() > 1e3 * rtol


def test_a_doppler_shift_reads_the_table_at_its_pixels(limb_case, column_case):
    """Checks the kernels' Doppler shifts against their own unshifted calls on a table moved by hand: a shift of
    whole pixels with weight 0 reads the table from that pixel, weight 1 from the next, weight 1/2 their mean, and
    a pixel past the padding is clipped to it. Shifts of another shape are refused. (Emission3D's tests compare
    per-cell shifts with plain JAX.)"""
    pad, rtol = 2, 1e-5  # the mean of two float32 log10 kappa rounds in another order
    lc, cc = limb_case, column_case
    # (pixel, weight, table read: the padded table's pixels from pad + first, the mean of two if halved)
    cases = ((0, 0.0, 0, False), (-2, 0.0, -2, False), (1, 0.0, 1, False), (-1, 1.0, 0, False),
             (0, 0.5, 0, True), (-7, 0.0, -2, False), (7, 0.0, 1, False), (7, 1.0, 2, False))

    def moved(tab, first, halved, n):
        out = tab[..., pad + first:pad + first + n]
        return 0.5 * (out + tab[..., pad + first + 1:pad + first + 1 + n]) if halved else out

    limb_tab = jnp.pad(lc['tab'][..., :NW], ((0, 0), (0, 0), (pad, pad)), mode='edge')
    column_tab = jnp.pad(cc['tab'][3], ((0, 0), (0, 0), (pad, pad)), mode='edge')
    for pixel, weight, first, halved in cases:
        shift = (jnp.full(lc['idx'].shape, pixel), jnp.full(lc['idx'].shape, weight, jnp.float32), pad)
        got = _limb_ffi({**lc, 'tab': limb_tab}, lc['tav'], lc['wts'], shift=shift)
        want = _limb_ffi({**lc, 'tab': moved(limb_tab, first, halved, NW)}, lc['tav'], lc['wts'])
        np.testing.assert_allclose(got, want, rtol=rtol, err_msg=f'limb {pixel} {weight}')
        shift = (jnp.full(cc['ts'].shape, pixel), jnp.full(cc['ts'].shape, weight, jnp.float32), pad)
        got = _column_ffi({**cc, 'tab': (*cc['tab'][:3], column_tab)}, cc['dl'], cc['ts'], shift=shift)
        want = _column_ffi({**cc, 'tab': (*cc['tab'][:3], moved(column_tab, first, halved, NW))}, cc['dl'],
                           cc['ts'])
        np.testing.assert_allclose(got, want, rtol=rtol, err_msg=f'column {pixel} {weight}')
    # The test can fail: one pixel moves the sums by far more than the tolerance.
    assert not np.allclose(_limb_ffi({**lc, 'tab': moved(limb_tab, 1, False, NW)}, lc['tav'], lc['wts']),
                           _limb_ffi({**lc, 'tab': moved(limb_tab, 0, False, NW)}, lc['tav'], lc['wts']),
                           rtol=100 * rtol, atol=0.0)
    with pytest.raises(ValueError, match='shift'):
        _limb_ffi({**lc, 'tab': limb_tab}, lc['tav'], lc['wts'], shift=(shift[0], shift[1], pad))
    with pytest.raises(ValueError, match='shift'):
        _column_ffi({**cc, 'tab': (*cc['tab'][:3], column_tab)}, cc['dl'], cc['ts'],
                    shift=(shift[0][..., :-1], shift[1][..., :-1], pad))


def _chord_radius(c, r_level, band, r_core, r_floor, gray=None, clouds=None, shift=None, depth=None):
    """rt.emission.tau_radius of the rays' optical depths, formed in float64 numpy from the case's crossings: a
    crossing's gas depth is its path length times the weighted geometric mean of its cells' kappa (the table's
    bilinear log10 kappa and the cells' ln shifts; with shift, each cell's ln kappa blended between two pixels
    of the padded table), a gray kappa adds its sum over the cells' paths, clouds add field x their table's
    row, unshifted, and depth is added to each crossing as it is."""
    m, w_temp, q, w_pres, low = (np.asarray(x) for x in c['prep'])
    tab = np.asarray(c['tab'], float)
    wt, wp = w_temp.astype(float)[:, None], w_pres.astype(float)[:, None]
    log_kappa = ((1 - wt) * (1 - wp) * tab[m, q] + wt * (1 - wp) * tab[m + 1, q] + (1 - wt) * wp * tab[m, q + 1] +
                 wt * wp * tab[m + 1, q + 1])
    ln_kappa = np.log(10.0) * log_kappa + low.astype(float)[:, None]
    idx, wts = np.asarray(c['idx']), np.asarray(c['wts'], float)
    if shift is None:
        of_cells = ln_kappa[idx][..., :NW]
    else:
        pixel, fraction, pad = shift
        at = np.arange(NW) + pad + np.asarray(pixel)[..., None]
        weight = np.asarray(fraction, float)[..., None]
        of_cells = (1 - weight) * ln_kappa[idx[..., None], at] + weight * ln_kappa[idx[..., None], at + 1]
    path = wts.sum(1)
    mean = np.einsum('rc,rcn->rn', wts / np.where(path > 0, path, 1.0)[:, None], of_cells)
    dtau = np.where(path[:, None] > 0, np.exp(mean) * path[:, None], 0.0)
    if gray is not None:
        dtau = dtau + np.einsum('rc,rc->r', wts, np.asarray(gray, float)[idx])[:, None]
    if clouds is not None:
        field, row, table = (np.asarray(x) for x in clouds)
        kappa = np.einsum('sc,scn->cn', field.astype(float), table.astype(float)[row][..., :NW])
        dtau = dtau + np.einsum('rc,rcn->rn', wts, kappa[idx])
    if depth is not None:
        dtau = dtau + np.asarray(depth, float)[:, None]
    nt = c['first'].shape[1] - 1
    tau = fast_transit.ray_sums(jnp.asarray(dtau), c['first'], LIMB_NL).reshape(1, LIMB_NL, 2, nt, NW)
    r_floor = jnp.broadcast_to(jnp.asarray(r_floor, jnp.float64), (LIMB_NL, 2))[None, :, :, None]
    return np.asarray(emission.tau_radius(tau, jnp.asarray(r_level), r_core, jnp.asarray(band), r_floor))[0]


@pytest.mark.parametrize('nt', [LIMB_NT, 7])
def test_the_limb_walk_gives_the_radius_of_optical_depth_two_thirds(nt):
    """With radius, sums_ffi also returns rt.emission.tau_radius of its rays' whole optical depths, against a
    float64 numpy reference: with an even and an odd count of levels (the middle pair's second ray is then empty),
    a floor per latitude and limb, a gray kappa, opaque lower levels (the paths of each pair's second ray 1e3
    times longer: its emission is complete at its first crossings, its whole depth is still summed, and it is the
    ray under the 2/3 level), those with clouds, with Doppler shifts and with both, a hard surface (its depth is
    in the sums and not in the rays' kept depths: the floor stands for it), a thin table (no ray reaches 2/3:
    the core, or the floor above it) and a table over the row budget (NaN). The sums keep the bits of a call
    without the radius, whose walk stops where a ray is opaque; such a call has no reverse mode."""
    rng = np.random.default_rng(3)
    c = _limb_sample(rng, nt=nt)
    c['tab'] = c['tab'] - 1.3  # a crossing's depth is then 0.01 to 1: the rays reach 2/3 some levels down
    r_level = np.linspace(1.10e8, 1.00e8, nt)
    band = rng.uniform(0.5, 1.5, LIMB_NL)
    band *= np.pi / band.sum()  # the two limbs' arcs make the whole circle
    r_core, rtol = 0.99e8, 1e-7  # float32 optical depths: the radius moves by a rounding of them times a level
    arguments = (r_level, band, r_core)
    plain = _limb_ffi(c, c['tav'], c['wts'])
    sums, got = _limb_ffi(c, c['tav'], c['wts'], radius=(*arguments, r_core))
    assert _same(sums, plain)
    want = _chord_radius(c, *arguments, r_core)
    np.testing.assert_allclose(got, want, rtol=rtol)
    # The test can fail: the radius varies with the wavelength by far more than the tolerance, below the top level.
    assert np.ptp(want) / want.mean() > 1e4 * rtol and want.max() < r_level[0]
    floor = rng.uniform(1.02e8, 1.08e8, (LIMB_NL, 2))
    gray = jnp.asarray(rng.uniform(0.0, 0.03, LIMB_CELLS), jnp.float32)
    sums, got = _limb_ffi(c, c['tav'], c['wts'], radius=(*arguments, floor), gray=gray)
    assert _same(sums, _limb_ffi(c, c['tav'], c['wts'], gray=gray))
    with_floor = _chord_radius(c, *arguments, floor, gray)
    np.testing.assert_allclose(got, with_floor, rtol=rtol)
    assert np.abs(with_floor / _chord_radius(c, *arguments, r_core, gray) - 1).max() > 1e4 * rtol
    assert np.abs(with_floor / _chord_radius(c, *arguments, floor) - 1).max() > 1e4 * rtol
    longer = np.broadcast_to(np.where(c['first'], 1.0, 1e3)[:, None, :], (LIMB_NL, 2, c['first'].shape[0], 2, nt + 1))
    deep = {**c, 'wts': c['wts'] * jnp.asarray(longer.reshape(-1, 1), jnp.float32)}
    sums, got = _limb_ffi(deep, c['tav'], deep['wts'], radius=(*arguments, r_core))
    assert _same(sums, _limb_ffi(deep, c['tav'], deep['wts']))
    np.testing.assert_allclose(got, _chord_radius(deep, *arguments, r_core), rtol=rtol)
    pad = 2
    shift = (jnp.asarray(rng.integers(-pad, pad, c['idx'].shape), jnp.int32),
             jnp.asarray(rng.random(c['idx'].shape), jnp.float32), pad)
    # Clouds that are most of the lower rays' depth, on a gas 1e3 times thinner: lost after the emission is
    # complete, they would move the radius.
    clouds = (jnp.asarray(rng.uniform(0.0, 3e-3, (2, LIMB_CELLS)), jnp.float32),
              jnp.asarray(rng.integers(0, 5, (2, LIMB_CELLS)), jnp.int32),
              jnp.asarray(rng.uniform(0.5, 1.5, (5, NW)), jnp.float32))
    cloudy = {**deep, 'tab': deep['tab'] - 3.0}
    for case, extra in ((cloudy, dict(clouds=clouds)), (deep, dict(shift=shift)),
                        (cloudy, dict(clouds=clouds, shift=shift))):
        sums, got = _limb_ffi(case, c['tav'], deep['wts'], radius=(*arguments, r_core), **extra)
        assert _same(sums, _limb_ffi(case, c['tav'], deep['wts'], **extra)), list(extra)
        want = _chord_radius(case, *arguments, r_core, **extra)
        np.testing.assert_allclose(got, want, rtol=rtol, err_msg=str(list(extra)))
        # The test can fail: the clouds and the shifts each move the radius by far more than the tolerance.
        assert np.abs(want / _chord_radius(case, *arguments, r_core) - 1).max() > 1e3 * rtol, list(extra)
    n_rows = c['idx'].shape[0]
    surface = (jnp.asarray(rng.uniform(0.0, 1.0, n_rows), jnp.float32),
               jnp.asarray(rng.uniform(300.0, 3000.0, n_rows), jnp.float32), jnp.asarray(rng.random(n_rows) < 0.3))
    for case, wts, extra in ((c, c['wts'], {}), (cloudy, deep['wts'], dict(clouds=clouds, shift=shift))):
        sums, got = _limb_ffi(case, c['tav'], wts, radius=(*arguments, floor), surface=surface, **extra)
        assert _same(sums, _limb_ffi(case, c['tav'], wts, surface=surface, **extra)), list(extra)
        ray = {**case, 'wts': wts}
        np.testing.assert_allclose(got, _chord_radius(ray, *arguments, floor, **extra), rtol=rtol,
                                   err_msg=str(list(extra)))
        # The test can fail: with the surface's depth in the rays' the radius is far outside the tolerance.
        counted = _chord_radius(ray, *arguments, floor, depth=surface[0], **extra)
        assert np.abs(counted / got - 1).max() > 1e4 * rtol, list(extra)
    with pytest.raises(ValueError, match='gray and surface'):
        _limb_ffi(c, c['tav'], c['wts'], radius=(*arguments, floor), gray=gray, surface=surface)
    thin = {**c, 'tab': c['tab'] - 9.0}
    _, got = _limb_ffi(thin, c['tav'], c['wts'], radius=(*arguments, 0.0))
    np.testing.assert_allclose(got, r_core, rtol=1e-15)
    _, got = _limb_ffi(thin, c['tav'], c['wts'], radius=(*arguments, floor))
    np.testing.assert_allclose(got, _chord_radius(thin, *arguments, floor), rtol=1e-15)
    sums, got = _limb_ffi(c, c['tav'], c['wts'], radius=(*arguments, r_core), max_table_rows=3)
    assert np.all(np.isnan(sums)) and np.all(np.isnan(got))
    with pytest.raises(TypeError, match='emitting radius'):
        jax.grad(lambda tav: _limb_ffi(c, tav, c['wts'], radius=(*arguments, r_core))[0].sum())(c['tav'])
    with pytest.raises(ValueError, match='radius'):
        _limb_ffi(c, c['tav'], c['wts'], radius=(r_level[1:], band, r_core, r_core))


def test_limb_ffi_with_every_input_batched(limb_case):
    """Checks vmap with each sample's own brackets, temperatures, crossings and areas as jit arguments (so each
    uses its own rows of the table), against the eager kernel on each."""
    samples = [_limb_sample(np.random.default_rng(seed), limb_case['tab']) for seed in range(10, 10 + N_SAMPLES)]
    want = np.stack([_eager_limb(x) for x in samples])
    assert len({row.tobytes() for row in want}) == N_SAMPLES
    stack = lambda key: jax.tree.map(lambda *xs: jnp.stack(xs), *(x[key] for x in samples))

    def run(tab, prep, tav, pref, x0, idx, wts, area2):
        return limb_cuda.sums_ffi(tab, prep, tav, pref, x0, idx, wts, area2, limb_case['first'])

    got = jax.jit(jax.vmap(run, in_axes=(None,) + (0,) * 7))(limb_case['tab'], *(
        stack(key) for key in ('prep', 'tav', 'pref', 'x0', 'idx', 'wts', 'area2')))
    assert _same(got, want)


def test_column_ffi_with_every_input_batched(column_case):
    """As the limb's, with the disc weights and the solid angle traced as well."""
    samples = [_column_sample(np.random.default_rng(seed), column_case['tab']) for seed in range(10, 10 + N_SAMPLES)]
    want = np.stack([column_cuda.start(x['bracket'], x['dl'], x['ts'], x['tab'], x['weight'], x['real'],
                                       x['solid']).result() for x in samples])
    assert len({row.tobytes() for row in want}) == N_SAMPLES
    stack = lambda key: jax.tree.map(lambda *xs: jnp.stack(xs), *(x[key] for x in samples))
    got = jax.jit(jax.vmap(column_cuda.flux_ffi, in_axes=(0, 0, 0, None, 0, 0, 0)))(
        stack('bracket'), stack('dl'), stack('ts'), column_case['tab'], stack('weight'), stack('real'),
        jnp.asarray([x['solid'] for x in samples]))
    assert _same(got, want)


def test_ffi_entry_points_refuse_bad_inputs(limb_case, column_case):
    lim, c = limb_case, column_case
    with pytest.raises(ValueError, match='tab must be float32'):
        _limb_ffi({**lim, 'tab': lim['tab'].astype(jnp.float64)}, lim['tav'], lim['wts'])
    with pytest.raises(ValueError, match='max_table_rows is 0'):
        _limb_ffi(lim, lim['tav'], lim['wts'], max_table_rows=0)
    with pytest.raises(ValueError, match='idx .* must be'):
        _limb_ffi({**lim, 'idx': lim['idx'][:-1]}, lim['tav'], lim['wts'][:-1])
    with pytest.raises(ValueError, match='max_table_rows is 901'):
        _column_ffi(c, c['dl'], c['ts'], max_table_rows=NT_NODES * NP_NODES + 1)
    with pytest.raises(ValueError, match='must be float32'):
        _column_ffi(c, c['dl'], c['ts'].astype(jnp.float64))
    cpu = _cpu()
    with pytest.raises(limb_cuda.Unsupported, match='need NVRTC and a table on one GPU'):
        _limb_ffi({**lim, 'tab': jax.device_put(lim['tab'], cpu)}, lim['tav'], lim['wts'])
    cpu_tab = tuple(jax.device_put(x, cpu) for x in c['tab'])
    with pytest.raises(column_cuda.Unsupported, match='need NVRTC and a table on one GPU'):
        _column_ffi({**c, 'tab': cpu_tab}, c['dl'], c['ts'])
    # A traced table names no device: the default one (here the CPU) decides.
    with jax.default_device(cpu), pytest.raises(limb_cuda.Unsupported, match='(?i)is on .*cpu'):
        jax.jit(lambda tab: _limb_ffi({**lim, 'tab': tab}, lim['tav'], lim['wts']))(lim['tab'])


def test_supported_follows_the_arrays_device(limb_case, column_case):
    """Checks that the kernels are used where the arrays live, not where jax.default_backend() says: on a GPU
    machine, a CPU array under jax.default_device(cpu) gets False (the kernels would read host memory as device
    pointers). Tracers follow the default device."""
    cpu = _cpu()
    model = types.SimpleNamespace(doppler=False, kappa_blend='state', dtype=np.float32)
    gpu_table, gpu_t = column_case['tab'][3], column_case['ts']
    cpu_table, cpu_t = jax.device_put(gpu_table, cpu), jax.device_put(gpu_t, cpu)
    assert column_cuda.supported(gpu_t, gpu_table) and column_kernel.supported(gpu_t, gpu_table)
    assert limb_cuda.supported(model, None, None, False, table=limb_case['tab'])
    assert not column_cuda.supported(cpu_t, cpu_table)
    assert not column_kernel.supported(cpu_t, cpu_table)
    assert not limb_cuda.supported(model, None, None, False, table=jax.device_put(limb_case['tab'], cpu))
    # Mixed devices name no device.
    assert not column_cuda.supported(cpu_t, gpu_table)
    seen = []
    jax.jit(lambda t, x: seen.append((column_cuda.supported(t, x), column_kernel.supported(t, x))) or t)(
        gpu_t, gpu_table)
    with jax.default_device(cpu):
        assert jax.default_backend() == 'gpu'  # what the old check decided on
        assert not column_cuda.supported(cpu_t, cpu_table)
        jax.jit(lambda t, x: seen.append((column_cuda.supported(t, x), column_kernel.supported(t, x))) or t)(
            cpu_t, cpu_table)
    assert seen == [(True, True), (False, False)]


def test_column_kernel_is_not_used_for_a_table_of_2_31_values():
    """Checks that column_kernel.supported refuses a table of 2**31 values or more: the Pallas kernel indexes the
    flattened table with int32, and such a table read out of bounds (CUDA_ERROR_ILLEGAL_ADDRESS). Shapes only,
    under jax.eval_shape: no table is allocated."""
    seen = []
    solve = jax.ShapeDtypeStruct((COL_NLAT, COL_NCOL, COL_NTAU), jnp.float32)
    for n_w in (2**11 - 1, 2**11):
        tab = jax.ShapeDtypeStruct((2**10, 2**10, n_w), jnp.float32)
        jax.eval_shape(lambda t, x: seen.append(column_kernel.supported(t, x)) or t, solve, tab)
    assert seen == [True, False]



def test_column_kernel_gives_nan_where_the_jax_path_does(column_case):
    """Checks that a NaN temperature, path length, bracket weight or shift in one layer of one column makes that
    column's intensity NaN in the Pallas kernel, as on the XLA path. In a Pallas kernel min and max return the
    operand that is not NaN, so the kernel's clips made the layer finite."""
    c = column_case
    n_w = c['tab'][3].shape[2]
    for field in ('ts', 'dl', 2, 3, 4):  # 2, 3, 4: the bracket's T weight, P weight and shift
        ts, dl = np.asarray(c['ts']).copy(), np.asarray(c['dl']).copy()
        bracket = [np.asarray(b).copy() for b in c['bracket']]
        {'ts': ts, 'dl': dl, 2: bracket[2], 3: bracket[3], 4: bracket[4]}[field][1, 1, COL_NTAU // 2] = np.nan
        bracket, dl, ts = tuple(map(jnp.asarray, bracket)), jnp.asarray(dl), jnp.asarray(ts)
        want = np.isnan(np.asarray(emission._block_intensity(0, n_w, bracket, ts, dl, c['tab'], n_w))).any(axis=0)
        got = np.isnan(np.asarray(column_kernel.intensities(bracket, dl, ts, c['tab']))).any(axis=0)
        assert want.sum() == 1 and want[1, 1], field
        assert np.array_equal(got, want), field

def _edge_tables(rows, rng):
    """A limb table and a column table with at least rows rows (of nT x nP)."""
    n_t = -(-rows // NP_NODES)
    limb_tab = jnp.asarray(_table(rng, (n_t, NP_NODES, NW_PAD)))
    nodes = _column_sample(rng)['tab']
    column_tab = (*nodes[:3], jnp.asarray(_table(rng, (n_t, NP_NODES, NW)) - 5.0))
    return limb_tab, column_tab


def test_row_budget_counts_the_static_shared_memory():
    """Checks that a budget which fits a block's shared memory only without the kernels' static arrays gives
    Unsupported (not a driver error), and that the largest budget which fits is accepted and agrees with a small
    one (the launches themselves are sized by the rows the calls use, far fewer).
    One row more than smem_max // row_bytes does not fit even without them, so this window is device independent."""
    ordinal = jax.devices()[0].local_hardware_id
    limb_mod = _cuda.module(limb_cuda._SOURCE, limb_cuda._NAMES, ordinal)
    row_bytes = (limb_cuda._WAVE + 1) * 4
    window = limb_mod.smem_max // row_bytes  # fits as dynamic memory alone
    fits = window - 3  # 3 rows (204 bytes) leave room for the kernels' static arrays (128 and 192 bytes)
    rng = np.random.default_rng(5)
    limb_tab, column_tab = _edge_tables(window, rng)
    lc, cc = _limb_sample(rng, limb_tab), _column_sample(rng, column_tab)
    with pytest.raises(limb_cuda.Unsupported, match='static arrays'):
        _limb_ffi(lc, lc['tav'], lc['wts'], max_table_rows=window)
    with pytest.raises(column_cuda.Unsupported, match='static arrays'):
        _column_ffi(cc, cc['dl'], cc['ts'], max_table_rows=window)
    for name, run in (('limb', lambda rows: _limb_ffi(lc, lc['tav'], lc['wts'], max_table_rows=rows)),
                      ('column', lambda rows: _column_ffi(cc, cc['dl'], cc['ts'], max_table_rows=rows))):
        assert _same(run(fits), run(400)), name


def _static_shared(function):
    """The static shared memory of a kernel (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES), bytes."""
    size = ctypes.c_int()
    _cuda.check(_cuda.driver().cuFuncGetAttribute(ctypes.byref(size), 1, function), 'static shared memory')
    return size.value


def test_eager_kernels_count_the_static_shared_memory(limb_case, column_case, monkeypatch):
    """As the FFI test above, for LimbKernel.sums and column_cuda.start, whose row count is read from the
    device: the block's limit is lowered to just under what the used rows and the static arrays need."""
    ordinal = jax.devices()[0].local_hardware_id
    c, cc = limb_case, column_case
    n_p = cc['tab'][3].shape[1]
    n_used = int(column_cuda._inputs(cc['bracket'], cc['dl'], cc['ts'], cc['tab'][2], cc['weight'],
                                     cc['real'], n_p=n_p, n_nodes=NT_NODES * NP_NODES)[4])
    column_mod = _cuda.module(column_cuda._SOURCE, column_cuda._NAMES, ordinal)
    need = _cuda.tile_bytes(n_used, column_cuda._WAVE, column_cuda._THREADS) + _static_shared(
        column_mod.fn['column_partial'])
    args = (cc['bracket'], cc['dl'], cc['ts'], cc['tab'], cc['weight'], cc['real'], cc['solid'])
    monkeypatch.setattr(column_mod, 'smem_max', need)
    column_cuda.start(*args).result()
    monkeypatch.setattr(column_mod, 'smem_max', need - 1)
    with pytest.raises(column_cuda.Unsupported, match='static arrays'):
        column_cuda.start(*args)

    limb_mod = _cuda.module(limb_cuda._SOURCE, limb_cuda._NAMES, ordinal)
    kernel = limb_cuda.LimbKernel(c['idx'], c['wts'], c['first'], c['area2'], LIMB_NL, LIMB_NT,
                                  NT_NODES * NP_NODES, jax.devices()[0])
    try:
        call = lambda: kernel.sums(c['tab'], c['prep'], c['tav'], c['pref'], c['x0'], NW)
        call()
        n_used = int(kernel.n_used.read(np.zeros(1, np.int32))[0])
        need = _cuda.tile_bytes(n_used, limb_cuda._WAVE, limb_cuda._THREADS) + _static_shared(
            limb_mod.fn['limb_partial'])
        monkeypatch.setattr(limb_mod, 'smem_max', need)
        call()
        monkeypatch.setattr(limb_mod, 'smem_max', need - 1)
        with pytest.raises(limb_cuda.Unsupported, match='static arrays'):
            call()
    finally:
        kernel.close()


def test_the_limb_sums_do_not_depend_on_the_block_size(monkeypatch):
    """With Doppler shifts a block of the sums' kernels holds limb_cuda._SHIFT_THREADS rays. A row of the partial
    sums holds 128 rays whatever the block's size, so the sums of 540 rays keep their bits with blocks of 128, 256
    and 384 rays (5, 3 and 2 blocks, the last part empty), with clouds and the radius walk too."""
    rng = np.random.default_rng(11)
    nt = 90
    c = _limb_sample(rng, nt=nt)
    assert c['area2'].size == 540  # one area a ray
    pad = 2
    shift = (jnp.asarray(rng.integers(-pad, pad, c['idx'].shape), jnp.int32),
             jnp.asarray(rng.random(c['idx'].shape), jnp.float32), pad)
    clouds = (jnp.asarray(rng.uniform(0.0, 3e-3, (2, LIMB_CELLS)), jnp.float32),
              jnp.asarray(rng.integers(0, 5, (2, LIMB_CELLS)), jnp.int32),
              jnp.asarray(rng.uniform(0.5, 1.5, (5, NW)), jnp.float32))
    radius = (np.linspace(1.10e8, 1.00e8, nt), np.full(LIMB_NL, np.pi / LIMB_NL), 0.99e8, 0.99e8)
    cases = (dict(shift=shift), dict(shift=shift, clouds=clouds), dict(shift=shift, clouds=clouds, radius=radius))
    got = {}
    for threads in (128, 256, 384):
        monkeypatch.setattr(limb_cuda, '_SHIFT_THREADS', threads)
        got[threads] = [np.asarray(x) for kw in cases for x in np.atleast_2d(_limb_ffi(c, c['tav'], c['wts'], **kw))]
    for threads in (256, 384):
        for a, b in zip(got[threads], got[128]):
            assert _same(a, b), threads
    # The test can fail: the sums are finite, and they change with one ray's area.
    sums = got[128][0]
    assert np.all(np.isfinite(sums)) and np.ptp(sums) > 0
    less = _limb_ffi({**c, 'area2': c['area2'].at[-1, -1, -1, -1].set(0.0)}, c['tav'], c['wts'], shift=shift)
    assert not _same(less, sums)


@pytest.mark.parametrize('name', ROW_CASES)
def test_ffi_launches_are_sized_by_the_rows_a_call_uses(name, limb_case):
    """Checks sums_ffi and flux_ffi against the eager kernels on calls that use 4, 722 and all 900 rows of the
    table. The launcher reads the count back and sizes the shared memory for it: the least a block needs, a size
    that passes 48 KiB only with the kernels' static arrays, and the whole table. (The results cannot show an
    undersized launch: test_ffi_launch_sizes_are_the_eager_kernels checks the sizes asked for.)"""
    rng = np.random.default_rng(7)
    n_rows = limb_case['idx'].shape[0]
    it, ip, rows = _cycle(ROW_CASES[name], ROW_CELLS)
    assert rows == ROW_COUNTS[name]
    # Every cell is on a crossing with a weight, so every bracket counts.
    assert 4 * n_rows >= ROW_CELLS
    lc = {**limb_case,
          'prep': (jnp.asarray(it), jnp.asarray(rng.random(ROW_CELLS), jnp.float32), jnp.asarray(ip),
                   jnp.asarray(rng.random(ROW_CELLS), jnp.float32),
                   jnp.asarray(rng.uniform(-2.0, 0.0, ROW_CELLS), jnp.float32)),
          'tav': jnp.asarray(rng.uniform(300.0, 3000.0, ROW_CELLS), jnp.float32),
          'idx': jnp.asarray(np.arange(4 * n_rows).reshape(n_rows, 4) % ROW_CELLS, jnp.int32),
          'wts': jnp.asarray(rng.uniform(0.5, 1.5, (n_rows, 4)), jnp.float32)}
    kernel = limb_cuda.LimbKernel(lc['idx'], lc['wts'], lc['first'], lc['area2'], LIMB_NL, LIMB_NT,
                                  NT_NODES * NP_NODES, jax.devices()[0])
    try:
        want = kernel.sums(lc['tab'], lc['prep'], lc['tav'], lc['pref'], lc['x0'], NW)
        assert int(kernel.n_used.read(np.zeros(1, np.int32))[0]) == rows
    finally:
        kernel.close()
    assert np.all(want > 0)
    assert _same(_limb_ffi(lc, lc['tav'], lc['wts']), want)
    assert _same(jax.jit(lambda t, w: _limb_ffi(lc, t, w))(lc['tav'], lc['wts']), want)
    # The radius walk's kernels stage the same rows, with a hard surface (here of no depth) and without.
    radius = (np.linspace(1.10e8, 1.00e8, LIMB_NT), np.full(LIMB_NL, np.pi / LIMB_NL), 0.99e8, 0.99e8)
    surface = (jnp.zeros(n_rows, jnp.float32), jnp.full(n_rows, 1e3, jnp.float32), jnp.zeros(n_rows, bool))
    assert _same(_limb_ffi(lc, lc['tav'], lc['wts'], radius=radius)[0], want)
    with_surface = _limb_ffi(lc, lc['tav'], lc['wts'], surface=surface)
    assert _same(_limb_ffi(lc, lc['tav'], lc['wts'], radius=radius, surface=surface)[0], with_surface)

    cc = _column_sample(rng, n_col=-(-ROW_CELLS // (COL_NLAT * COL_NTAU)))
    shape = cc['ts'].shape
    it, ip, _ = _cycle(ROW_CASES[name], int(np.prod(shape)))
    cc['bracket'] = (jnp.asarray(it.reshape(shape)), jnp.asarray(ip.reshape(shape)), *cc['bracket'][2:])
    args = (cc['bracket'], cc['dl'], cc['ts'], cc['tab'], cc['weight'], cc['real'], cc['solid'])
    assert int(column_cuda._inputs(*args[:3], cc['tab'][2], cc['weight'], cc['real'], n_p=NP_NODES,
                                   n_nodes=NT_NODES * NP_NODES)[4]) == rows
    want = column_cuda.start(*args).result()
    assert np.all(want > 0)
    assert _same(_column_ffi(cc, cc['dl'], cc['ts']), want)
    got = jax.jit(lambda d, t: _column_ffi(cc, d, t))(cc['dl'], cc['ts'])
    np.testing.assert_allclose(got, want, rtol=JIT_FLUX_RTOL, atol=0.0)


def test_ffi_launch_sizes_are_the_eager_kernels(limb_case, column_case, monkeypatch):
    """Checks what sums_ffi and flux_ffi ask the launcher for: with their bytes per row and least bytes, a launch
    of n rows gets _cuda.tile_bytes(n), the eager kernels' size, for every n up to the budget, and the budget's
    size above it (where the kernels write NaN and stage nothing)."""
    asked = []
    launch = column_cuda._ffi.launch

    def spy(kernel, *args, shared_count=None, **kwargs):
        if shared_count is not None:
            asked.append((kwargs['shared_bytes'], *shared_count[1:]))
        return launch(kernel, *args, shared_count=shared_count, **kwargs)

    monkeypatch.setattr(column_cuda._ffi, 'launch', spy)
    lc, cc = limb_case, column_case
    budget = 400
    _limb_ffi(lc, lc['tav'], lc['wts'], max_table_rows=budget)
    _column_ffi(cc, cc['dl'], cc['ts'], max_table_rows=budget)
    assert len(asked) == 2
    for (cap, per_row, least), lib in zip(asked, (limb_cuda, column_cuda)):
        size = lambda n: _cuda.tile_bytes(n, lib._WAVE, lib._THREADS)
        assert cap == size(budget)
        assert all(min(max(n * per_row, least), cap) == size(min(n, budget)) for n in range(2 * budget))


def test_column_workspaces_do_not_accumulate(column_case):
    """Checks that the idle workspace is one per device: a larger launch replaces it (freeing the old buffers),
    a smaller one reuses it, and a Pending dropped without result() gives its workspace back."""
    c = column_case
    ordinal = jax.devices()[0].local_hardware_id
    # Start with no idle workspace: one left by an earlier test (a larger
    # launch in test_column_cuda.py) would hold both sizes below.
    leftover = column_cuda._IDLE.pop(ordinal, None)
    if leftover is not None:
        leftover.free()

    def run(ncol, take_result=True):
        x = _column_sample(np.random.default_rng(ncol), c['tab'], n_col=ncol)
        pending = column_cuda.start(x['bracket'], x['dl'], x['ts'], x['tab'], x['weight'], x['real'], x['solid'])
        return pending.result() if take_result else pending

    run(5)
    small = column_cuda._IDLE[ordinal]
    run(600)
    large = column_cuda._IDLE[ordinal]
    assert large is not small and small.partial.ptr == 0 and small.total.ptr == 0
    assert large.partial.nbytes > small.partial.nbytes
    run(5)
    assert column_cuda._IDLE[ordinal] is large
    run(300, take_result=False)  # dropped: the finalizer waits for the kernels, then returns the workspace
    gc.collect()
    assert column_cuda._IDLE[ordinal] is large


def test_column_entry_points_refuse_wavelengths_that_do_not_match_the_table(column_case):
    """Checks that a wavelength array shorter than the opacity table's last axis is refused (the kernels read
    the scale and x0 of every opacity wavelength)."""
    c = column_case
    short = (*c['tab'][:2], c['tab'][2][:-3], c['tab'][3])
    with pytest.raises(ValueError, match='wavelengths'):
        _column_ffi({**c, 'tab': short}, c['dl'], c['ts'])
    with pytest.raises(ValueError, match='wavelengths'):
        column_cuda.start(c['bracket'], c['dl'], c['ts'], short, c['weight'], c['real'], c['solid'])
