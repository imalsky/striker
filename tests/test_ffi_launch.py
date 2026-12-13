"""CUDA kernels as XLA custom calls (rt/_ffi.py).

A trivial kernel launched eagerly, under jit, under vmap (batched and shared
operands, nested vmap, lax.map over vmap) and between jnp operations equals a
jnp reference. These tests skip without a GPU. The build, cache and error
tests need only g++ and run on the CPU backend too.
"""
import pathlib
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from striker.rt import _cuda, _ffi

KERNELS = pathlib.Path(__file__).parent / 'data' / 'ffi_test_kernels.cu'
NAMES = ('axpy', 'double_and_shift', 'accumulate')
N = 1000
BLOCK = 256
BATCH = 5
# float32 sums in another order (atomics) differ by a few ulp.
RTOL = 1e-5

on_gpu = pytest.mark.skipif(
    jax.default_backend() != 'gpu' or not _cuda.nvrtc_available(),
    reason='the FFI launcher runs CUDA kernels on a GPU')
needs_gxx = pytest.mark.skipif(shutil.which('g++') is None,
                               reason='the FFI launcher builds with g++')


@pytest.fixture(scope='module', name='kernels')
def _kernels():
    """The test kernels' CUfunctions on JAX's device."""
    device = jax.devices()[0]
    jnp.zeros(1).block_until_ready()  # JAX's context exists before ours
    return _cuda.module(KERNELS, NAMES, device.local_hardware_id).fn


def _axpy(kernels, a, w, b):
    return _ffi.launch(kernels['axpy'], (-(-a.shape[-1] // BLOCK),), (BLOCK,),
                       (a, w, b), (jax.ShapeDtypeStruct(a.shape, a.dtype),),
                       scalars=(a.shape[-1],))[0]


def _inputs():
    rng = np.random.default_rng(0)
    draw = lambda *shape: jnp.asarray(rng.normal(size=shape), jnp.float32)
    return draw(BATCH, N), draw(BATCH, 1), draw(BATCH, N)


def _same(got, want):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=RTOL,
                               atol=1e-6)


@on_gpu
def test_eager_and_jit(kernels):
    a, w, b = (x[0] for x in _inputs())
    want = a * w[0] + b
    _same(_axpy(kernels, a, w, b), want)
    _same(jax.jit(lambda *x: _axpy(kernels, *x))(a, w, b), want)


@on_gpu
def test_vmap_batched_and_shared(kernels):
    a, w, b = _inputs()
    f = lambda *x: _axpy(kernels, *x)
    # w shared by every element.
    got = jax.jit(jax.vmap(f, in_axes=(0, None, 0)))(a, w[0], b)
    _same(got, a * w[0, 0] + b)
    # Only w batched; a and b shared.
    got = jax.jit(jax.vmap(f, in_axes=(None, 0, None)))(a[0], w, b[0])
    _same(got, a[0] * w + b[0])
    # Without jit.
    _same(jax.vmap(f, in_axes=(0, None, 0))(a, w[0], b), a * w[0, 0] + b)


@on_gpu
def test_lax_map_over_vmap(kernels):
    a, w, b = _inputs()
    a, b = a[:4].reshape(2, 2, N), b[:4].reshape(2, 2, N)
    f = lambda *x: _axpy(kernels, *x)

    def run(a, b, w):
        inner = lambda ab: jax.vmap(f, in_axes=(0, None, 0))(ab[0], w, ab[1])
        return jax.lax.map(inner, (a, b))

    _same(jax.jit(run)(a, b, w[0]), a * w[0, 0] + b)


@on_gpu
def test_nested_vmap(kernels):
    a, w, b = _inputs()
    a3 = jnp.stack([a[:3], a[2:5]])  # (2, 3, N)
    f = lambda *x: _axpy(kernels, *x)
    both = jax.vmap(jax.vmap(f, in_axes=(0, None, 0)), in_axes=(0, 0, None))
    run = jax.jit(both)
    want = a3 * w[:2, 0][:, None, None] + b[:3][None]
    _same(run(a3, w[:2], b[:3]), want)


@on_gpu
def test_between_jnp_operations(kernels):
    a, w, b = _inputs()

    def pipeline(a, w, b):
        x = jnp.cumsum(a) * 0.001 + jnp.sin(b)
        y = _axpy(kernels, x, w * 2.0, b)
        return jnp.tanh(y).sum() + y[:7].sum()

    def reference(a, w, b):
        y = (jnp.cumsum(a) * 0.001 + jnp.sin(b)) * (w[0] * 2.0) + b
        return jnp.tanh(y).sum() + y[:7].sum()

    _same(jax.jit(pipeline)(a[0], w[0], b[0]), reference(a[0], w[0], b[0]))
    got = jax.jit(jax.vmap(pipeline, in_axes=(0, None, 0)))(a, w[0], b)
    _same(got, jax.vmap(reference, in_axes=(0, None, 0))(a, w[0], b))


@on_gpu
def test_two_results_and_zeroed_outputs(kernels):
    a = _inputs()[0]
    n = 64
    a = a[:, :n]
    two = jax.ShapeDtypeStruct((n,), jnp.float32)

    def split(x):
        return _ffi.launch(kernels['double_and_shift'], (1,), (n,), (x,),
                           (two, two))

    twice, shifted = jax.jit(jax.vmap(split))(a)
    _same(twice, 2 * a)
    _same(shifted, a + 1)

    def total(x):  # the pointers arrive as a struct by value
        return _ffi.launch(kernels['accumulate'], (1,), (n,), (x,),
                           (jax.ShapeDtypeStruct((1,), jnp.float32),),
                           scalars=(n, 3), zero_outputs=True)[0]

    _same(jax.jit(jax.vmap(total))(a), 3 * a.sum(-1, keepdims=True))
    _same(jax.jit(total)(a[0]), 3 * a[0].sum(keepdims=True))


def _raw_call(spec, operands, **attrs):
    """A call of the registered handler with attributes as given."""
    return jax.ffi.ffi_call(_ffi.TARGET, spec)(*operands, **attrs)


@on_gpu
def test_handler_rejects_bad_attributes(kernels):
    """The handler's own checks give clear errors through XLA."""
    _ffi._ensure_registered()  # pylint: disable=protected-access
    a, w, b = (x[0] for x in _inputs())
    spec = jax.ShapeDtypeStruct((N,), jnp.float32)
    attrs = dict(function=int(kernels['axpy'].value),
                 ranks='1,1,1,1',
                 gx=-(-N // BLOCK),
                 bx=BLOCK,
                 scalars=str(N))
    _same(_raw_call(spec, (a, w, b), **attrs), a * w[0] + b)
    bad = {
        'ranks has 2 entries for 4 buffers': {'ranks': '1,1'},
        'rank -1 is negative': {'ranks': '1,-1,1,1'},
        'scalars is not comma-separated integers': {'scalars': '12x'},
        'gx is 0, outside': {'gx': 0},
        'smem is -1, outside': {'smem': -1},
    }
    for message, change in bad.items():
        with pytest.raises(jax.errors.JaxRuntimeError, match=message):
            _raw_call(spec, (a, w, b), **{**attrs, **change}
                      ).block_until_ready()
    del attrs['function']
    with pytest.raises(jax.errors.JaxRuntimeError,
                       match='attributes function and ranks'):
        _raw_call(spec, (a, w, b), **attrs).block_until_ready()


@on_gpu
def test_launch_rejects_bad_arguments(kernels):
    spec = (jax.ShapeDtypeStruct((N,), jnp.float32),)
    x = jnp.ones(N, jnp.float32)
    fn = kernels['axpy']
    with pytest.raises(ValueError, match='grid must be 1 to 3 integers'):
        _ffi.launch(fn, (0,), (BLOCK,), (x,), spec)
    with pytest.raises(ValueError, match='block must be 1 to 3 integers'):
        _ffi.launch(fn, (1,), (1, 2, 3, 4), (x,), spec)
    with pytest.raises(ValueError, match='kernel must be a CUfunction'):
        _ffi.launch(None, (1,), (BLOCK,), (x,), spec)
    with pytest.raises(ValueError, match='at least one result'):
        _ffi.launch(fn, (1,), (BLOCK,), (x,), ())
    with pytest.raises(ValueError, match='does not fit an int32'):
        _ffi.launch(fn, (1,), (BLOCK,), (x,), spec, scalars=(2**31,))


@needs_gxx
def test_build_is_cached_and_keyed(tmp_path, monkeypatch):
    # pylint: disable=protected-access
    monkeypatch.setenv(_ffi._CACHE_ENV, str(tmp_path))
    built = _ffi._build_library()
    assert built.parent == tmp_path and built.suffix == '.so'
    assert [p.name for p in tmp_path.iterdir()] == [built.name]
    stamp = built.stat().st_mtime_ns
    assert _ffi._build_library() == built
    assert built.stat().st_mtime_ns == stamp
    monkeypatch.setattr(jax, '__version__', '0.0.0')
    other = _ffi._build_library()
    assert other != built


@needs_gxx
def test_a_library_cut_short_is_refused(tmp_path, monkeypatch):
    """A cached library cut short (a partial copy, a full disk) raises
    FFIError before it is loaded: loading it killed the process (SIGBUS)."""
    # pylint: disable=protected-access
    monkeypatch.setenv(_ffi._CACHE_ENV, str(tmp_path))
    built = _ffi._build_library()
    _ffi._check_complete(built)
    data = built.read_bytes()
    built.write_bytes(data[:len(data) // 2])
    with pytest.raises(_ffi.FFIError, match='cut short'):
        _ffi._check_complete(built)


def test_missing_compiler_error(monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda _: None)
    with pytest.raises(_ffi.FFIError, match='g\\+\\+ is not on PATH'):
        _ffi._build_library()  # pylint: disable=protected-access


@pytest.mark.skipif(jax.default_backend() == 'gpu', reason='needs no GPU')
def test_no_gpu_error():
    with pytest.raises(_ffi.FFIError, match='need a CUDA GPU backend'):
        _ffi.launch(1, (1,), (1,), (jnp.ones(1),),
                    (jax.ShapeDtypeStruct((1,), jnp.float32),))


@on_gpu
def test_registration_finds_a_gpu_that_is_not_the_first_device(monkeypatch):
    """Checks that the handler registers when jax.devices() lists the CPU
    first (JAX_PLATFORMS=cpu,cuda)."""
    # pylint: disable=protected-access
    devices = jax.devices
    monkeypatch.setattr(
        jax, 'devices',
        lambda backend=None: devices('cpu' if backend is None else backend))
    # Put back after the registration below.
    for name in ('_registered', '_session', '_library'):
        monkeypatch.setattr(_ffi, name, getattr(_ffi, name))
    monkeypatch.setattr(_ffi, '_registered', False)
    _ffi._ensure_registered()
    assert _ffi._registered
