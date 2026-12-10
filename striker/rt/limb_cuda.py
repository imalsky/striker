"""The clear-sky limb emission sums as CUDA kernels (kernels/limb_emission.cu).

Transit3D.limb_emission's path on a GPU for float32, the log blend and no
clouds, deck or Doppler. NVRTC compiles the kernels at first use; the CUDA
driver launches them in JAX's context, on JAX's device arrays.
"""
import contextlib
import ctypes
import functools
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ['supported', 'LimbKernel', 'Unsupported', 'release']

_SOURCE = pathlib.Path(__file__).parent / 'kernels' / 'limb_emission.cu'
# The kernel file's kWidth, kSlots and kWave.
_WIDTH = 4
_SLOTS = 16
_WAVE = 16
# Rays per block of limb_partial.
_THREADS = 128
_STENCIL_THREADS = 256
_REDUCE_THREADS = 256
_WARP = 32
_NVRTC_LIBRARY = 'libnvrtc.so.12'  # inside the nvidia-cuda-nvrtc wheel
# Which operations fuse sets the result's bits: the default, stated.
_NVRTC_OPTIONS = (b'-std=c++17', b'--fmad=true')
_ATTR_MAX_DYNAMIC_SHARED = 8  # CUfunction_attribute
_ATTR_CC_MAJOR, _ATTR_CC_MINOR = 75, 76  # CUdevice_attribute
_ATTR_MAX_SHARED_OPTIN = 97  # CUdevice_attribute
# Dynamic shared memory a launch may use without opting in, bytes.
_BYTES_FREE_SHARED = 48 * 1024
_INT32_MAX = 2**31 - 1  # the kernels index with int
# Relative excess of a crossing's float32 weighted mean T over the largest of
# its cells' (a few roundings).
_T_MEAN_ROUNDING = 1e-6
_T_FLOOR = 1.0  # K, the kernel file's kTempFloor


class Unsupported(RuntimeError):
    """A case the kernels cannot do: the XLA path does it instead."""


def supported(model, clouds, deck, return_rays):
    """Whether LimbKernel runs for this limb_emission call: on a GPU, a
    model without Doppler, the log blend, float32, no clouds, deck or
    returned rays, and the NVRTC wheel importable."""
    if (jax.default_backend() != 'gpu' or clouds is not None or
            deck is not None or return_rays or model.doppler or
            model.kappa_blend == 'linear' or
            np.dtype(model.dtype) != np.float32):
        return False
    try:
        import nvidia.cuda_nvrtc  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return False
    return True


@functools.cache
def _driver():
    """The CUDA driver library (ctypes), loaded once."""
    cu = ctypes.CDLL('libcuda.so.1')
    vp, ui, i32, u64 = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                        ctypes.c_uint64)
    cu.cuLaunchKernel.argtypes = [vp] + [ui] * 7 + [
        vp, ctypes.POINTER(vp), vp
    ]
    cu.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
    cu.cuFuncSetAttribute.argtypes = [vp, i32, i32]
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(u64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [u64]
    cu.cuMemcpyHtoD_v2.argtypes = [u64, vp, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [vp, u64, ctypes.c_size_t]
    cu.cuMemsetD32_v2.argtypes = [u64, ui, ctypes.c_size_t]
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(i32), i32]
    cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(i32), i32, i32]
    cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(vp), i32]
    cu.cuCtxSetCurrent.argtypes = [vp]
    cu.cuGetErrorString.argtypes = [i32, ctypes.POINTER(ctypes.c_char_p)]
    _check(cu.cuInit(0), 'cuInit', cu)
    return cu


def _check(result, what, cu=None):
    """Raises RuntimeError with the driver's message unless result is 0."""
    if result != 0:
        msg = ctypes.c_char_p()
        (cu or _driver()).cuGetErrorString(result, ctypes.byref(msg))
        raise RuntimeError(f'CUDA driver, {what}: error {result} '
                           f'({(msg.value or b"").decode()})')


@functools.cache
def _primary_context(ordinal):
    """The device's primary context, the one JAX uses (retained once)."""
    cu, dev, ctx = _driver(), ctypes.c_int(), ctypes.c_void_p()
    _check(cu.cuDeviceGet(ctypes.byref(dev), ordinal), f'device {ordinal}')
    _check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value),
           'primary context')
    return dev.value, ctx


def _bind(ordinal):
    """Makes the device's primary context current on this thread; returns
    the CUdevice."""
    dev, ctx = _primary_context(ordinal)
    _check(_driver().cuCtxSetCurrent(ctx), 'setting the context')
    return dev


@functools.cache
def _cubin(arch):
    """kernels/limb_emission.cu compiled for sm_<arch> with NVRTC."""
    import nvidia.cuda_nvrtc  # pylint: disable=import-outside-toplevel
    lib = pathlib.Path(next(iter(
        nvidia.cuda_nvrtc.__path__))) / 'lib' / _NVRTC_LIBRARY
    nv = ctypes.CDLL(str(lib))
    nv.nvrtcGetErrorString.restype = ctypes.c_char_p
    prog = ctypes.c_void_p()
    if nv.nvrtcCreateProgram(ctypes.byref(prog),
                             _SOURCE.read_text().encode(),
                             _SOURCE.name.encode(), 0, None, None):
        raise RuntimeError(f'NVRTC could not create a program of {_SOURCE}')
    try:
        opts = (f'-arch=sm_{arch}'.encode(),) + _NVRTC_OPTIONS
        res = nv.nvrtcCompileProgram(prog, len(opts),
                                     (ctypes.c_char_p * len(opts))(*opts))
        size = ctypes.c_size_t()
        nv.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(prog, log)
        if res:
            raise RuntimeError(
                f'NVRTC: {nv.nvrtcGetErrorString(res).decode()}\n'
                f'{log.value.decode()}')
        nv.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        nv.nvrtcGetCUBIN(prog, cubin)
    finally:
        nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return cubin.raw


@functools.cache
def _functions(ordinal):
    """The kernels, loaded once per device (a module is a few hundred KB)."""
    cu, dev = _driver(), _bind(ordinal)
    cc = [ctypes.c_int(), ctypes.c_int()]
    for v, attr in zip(cc, (_ATTR_CC_MAJOR, _ATTR_CC_MINOR)):
        _check(cu.cuDeviceGetAttribute(ctypes.byref(v), attr, dev),
               'compute capability')
    smem_max = ctypes.c_int()
    _check(
        cu.cuDeviceGetAttribute(ctypes.byref(smem_max), _ATTR_MAX_SHARED_OPTIN,
                                dev), 'shared memory per block')
    module = ctypes.c_void_p()
    _check(
        cu.cuModuleLoadData(ctypes.byref(module),
                            _cubin(f'{cc[0].value}{cc[1].value}')),
        'loading the limb kernels')
    out = {}
    for name in ('limb_stencils', 'limb_compact', 'limb_pack', 'limb_partial',
                 'limb_reduce'):
        fn = ctypes.c_void_p()
        _check(cu.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()),
               name)
        out[name] = fn
    return out, smem_max.value


class _Buffer:
    """A device allocation (cuMemAlloc), freed by free()."""

    def __init__(self, nbytes):
        self.nbytes = int(max(nbytes, 4))
        ptr = ctypes.c_uint64()
        _check(_driver().cuMemAlloc_v2(ctypes.byref(ptr), self.nbytes),
               f'allocating {self.nbytes} bytes')
        self.ptr = ptr.value

    @classmethod
    def of(cls, array):
        """A device copy of a host array."""
        array = np.ascontiguousarray(array)
        buf = cls(array.nbytes)
        _check(
            _driver().cuMemcpyHtoD_v2(buf.ptr, array.ctypes.data,
                                      array.nbytes), 'copy to the device')
        return buf

    def free(self):
        if self.ptr:
            _check(_driver().cuMemFree_v2(self.ptr), 'free')
            self.ptr = 0


def _pointers(n):
    """A ctypes struct of n device pointers: a kernel's struct argument."""
    return type(f'_Pointers{n}', (ctypes.Structure,),
                {'_fields_': [(f'p{i}', ctypes.c_uint64) for i in range(n)]})


_Layout, _Stencils, _Cells = _pointers(3), _pointers(5), _pointers(6)


def _ptr(x):
    """A device pointer argument: a _Buffer or a ready JAX array."""
    if isinstance(x, _Buffer):
        return ctypes.c_uint64(x.ptr)
    return ctypes.c_uint64(x.unsafe_buffer_pointer())


@jax.jit
def _cell_arrays(prep, tav):
    """TableOpacity.prepare's brackets and the pairs' T, flat, in the
    kernels' dtypes: (m, q) int32, (w_temp, w_pres, shift, temp) float32."""
    m, wt, q, wp, shift = prep
    return (m.reshape(-1).astype(jnp.int32), q.reshape(-1).astype(jnp.int32),
            *(x.reshape(-1).astype(jnp.float32)
              for x in (wt, wp, shift, tav)))


class LimbKernel:
    """One phase's limb sums on one GPU, for one Transit3D.

    Holds the crossings' layout on the device in the kernels' order (built
    once) and the per-call buffers; close() frees them.

    Args:
        idx: (n_rows, 4) the layout's crossing cells (Transit3D arrs).
        wts: (n_rows, 4) their weights [m].
        first: (nf, nt + 1) bool, which crossings are a folded row's first
            ray's (Transit3D._limb_geometry).
        area2: (nlat, 2 [limb], nf, 2) each pair's two rays' areas /
            r_star^2.
        nl, nt: Latitudes and levels of the model.
        n_nodes: Table rows (temperatures x pressures).
        device: The jax.Device the inputs of sums() live on.
    """

    def __init__(self, idx, wts, first, area2, nl, nt, n_nodes, device):
        nf, p = -(-nt // 2), nt + 1
        n_pairs = nl * 2 * nf
        self.n_rays = 2 * n_pairs
        self.n_nodes = int(n_nodes)
        self.device = device
        idx, wts = np.asarray(idx), np.asarray(wts, np.float32)
        n_rows = n_pairs * 2 * p
        if (idx.ndim != 2 or idx.shape[0] != n_rows or
                wts.shape != idx.shape or idx.shape[1] > _WIDTH):
            raise ValueError(f'idx {idx.shape} and wts {wts.shape} must be '
                             f'({n_rows}, <= {_WIDTH}) for nl {nl} and nt {nt}')
        # Fewer cells per crossing (no latitude drift): zero-weight padding.
        pad = ((0, 0), (0, _WIDTH - idx.shape[1]))
        idx, wts = np.pad(idx, pad), np.pad(wts, pad)
        # Each pair's crossings: the near side top-down, then the far side
        # back up; the layout's rows are (nl, limb, nf, side, p), the near
        # side of limb 0 (east) being side 0. A pair's first ray (a) takes
        # the crossings that first marks, the other (b) the rest.
        lay = np.arange(n_rows).reshape(nl, 2, nf, 2, p)
        limb = np.arange(2)[None, :, None]
        ll, ff = np.arange(nl)[:, None, None], np.arange(nf)[None, None, :]
        near = lay[ll, limb, ff, limb].reshape(n_pairs, p)
        far = lay[ll, limb, ff, 1 - limb].reshape(n_pairs, p)[:, ::-1]
        crossings = np.concatenate([near, far], 1)  # (pairs, 2 p)
        first = np.asarray(first, bool)
        on_a = np.concatenate([first, first[:, ::-1]], 1)  # (nf, 2 p)
        # Lanes take the rays f-major, then by ray (a or b): a warp's lanes
        # then share their crossings' places, and see similar optical depths
        # (so skip together).
        n_l2 = nl * 2
        ray_f, ray_side, ray_l2 = (a.reshape(-1) for a in np.meshgrid(
            np.arange(nf), np.arange(2), np.arange(n_l2), indexing='ij'))
        mine = on_a[ray_f] == (ray_side == 0)[:, None]  # (rays, 2 p)
        steps = mine.sum(1)
        n_steps = int(steps.max())
        # (rays, n_steps) layout rows, padded with an empty crossing.
        rank = np.cumsum(mine, 1) - 1
        order = np.full((self.n_rays, n_steps), n_rows)
        ray_of, col = np.nonzero(mine)
        order[ray_of, rank[ray_of, col]] = crossings[ray_l2 * nf + ray_f][ray_of, col]
        idx = np.concatenate([idx, np.zeros((1, _WIDTH), idx.dtype)])
        wts = np.concatenate([wts, np.zeros((1, _WIDTH), np.float32)])
        order = order.T  # (steps, rays)
        n_x = order.size
        if n_x * _SLOTS > _INT32_MAX:
            raise Unsupported(f'{n_x} limb crossings: too many for the '
                              'kernels\' int indices')
        self.n_x = n_x
        wsum = wts.sum(-1)
        pos = wsum > 0
        # Normalized as _limb_kernel normalizes them (float32).
        what = np.where(pos[:, None],
                        wts / np.where(pos, wsum, np.float32(1.0))[:, None],
                        np.float32(0.0)).astype(np.float32)
        area = np.asarray(area2, np.float64).reshape(n_pairs, 2)[
            ray_l2 * nf + ray_f, ray_side]
        self.blocks = -(-self.n_rays // _THREADS)
        self._fn, self._smem_max = _functions(device.local_hardware_id)
        _bind(device.local_hardware_id)
        self._bufs = []
        self._nw = None
        try:
            keep = self._keep
            self.layout = _Layout(*(_ptr(keep(_Buffer.of(a))) for a in (
                idx[order].astype(np.int32), what[order], wsum[order])))
            self.steps = keep(_Buffer.of(steps.astype(np.int32)))
            self.area = keep(_Buffer.of(area))
            self.stencils = _Stencils(*(_ptr(keep(_Buffer(n_x * 4 * k)))
                                        for k in (1, _SLOTS, _SLOTS, 1, 1)))
            self.used, self.remap, self.list = (keep(
                _Buffer(self.n_nodes * 4)) for _ in range(3))
            self.n_used = keep(_Buffer(4))
            self.heads = keep(_Buffer(n_x * 16))
            self.slots = keep(_Buffer(n_x * _SLOTS * 8))
        except Exception:
            self.close()
            raise

    def _keep(self, buf):
        self._bufs.append(buf)
        return buf

    def close(self):
        """Frees the device buffers."""
        if getattr(self, '_bufs', None):
            _bind(self.device.local_hardware_id)
        while getattr(self, '_bufs', None):
            self._bufs.pop().free()

    def _launch(self, name, grid, block, smem, args):
        argv = (ctypes.c_void_p * len(args))(
            *[ctypes.addressof(a) for a in args])
        _check(
            _driver().cuLaunchKernel(self._fn[name], grid[0], grid[1], 1,
                                     block, 1, 1, smem, None, argv, None),
            f'launching {name}')

    def _sums_buffers(self, nw):
        """The partial and total sums' buffers for nw wavelengths."""
        if self._nw != nw:
            for buf in (getattr(self, 'partial', None),
                        getattr(self, 'total', None),
                        getattr(self, 'b_max', None)):
                if buf is not None:
                    self._bufs.remove(buf)
                    buf.free()
            self.partial = self._keep(_Buffer(self.blocks * nw * 8))
            self.total = self._keep(_Buffer(nw * 8))
            self.b_max = self._keep(_Buffer(nw * 4))
            self._nw = nw

    def sums(self, tab, prep, tav, pref, x0, nw):
        """The limb sums at every wavelength.

        Args:
            tab: (nT, nP, nw_pad) float32 log10 kappa table on the device
                (the model's padded copy; no padding without Doppler).
            prep: TableOpacity.prepare of the pairs (Transit3D.prepare's
                pre['kw']['prep']).
            tav: (nlat, A) the pairs' temperatures [K].
            pref: (nw,) float32 2 h nu^3 / c^2.
            x0: (nw,) float32 h nu / k [K].
            nw: Number of wavelengths.

        Returns:
            (nw,) float64 sum over the limb rays of I * (projected area) /
            r_star^2 [W m^-2 Hz^-1 sr^-1].
        """
        cells = _cell_arrays(prep, tav)
        tab = jnp.asarray(tab)
        n_t, n_p, nw_pad = tab.shape
        if n_t * n_p != self.n_nodes or nw_pad < nw:
            raise ValueError(f'the table {tab.shape} does not fit the kernel '
                             f'({self.n_nodes} rows, {nw} wavelengths)')
        for name, x in (('tab', tab), ('pref', pref), ('x0', x0)):
            if x.dtype != jnp.float32 or x.devices() != {self.device}:
                raise ValueError(f'{name} must be float32 on {self.device}; '
                                 f'it is {x.dtype} on {x.devices()}')
        jax.block_until_ready((cells, tab, pref, x0))
        # B at the call's largest T bounds every crossing's B (B grows with
        # T, and the crossings' T are means of the pairs'; the margin covers
        # their rounding): the kernels' skip needs it, and needs it finite.
        t_max = max(float(jnp.max(cells[5])) * (1.0 + _T_MEAN_ROUNDING),
                    _T_FLOOR)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            b_max = np.asarray(pref) / np.expm1(
                np.asarray(x0) * np.float32(1.0 / t_max))
        if not np.all(np.isfinite(b_max)):
            raise Unsupported(f'B(T) is not finite at T = {t_max:.3g} K at '
                              'some wavelength')
        # (Floored: the bound must also hold where B is subnormal or 0, as
        # rounded in the kernels.)
        b_max = np.maximum(b_max, np.finfo(np.float32).tiny)
        cu = _driver()
        _bind(self.device.local_hardware_id)
        n_x = self.n_x
        i32 = ctypes.c_int
        _check(cu.cuMemsetD32_v2(self.used.ptr, 0, self.n_nodes), 'memset')
        self._launch('limb_stencils', (-(-n_x // _STENCIL_THREADS), 1),
                     _STENCIL_THREADS, 0, [
                         self.layout,
                         _Cells(*(_ptr(c) for c in cells)), self.stencils,
                         _ptr(self.used),
                         i32(n_x),
                         i32(self.n_rays),
                         i32(n_p)
                     ])
        self._launch('limb_compact', (1, 1), 1, 0, [
            _ptr(self.used),
            _ptr(self.remap),
            _ptr(self.list),
            _ptr(self.n_used),
            i32(self.n_nodes)
        ])
        self._launch('limb_pack', (-(-n_x // _STENCIL_THREADS), 1),
                     _STENCIL_THREADS, 0, [
                         self.stencils,
                         _ptr(self.remap),
                         _ptr(self.heads),
                         _ptr(self.slots),
                         i32(n_x),
                         i32(self.n_rays)
                     ])
        n_used = np.zeros(1, np.int32)
        _check(cu.cuMemcpyDtoH_v2(n_used.ctypes.data, self.n_used.ptr, 4),
               'copy from the device')
        n_used = int(n_used[0])
        smem = max(n_used * (_WAVE + 1) * 4,
                   _THREADS // _WARP * _WAVE * 8)
        if smem > self._smem_max:
            raise Unsupported(
                f'the limb uses {n_used} table rows: {smem} bytes of shared '
                f'memory, over the {self._smem_max} a block has')
        if smem > _BYTES_FREE_SHARED:
            _check(
                cu.cuFuncSetAttribute(self._fn['limb_partial'],
                                      _ATTR_MAX_DYNAMIC_SHARED, smem),
                f'{smem} bytes of shared memory')
        self._sums_buffers(nw)
        b_max = np.ascontiguousarray(b_max, np.float32)
        _check(
            cu.cuMemcpyHtoD_v2(self.b_max.ptr, b_max.ctypes.data,
                               b_max.nbytes), 'copy to the device')
        self._launch('limb_partial', (-(-nw // _WAVE), self.blocks), _THREADS,
                     smem, [
                         _ptr(tab),
                         _ptr(self.list),
                         _ptr(self.heads),
                         _ptr(self.slots),
                         _ptr(self.steps),
                         _ptr(self.area),
                         _ptr(pref),
                         _ptr(x0),
                         _ptr(self.b_max),
                         _ptr(self.partial),
                         i32(n_used),
                         i32(self.n_rays),
                         i32(nw),
                         i32(nw_pad)
                     ])
        self._launch('limb_reduce', (-(-nw // _REDUCE_THREADS), 1),
                     _REDUCE_THREADS, 0, [
                         _ptr(self.partial),
                         _ptr(self.total),
                         i32(self.blocks),
                         i32(nw)
                     ])
        out = np.empty(nw, np.float64)
        # Synchronous: waits for the kernels on the legacy default stream.
        _check(cu.cuMemcpyDtoH_v2(out.ctypes.data, self.total.ptr, out.nbytes),
               'copy from the device')
        return out


def release(kernels):
    """Closes LimbKernels, ignoring errors: it also runs from finalizers,
    possibly at exit after the CUDA context is gone."""
    for k in kernels:
        with contextlib.suppress(Exception):
            k.close()
