"""CUDA kernel files run in JAX's context, through the CUDA driver and NVRTC.

NVRTC compiles a file of striker/rt/kernels at first use; the driver loads it
into the device's primary context (the one JAX uses) and launches its kernels
on JAX's device arrays or on Buffers. Kernels and copies run on a stream of
their own that does not wait for JAX's work (nor JAX's for it), so JAX
inputs must be ready before a launch and kept alive until it finishes.
"""
import ctypes
import functools
import pathlib
import threading

import jax
import numpy as np

KERNELS = pathlib.Path(__file__).parent / 'kernels'
# Shared memory (static and dynamic together) a launch may use without
# opting in, bytes.
BYTES_FREE_SHARED = 48 * 1024
_NVRTC_LIBRARY = 'libnvrtc.so.12'  # inside the nvidia-cuda-nvrtc wheel
# Which operations fuse sets the result's bits: the default, stated.
_NVRTC_OPTIONS = (b'-std=c++17', b'--fmad=true')
_ATTR_STATIC_SHARED = 1  # CUfunction_attribute SHARED_SIZE_BYTES
_ATTR_MAX_DYNAMIC_SHARED = 8  # CUfunction_attribute
_ATTR_CC_MAJOR, _ATTR_CC_MINOR = 75, 76  # CUdevice_attribute
_ATTR_MAX_SHARED_OPTIN = 97  # CUdevice_attribute
_STREAM_NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING
_STREAM_LOCK = threading.Lock()
_WARP = 32  # threads per warp


def nvrtc_available():
    """Whether the NVRTC wheel imports."""
    try:
        # pylint: disable-next=import-outside-toplevel,unused-import
        import nvidia.cuda_nvrtc  # noqa: F401
    except ImportError:
        return False
    return True


def default_device():
    """The device JAX places new arrays and jit programs on: the one set
    by jax.default_device, else the first."""
    chosen = jax.config.jax_default_device
    if chosen is None:
        return jax.devices()[0]
    if isinstance(chosen, str):  # a platform name
        return jax.devices(chosen)[0]
    return chosen


def device_of(*arrays):
    """The one device the arrays live on, or None if they are on several.

    Tracers and host arrays do not name a device: a jit program runs on the
    default device, which stands for them (and for no arrays at all).
    jax.default_backend() is no substitute: it ignores jax.default_device,
    so on a GPU machine it says 'gpu' for arrays that live on the CPU.
    """
    devices = set()
    for x in arrays:
        if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer):
            devices |= x.devices()
    if not devices:
        devices = {default_device()}
    return next(iter(devices)) if len(devices) == 1 else None


def on_gpu(*arrays):
    """Whether the arrays all live on one GPU (see device_of)."""
    device = device_of(*arrays)
    return device is not None and device.platform == 'gpu'


def tile_bytes(n_rows, wave, threads, pad=0):
    """Dynamic shared memory of a kernel that stages n_rows table rows for
    wave wavelengths, with pad more on each side for Doppler shifts, and
    then reuses them for its block's float64 sums, bytes."""
    return max(n_rows * tile_row_bytes(wave, pad),
               threads // _WARP * wave * 8)


def tile_row_bytes(wave, pad=0):
    """Shared memory of one staged table row of tile_bytes, bytes: its
    stride is odd, wave + 2 pad + 1 floats, against bank conflicts."""
    return (wave + 2 * pad + 1) * 4


@functools.cache
def driver():
    """The CUDA driver library (ctypes), loaded and initialized once."""
    cu = ctypes.CDLL('libcuda.so.1')
    vp, ui, i32, u64 = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                        ctypes.c_uint64)
    cu.cuLaunchKernel.argtypes = [vp] + [ui] * 7 + [
        vp, ctypes.POINTER(vp), vp
    ]
    cu.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
    cu.cuFuncSetAttribute.argtypes = [vp, i32, i32]
    cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(i32), i32, vp]
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(u64), ctypes.c_size_t]
    cu.cuMemFree_v2.argtypes = [u64]
    cu.cuMemcpyHtoDAsync_v2.argtypes = [u64, vp, ctypes.c_size_t, vp]
    cu.cuMemcpyDtoHAsync_v2.argtypes = [vp, u64, ctypes.c_size_t, vp]
    cu.cuMemsetD32Async.argtypes = [u64, ui, ctypes.c_size_t, vp]
    cu.cuStreamCreate.argtypes = [ctypes.POINTER(vp), ui]
    cu.cuStreamSynchronize.argtypes = [vp]
    cu.cuCtxGetDevice.argtypes = [ctypes.POINTER(i32)]
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(i32), i32]
    cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(i32), i32, i32]
    cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(vp), i32]
    cu.cuCtxSetCurrent.argtypes = [vp]
    cu.cuGetErrorString.argtypes = [i32, ctypes.POINTER(ctypes.c_char_p)]
    check(cu.cuInit(0), 'cuInit', cu)
    return cu


def check(result, what, cu=None):
    """Raises RuntimeError with the driver's message unless result is 0."""
    if result != 0:
        msg = ctypes.c_char_p()
        (cu or driver()).cuGetErrorString(result, ctypes.byref(msg))
        raise RuntimeError(f'CUDA driver, {what}: error {result} '
                           f'({(msg.value or b"").decode()})')


@functools.cache
def _primary_context(ordinal):
    """The device's primary context, the one JAX uses (retained once)."""
    cu, dev, ctx = driver(), ctypes.c_int(), ctypes.c_void_p()
    check(cu.cuDeviceGet(ctypes.byref(dev), ordinal), f'device {ordinal}')
    check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value),
          'primary context')
    return dev.value, ctx


def bind(ordinal):
    """Makes the device's primary context current on this thread; returns
    the CUdevice."""
    dev, ctx = _primary_context(ordinal)
    check(driver().cuCtxSetCurrent(ctx), 'setting the context')
    return dev


@functools.cache
def _stream_of(dev):
    """The device's stream for these kernels (created once, in its bound
    primary context)."""
    s = ctypes.c_void_p()
    check(driver().cuStreamCreate(ctypes.byref(s), _STREAM_NON_BLOCKING),
          'creating a stream')
    return s


def stream():
    """The stream of the device whose context is current."""
    dev = ctypes.c_int()
    check(driver().cuCtxGetDevice(ctypes.byref(dev)), 'current device')
    with _STREAM_LOCK:  # one stream per device, even on a first race
        return _stream_of(dev.value)


def synchronize():
    """Waits for the current device's kernels and copies."""
    check(driver().cuStreamSynchronize(stream()), 'waiting for the stream')


@functools.cache
def cubin(source, arch):
    """The kernel file source (a pathlib.Path) compiled for sm_<arch> with
    NVRTC."""
    import nvidia.cuda_nvrtc  # pylint: disable=import-outside-toplevel
    lib = pathlib.Path(next(iter(
        nvidia.cuda_nvrtc.__path__))) / 'lib' / _NVRTC_LIBRARY
    nv = ctypes.CDLL(str(lib))
    nv.nvrtcGetErrorString.restype = ctypes.c_char_p
    prog = ctypes.c_void_p()
    created = nv.nvrtcCreateProgram(ctypes.byref(prog),
                                    source.read_text().encode(),
                                    source.name.encode(), 0, None, None)
    if created:
        raise RuntimeError(
            f'NVRTC could not create a program of {source}: '
            f'{nv.nvrtcGetErrorString(created).decode()} (error {created})')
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
        out = ctypes.create_string_buffer(size.value)
        nv.nvrtcGetCUBIN(prog, out)
    finally:
        nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return out.raw


class Module:
    """A kernel file's kernels on one device: fn[name], the device's shared
    memory per block (smem_max, bytes) and each kernel's static shared memory
    (static_shared[name], bytes), which counts against smem_max.

    Args:
        source: pathlib.Path of the kernel file.
        names: Its kernels to load.
        ordinal: The device (jax.Device.local_hardware_id).
    """

    def __init__(self, source, names, ordinal):
        cu, dev = driver(), bind(ordinal)
        self.ordinal = ordinal
        cc = [ctypes.c_int(), ctypes.c_int()]
        for v, attr in zip(cc, (_ATTR_CC_MAJOR, _ATTR_CC_MINOR)):
            check(cu.cuDeviceGetAttribute(ctypes.byref(v), attr, dev),
                  'compute capability')
        smem_max = ctypes.c_int()
        check(
            cu.cuDeviceGetAttribute(ctypes.byref(smem_max),
                                    _ATTR_MAX_SHARED_OPTIN, dev),
            'shared memory per block')
        self.smem_max = smem_max.value
        module = ctypes.c_void_p()
        check(
            cu.cuModuleLoadData(ctypes.byref(module),
                                cubin(source, f'{cc[0].value}{cc[1].value}')),
            f'loading {source.name}')
        self._shared_allowed = {}
        self.fn = {}
        self.static_shared = {}
        for name in names:
            fn = ctypes.c_void_p()
            check(cu.cuModuleGetFunction(ctypes.byref(fn), module,
                                         name.encode()), name)
            self.fn[name] = fn
            static = ctypes.c_int()
            check(
                cu.cuFuncGetAttribute(ctypes.byref(static),
                                      _ATTR_STATIC_SHARED, fn),
                f'static shared memory of {name}')
            self.static_shared[name] = static.value

    def max_dynamic_shared(self, name):
        """The most dynamic shared memory a launch of kernel name may ask
        for, bytes: the block's limit less the kernel's static shared
        memory."""
        return self.smem_max - self.static_shared[name]

    def allow_shared(self, name, smem):
        """Lets kernel name use smem bytes of dynamic shared memory per
        block (a launch needs this first when the kernel's static and
        dynamic shared memory together exceed 48 KiB). The limit only
        grows, so a launch compiled earlier into a jit program (rt/_ffi.py)
        stays valid after a smaller eager one."""
        free = BYTES_FREE_SHARED - self.static_shared[name]
        if smem > max(self._shared_allowed.get(name, 0), free):
            bind(self.ordinal)
            check(
                driver().cuFuncSetAttribute(self.fn[name],
                                            _ATTR_MAX_DYNAMIC_SHARED, smem),
                f'{smem} bytes of shared memory')
            self._shared_allowed[name] = smem

    def launch(self, name, grid, block, smem, args):
        """Launches kernel name on a (gx, gy) grid of block threads with
        smem bytes of dynamic shared memory (opting in where needed); args
        are ctypes values in the kernel's order."""
        self.allow_shared(name, smem)
        argv = (ctypes.c_void_p * len(args))(
            *[ctypes.addressof(a) for a in args])
        check(
            driver().cuLaunchKernel(self.fn[name], grid[0], grid[1], 1, block,
                                    1, 1, smem, stream(), argv, None),
            f'launching {name}')


@functools.cache
def module(source, names, ordinal):
    """Module(source, names, ordinal), loaded once (a module is a few
    hundred KB); names a tuple."""
    return Module(source, names, ordinal)


class Buffer:
    """A device allocation (cuMemAlloc), freed by free()."""

    def __init__(self, nbytes):
        self.nbytes = int(max(nbytes, 4))
        ptr = ctypes.c_uint64()
        check(driver().cuMemAlloc_v2(ctypes.byref(ptr), self.nbytes),
              f'allocating {self.nbytes} bytes')
        self.ptr = ptr.value

    @classmethod
    def of(cls, array):
        """A device copy of a host array."""
        array = np.ascontiguousarray(array)
        buf = cls(array.nbytes)
        buf.write(array)
        return buf

    def write(self, array):
        """Copies a host array into the buffer's start, after the kernels
        launched before. The copy is queued: keep array alive and unchanged
        until the stream is next waited for (read() or synchronize())."""
        array = np.ascontiguousarray(array)
        check(
            driver().cuMemcpyHtoDAsync_v2(self.ptr, array.ctypes.data,
                                          array.nbytes, stream()),
            'copy to the device')

    def read(self, out):
        """Copies the buffer's start into the host array out, once the
        kernels launched before have finished."""
        check(
            driver().cuMemcpyDtoHAsync_v2(out.ctypes.data, self.ptr,
                                          out.nbytes, stream()),
            'copy from the device')
        synchronize()
        return out

    def zero(self, n_words):
        """Sets the buffer's first n_words 32-bit words to 0, after the
        kernels launched before."""
        check(driver().cuMemsetD32Async(self.ptr, 0, n_words, stream()),
              'zeroing')

    def free(self):
        if self.ptr:
            check(driver().cuMemFree_v2(self.ptr), 'free')
            self.ptr = 0


def pointers(n):
    """A ctypes struct of n device pointers: a kernel's struct argument."""
    return type(f'Pointers{n}', (ctypes.Structure,),
                {'_fields_': [(f'p{i}', ctypes.c_uint64) for i in range(n)]})


def ptr(x):
    """A device pointer argument: a Buffer or a ready JAX array."""
    if isinstance(x, Buffer):
        return ctypes.c_uint64(x.ptr)
    return ctypes.c_uint64(x.unsafe_buffer_pointer())
