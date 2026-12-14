"""CUDA kernels as XLA FFI custom calls: they run inside jax.jit and jax.vmap.

launch() starts a kernel of a loaded module (rt/_cuda.py) on XLA's own
stream, so it is ordered with the surrounding JAX operations. A small C++
handler (kernels/ffi_launch.cc) does the launch. It is built with the system
C++ compiler at first use, against the running jaxlib's FFI headers, and
cached (STRIKER_FFI_CACHE_DIR, default ~/.cache/striker_ffi). Importing this
module compiles and loads nothing. See docs/gpu.rst.
"""
import ctypes
import hashlib
import struct
import operator
import os
import pathlib
import secrets
import shutil
import subprocess
import tempfile
import threading

import jax
import jaxlib
import numpy as np

from striker.rt import _cuda

__all__ = ['launch', 'FFIError']

TARGET = 'striker_launch'  # the custom call's name in XLA
_SOURCE = _cuda.KERNELS / 'ffi_launch.cc'
_SYMBOL = 'LaunchKernel'  # the handler's name in the library
_COMPILER = 'g++'
_CPP_FLAGS = ('-std=c++17', '-O2', '-fPIC', '-shared', '-Wall', '-Wextra')
_HEADER = pathlib.Path('xla') / 'ffi' / 'api' / 'c_api.h'
_CACHE_ENV = 'STRIKER_FFI_CACHE_DIR'
_DEFAULT_CACHE = '~/.cache/striker_ffi'
_HASH_CHARS = 16
_VERSION_TIMEOUT_S = 30
_BUILD_TIMEOUT_S = 300
_PLATFORM = 'CUDA'  # XLA's name for the NVIDIA backend
_INT32_MAX = 2**31 - 1
_MAX_GRID_DIMS = 3
_SESSION_BITS = 62  # random bits of the per-process attribute
# ELF64 little-endian header: e_shoff (section table offset) at byte 40,
# e_shentsize and e_shnum at 58 and 60; the section table ends the file.
_ELF64_HEADER = struct.Struct('<4sB35xQ10xHH')
_ELF_MAGIC = b'\x7fELF'
_ELFCLASS64 = 2

_LOCK = threading.Lock()
_library = None  # the loaded handler; kept for the life of the process
_registered = False
_session = 0  # random per process, set with the registration


class FFIError(RuntimeError):
    """The FFI launcher could not be built, loaded or registered."""


def _include_dir():
    """The directory with jaxlib's xla/ffi/api/c_api.h."""
    try:
        include = pathlib.Path(jax.ffi.include_dir())
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise FFIError('could not find the FFI headers of jaxlib '
                       f'{jaxlib.__version__}: {exc}. Install a jaxlib '
                       'that ships them.') from exc
    if not (include / _HEADER).is_file():
        raise FFIError(f'{include / _HEADER} does not exist. Install a '
                       'jaxlib that ships its FFI headers.')
    return include


def _cache_dir():
    return pathlib.Path(os.environ.get(_CACHE_ENV)
                        or _DEFAULT_CACHE).expanduser()


def _build_library():
    """Compiles the handler if the cache lacks it; returns the .so path.

    The cache key hashes the source, the JAX and jaxlib versions, the
    compiler's version line and its flags.
    """
    compiler = shutil.which(_COMPILER)
    if compiler is None:
        raise FFIError(
            f'the FFI launcher needs a C++ compiler and {_COMPILER} is not '
            f'on PATH. Install one (for example "apt install g++" or '
            f'"conda install gxx_linux-64") and run again.')
    include = _include_dir()
    flags = list(_CPP_FLAGS)
    try:
        version = subprocess.run([compiler, '--version'],
                                 capture_output=True,
                                 text=True,
                                 check=True,
                                 timeout=_VERSION_TIMEOUT_S).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise FFIError(f'{compiler} --version failed: {exc}') from exc
    digest = hashlib.sha256()
    for part in (_SOURCE.read_bytes(), jax.__version__, jaxlib.__version__,
                 version.splitlines()[0] if version else '', *flags):
        digest.update(part if isinstance(part, bytes) else part.encode())
        digest.update(b'\0')
    cache = _cache_dir()
    path = cache / f'ffi_launch-{digest.hexdigest()[:_HASH_CHARS]}.so'
    if path.is_file():
        return path
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # Built beside the target and renamed, so two processes that build at
        # once never see a half-written library.
        handle, tmp_name = tempfile.mkstemp(suffix='.tmp', dir=cache)
        os.close(handle)
    except OSError as exc:
        raise FFIError(f'cannot write the FFI build cache {cache}: {exc}. '
                       f'Set {_CACHE_ENV} to a writable directory.') from exc
    try:
        command = [
            compiler, *flags,
            str(_SOURCE), '-I',
            str(include), '-ldl', '-o', tmp_name
        ]
        done = subprocess.run(command,
                              capture_output=True,
                              text=True,
                              check=False,
                              timeout=_BUILD_TIMEOUT_S)
        if done.returncode != 0:
            raise FFIError(f'building the FFI launcher failed ('
                           f'{" ".join(command)}):\n{done.stderr}\n'
                           'Check that the compiler supports C++17.')
        os.replace(tmp_name, path)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FFIError(f'building the FFI launcher failed: {exc}') from exc
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _check_complete(path):
    """Refuses a cached library cut short (a partial copy, a full disk):
    loading one kills the process with SIGBUS instead of raising. Its ELF
    header says where the section table ends, which is the file's end. A
    file that is not ELF64 is left to ctypes, which refuses it."""
    with open(path, 'rb') as file:
        header = file.read(_ELF64_HEADER.size)
    if len(header) < _ELF64_HEADER.size:
        return
    magic, elf_class, shoff, shentsize, shnum = _ELF64_HEADER.unpack(header)
    if magic != _ELF_MAGIC or elf_class != _ELFCLASS64:
        return
    size = os.path.getsize(path)
    if shoff + shentsize * shnum > size:
        raise FFIError(f'the cached FFI launcher {path} is cut short ({size} '
                       f'bytes; its section table ends at byte '
                       f'{shoff + shentsize * shnum}). Delete the cache '
                       f'directory {_cache_dir()} and run again.')


def _ensure_registered():
    """Builds, loads and registers the handler, once per process."""
    global _library, _registered, _session  # pylint: disable=global-statement
    if _registered:
        return
    with _LOCK:
        if _registered:
            return
        # The backend must exist before the driver path binds its context.
        # (Not jax.devices()[0]: with JAX_PLATFORMS=cpu,cuda that is a CPU.)
        try:
            has_gpu = bool(jax.devices('gpu'))
        except RuntimeError:  # no GPU backend in this process
            has_gpu = False
        if not has_gpu:
            raise FFIError('CUDA kernels in jit need a CUDA GPU backend; '
                           f'JAX runs on {jax.default_backend()!r}.')
        path = _build_library()
        _check_complete(path)
        try:
            library = ctypes.CDLL(str(path))
            jax.ffi.register_ffi_target(TARGET,
                                        jax.ffi.pycapsule(
                                            getattr(library, _SYMBOL)),
                                        platform=_PLATFORM)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise FFIError(f'could not load or register {path}: {exc}. '
                           f'Delete the cache directory {_cache_dir()} and '
                           'run again.') from exc
        # _session is set first: other threads read _registered unlocked.
        _session = secrets.randbits(_SESSION_BITS)
        _library, _registered = library, True


def _dims(values, what):
    """values (1 to 3 ints, each >= 1) as three ints."""
    try:
        dims = [operator.index(v) for v in values]
    except TypeError as exc:
        raise ValueError(f'{what} must be 1 to 3 integers, got {values!r}'
                         ) from exc
    if not 1 <= len(dims) <= _MAX_GRID_DIMS or min(dims) < 1 or max(
            dims) > _INT32_MAX:
        raise ValueError(f'{what} must be 1 to 3 integers in '
                         f'[1, {_INT32_MAX}], got {values!r}')
    return dims + [1] * (_MAX_GRID_DIMS - len(dims))


def _function_address(kernel):
    """The CUfunction address of a ctypes.c_void_p or an int."""
    address = getattr(kernel, 'value', kernel)
    if not isinstance(address, int) or address <= 0:
        raise ValueError('kernel must be a CUfunction (the c_void_p of '
                         f'_cuda.Module.fn[name]), got {kernel!r}')
    return address


def launch(kernel,
           grid,
           block,
           operands,
           result_shape_dtypes,
           *,
           scalars=(),
           shared_bytes=0,
           shared_count=None,
           zero_outputs=False):
    """Runs a CUDA kernel as an XLA custom call, usable in jit and vmap.

    The kernel's parameters are, in order: a device pointer for each
    operand, one for each result, then each scalar as an int32 (a
    by-value struct of pointers has the same layout). Under vmap the kernel
    runs once per batch element, on that element's slices; an operand that
    is not batched is passed whole each time. The first call of the process
    builds the handler (see the module docstring), which needs a C++
    compiler.

    The launcher cannot check these counts against the kernel. Reading a
    kernel's parameter list needs cuFuncGetParamInfo (CUDA 12.4 and later),
    which older drivers lack, and the argument list is built from the call
    alone. A call with too few operands, results or scalars makes the kernel
    read garbage arguments; the tests launch every kernel of the package.
    The counts must match the kernel's signature.

    The first operand's device does not choose where the kernel runs: the
    XLA program does, and the CUfunction belongs to one device's module.
    Under jit the program must run on the device the module was loaded on.

    The module that holds the kernel must stay loaded while the compiled
    program can run (_cuda.module keeps its modules for the process). A
    compiled program holds the kernel's address, so it cannot be reused by
    another process.

    Args:
        kernel: The CUfunction, ctypes.c_void_p (_cuda.Module.fn[name]) or
            int.
        grid: One to three ints, blocks per grid dimension.
        block: One to three ints, threads per block dimension.
        operands: Sequence of arrays (device arrays or tracers), at least
            their unbatched shapes under vmap.
        result_shape_dtypes: Sequence of jax.ShapeDtypeStruct, one per
            result, with the unbatched shapes. Contents are undefined
            unless the kernel writes them or zero_outputs is set.
        scalars: Ints passed to the kernel as int32 after the pointers.
        shared_bytes: Dynamic shared memory per block, bytes. Where the
            kernel's static and dynamic shared memory together exceed
            48 KiB, the kernel needs _cuda.Module.allow_shared first.
        shared_count: None, or (count, bytes_per_count, min_bytes), count
            being one of the operands: an int32 array whose first value an
            earlier operation of the program has written. The handler reads it
            back from the device (once per batch element) and launches with
            max(count * bytes_per_count, min_bytes) bytes of dynamic shared
            memory, at most shared_bytes. A kernel that fills its shared
            memory from data then gets blocks no larger than a call needs,
            and more of them run at once. The read waits for the kernels
            before it, so use it once per call, not in an inner loop.
        zero_outputs: Set every result to zero bytes before each launch
            sequence (once per call, not per batch element).

    Returns:
        Tuple of the results, one array per entry of result_shape_dtypes.

    Raises:
        ValueError: A bad kernel, grid, block, scalar, result list or
            shared_count.
        FFIError: The handler could not be built or registered, or JAX has
            no CUDA backend.
    """
    function = _function_address(kernel)
    gx, gy, gz = _dims(grid, 'grid')
    bx, by, bz = _dims(block, 'block')
    operands, results = tuple(operands), tuple(result_shape_dtypes)
    if not results:
        raise ValueError('result_shape_dtypes is empty: the kernel must '
                         'write at least one result')
    scalars = [operator.index(s) for s in scalars]
    for s in scalars:
        if not -_INT32_MAX - 1 <= s <= _INT32_MAX:
            raise ValueError(f'scalar {s} does not fit an int32')
    shared_bytes = operator.index(shared_bytes)
    if shared_bytes < 0:
        raise ValueError(f'shared_bytes is {shared_bytes}, must be >= 0')
    count_operand, count_bytes, count_floor = _shared_count(
        shared_count, operands, shared_bytes)
    ranks = [np.ndim(x) for x in operands] + [len(r.shape) for r in results]
    attrs = dict(function=function,
                 gx=gx,
                 gy=gy,
                 gz=gz,
                 bx=bx,
                 by=by,
                 bz=bz,
                 smem=shared_bytes,
                 smem_operand=count_operand,
                 smem_per_count=count_bytes,
                 smem_floor=count_floor,
                 zero_outputs=int(bool(zero_outputs)),
                 scalars=','.join(map(str, scalars)),
                 ranks=','.join(map(str, ranks)))
    return tuple(_call(results, operands, attrs))


def _shared_count(shared_count, operands, shared_bytes):
    """launch's shared_count as the handler's attributes: the count's place
    among the operands (-1 for None), the bytes per count and the least
    bytes."""
    if shared_count is None:
        return -1, 0, 0
    if len(shared_count) != 3:
        raise ValueError(
            f'shared_count has {len(shared_count)} entries: it must be '
            '(count, bytes_per_count, min_bytes)')
    count, per_count, floor = shared_count
    per_count, floor = operator.index(per_count), operator.index(floor)
    where = [i for i, x in enumerate(operands) if x is count]
    if len(where) != 1:
        raise ValueError(
            f"shared_count's count is operand {where or 'none'}: it must be "
            'one of the operands (the same array object), once')
    dtype = getattr(count, 'dtype', None)
    if dtype != np.int32 or 0 in np.shape(count):
        raise ValueError(
            f"shared_count's count has dtype {dtype} and shape "
            f'{np.shape(count)}: it must be int32 with at least one value')
    if per_count < 0 or floor < 0:
        raise ValueError(
            f'shared_count has bytes_per_count {per_count} and min_bytes '
            f'{floor}: both must be >= 0')
    if shared_bytes == 0:
        raise ValueError(
            'shared_count needs shared_bytes, the most shared memory a '
            'launch may use, and it is 0')
    return where[0], per_count, floor


def _call(results, operands, attrs):
    """The FFI call. Under vmap, unbatched operands get size-1 leading
    dimensions ('expand_dims'), which the handler reads as shared."""
    _ensure_registered()
    attrs = {**attrs, 'session': _session}
    return jax.ffi.ffi_call(TARGET, results,
                            vmap_method='expand_dims')(*operands, **attrs)
