"""The clear-sky column solve and its disc sum as CUDA kernels.

emission's 'block' path on a GPU in float32 (kernels/column_emission.cu): each
lane walks one visible column up its layers for 16 wavelengths, and the
kernels sum the columns over the disc. The method of column_kernel (the
Pallas kernel it replaces where NVRTC is available), with series for the
thin-layer terms that would cancel in float32. start() launches eagerly;
flux_ffi runs inside jax.jit and jax.vmap (XLA custom calls, rt/_ffi.py).
"""
import ctypes
import functools
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from striker.rt import _cuda, _ffi, two_stream
from striker.utils import constants

__all__ = ['supported', 'start', 'flux_ffi', 'Unsupported', 'Pending']

_SOURCE = _cuda.KERNELS / 'column_emission.cu'
_NAMES = ('column_partial', 'column_partial_shifted', 'column_reduce')
_WAVE = 16  # the kernel file's kWave
_THREADS = 128  # columns per block of column_partial
_REDUCE_THREADS = 256
_Layers = _cuda.pointers(5)


class Unsupported(RuntimeError):
    """A case the kernels cannot do: column_kernel does it instead."""


def supported(temperature_solve, table):
    """Whether start() runs here: with the arrays on a GPU, a float32 solve
    and table, and the NVRTC wheel importable."""
    return (_cuda.on_gpu(temperature_solve, table) and
            temperature_solve.dtype == jnp.float32 and
            table.dtype == jnp.float32 and _cuda.nvrtc_available())


def _by_layer(x):
    """(..., ntau) per-cell values as the kernels' [layer, column]."""
    return jnp.moveaxis(x.reshape(-1, x.shape[-1]), -1, 0)


@functools.partial(jax.jit, static_argnames=('n_p', 'n_nodes', 'pad'))
def _inputs(bracket, dl, temperature_solve, wavelength, weight, real, *, n_p,
            n_nodes, pad=0):
    """The kernels' per-call arrays (see kernels/column_emission.cu); pad:
    the pixels a staged table row has on each side for Doppler shifts."""
    m, q, wt, wp, shift = bracket
    node = _by_layer(m * n_p + q).astype(jnp.int32)
    corner = jnp.stack([node, node + 1, node + n_p, node + n_p + 1], -1)
    used = jnp.zeros(n_nodes, bool).at[corner.reshape(-1)].set(True)
    rows = jnp.nonzero(used, size=n_nodes, fill_value=0)[0].astype(jnp.int32)
    stride = _cuda.tile_row_bytes(_WAVE, pad) // 4
    tile = ((jnp.cumsum(used) - 1) * stride).astype(jnp.int32)
    cell = jnp.stack([_by_layer(x[..., 0]) for x in (wt, wp, shift)] +
                     [_by_layer(dl)], -1).astype(jnp.float32)
    t_iface = jnp.maximum(
        _by_layer(two_stream.interface_temperatures(temperature_solve)),
        jnp.float32(1.0))
    iface = jnp.stack([t_iface, jnp.float32(1.0) / t_iface], -1)
    # two_stream.planck_nu's factors, formed in float64 from the float32
    # frequency, as the XLA path does.
    nu = jnp.asarray(constants.C / wavelength, jnp.float64)
    scale = (2.0 * constants.H * nu**3 / constants.C**2).astype(jnp.float32)
    x0 = (constants.H * nu / constants.K_B).astype(jnp.float32)
    weight = jnp.where(real, weight, 0.0).reshape(-1).astype(jnp.float64)
    return (tile[corner], cell, iface, rows, used.sum(dtype=jnp.int32), weight,
            scale, x0)


def _count_columns(temperature_solve, weight, tab, pad=0):
    """The number of columns of the temperatures (..., ntau).

    Raises:
        ValueError: If weight does not have one entry per column, or the
            table's wavelengths are not as many as its opacity table's
            without the pad pixels on each side.
    """
    ncol = int(np.prod(temperature_solve.shape[:-1]))
    if np.size(weight) != ncol:
        raise ValueError(
            f'weight {np.shape(weight)} has {np.size(weight)} entries; the '
            f'temperatures {temperature_solve.shape} have {ncol} columns')
    if np.shape(tab[2]) != (tab[3].shape[2] - 2 * pad,):
        raise ValueError(
            f'the table has {tab[3].shape[2]} wavelengths in its opacities, '
            f'{pad} of them padding on each side, but wavelengths of shape '
            f'{np.shape(tab[2])}; the kernels read one per opacity')
    return ncol


class _Workspace:
    """The partial and total sums' buffers of a launch."""

    def __init__(self, partial_bytes, total_bytes):
        self.partial = _cuda.Buffer(partial_bytes)
        self.total = _cuda.Buffer(total_bytes)

    def free(self):
        self.partial.free()
        self.total.free()


# The idle workspace of each device (device ordinal -> _Workspace), kept for
# the process so that a launch allocates nothing: one per device, replaced
# when a launch needs larger buffers, so the memory does not grow with the
# shapes launched. A Pending holds one until its result is read or it is
# dropped. Reuse is safe once a workspace is back: every launch on a device
# runs on one stream, in order, and _give_back waits for it. (No lock: dict
# pop and setdefault are atomic, and the return also runs from finalizers.)
_IDLE = {}


def _take_workspace(ordinal, n_blocks, nw):
    """An idle workspace of the device with room for n_blocks x nw sums, or
    a new one. The device's context must be bound."""
    partial_bytes, total_bytes = n_blocks * nw * 8, nw * 8
    ws = _IDLE.pop(ordinal, None)
    if ws is not None:
        if (ws.partial.nbytes >= partial_bytes and
                ws.total.nbytes >= total_bytes):
            return ws
        partial_bytes = max(partial_bytes, ws.partial.nbytes)
        total_bytes = max(total_bytes, ws.total.nbytes)
        ws.free()
    return _Workspace(partial_bytes, total_bytes)


def _give_back(ordinal, workspace, keep):
    """Waits for the launches that use workspace and keep (the JAX inputs
    they read), then makes workspace the device's idle one: a second idle
    workspace is freed."""
    _cuda.bind(ordinal)
    _cuda.synchronize()
    if _IDLE.setdefault(ordinal, workspace) is not workspace:
        workspace.free()


class Pending:
    """Launched column kernels; result() waits for them, once."""

    def __init__(self, ordinal, workspace, nw, solid, keep):
        self._ws, self._nw, self._solid = workspace, nw, solid
        self._ordinal = ordinal
        # keep: inputs the kernels read until they finish; the finalizer
        # holds them, so a dropped Pending frees nothing before the kernels
        # end. (Not at exit: the context may be gone.)
        self._release = weakref.finalize(self, _give_back, ordinal, workspace,
                                         keep)
        self._release.atexit = False

    def result(self):
        """(nw,) float64 thermal flux of the visible disc, W m^-2 Hz^-1
        (emission.visible_flux of the intensities).

        Raises:
            RuntimeError: if the result was already taken.
        """
        if not self._release.alive:
            raise RuntimeError('this column_cuda result was already taken')
        _cuda.bind(self._ordinal)
        out = self._ws.total.read(np.empty(self._nw, np.float64))
        self._release()
        return out * np.pi / self._solid


def start(bracket, dl, temperature_solve, tab, weight, real, solid):
    """Launches the thermal flux of the visible disc at every wavelength of
    the table.

    Args:
        bracket: emission._pair_lookup of the cells: T and log P bracket
            indices (..., ntau), their weights and the low-pressure shift
            (..., ntau, 1).
        dl: (..., ntau) path length through each cell, m.
        temperature_solve: (..., ntau) cell temperatures, K; float32.
        tab: the opacity table on the device, float32: temperatures, log10
            pressures, wavelengths [m] (nw,) and log10 kappa (nT, nP, nw).
        weight, real, solid: emission._visible_disc: the columns' (nlat,
            ncol) disc weights, which are real (ncol,), and the weights'
            sum.

    Returns:
        Pending: its result() is emission.visible_flux of the column
        intensities.

    Raises:
        Unsupported: if the table rows the columns use do not fit in a
            block's shared memory.
        ValueError: if weight does not have one entry per column, or the
            table's wavelengths do not match its opacities.
    """
    n_t, n_p, nw = tab[3].shape
    ntau = temperature_solve.shape[-1]
    ncol = _count_columns(temperature_solve, weight, tab)
    device = next(iter(tab[3].devices()))
    mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
    arrays = _inputs(bracket, dl, temperature_solve, tab[2], weight, real,
                     n_p=n_p, n_nodes=n_t * n_p)
    corner, cell, iface, rows, n_used, weight, scale, x0 = arrays
    n_used_array = n_used
    n_used = int(n_used)  # waits for _inputs
    smem = _cuda.tile_bytes(n_used, _WAVE, _THREADS)
    if smem > mod.max_dynamic_shared('column_partial'):
        raise Unsupported(
            f'the columns use {n_used} table rows: {smem} bytes of shared '
            f'memory, over the {mod.max_dynamic_shared("column_partial")} a '
            'block has left after its static arrays')
    _cuda.bind(device.local_hardware_id)
    n_blocks = -(-ncol // _THREADS)
    ws = _take_workspace(device.local_hardware_id, n_blocks, nw)
    jax.block_until_ready((arrays, tab[3]))
    i32, ptr = ctypes.c_int, _cuda.ptr
    mod.launch('column_partial', (-(-nw // _WAVE), n_blocks), _THREADS, smem, [
        ptr(tab[3]),
        ptr(rows),
        # No gray cloud and no Doppler shifts.
        _Layers(ptr(corner), ptr(cell), ptr(iface), 0, 0),
        ptr(weight),
        ptr(scale),
        ptr(x0),
        ptr(n_used_array),
        ptr(ws.partial),
        i32(ncol),
        i32(ntau),
        i32(nw),
        i32(nw),
        i32(n_used),
        i32(0)
    ])
    mod.launch('column_reduce', (-(-nw // _REDUCE_THREADS), 1),
               _REDUCE_THREADS, 0,
               [ptr(ws.partial),
                ptr(ws.total),
                i32(n_blocks), i32(nw)])
    return Pending(device.local_hardware_id, ws, nw, float(solid),
                   (arrays, tab[3]))


def flux_ffi(bracket, dl, temperature_solve, tab, weight, real, solid, *,
             max_table_rows=None, gray=None, shift=None):
    """The thermal flux of the visible disc at every wavelength of the
    table, as XLA custom calls: usable inside jax.jit, jax.vmap and
    jax.lax.map, with every input an operand.

    The same kernels as start() on the same arrays. Called eagerly, the flux
    has the same bits as start()'s. Under jit it agrees to a relative 1e-15
    (a few float64 ulp): XLA turns the division by the constant solid angle
    into a multiplication by its inverse. The first call of the process
    builds the FFI launcher (rt/_ffi).

    Device limit: the kernels are loaded on the table's device. Under jit,
    vmap or lax.map the table is a tracer, which names no device, so they
    are loaded on the default device (jax.default_device, else the first)
    and the program must run there. With several GPUs, make the table's GPU
    the default; under a default device that is not a GPU this raises
    Unsupported, even if the table is on a GPU.

    Shared memory sets the speed (the whole table's is 1.9x slower than
    that of the rows a call uses; production grid, RTX 6000 Ada), so the
    launcher reads the count of rows the columns use back from the device
    and sizes each launch for it (_ffi.launch, shared_count).
    max_table_rows is only the limit: if the columns use more rows, every
    flux is NaN (nothing else can signal it in jit).

    Args:
        bracket: emission._pair_lookup of the cells: T and log P bracket
            indices (..., ntau), their weights and the low-pressure shift
            (..., ntau, 1).
        dl: (..., ntau) path length through each cell, m.
        temperature_solve: (..., ntau) float32 cell temperatures, K.
        tab: The opacity table on the device, float32: temperatures, log10
            pressures, wavelengths [m] (nw,) and log10 kappa (nT, nP, nw);
            with shift, (nT, nP, nw + 2 pad), each end's pad pixels
            repeating the edge (TableOpacity.pad).
        weight, real, solid: emission._visible_disc: the columns' (nlat,
            ncol) disc weights, which are real (ncol,), and the weights'
            sum.
        max_table_rows: Most table rows (of nT x nP) a call may use; None:
            all of them. It must fit in a block's shared memory.
        gray: None, or (..., ntau) float32 gray kappa [1/m] added to the
            table's in each cell (a gray cloud deck).
        shift: None, or (pixel, weight, pad), the cells' Doppler shifts: at
            wavelength i a cell's log10 kappa is (1 - weight) times the
            table's at i + pixel plus weight times that at i + pixel + 1.
            pixel is (..., ntau) int, clipped to [-pad, pad - 1] as
            fast_transit.doppler_rows clips it; weight is (..., ntau)
            float32; pad is the int count of pixels the table is padded by.

    Returns:
        (nw,) float64 emission.visible_flux of the column intensities,
        W m^-2 Hz^-1.

    Raises:
        Unsupported: If the table is not on a GPU, NVRTC is missing, or
            the rows do not fit in a block's shared memory.
        ValueError: If an argument does not fit the others.
    """
    pad = 0 if shift is None else int(shift[2])
    n_t, n_p, nw_table = tab[3].shape
    nw = nw_table - 2 * pad
    n_nodes, ntau = n_t * n_p, temperature_solve.shape[-1]
    ncol = _count_columns(temperature_solve, weight, tab, pad)
    if temperature_solve.dtype != jnp.float32 or tab[3].dtype != jnp.float32:
        raise ValueError('temperature_solve and the table must be float32; '
                         f'they are {temperature_solve.dtype} and '
                         f'{tab[3].dtype}')
    if not jax.config.jax_enable_x64:
        raise ValueError('flux_ffi needs float64 (the disc sum): enable '
                         'jax_enable_x64, as importing striker does')
    max_rows = n_nodes if max_table_rows is None else int(max_table_rows)
    if not 1 <= max_rows <= n_nodes:
        raise ValueError(f'max_table_rows is {max_table_rows}, must be in '
                         f'[1, {n_nodes}] (the table\'s rows)')
    device = _cuda.device_of(tab[3])
    if (device is None or device.platform != 'gpu' or
            not _cuda.nvrtc_available()):
        raise Unsupported(
            'the column kernels need NVRTC and a table on one GPU; the table '
            f'is on {device or "several devices"}')
    mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
    kernel = 'column_partial' if shift is None else 'column_partial_shifted'
    smem = _cuda.tile_bytes(max_rows, _WAVE, _THREADS, pad)
    if smem > mod.max_dynamic_shared(kernel):
        raise Unsupported(
            f'{max_rows} table rows need {smem} bytes of shared memory, over '
            f'the {mod.max_dynamic_shared(kernel)} a block has left after '
            'its static arrays: allow fewer table rows (max_table_rows; '
            'Emission3D derives it from temperature_range)')
    mod.allow_shared(kernel, smem)
    corner, cell, iface, rows, n_used, disc_weight, scale, x0 = _inputs(
        bracket, dl, temperature_solve, tab[2], weight, real, n_p=n_p,
        n_nodes=n_nodes, pad=pad)
    n_blocks = -(-ncol // _THREADS)
    blend = jnp.zeros(1, jnp.float32)  # not read
    scalars = (ncol, ntau, nw, nw_table, max_rows, int(gray is not None))
    if shift is not None:
        pixel, blend = (jnp.asarray(x) for x in shift[:2])
        if not (pixel.shape == blend.shape == temperature_solve.shape and
                pad > 0):
            raise ValueError(
                f'shift is (pixel {pixel.shape}, weight {blend.shape}, pad '
                f'{pad}); it must have the shape of temperature_solve, '
                f'{temperature_solve.shape}, and a pad of at least 1')
        first = pad + jnp.clip(pixel, -pad, pad - 1).astype(jnp.int32)
        corner = corner + _by_layer(first)[..., None]
        blend = _by_layer(blend.astype(jnp.float32))
        scalars += (pad,)
    if gray is None:
        gray_cells = jnp.zeros(1, jnp.float32)  # not read
    elif jnp.shape(gray) != temperature_solve.shape:
        raise ValueError(f'gray {jnp.shape(gray)} must have the shape of '
                         f'temperature_solve, {temperature_solve.shape}: '
                         'one kappa per cell')
    else:
        gray_cells = jnp.moveaxis(
            jnp.asarray(gray, jnp.float32).reshape(-1, ntau), -1, 0)
    partial, = _ffi.launch(
        mod.fn[kernel], (-(-nw // _WAVE), n_blocks), (_THREADS,),
        (tab[3], rows, corner, cell, iface, gray_cells, blend, disc_weight,
         scale, x0, n_used),
        (jax.ShapeDtypeStruct((n_blocks, nw), jnp.float64),),
        scalars=scalars, shared_bytes=smem,
        shared_count=(n_used, _cuda.tile_row_bytes(_WAVE, pad),
                      _cuda.tile_bytes(0, _WAVE, _THREADS, pad)))
    total, = _ffi.launch(
        mod.fn['column_reduce'], (-(-nw // _REDUCE_THREADS),),
        (_REDUCE_THREADS,), (partial,),
        (jax.ShapeDtypeStruct((nw,), jnp.float64),),
        scalars=(n_blocks, nw))
    return total * jnp.pi / solid
