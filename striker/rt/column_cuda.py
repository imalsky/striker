"""The clear-sky column solve and its disc sum as CUDA kernels.

emission's 'block' path on a GPU in float32 (kernels/column_emission.cu): each
lane walks one visible column up its layers for 16 wavelengths, and the
kernels sum the columns over the disc. The method of column_kernel (the
Pallas kernel it replaces where NVRTC is available), with series for the
thin-layer terms that would cancel in float32. start() launches eagerly;
flux_ffi runs inside jax.jit and jax.vmap (XLA custom calls, rt/_ffi.py), and
its reverse mode runs adjoint kernels.
"""
import ctypes
import dataclasses
import functools
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from striker.rt import _cuda, _ffi, two_stream
from striker.utils import constants

__all__ = ['supported', 'start', 'flux_ffi', 'row_limit', 'Unsupported',
           'Pending']

_SOURCE = _cuda.KERNELS / 'column_emission.cu'
_NAMES = ('column_partial', 'column_partial_shifted', 'column_reduce',
          'column_adjoint', 'column_adjoint_shifted', 'column_adjoint_reduce')
_WAVE = 16  # the kernel file's kWave
_THREADS = 128  # columns per block of column_partial
_REDUCE_THREADS = 256
# Wavelength tiles (of _WAVE) that a block of the adjoint kernel sums in
# float32, before the float64 sum over the groups: 512 wavelengths. More
# tiles a group mean less memory for the partial sums (groups x rows x columns
# x 4 bytes) and more float32 rounding in them.
_GROUP_TILES = 32
# The kernels' per-call arrays that have no gradient.
_FIXED = ('the opacity table', 'the table rows', 'the tile offsets',
          'the Planck scale', 'the Planck x0', 'the row count')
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


@dataclasses.dataclass(frozen=True)
class _Launch:
    """The fixed values of one flux_ffi call's launches."""
    mod: _cuda.Module
    ncol: int
    ntau: int
    nw: int
    nw_table: int
    max_rows: int
    has_gray: bool
    pad: int  # Doppler padding of the table, 0 without shifts
    smem: int  # the most dynamic shared memory of a block, bytes

    @property
    def n_blocks(self):
        return -(-self.ncol // _THREADS)

    def scalars(self, *more):
        tail = (self.pad,) if self.pad else ()
        return (self.ncol, self.ntau, self.nw, self.nw_table, self.max_rows,
                int(self.has_gray), *more, *tail)

    def shared_count(self, n_used):
        return (n_used, _cuda.tile_row_bytes(_WAVE, self.pad),
                _cuda.tile_bytes(0, _WAVE, _THREADS, self.pad))


def _disc_sums(call):
    """The column kernels as a function of their per-call arrays, with the
    adjoint kernels as its reverse mode.

    Args:
        call: The call's _Launch.

    Returns:
        f(cell, iface, gray, blend, weight, table, rows, corner, scale, x0,
        n_used) -> (nw,) float64 sums over the columns of weight times
        intensity. The arrays are those of kernels/column_emission.cu, in
        its [layer, column] layout. Reverse mode gives the cotangents of the
        first five (gray's and blend's only where the call has them); a
        gradient with respect to one of the others raises TypeError. The
        interface temperatures' cotangent is in iface's T, and its 1 / T
        gets 0: the kernels read the pair as one temperature.
    """
    mod, nw, ntau = call.mod, call.nw, call.ntau
    name = '_shifted' if call.pad else ''

    def sums(cell, iface, gray, blend, weight, table, rows, corner, scale, x0,
             n_used):
        partial, = _ffi.launch(
            mod.fn['column_partial' + name],
            (-(-nw // _WAVE), call.n_blocks), (_THREADS,),
            (table, rows, corner, cell, iface, gray, blend, weight, scale, x0,
             n_used),
            (jax.ShapeDtypeStruct((call.n_blocks, nw), jnp.float64),),
            scalars=call.scalars(), shared_bytes=call.smem,
            shared_count=call.shared_count(n_used))
        total, = _ffi.launch(
            mod.fn['column_reduce'], (-(-nw // _REDUCE_THREADS),),
            (_REDUCE_THREADS,), (partial,),
            (jax.ShapeDtypeStruct((nw,), jnp.float64),),
            scalars=(call.n_blocks, nw))
        return total

    def forward(*operands):
        for what, x in zip(_FIXED, operands[5:]):
            if x.perturbed:
                raise TypeError(
                    f'the column kernels have no gradient with respect to '
                    f'{what}: take that gradient on the XLA path')
        values = tuple(x.value for x in operands)
        return sums(*values), values

    def backward(values, cotangent):
        if isinstance(cotangent, SymbolicZero):
            return (None,) * len(values)
        (cell, iface, gray, blend, weight, table, rows, corner, scale, x0,
         n_used) = values
        tiles = -(-nw // _WAVE)
        groups = -(-tiles // _GROUP_TILES)
        # The kernel's rows: four of the cell, the interfaces, the weight,
        # then gray and blend where the call has them.
        row_gray = 5 * ntau + 2
        row_blend = row_gray + ntau * call.has_gray
        n_rows = row_blend + ntau * bool(call.pad)
        lanes = call.n_blocks * _THREADS
        partial, = _ffi.launch(
            mod.fn['column_adjoint' + name], (groups, call.n_blocks),
            (_THREADS,),
            (table, rows, corner, cell, iface, gray, blend, weight, scale, x0,
             jnp.asarray(cotangent, jnp.float64), n_used),
            (jax.ShapeDtypeStruct((groups, n_rows, lanes), jnp.float32),),
            scalars=call.scalars(_GROUP_TILES), shared_bytes=call.smem,
            shared_count=call.shared_count(n_used), zero_outputs=True)
        out, = _ffi.launch(
            mod.fn['column_adjoint_reduce'],
            (-(-n_rows * lanes // _REDUCE_THREADS),), (_REDUCE_THREADS,),
            (partial,),
            (jax.ShapeDtypeStruct((n_rows, lanes), jnp.float64),),
            scalars=(groups, n_rows * lanes))
        out = out[:, :call.ncol]
        by_cell = jnp.stack(
            [out[v * ntau:(v + 1) * ntau] for v in range(4)], -1)
        by_temp = out[4 * ntau:5 * ntau + 1]
        by_iface = jnp.stack([by_temp, jnp.zeros_like(by_temp)], -1)
        f32 = jnp.float32
        return (by_cell.astype(f32), by_iface.astype(f32),
                (out[row_gray:row_gray + ntau].astype(f32)
                 if call.has_gray else None),
                (out[row_blend:row_blend + ntau].astype(f32)
                 if call.pad else None), out[5 * ntau + 1], *(None,) * 6)

    sums_vjp = jax.custom_vjp(sums)
    sums_vjp.defvjp(forward, backward, symbolic_zeros=True)
    return sums_vjp


def _block_room(table, shifted):
    """The kernels of a flux_ffi call and their blocks' shared memory.

    Args:
        table: The log10 kappa table the kernels will read.
        shifted: Whether the call has Doppler shifts.

    Returns:
        (the loaded module, the names of the call's sum and adjoint kernels,
        the dynamic shared memory a block of either has, bytes).

    Raises:
        Unsupported: If the table is not on one GPU or NVRTC is missing.
    """
    device = _cuda.device_of(table)
    if (device is None or device.platform != 'gpu' or
            not _cuda.nvrtc_available()):
        raise Unsupported(
            'the column kernels need NVRTC and a table on one GPU; the table '
            f'is on {device or "several devices"}')
    mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
    kernels = [name + ('_shifted' if shifted else '')
               for name in ('column_partial', 'column_adjoint')]
    return mod, kernels, min(mod.max_dynamic_shared(k) for k in kernels)


def row_limit(table, pad=0):
    """Counts the table rows flux_ffi can stage in a block's shared memory.

    Args:
        table: The (nT, nP, nw + 2 pad) log10 kappa table the kernels will
            read.
        pad: Pixels the table is padded by on each side for Doppler shifts
            (0: a call without shifts).

    Returns:
        The largest max_table_rows flux_ffi takes for this table, an int: at
        most the table's rows.

    Raises:
        Unsupported: If the table is not on one GPU or NVRTC is missing.
    """
    room = _block_room(table, pad > 0)[2]
    return min(table.shape[0] * table.shape[1],
               room // _cuda.tile_row_bytes(_WAVE, pad))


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

    Reverse mode (jax.grad, jax.vjp) runs adjoint kernels: the gradient
    with respect to the bracket weights and shift, dl, temperature_solve,
    weight, solid, gray and the shift's weight costs about as much as a few
    calls, and nothing is stored per wavelength. Its work array is 4 bytes
    times the columns of a whole number of blocks, 5 values per layer (6
    with gray, one more with shifts) and the groups of _GROUP_TILES
    wavelength tiles. The bracket indices and the shift's pixel are
    integers. A gradient with respect to the table or its wavelengths
    raises TypeError, as forward mode does. Each cotangent is float32:
    within 2.4e-5 of its largest entry of the float64 solve's on the cases
    of tests/test_ffi_emission_gradients.py (see kernels/column_emission.cu).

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
    mod, kernels, room = _block_room(tab[3], shift is not None)
    smem = _cuda.tile_bytes(max_rows, _WAVE, _THREADS, pad)
    if smem > room:
        raise Unsupported(
            f'{max_rows} table rows need {smem} bytes of shared memory, over '
            f'the {room} a block has left after its static arrays: allow '
            'fewer table rows (max_table_rows; Emission3D derives it from '
            'temperature_range)')
    for kernel in kernels:
        mod.allow_shared(kernel, smem)
    corner, cell, iface, rows, n_used, disc_weight, scale, x0 = _inputs(
        bracket, dl, temperature_solve, tab[2], weight, real, n_p=n_p,
        n_nodes=n_nodes, pad=pad)
    blend = jnp.zeros(1, jnp.float32)  # not read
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
    if gray is None:
        gray_cells = jnp.zeros(1, jnp.float32)  # not read
    elif jnp.shape(gray) != temperature_solve.shape:
        raise ValueError(f'gray {jnp.shape(gray)} must have the shape of '
                         f'temperature_solve, {temperature_solve.shape}: '
                         'one kappa per cell')
    else:
        gray_cells = jnp.moveaxis(
            jnp.asarray(gray, jnp.float32).reshape(-1, ntau), -1, 0)
    call = _Launch(mod, ncol, ntau, nw, nw_table, max_rows, gray is not None,
                   pad, smem)
    total = _disc_sums(call)(cell, iface, gray_cells, blend, disc_weight,
                             tab[3], rows, corner, scale, x0, n_used)
    return total * jnp.pi / solid
