"""The clear-sky column solve and its disc sum as CUDA kernels.

emission's 'block' path on a GPU in float32 (kernels/column_emission.cu): each
lane walks one visible column up its layers for 16 wavelengths, and the
kernels sum the columns over the disc. The method of column_kernel (the
Pallas kernel it replaces where NVRTC is available), with series for the
thin-layer terms that would cancel in float32.
"""
import collections
import ctypes
import functools
import threading
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from striker.rt import _cuda, two_stream
from striker.utils import constants

__all__ = ['supported', 'start', 'Unsupported']

_SOURCE = _cuda.KERNELS / 'column_emission.cu'
_NAMES = ('column_partial', 'column_reduce')
_WAVE = 16  # the kernel file's kWave
_THREADS = 128  # columns per block of column_partial
_REDUCE_THREADS = 256
_WARP = 32
_Layers = _cuda.pointers(3)


class Unsupported(RuntimeError):
    """A case the kernels cannot do: column_kernel does it instead."""


def supported(temperature_solve, table):
    """Whether start() runs here: on a GPU, with a float32 solve and table,
    and the NVRTC wheel importable."""
    return (jax.default_backend() == 'gpu' and
            temperature_solve.dtype == jnp.float32 and
            table.dtype == jnp.float32 and _cuda.nvrtc_available())


@functools.partial(jax.jit, static_argnames=('n_p', 'n_nodes'))
def _inputs(bracket, dl, temperature_solve, wavelength, weight, real, *, n_p,
            n_nodes):
    """The kernels' per-call arrays (see kernels/column_emission.cu)."""
    m, q, wt, wp, shift = bracket

    def by_layer(x):
        # [level, column]
        return jnp.moveaxis(x.reshape(-1, x.shape[-1]), -1, 0)

    node = by_layer(m * n_p + q).astype(jnp.int32)
    corner = jnp.stack([node, node + 1, node + n_p, node + n_p + 1], -1)
    used = jnp.zeros(n_nodes, bool).at[corner.reshape(-1)].set(True)
    rows = jnp.nonzero(used, size=n_nodes, fill_value=0)[0].astype(jnp.int32)
    tile = ((jnp.cumsum(used) - 1) * (_WAVE + 1)).astype(jnp.int32)
    cell = jnp.stack([by_layer(x[..., 0]) for x in (wt, wp, shift)] +
                     [by_layer(dl)], -1).astype(jnp.float32)
    t_iface = jnp.maximum(
        by_layer(two_stream.interface_temperatures(temperature_solve)),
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


class _Workspace:
    """The partial and total sums' buffers of one launch."""

    def __init__(self, n_blocks, nw):
        self.partial = _cuda.Buffer(n_blocks * nw * 8)
        self.total = _cuda.Buffer(nw * 8)


# Idle workspaces by (device ordinal, blocks, wavelengths), kept for the
# process so that a launch allocates nothing; a Pending holds one until its
# result is read or it is dropped. Reuse is safe once a workspace is back:
# every launch on a device runs on one stream, in order.
_IDLE = collections.defaultdict(list)
_IDLE_LOCK = threading.Lock()


def _take_workspace(key):
    with _IDLE_LOCK:
        if _IDLE[key]:
            return _IDLE[key].pop()
    return _Workspace(*key[1:])


def _return_workspace(key, workspace):
    with _IDLE_LOCK:
        _IDLE[key].append(workspace)


class Pending:
    """Launched column kernels; result() waits for them, once."""

    def __init__(self, key, workspace, nw, solid, keep):
        self._ws, self._nw, self._solid = workspace, nw, solid
        self._keep = keep  # inputs the kernels read until they finish
        self._release = weakref.finalize(self, _return_workspace, key,
                                         workspace)

    def result(self):
        """(nw,) float64 thermal flux of the visible disc, W m^-2 Hz^-1
        (emission._visible_flux of the intensities).

        Raises:
            RuntimeError: if the result was already taken.
        """
        if not self._release.alive:
            raise RuntimeError('this column_cuda result was already taken')
        out = self._ws.total.read(np.empty(self._nw, np.float64))
        self._keep = None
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
        Pending: its result() is emission._visible_flux of the column
        intensities.

    Raises:
        Unsupported: if the table rows the columns use do not fit in a
            block's shared memory.
        ValueError: if weight does not have one entry per column.
    """
    n_t, n_p, nw = tab[3].shape
    ntau = temperature_solve.shape[-1]
    ncol = int(np.prod(temperature_solve.shape[:-1]))
    if np.size(weight) != ncol:
        raise ValueError(f'weight has {np.size(weight)} columns; the '
                         f'temperatures have {ncol}')
    device = next(iter(tab[3].devices()))
    mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
    arrays = _inputs(bracket, dl, temperature_solve, tab[2], weight, real,
                     n_p=n_p, n_nodes=n_t * n_p)
    corner, cell, iface, rows, n_used, weight, scale, x0 = arrays
    n_used = int(n_used)  # waits for _inputs
    smem = max(n_used * (_WAVE + 1) * 4, _THREADS // _WARP * _WAVE * 8)
    if smem > mod.smem_max:
        raise Unsupported(f'the columns use {n_used} table rows: {smem} '
                          f'bytes of shared memory, over the {mod.smem_max} '
                          'a block has')
    _cuda.bind(device.local_hardware_id)
    n_blocks = -(-ncol // _THREADS)
    key = (device.local_hardware_id, n_blocks, nw)
    ws = _take_workspace(key)
    jax.block_until_ready((arrays, tab[3]))
    i32, ptr = ctypes.c_int, _cuda.ptr
    mod.launch('column_partial', (-(-nw // _WAVE), n_blocks), _THREADS, smem, [
        ptr(tab[3]),
        ptr(rows),
        _Layers(ptr(corner), ptr(cell), ptr(iface)),
        ptr(weight),
        ptr(scale),
        ptr(x0),
        ptr(ws.partial),
        i32(n_used),
        i32(ncol),
        i32(ntau),
        i32(nw),
        i32(nw)
    ])
    mod.launch('column_reduce', (-(-nw // _REDUCE_THREADS), 1),
               _REDUCE_THREADS, 0,
               [ptr(ws.partial),
                ptr(ws.total),
                i32(n_blocks), i32(nw)])
    return Pending(key, ws, nw, float(solid), (arrays, tab[3]))
