"""The limb emission sums as CUDA kernels (kernels/limb_emission.cu).

Transit3D.limb_emission's path on a GPU for float32, the log blend and no
clouds, deck or Doppler; sums_ffi also takes a gray kappa per pair (the
retrieval models' deck) and Doppler shifts of the crossings' cells. NVRTC
compiles the kernels at first use; the CUDA driver launches them in JAX's
context, on JAX's device arrays. Two ways in: LimbKernel launches eagerly
for one model, with its crossing layout built once; sums_ffi runs inside
jax.jit and jax.vmap (XLA custom calls, rt/_ffi.py) with every input, the
layout included, an operand of the call, and its reverse mode runs adjoint
kernels.
"""
import contextlib
import ctypes
import dataclasses
import threading

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from striker.rt import _cuda, _ffi

__all__ = ['supported', 'ffi_supported', 'LimbKernel', 'sums_ffi', 'row_limit',
           'Unsupported', 'release']

_SOURCE = _cuda.KERNELS / 'limb_emission.cu'
_NAMES = ('limb_stencils', 'limb_compact', 'limb_pack', 'limb_partial',
          'limb_partial_clouds', 'limb_partial_chord',
          'limb_partial_clouds_chord', 'limb_partial_bare',
          'limb_partial_clouds_bare', 'limb_chord_radius', 'limb_reduce',
          'limb_adjoint', 'limb_adjoint_cells')
# The kernel file's kWidth, kSlots, kMaxSlots (the slots with Doppler shifts)
# and kWave.
_WIDTH = 4
_SLOTS = 16
_MAX_SLOTS = 32
_WAVE = 16
# The kernel file's kHeadRows: limb_adjoint's sums per crossing before its
# slots'.
_HEAD_ROWS = 3
# The kernel file's 1 << kRefShift: a slot's table node and pixel share an
# int with its reference slot (reverse mode), so nodes x pixels stay under it.
_NODE_KEYS = 2**24
# The kernels that stage table rows in dynamic shared memory.
_SHARED_KERNELS = ('limb_partial', 'limb_partial_clouds', 'limb_partial_chord',
                   'limb_partial_clouds_chord', 'limb_partial_bare',
                   'limb_partial_clouds_bare', 'limb_adjoint')
# Wavelength tiles a block of limb_adjoint sums in float32 before the groups
# are summed in float64. More tiles: less memory (4 bytes per group, crossing
# and row) and more rounding. Fewer than about 300 blocks leave the GPU idle.
_GROUP_TILES = 128
# Rays per block of limb_partial and limb_adjoint, a multiple of _SUM_RAYS.
_THREADS = 128
# Rays per block of limb_partial with Doppler shifts, a multiple of
# _SUM_RAYS. Measured (docs/gpu.rst): the sums then take 5 to 10 ms less of
# 55 than with 128; 384 gains nothing and 512 half of it. Without shifts 128
# is as fast, and limb_adjoint is 15 % slower with 256. The cause was not
# found: a block's staged rows take 32 KB of shared memory with shifts
# against 20 to 22 without.
_SHIFT_THREADS = 256
# The kernel file's kSumRays: the rays a row of limb_partial's sums holds,
# whatever the block's size, so that size changes no sum's order.
_SUM_RAYS = 128
_STENCIL_THREADS = 256
_REDUCE_THREADS = 256
_INT32_MAX = 2**31 - 1  # the kernels index with int
# Relative excess of a crossing's float32 weighted mean T over the largest of
# its cells' (a few roundings).
_T_MEAN_ROUNDING = 1e-6
_T_FLOOR = 1.0  # K, the kernel file's kTempFloor
_FLT_TINY = float(np.finfo(np.float32).tiny)


class Unsupported(RuntimeError):
    """A case the kernels cannot do: the XLA path does it instead."""


def supported(model, clouds, deck, return_rays, table):
    """Whether LimbKernel runs for this limb_emission call: the opacity
    table on a GPU, a model without Doppler, a kappa blend in ln kappa
    ('state' or 'log', not 'linear'), float32, no clouds, deck or returned
    rays, and the NVRTC wheel importable.

    table is the opacity table array the kernels will read. Its device
    decides: the default device is wrong for a table on another device (a
    CPU table under jax.default_device on a GPU machine).
    """
    return (_cuda.on_gpu(table) and
            clouds is None and deck is None and not return_rays and
            not model.doppler and model.kappa_blend != 'linear' and
            np.dtype(model.dtype) == np.float32 and _cuda.nvrtc_available())


def ffi_supported(model, return_rays, table):
    """Whether sums_ffi runs for this limb_emission call: as supported, but
    with Doppler shifts, an opaque deck and clouds too (LimbKernel has none
    of them)."""
    return (_cuda.on_gpu(table) and not return_rays and
            model.kappa_blend != 'linear' and
            np.dtype(model.dtype) == np.float32 and _cuda.nvrtc_available())


_Layout, _Stencils, _Cells, _Shifts = (_cuda.pointers(n)
                                       for n in (3, 5, 6, 2))


@jax.jit
def _cell_arrays(prep, tav):
    """TableOpacity.prepare's brackets and the pairs' T, flat, in the
    kernels' dtypes: (m, q) int32, (w_temp, w_pres, shift, temp) float32."""
    m, wt, q, wp, shift = prep
    return (m.reshape(-1).astype(jnp.int32), q.reshape(-1).astype(jnp.int32),
            *(x.reshape(-1).astype(jnp.float32)
              for x in (wt, wp, shift, tav)))


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Where each ray's crossings sit in the kernels' order. It depends on
    the grid only (nl, nt and which crossings start a folded row's first
    ray), so it is built on the host and is the same for every call."""
    n_rows: int  # crossings of the layout
    n_rays: int
    n_steps: int  # crossings of the longest ray
    order: np.ndarray  # [step, ray] layout row; n_rows: an empty crossing
    steps: np.ndarray  # [ray] int32, the crossings of the ray
    pair: np.ndarray  # [ray] index of the ray's pair in area2's (pair, side)
    side: np.ndarray  # [ray] 0 for a pair's first ray (a), 1 for the other

    @property
    def n_x(self):
        """Crossings of all the rays: steps x rays."""
        return self.n_steps * self.n_rays


def _plan(first, nl, nt, n_slots=_SLOTS):
    """The _Plan of a layout of nl latitudes and nt levels.

    Args:
        first: (nf, nt + 1) bool, which crossings are a folded row's first
            ray's (Transit3D._limb_geometry).
        n_slots: Slots the kernels keep per crossing.

    Raises:
        ValueError: If first is not (ceil(nt / 2), nt + 1).
        Unsupported: If the kernels' int indices cannot address the
            crossings.
    """
    nf, p = -(-nt // 2), nt + 1
    first = np.asarray(first, bool)
    if first.shape != (nf, p):
        raise ValueError(f'first is {first.shape}, must be ({nf}, {p}) for '
                         f'nt {nt}')
    n_pairs = nl * 2 * nf
    n_rows = n_pairs * 2 * p
    n_rays = 2 * n_pairs
    # Each pair's crossings: the near side top-down, then the far side back
    # up; the layout's rows are (nl, limb, nf, side, p), the near side of
    # limb 0 (east) being side 0. A pair's first ray (a) takes the crossings
    # that first marks, the other (b) the rest.
    lay = np.arange(n_rows).reshape(nl, 2, nf, 2, p)
    limb = np.arange(2)[None, :, None]
    ll, ff = np.arange(nl)[:, None, None], np.arange(nf)[None, None, :]
    near = lay[ll, limb, ff, limb].reshape(n_pairs, p)
    far = lay[ll, limb, ff, 1 - limb].reshape(n_pairs, p)[:, ::-1]
    crossings = np.concatenate([near, far], 1)  # (pairs, 2 p)
    on_a = np.concatenate([first, first[:, ::-1]], 1)  # (nf, 2 p)
    # Lanes take the rays f-major, then by ray (a or b): a warp's lanes then
    # share their crossings' places, and see similar optical depths (so
    # skip together).
    ray_f, ray_side, ray_l2 = (a.reshape(-1) for a in np.meshgrid(
        np.arange(nf), np.arange(2), np.arange(nl * 2), indexing='ij'))
    mine = on_a[ray_f] == (ray_side == 0)[:, None]  # (rays, 2 p)
    steps = mine.sum(1)
    n_steps = int(steps.max())
    # (rays, n_steps) layout rows, padded with an empty crossing.
    rank = np.cumsum(mine, 1) - 1
    order = np.full((n_rays, n_steps), n_rows)
    ray_of, col = np.nonzero(mine)
    pair = ray_l2 * nf + ray_f
    order[ray_of, rank[ray_of, col]] = crossings[pair][ray_of, col]
    if n_steps * n_rays * n_slots > _INT32_MAX:
        raise Unsupported(
            f'{n_steps * n_rays} limb crossings, over the '
            f'{_INT32_MAX // n_slots} the kernels\' int indices can address: '
            'use fewer latitudes or levels')
    return _Plan(n_rows, n_rays, n_steps,
                 np.ascontiguousarray(order.T, np.int32),
                 steps.astype(np.int32), pair, ray_side)


def _ordered_layout(idx, wts, area2, plan):
    """The crossings' cells, weights and the rays' areas, in the kernels'
    order (a gather by the plan).

    Args:
        idx: (n_rows, <= 4) the layout's crossing cells (Transit3D arrs).
        wts: (n_rows, <= 4) their weights [m].
        area2: (nl, 2 [limb], nf, 2) each pair's two rays' areas / r_star^2.
        plan: The layout's _Plan.

    Returns:
        (cell, what, wsum, area): (steps, rays, 4) int32 cells, (steps,
        rays, 4) float32 weights normalized to sum to 1 (0 for an empty
        crossing), (steps, rays) float32 their total [m] and (rays,)
        float64 areas.

    Raises:
        ValueError: If idx and wts do not fit the plan.
    """
    idx, wts = jnp.asarray(idx), jnp.asarray(wts, jnp.float32)
    if (idx.ndim != 2 or idx.shape[0] != plan.n_rows or
            wts.shape != idx.shape or idx.shape[1] > _WIDTH):
        raise ValueError(f'idx {idx.shape} and wts {wts.shape} must be '
                         f'({plan.n_rows}, <= {_WIDTH}) for this grid')
    # Fewer cells per crossing (no latitude drift): zero-weight padding.
    pad = ((0, 0), (0, _WIDTH - idx.shape[1]))
    idx, wts = jnp.pad(idx, pad), jnp.pad(wts, pad)
    idx = jnp.concatenate([idx, jnp.zeros((1, _WIDTH), idx.dtype)])
    wts = jnp.concatenate([wts, jnp.zeros((1, _WIDTH), jnp.float32)])
    # Summed in order, as numpy sums four floats.
    wsum = ((wts[:, 0] + wts[:, 1]) + wts[:, 2]) + wts[:, 3]
    pos = wsum > 0
    # Normalized as _limb_kernel normalizes them (float32). The quotient is
    # formed in float64, where it rounds correctly to float32 (as numpy's
    # float32 division does; XLA's on a GPU is not always correctly rounded).
    # The barrier keeps XLA from fusing it back into a float32 division.
    num, den = jax.lax.optimization_barrier(
        (wts.astype(jnp.float64),
         jnp.where(pos, wsum, jnp.float32(1.0)).astype(jnp.float64)))
    what = jnp.where(pos[:, None], (num / den[:, None]).astype(jnp.float32),
                     jnp.float32(0.0))
    area = jnp.asarray(area2, jnp.float64).reshape(-1, 2)[plan.pair, plan.side]
    return (idx[plan.order].astype(jnp.int32), what[plan.order],
            wsum[plan.order], area)


def _ordered(values, plan, dtype):
    """(n_rows, <= 4) values of the crossings' cells in the kernels' order,
    (steps, rays, 4) in dtype: 0 for a missing cell and an empty crossing."""
    values = jnp.asarray(values, dtype)
    values = jnp.pad(values, ((0, 1), (0, _WIDTH - values.shape[1])))
    return values[plan.order]


@jax.jit
def _b_bound(temp, pref, x0, others):
    """B at the call's largest T, floored at the smallest normal float32:
    (nw,) float32, an upper bound of every crossing's B that limb_partial's
    skip needs. B grows with T, and the crossings' T are means of the
    pairs'; the margin covers the rounding of those means. (Floored: the
    bound must also hold where B is subnormal or 0, as rounded in the
    kernels.) Not finite if B is not at that T; NaN if temp or one of the
    arrays in others (the call's other per-crossing inputs) holds a NaN,
    which turns the skip off so the NaN reaches the sums."""
    t_max = jnp.maximum(
        jnp.max(temp).astype(jnp.float64) * (1.0 + _T_MEAN_ROUNDING), _T_FLOOR)
    inv_t_max = (1.0 / t_max).astype(jnp.float32)
    bound = jnp.maximum(pref / jnp.expm1(x0 * inv_t_max), _FLT_TINY)
    has_nan = jnp.any(jnp.stack([jnp.isnan(x).any() for x in others]))
    return jnp.where(has_nan, jnp.nan, bound)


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
        plan = _plan(first, nl, nt)
        self.n_rays, self.n_x = plan.n_rays, plan.n_x
        self.n_nodes = int(n_nodes)
        self.device = device
        layout = _ordered_layout(idx, wts, area2, plan)
        cell, what, wsum, area = (np.asarray(x) for x in layout)
        self.blocks = -(-self.n_rays // _THREADS)
        self._mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
        _cuda.bind(device.local_hardware_id)
        self._bufs = []
        self._nw = None
        self.partial = self.total = self.b_max = None
        self._lock = threading.Lock()
        try:
            keep, buf = self._keep, _cuda.Buffer
            self.layout = _Layout(*(_cuda.ptr(keep(buf.of(a)))
                                    for a in (cell, what, wsum)))
            self.steps = keep(buf.of(plan.steps))
            self.area = keep(buf.of(area))
            self.stencils = _Stencils(*(_cuda.ptr(keep(buf(self.n_x * 4 * k)))
                                        for k in (1, _SLOTS, _SLOTS, 1, 1)))
            self.used, self.remap, self.list = (keep(buf(self.n_nodes * 4))
                                                for _ in range(3))
            self.n_used = keep(buf(4))
            self.heads = keep(buf(self.n_x * 16))
            self.slots = keep(buf(self.n_x * _SLOTS * 8))
        except Exception:
            self.close()
            raise

    def _keep(self, buf):
        self._bufs.append(buf)
        return buf

    def close(self):
        """Frees the device buffers."""
        if self._bufs:
            _cuda.bind(self.device.local_hardware_id)
        while self._bufs:
            self._bufs.pop().free()

    def _sums_buffers(self, nw):
        """The partial and total sums' buffers for nw wavelengths."""
        if self._nw != nw:
            for buf in (self.partial, self.total, self.b_max):
                if buf is not None:
                    self._bufs.remove(buf)
                    buf.free()
            self.partial = self._keep(_cuda.Buffer(self.blocks * nw * 8))
            self.total = self._keep(_cuda.Buffer(nw * 8))
            self.b_max = self._keep(_cuda.Buffer(nw * 4))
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
        b_max = np.asarray(_b_bound(cells[5], pref, x0, cells[2:5]))
        if not np.all(np.isfinite(b_max)):
            n_bad = b_max.size - np.count_nonzero(np.isfinite(b_max))
            raise Unsupported(
                f"B(T) is not finite at {n_bad} of {b_max.size} wavelengths "
                "at the call's largest T, or an input is NaN: check the "
                'temperatures and the wavelength grid for NaN, inf or values '
                'far out of range')
        # (One call at a time: the buffers are the kernel's own.)
        with self._lock:
            _cuda.bind(self.device.local_hardware_id)
            n_x = self.n_x
            i32 = ctypes.c_int
            self.used.zero(self.n_nodes)
            launch, ptr = self._mod.launch, _cuda.ptr
            launch('limb_stencils', (-(-n_x // _STENCIL_THREADS), 1),
                   _STENCIL_THREADS, 0, [
                       self.layout,
                       _Cells(*(ptr(c) for c in cells)),
                       _Shifts(0, 0),  # no Doppler shifts: pad 0
                       self.stencils,
                       ptr(self.used),
                       i32(n_x),
                       i32(self.n_rays),
                       i32(n_p),
                       i32(0),
                       i32(0)  # no slots of weight 0
                   ])
            launch('limb_compact', (1, 1), 1, 0, [
                ptr(self.used),
                ptr(self.remap),
                ptr(self.list),
                ptr(self.n_used),
                i32(self.n_nodes)
            ])
            launch('limb_pack', (-(-n_x // _STENCIL_THREADS), 1),
                   _STENCIL_THREADS, 0, [
                       self.stencils,
                       ctypes.c_uint64(0),  # no gray cloud
                       ptr(self.remap),
                       ptr(self.heads),
                       ptr(self.slots),
                       i32(n_x),
                       i32(self.n_rays),
                       i32(0),
                       i32(0)
                   ])
            n_used = int(self.n_used.read(np.zeros(1, np.int32))[0])
            smem = _cuda.tile_bytes(n_used, _WAVE, _THREADS)
            room = self._mod.max_dynamic_shared('limb_partial')
            if smem > room:
                raise Unsupported(
                    f'the limb uses {n_used} table rows: {smem} bytes of '
                    f'shared memory, over the {room} a block has left after '
                    'its static arrays')
            self._sums_buffers(nw)
            self.b_max.write(b_max)  # (b_max stays alive until the read)
            launch('limb_partial', (-(-nw // _WAVE), self.blocks), _THREADS,
                   smem, [
                       ptr(tab),
                       ptr(self.list),
                       ptr(self.heads),
                       ptr(self.slots),
                       ptr(self.steps),
                       ptr(self.area),
                       ptr(pref),
                       ptr(x0),
                       ptr(self.b_max),
                       ptr(self.n_used),
                       ptr(self.partial),
                       i32(self.n_rays),
                       i32(nw),
                       i32(nw_pad),
                       i32(n_used),
                       i32(0)
                   ])
            launch('limb_reduce', (-(-nw // _REDUCE_THREADS), 1),
                   _REDUCE_THREADS, 0, [ptr(self.partial),
                       ptr(self.total),
                       i32(self.blocks),
                       i32(nw)])
            return self.total.read(np.empty(nw, np.float64))


def _i32(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.int32)


def _f32(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.float32)


def _f64(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.float64)


@dataclasses.dataclass(frozen=True)
class _Launch:
    """The fixed values of one sums_ffi call's launches."""
    mod: _cuda.Module
    plan: _Plan
    n_p: int  # pressure nodes of the table
    n_nodes: int  # rows of the table
    nw: int
    nw_pad: int
    max_rows: int
    has_gray: bool
    pad: int  # Doppler padding of the table, 0 without shifts
    smem: int  # the most dynamic shared memory of a block, bytes
    has_surface: bool = False  # crossings that emit at a given temperature
    n_cloud_slots: int = 0  # cloud slots a crossing has room for
    radius: bool = False  # the call also returns the emitting radius
    threads: int = _THREADS  # rays per block of the sums' kernels

    @property
    def n_slots(self):
        return _MAX_SLOTS if self.pad else _SLOTS

    def blocks(self, threads):
        return -(-self.plan.n_rays // threads)

    def shared_count(self, n_used, threads):
        return (n_used, _cuda.tile_row_bytes(_WAVE, self.pad),
                _cuda.tile_bytes(0, _WAVE, threads, self.pad))


def _packed(call, layout, cells, shifts, gray_depth, keep, surface_inv=None):
    """Packs the crossings for limb_partial and limb_adjoint: limb_stencils,
    limb_compact and limb_pack.

    Args:
        call: The call's _Launch.
        layout: (cell, what, wsum) of _ordered_layout.
        cells: _cell_arrays.
        shifts: (pixel, fraction) in the kernels' order.
        gray_depth: The crossings' gray optical depths.
        keep: Whether a table node of weight 0 keeps its slot (reverse
            mode).
        surface_inv: None, or (steps, rays) float32 1 / T [1/K] of the
            crossings that emit at a given temperature, 0 for the others.

    Returns:
        (heads, slots, rows, n_used): the packed crossings, the table rows
        they use and the count of those.
    """
    plan, n_slots, fn = call.plan, call.n_slots, call.mod.fn
    n_steps, n_rays, n_x = plan.n_steps, plan.n_rays, plan.n_x
    blocks_x = -(-n_x // _STENCIL_THREADS)
    # `used` and the stencils start at zero: the kernel sets only the rows
    # and slots it uses.
    count, node, weight, offset, inv_temp, used = _ffi.launch(
        fn['limb_stencils'], (blocks_x,), (_STENCIL_THREADS,),
        (*layout, *cells, *shifts),
        (_i32(n_steps, n_rays), _i32(n_steps, n_slots, n_rays),
         _f32(n_steps, n_slots, n_rays), _f32(n_steps, n_rays),
         _f32(n_steps, n_rays), _i32(call.n_nodes)),
        scalars=(n_x, n_rays, call.n_p, call.pad, int(keep)),
        zero_outputs=True)
    if surface_inv is not None:
        inv_temp = jnp.where(surface_inv > 0, surface_inv, inv_temp)
    remap, rows, n_used = _ffi.launch(
        fn['limb_compact'], (1,), (1,), (used,),
        (_i32(call.n_nodes), _i32(call.n_nodes), _i32(1)),
        scalars=(call.n_nodes,))
    heads, slots = _ffi.launch(
        fn['limb_pack'], (blocks_x,), (_STENCIL_THREADS,),
        (count, node, weight, offset, inv_temp, gray_depth, remap),
        (_i32(n_steps, n_rays, 4), _i32(n_steps, n_slots, n_rays, 2)),
        scalars=(n_x, n_rays, int(call.has_gray), call.pad))
    return heads, slots, rows, n_used


# The operands of _limb_sums' function that have no gradient.
_FIXED = ('the crossings\' cells', 'the T brackets', 'the P brackets',
          'the Doppler pixels', 'the opacity table', 'the wavelengths',
          'the wavelengths', 'the bound of B', 'the surface temperatures',
          'the clouds', 'the clouds', 'the clouds\' table', 'the clouds',
          'the levels\' radii', 'the limb arcs', 'the radius floors')


def _limb_sums(call):
    """The limb kernels as a function of their per-call arrays, with the
    adjoint kernels as its reverse mode.

    Args:
        call: The call's _Launch.

    Returns:
        f(what, wsum, w_temp, w_pres, shift, temp, fraction, gray_depth,
        area, cell, m, q, pixel, tab, pref, x0, b_max, surface_inv,
        cloud_count, cloud_slot, cloud_table, cloud_weight, r_level, band,
        floor) -> (nw,) float64 limb sums; with call.radius, (sums, (nw,)
        float64 emitting radius [m]). The arrays are _ordered_layout's,
        _cell_arrays' and the shifts, gray depths and surface temperatures
        (_packed) in the kernels' order, then the clouds' (_cloud_slots; the
        kernels read the weights' bits from cloud_slot, and cloud_weight is
        an operand so that a gradient in the cloud fields raises and is not
        a silent 0), then limb_chord_radius' float64 arrays (read only with
        call.radius).
        Reverse mode gives the cotangents
        of the first nine (fraction's and gray_depth's only where the call
        has them); a gradient with respect to one of the others, or of a
        call with a surface, with clouds or with the radius, raises
        TypeError.
    """
    mod, plan, nw, pad = call.mod, call.plan, call.nw, call.pad
    n_steps, n_rays, n_x = plan.n_steps, plan.n_rays, plan.n_x
    tiles = -(-nw // _WAVE)

    def sums(what, wsum, w_temp, w_pres, shift, temp, fraction, gray_depth,
             area, cell, m, q, pixel, tab, pref, x0, b_max, surface_inv,
             cloud_count, cloud_slot, cloud_table, cloud_weight, r_level,
             band, floor):
        del cloud_weight
        heads, slots, rows, n_used = _packed(
            call, (cell, what, wsum), (m, q, w_temp, w_pres, shift, temp),
            (pixel, fraction), gray_depth, keep=False,
            surface_inv=surface_inv if call.has_surface else None)
        name, operands = 'limb_partial', (tab, rows, heads, slots, plan.steps,
                                          area, pref, x0, b_max, n_used)
        scalars = (n_rays, nw, call.nw_pad, call.max_rows, pad)
        if call.n_cloud_slots:
            name = 'limb_partial_clouds'
            operands += (cloud_count, cloud_slot, cloud_table)
            scalars += (call.n_cloud_slots, cloud_table.shape[1])
        threads = call.threads
        blocks = call.blocks(threads)
        sum_rows = blocks * (threads // _SUM_RAYS)
        results = (_f64(sum_rows, nw),)
        nt, n_l2 = r_level.shape[0], 2 * band.shape[0]
        if call.radius:
            # Each ray's optical depth: 4 bytes a ray and wavelength. A
            # surface's depth is left out of it: the radius' floor is the
            # surface.
            name += '_bare' if call.has_surface else '_chord'
            results += (_f32(n_l2 * nt, nw),)
            scalars += (nt, n_l2)
        partial, *chord = _ffi.launch(
            mod.fn[name], (tiles, blocks), (threads,), operands,
            results, scalars=scalars, shared_bytes=call.smem,
            shared_count=call.shared_count(n_used, threads))
        total, = _ffi.launch(
            mod.fn['limb_reduce'], (-(-nw // _REDUCE_THREADS),),
            (_REDUCE_THREADS,), (partial,), (_f64(nw),),
            scalars=(sum_rows, nw))
        if not call.radius:
            return total
        radius, = _ffi.launch(
            mod.fn['limb_chord_radius'], (-(-nw // _REDUCE_THREADS),),
            (_REDUCE_THREADS,), (*chord, r_level, band, floor, n_used),
            (_f64(nw),), scalars=(nw, nt, n_l2, call.max_rows))
        return total, radius

    def forward(*operands):
        if call.has_surface:
            # The adjoint kernels take each crossing's temperature from its
            # cells; a surface's is another function of them.
            raise TypeError(
                'the limb kernels have no gradient for crossings with a '
                'surface temperature (an opaque deck as a hard surface): '
                'take that gradient on the XLA path')
        if call.n_cloud_slots:
            raise TypeError(
                'the limb kernels have no gradient for a call with clouds: '
                'take that gradient on the XLA path')
        if call.radius:
            raise TypeError(
                'the limb kernels have no gradient for a call that returns '
                'the emitting radius: take that gradient on the XLA path')
        for name, x in zip(_FIXED, operands[9:]):
            if x.perturbed:
                raise TypeError(
                    f'the limb kernels have no gradient with respect to '
                    f'{name}: take that gradient on the XLA path')
        values = tuple(x.value for x in operands)
        return sums(*values), values

    def backward(values, cotangent):
        if isinstance(cotangent, SymbolicZero):
            return (None,) * len(values)
        (what, wsum, w_temp, w_pres, shift, temp, fraction, gray_depth, area,
         cell, m, q, pixel, tab, pref, x0, b_max, *fixed) = values
        layout, cells = (cell, what, wsum), (m, q, w_temp, w_pres, shift, temp)
        heads, slots, rows, n_used = _packed(
            call, layout, cells, (pixel, fraction), gray_depth, keep=True)
        groups = -(-tiles // _GROUP_TILES)
        per = _HEAD_ROWS + call.n_slots
        partial, by_ray = _ffi.launch(
            mod.fn['limb_adjoint'], (groups, call.blocks(_THREADS)),
            (_THREADS,),
            (tab, rows, heads, slots, plan.steps, area, pref, x0, b_max,
             jnp.asarray(cotangent, jnp.float64), n_used),
            (_f32(groups, n_steps, per, n_rays), _f64(groups, n_rays)),
            scalars=(n_rays, nw, call.nw_pad, call.max_rows, pad, n_steps,
                     _GROUP_TILES),
            shared_bytes=call.smem,
            shared_count=call.shared_count(n_used, _THREADS),
            zero_outputs=True)
        per_cell = _f64(n_steps, n_rays, _WIDTH)
        (by_what, by_w_temp, by_w_pres, by_shift, by_temp, by_fraction,
         by_wsum, by_gray) = _ffi.launch(
             mod.fn['limb_adjoint_cells'], (-(-n_x // _STENCIL_THREADS),),
             (_STENCIL_THREADS,), (*layout, *cells, pixel, fraction, partial),
             (per_cell,) * 5 + (per_cell if pad else _f64(1),
                                _f64(n_steps, n_rays), _f64(n_steps, n_rays)),
             scalars=(n_x, n_rays, call.n_p, pad, groups, n_steps))

        def over_crossings(by_crossing):
            # A cell's cotangent: the sum over the crossings it is in.
            total = jnp.zeros(w_temp.shape, jnp.float64).at[
                cell.reshape(-1)].add(by_crossing.reshape(-1))
            return total.astype(jnp.float32)

        f32 = jnp.float32
        return (by_what.astype(f32), by_wsum.astype(f32),
                *(over_crossings(x)
                  for x in (by_w_temp, by_w_pres, by_shift, by_temp)),
                by_fraction.astype(f32) if pad else None,
                by_gray.astype(f32) if call.has_gray else None,
                by_ray.sum(0), *(None,) * (8 + len(fixed)))

    sums_vjp = jax.custom_vjp(sums)
    sums_vjp.defvjp(forward, backward, symbolic_zeros=True)
    return sums_vjp


def _block_room(table):
    """The loaded limb kernels and the dynamic shared memory a block of the
    sums' kernel and of the adjoint kernel has, bytes.

    Raises:
        Unsupported: If the table is not on one GPU or NVRTC is missing.
    """
    device = _cuda.device_of(table)
    if (device is None or device.platform != 'gpu' or
            not _cuda.nvrtc_available()):
        raise Unsupported(
            'the limb kernels need NVRTC and a table on one GPU; the table '
            f'is on {device or "several devices"}')
    mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
    return mod, min(mod.max_dynamic_shared(k) for k in _SHARED_KERNELS)


def row_limit(table, pad=0):
    """Counts the table rows sums_ffi can stage in a block's shared memory.

    Args:
        table: The (nT, nP, nw_pad) log10 kappa table the kernels will read.
        pad: Pixels the table is padded by on each side for Doppler shifts
            (0: a call without shifts).

    Returns:
        The largest max_table_rows sums_ffi takes for this table, an int: at
        most the table's rows.

    Raises:
        Unsupported: If the table is not on one GPU or NVRTC is missing.
    """
    return min(table.shape[0] * table.shape[1],
               _block_room(table)[1] // _cuda.tile_row_bytes(_WAVE, pad))


def _cloud_slots(clouds, idx, wts, plan, nw):
    """The crossings' cloud slots for limb_partial_clouds (its CloudSlots).

    Args:
        clouds: sums_ffi's (field, row, table).
        idx: (n_rows, <= 4) the layout's crossing cells.
        wts: (n_rows, <= 4) their weights [m].
        plan: The layout's _Plan.
        nw: Wavelengths of the call.

    Returns:
        (count, slot, table, weight): (steps, rays) int32 slots to read per
        crossing, (steps, slots, rays, 2) int32 (table row, the bits of the
        float32 weight [m] x field [1/m]), the (rows, >= nw) float32 table
        and the weights (for the NaN check of the bound of B).

    Raises:
        ValueError: If the arrays do not fit each other.
        Unsupported: If the kernels' int indices cannot address the slots.
    """
    field, row, table = clouds
    idx, wts = jnp.asarray(idx), jnp.asarray(wts, jnp.float32)
    field = jnp.asarray(field, jnp.float32)
    field = field.reshape(field.shape[0], -1)
    row = jnp.asarray(row).reshape(field.shape[0], -1).astype(jnp.int32)
    if (row.shape != field.shape or table.ndim != 2 or table.shape[1] < nw or
            table.dtype != jnp.float32):
        raise ValueError(
            f'clouds is (field {jnp.shape(clouds[0])}, row '
            f'{jnp.shape(clouds[1])}, table {table.shape} {table.dtype}): '
            'field and row must be (ncloud,) + the pairs\' shape, and table '
            f'float32 (rows, >= {nw} wavelengths)')
    n_slots = idx.shape[1] * field.shape[0]
    if plan.n_x * n_slots > _INT32_MAX:
        raise Unsupported(
            f'{plan.n_x} limb crossings with {n_slots} cloud slots each are '
            f'over the {_INT32_MAX} the kernels\' int indices can address: '
            'use fewer clouds, latitudes or levels')
    # (crossing, cell, cloud): the cell's weight times each cloud's field
    # there, and that cloud's table row.
    weight = (wts[:, :, None] * field.T[idx]).reshape(-1, n_slots)
    rows = row.T[idx].reshape(-1, n_slots)
    slot = jnp.stack([rows, jax.lax.bitcast_convert_type(weight, jnp.int32)],
                     -1)
    used = jnp.where(weight != 0, jnp.arange(1, n_slots + 1), 0).max(1)
    # (An empty crossing is the row after the last.)
    slot = jnp.concatenate([slot, jnp.zeros((1, n_slots, 2), jnp.int32)])
    used = jnp.concatenate([used, jnp.zeros(1, used.dtype)])
    return (used[plan.order].astype(jnp.int32),
            jnp.moveaxis(slot[plan.order], 2, 1), table, weight)


def sums_ffi(tab, prep, tav, pref, x0, idx, wts, area2, first, *,
             max_table_rows=None, gray=None, shift=None, surface=None,
             clouds=None, radius=None):
    """The limb sums at every wavelength, as XLA custom calls: usable inside
    jax.jit, jax.vmap and jax.lax.map, with every input an operand.

    The same kernels as LimbKernel.sums on the same arrays: the results
    agree bit for bit, under jit too, when the crossing layout is the
    model's. Each call allocates its stencils (about 300 bytes per crossing,
    per vmapped sample; twice that with Doppler shifts). The first call of
    the process builds the FFI launcher (rt/_ffi).

    Device limit: the kernels are loaded on the table's device. Under jit,
    vmap or lax.map the table is a tracer, which names no device, so they
    are loaded on the default device (jax.default_device, else the first)
    and the program must run there. With several GPUs, make the table's GPU
    the default; under a default device that is not a GPU this raises
    Unsupported, even if the table is on a GPU.

    Shared memory sets the speed (the whole table's is 2.7x slower than
    that of the rows a call uses; production grid, RTX 6000 Ada), so the
    launcher reads the count of rows the call uses back from the device and
    sizes each launch for it (_ffi.launch, shared_count). max_table_rows is
    only the limit: if the call uses more rows, every sum is NaN (nothing
    else can signal it in jit).

    Reverse mode (jax.grad, jax.vjp) runs adjoint kernels: the gradient
    with respect to prep's weights and shift, tav, wts, area2, gray and the
    shift's fraction walks each ray twice more and stores nothing per
    wavelength. Its work array is 4 bytes times the crossings, a crossing's
    slots plus 3, and the groups of _GROUP_TILES wavelength tiles. The
    bracket indices, idx and the shift's pixel are integers. A gradient
    with respect to the table, pref or x0 raises TypeError, as forward mode
    does. Each cotangent is float32: within 4e-5 of its largest entry of the
    float64 kernel's on the cases of tests/test_ffi_emission_gradients.py
    (see kernels/limb_emission.cu). The
    gradient can use more table rows than the sums: a node of weight 0 (a
    cell on a table node, a Doppler shift of whole pixels) is not read for
    the sums, and its row is for the gradient. Over max_table_rows the
    gradient is NaN. A cell's cotangents sum its crossings' with XLA's
    scatter, whose order is not fixed: summed in float64 and rounded to
    float32, they almost always repeat bit for bit.

    Args:
        tab: (nT, nP, nw_pad) float32 log10 kappa table on the device; with
            shift, nw_pad is at least nw + 2 pad and wavelength i is at
            pixel i + pad (TableOpacity.pad).
        prep: TableOpacity.prepare of the pairs: (m, w_temp, q, w_pres,
            shift) arrays of the same shape.
        tav: The pairs' temperatures [K], as many as prep's cells.
        pref: (nw,) float32 2 h nu^3 / c^2.
        x0: (nw,) float32 h nu / k [K].
        idx: (n_rows, <= 4) int the layout's crossing cells, as indices
            into the flattened prep (Transit3D arrs; Limb.layout in
            retrieval/emission_limb.py).
        wts: (n_rows, <= 4) their weights [m].
        area2: (nlat, 2 [limb], nf, 2) float64 each pair's two rays' areas /
            r_star^2.
        first: (nf, nt + 1) bool numpy array, which crossings are a folded
            row's first ray's (Transit3D._limb_geometry). Fixed: it shapes
            the program.
        max_table_rows: Most table rows (of nT x nP) a call may use; None:
            all of them. It must fit in a block's shared memory, for the
            sums' kernel and for the gradient's.
        gray: None, or the pairs' float32 gray kappa [1/m] (prep's shape):
            a crossing's cells add theirs, weighted by their path lengths,
            to its optical depth (a gray cloud deck, as _limb_kernel's
            linear term).
        shift: None, or (pixel, fraction, pad), the Doppler shifts of the
            crossings' cells: at wavelength i a cell's ln kappa is (1 -
            fraction) times the table's at i + pixel plus fraction times
            that at i + pixel + 1. pixel is idx's shape, int, clipped to
            [-pad, pad - 1] as fast_transit.doppler_rows clips it; fraction
            is idx's shape, float32; pad is the int count of pixels the
            table is padded by on each side.
        surface: None, or (depth, temperature, covered), each (n_rows,): an
            opaque deck as a hard surface (fast_transit.limb_surface).
            depth is the float32 optical depth the deck adds to each
            crossing; a crossing with covered (bool) emits at temperature
            [K], that of the surface its ray meets there, in place of its
            cells' mean. A call with a surface has no reverse mode
            (TypeError).
        clouds: None, or (field, row, table), clouds whose extinction
            depends on the wavelength: field is (ncloud,) + prep's shape,
            float32 [1/m]; row the same shape, int, each cloud's row of
            table in the pair; table (rows, >= nw) float32 on the device,
            extinction per unit field. A crossing's cells add field x
            table[row, wavelength], weighted by their path lengths, to its
            optical depth (_limb_kernel's klin term). A call with clouds has
            no reverse mode (TypeError).
        radius: None, or (r_level, band, r_core, r_floor), to also return
            the radius where the rays' optical depth reaches 2/3, as
            rt.emission.tau_radius forms it from the same crossings: r_level
            (nt,) the levels' radii [m], top first; band (nlat,) the limb arc
            of each latitude [rad]; r_core the radius taken where no ray
            reaches 2/3 [m]; r_floor a scalar or (nlat, 2), the radius that
            bounds each latitude and limb from below [m] (tau_radius' r_deck).
            The walk then follows every ray to its end and keeps its optical
            depth: 4 bytes per ray and wavelength (nlat x 2 x nt x nw) for
            the call. With a surface the kept depth leaves the surface's
            out, as Transit3D.tau without a deck does: r_floor is then the
            surface's radius (gray cannot be given too). The sums' bits do
            not change. Such a call has no reverse mode (TypeError).

    Returns:
        (nw,) float64 sum over the limb rays of I * (projected area) /
        r_star^2 [W m^-2 Hz^-1 sr^-1]; with radius, (sums, (nw,) float64
        radius [m]). Over max_table_rows the radius is NaN, as the sums.

    Raises:
        Unsupported: If the table is not on a GPU, NVRTC is missing, the
            rows do not fit in a block's shared memory, or there are too
            many crossings or table rows for the kernels' int indices.
        ValueError: If an argument does not fit the others.
    """
    pad = 0 if shift is None else int(shift[2])
    n_slots = _SLOTS if shift is None else _MAX_SLOTS
    n_t, n_p, nw_pad = tab.shape
    nw, n_nodes = pref.shape[0], n_t * n_p
    if n_nodes * (2 * pad + 1) > _NODE_KEYS:
        raise Unsupported(
            f'{n_nodes} table rows at {2 * pad + 1} pixels (a Doppler pad of '
            f'{pad}) are over the {_NODE_KEYS} the limb kernels can index: '
            'use a table of fewer (T, P) nodes or a smaller pad')
    for name, x in (('tab', tab), ('pref', pref), ('x0', x0)):
        if x.dtype != jnp.float32:
            raise ValueError(f'{name} must be float32; it is {x.dtype}')
    if x0.shape != pref.shape or pref.ndim != 1 or nw_pad < nw + 2 * pad:
        raise ValueError(f'tab {tab.shape}, pref {pref.shape} and x0 '
                         f'{x0.shape} must be (nT, nP, nw_pad), (nw,) and '
                         f'(nw,) with nw + {2 * pad} (the Doppler padding) '
                         '<= nw_pad')
    if not jax.config.jax_enable_x64:
        raise ValueError('sums_ffi needs float64 (areas, weights): enable '
                         'jax_enable_x64, as importing striker does')
    max_rows = n_nodes if max_table_rows is None else int(max_table_rows)
    if not 1 <= max_rows <= n_nodes:
        raise ValueError(f'max_table_rows is {max_table_rows}, must be in '
                         f'[1, {n_nodes}] (the table\'s rows)')
    mod, room = _block_room(tab)
    threads = _SHIFT_THREADS if pad else _THREADS
    smem = _cuda.tile_bytes(max_rows, _WAVE, threads, pad)
    if smem > room:
        raise Unsupported(
            f'{max_rows} table rows need {smem} bytes of shared memory, over '
            f'the {room} a block has left after its static arrays: allow '
            'fewer table rows (max_table_rows; Emission3D derives it from '
            'temperature_range)')
    for kernel in _SHARED_KERNELS:
        mod.allow_shared(kernel, smem)

    nl = area2.shape[0]
    plan = _plan(first, nl, first.shape[1] - 1, n_slots)
    cell, what, wsum, area = _ordered_layout(idx, wts, area2, plan)
    cells = _cell_arrays(prep, tav)
    # (Not read without shifts.)
    pixel, fraction = jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.float32)
    if shift is not None:
        pixel, fraction = (jnp.asarray(x) for x in shift[:2])
        if not (pixel.shape == fraction.shape == jnp.shape(idx) and pad > 0):
            raise ValueError(
                f'shift is (pixel {pixel.shape}, fraction {fraction.shape}, '
                f'pad {pad}); it must have the shape of idx, '
                f'{jnp.shape(idx)}, and a pad of at least 1')
        pixel = _ordered(jnp.clip(pixel, -pad, pad - 1), plan, jnp.int32)
        fraction = _ordered(fraction, plan, jnp.float32)
    if gray is None:
        gray_depth = jnp.zeros(1, jnp.float32)  # not read
    elif jnp.shape(gray) != prep[0].shape:
        raise ValueError(f'gray {jnp.shape(gray)} must have the shape of '
                         f'prep, {prep[0].shape}: one kappa per pair')
    else:
        # (Gathered in float64 and cast back, the same values: reverse mode
        # then sums a pair's crossings in float64, as _limb_sums does.)
        kappa = jnp.asarray(gray, jnp.float32).astype(jnp.float64)
        depth = jnp.einsum('rw,rw->r', jnp.asarray(wts, jnp.float32),
                           kappa.reshape(-1)[idx].astype(jnp.float32))
        # (An empty crossing is the row after the last.)
        gray_depth = jnp.concatenate([depth,
                                      jnp.zeros(1, jnp.float32)])[plan.order]
    surface_inv = jnp.zeros(1, jnp.float32)  # not read
    hottest = cells[5]
    if surface is not None:
        depth, at_surface, covered = (jnp.asarray(x) for x in surface)
        if not depth.shape == at_surface.shape == covered.shape == (
                plan.n_rows,):
            raise ValueError(
                f'surface is (depth {depth.shape}, temperature '
                f'{at_surface.shape}, covered {covered.shape}); each must be '
                f'({plan.n_rows},), one value per crossing')

        def ordered(per_crossing):
            # (An empty crossing is the row after the last.)
            return jnp.concatenate([per_crossing.astype(jnp.float32),
                                    jnp.zeros(1, jnp.float32)])[plan.order]

        deck_depth = ordered(depth)
        gray_depth = deck_depth if gray is None else gray_depth + deck_depth
        # 1 / max(T, 1 K) rounded from float64, as limb_stencils rounds it.
        inverse = 1.0 / jnp.maximum(at_surface.astype(jnp.float64), _T_FLOOR)
        surface_inv = ordered(jnp.where(covered, inverse, 0.0))
        hottest = jnp.concatenate([
            hottest, jnp.where(covered, at_surface, 0.0).astype(jnp.float32)])
    cloud_count = jnp.zeros(1, jnp.int32)  # not read
    cloud_slot, cloud_table = jnp.zeros((1, 2), jnp.int32), pref
    cloud_weight = jnp.zeros(1, jnp.float32)
    n_cloud_slots = 0
    if clouds is not None:
        cloud_count, cloud_slot, cloud_table, cloud_weight = _cloud_slots(
            clouds, idx, wts, plan, nw)
        n_cloud_slots = cloud_slot.shape[1]
    # An infinite bound (T beyond float32's B) or a NaN one (a NaN input)
    # turns the skip off: inf x 0 is NaN, which never compares as small. Then
    # an inf or NaN behind an opaque crossing reaches the sums, as on the XLA
    # path. The sums do not depend on the bound.
    b_max = jax.lax.stop_gradient(
        _b_bound(hottest, pref, x0, (*cells[2:5], wts, gray_depth, fraction,
                                     cloud_weight)))
    # (Not read without radius.)
    r_level = band = floor = jnp.zeros(1, jnp.float64)
    if radius is not None:
        if gray is not None and surface is not None:
            raise ValueError(
                'radius with both gray and surface: the kept optical depth '
                'leaves out the crossings\' gray depths with a surface, and '
                'would lose the gray cloud\'s; give one of the two')
        nt = first.shape[1] - 1
        r_level, band, r_core, r_floor = (jnp.asarray(x, jnp.float64)
                                          for x in radius)
        if (r_level.shape != (nt,) or band.shape != (nl,) or r_core.ndim or
                r_floor.shape not in ((), (nl, 2)) or nt < 2):
            raise ValueError(
                f'radius is (r_level {r_level.shape}, band {band.shape}, '
                f'r_core {r_core.shape}, r_floor {r_floor.shape}); it must '
                f'be (({nt},), ({nl},), a scalar, a scalar or ({nl}, 2)) '
                'with at least 2 levels')
        floor = jnp.concatenate([
            jnp.broadcast_to(r_floor, (nl, 2)).reshape(-1), r_core[None]])
    call = _Launch(mod, plan, n_p, n_nodes, nw, nw_pad, max_rows,
                   gray is not None or surface is not None, pad, smem,
                   surface is not None, n_cloud_slots, radius is not None,
                   threads)
    m, q, w_temp, w_pres, low_shift, temp = cells
    return _limb_sums(call)(what, wsum, w_temp, w_pres, low_shift, temp,
                            fraction, gray_depth, area, cell, m, q, pixel, tab,
                            pref, x0, b_max, surface_inv, cloud_count,
                            cloud_slot, cloud_table, cloud_weight, r_level,
                            band, floor)


def release(kernels):
    """Closes LimbKernels, ignoring errors: it also runs from finalizers,
    possibly at exit after the CUDA context is gone."""
    for k in kernels:
        with contextlib.suppress(Exception):
            k.close()
