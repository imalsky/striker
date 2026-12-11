"""The clear-sky limb emission sums as CUDA kernels (kernels/limb_emission.cu).

Transit3D.limb_emission's path on a GPU for float32, the log blend and no
clouds, deck or Doppler. NVRTC compiles the kernels at first use; the CUDA
driver launches them in JAX's context, on JAX's device arrays.
"""
import contextlib
import ctypes
import threading

import jax
import jax.numpy as jnp
import numpy as np

from striker.rt import _cuda

__all__ = ['supported', 'LimbKernel', 'Unsupported', 'release']

_SOURCE = _cuda.KERNELS / 'limb_emission.cu'
_NAMES = ('limb_stencils', 'limb_compact', 'limb_pack', 'limb_partial',
          'limb_reduce')
# The kernel file's kWidth, kSlots and kWave.
_WIDTH = 4
_SLOTS = 16
_WAVE = 16
# Rays per block of limb_partial.
_THREADS = 128
_STENCIL_THREADS = 256
_REDUCE_THREADS = 256
_WARP = 32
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
    return (jax.default_backend() == 'gpu' and clouds is None and
            deck is None and not return_rays and not model.doppler and
            model.kappa_blend != 'linear' and
            np.dtype(model.dtype) == np.float32 and _cuda.nvrtc_available())


_Layout, _Stencils, _Cells = (_cuda.pointers(n) for n in (3, 5, 6))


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
        ray_crossings = crossings[ray_l2 * nf + ray_f]  # (rays, 2 p)
        order[ray_of, rank[ray_of, col]] = ray_crossings[ray_of, col]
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
        self._mod = _cuda.module(_SOURCE, _NAMES, device.local_hardware_id)
        _cuda.bind(device.local_hardware_id)
        self._bufs = []
        self._nw = None
        self._lock = threading.Lock()
        try:
            keep, buf = self._keep, _cuda.Buffer
            self.layout = _Layout(*(_cuda.ptr(keep(buf.of(a))) for a in (
                idx[order].astype(np.int32), what[order], wsum[order])))
            self.steps = keep(buf.of(steps.astype(np.int32)))
            self.area = keep(buf.of(area))
            self.stencils = _Stencils(*(_cuda.ptr(keep(buf(n_x * 4 * k)))
                                        for k in (1, _SLOTS, _SLOTS, 1, 1)))
            self.used, self.remap, self.list = (keep(buf(self.n_nodes * 4))
                                                for _ in range(3))
            self.n_used = keep(buf(4))
            self.heads = keep(buf(n_x * 16))
            self.slots = keep(buf(n_x * _SLOTS * 8))
        except Exception:
            self.close()
            raise

    def _keep(self, buf):
        self._bufs.append(buf)
        return buf

    def close(self):
        """Frees the device buffers."""
        if getattr(self, '_bufs', None):
            _cuda.bind(self.device.local_hardware_id)
        while getattr(self, '_bufs', None):
            self._bufs.pop().free()

    def _sums_buffers(self, nw):
        """The partial and total sums' buffers for nw wavelengths."""
        if self._nw != nw:
            for buf in (getattr(self, 'partial', None),
                        getattr(self, 'total', None),
                        getattr(self, 'b_max', None)):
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
        # (Kept until the read below: the copy to the device is queued.)
        b_max = np.maximum(b_max, np.finfo(np.float32).tiny).astype(
            np.float32)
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
                       _Cells(*(ptr(c) for c in cells)), self.stencils,
                       ptr(self.used),
                       i32(n_x),
                       i32(self.n_rays),
                       i32(n_p)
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
                       ptr(self.remap),
                       ptr(self.heads),
                       ptr(self.slots),
                       i32(n_x),
                       i32(self.n_rays)
                   ])
            n_used = int(self.n_used.read(np.zeros(1, np.int32))[0])
            smem = max(n_used * (_WAVE + 1) * 4,
                       _THREADS // _WARP * _WAVE * 8)
            if smem > self._mod.smem_max:
                raise Unsupported(
                    f'the limb uses {n_used} table rows: {smem} bytes of '
                    f'shared memory, over the {self._mod.smem_max} a block '
                    'has')
            self._sums_buffers(nw)
            self.b_max.write(b_max)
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
                       ptr(self.partial),
                       i32(n_used),
                       i32(self.n_rays),
                       i32(nw),
                       i32(nw_pad)
                   ])
            launch('limb_reduce', (-(-nw // _REDUCE_THREADS), 1),
                   _REDUCE_THREADS, 0, [ptr(self.partial),
                       ptr(self.total),
                       i32(self.blocks),
                       i32(nw)])
            return self.total.read(np.empty(nw, np.float64))


def release(kernels):
    """Closes LimbKernels, ignoring errors: it also runs from finalizers,
    possibly at exit after the CUDA context is gone."""
    for k in kernels:
        with contextlib.suppress(Exception):
            k.close()
