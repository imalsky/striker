"""The clear-sky column solve as one GPU kernel (Pallas, Triton backend).

emission's 'block' path in float32 on a GPU: each program walks one column
up its layers for a block of wavelengths, in registers. The table lookup is
emission._block_kappa's, the layer terms and the upward recursion are
two_stream.thermal_pure_absorption's, in the same order of operations. On an
RTX 6000 Ada the column intensities equal the XLA path's bit for bit (a test
grid with layer optical depths up to 1e13). On the production GCM grid
(31,783 wavelengths) at four temperature fields and two phases the
disc-summed spectra agreed to 1e-15 relative (the float64 sums run in
another order). The XLA path writes every layer's optical depth, Planck
function and source term to memory and loops over blocks of 64 wavelengths;
this kernel keeps them in registers (about 5x faster there). It holds every
column's intensity at once: about 1.5 GB with the float64 disc sum on the
production grid. The CPU keeps the XLA path.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from striker.rt import _cuda, two_stream
from striker.utils import constants

__all__ = ['supported', 'intensities']

# Wavelengths per program, and warps per program: the fastest of 64-512 and
# 2-8 on an RTX 6000 Ada (33 ms for 2352 columns x 31,783 wavelengths).
BLOCK_WAVELENGTHS = 256
NUM_WARPS = 4
# two_stream._thin_layer_terms' series cut in float32.
_THIN_CUT = float((420.0 * np.finfo(np.float32).eps)**0.2)
# The kernel indexes the flattened table with int32; a larger one read out of
# bounds (CUDA_ERROR_ILLEGAL_ADDRESS).
_MAX_TABLE_SIZE = 2**31 - 1


def supported(temperature_solve, table):
    """Whether intensities() runs here: with the arrays on a GPU, a float32
    solve and table, and a table of under 2**31 values."""
    return (_cuda.on_gpu(temperature_solve, table) and
            temperature_solve.dtype == jnp.float32 and
            table.dtype == jnp.float32 and table.size <= _MAX_TABLE_SIZE)


def _clip(x, lo, hi):
    """jnp.clip that keeps a NaN, as it does on the XLA path: in a Pallas
    kernel min and max return the operand that is not NaN."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


def _column(m_ref, q_ref, wt_ref, wp_ref, sh_ref, dl_ref, tif_ref, tab_ref,
            scale_ref, x0_ref, out_ref, *, ntau, n_p, nw):
    """One column's intensity at one block of wavelengths (see module)."""
    c = pl.program_id(0)
    lam = pl.program_id(1) * BLOCK_WAVELENGTHS + jnp.arange(BLOCK_WAVELENGTHS)
    # (Past the last wavelength the block repeats it, into padding of the
    # output that is dropped.)
    lam = jnp.minimum(lam, nw - 1)
    scale = scale_ref[lam]
    x0 = x0_ref[lam]
    two_pi = jnp.float32(2.0 * np.pi)

    def planck(t):
        # two_stream.planck_nu, its factors formed in float64 outside.
        # (A comparison, not jnp.maximum, keeps a NaN: see _clip.)
        x = x0 / jnp.where(t < 1.0, jnp.float32(1.0), t)
        return scale * jnp.exp(-x) / -jnp.expm1(-x)

    def dtau_at(k):
        # emission._block_kappa times the path length, then the two clips of
        # thermal_pure_absorption: (for the exponentials, for the slope).
        m, q = m_ref[c, k], q_ref[c, k]
        wt, wp, sh, dl = wt_ref[c, k], wp_ref[c, k], sh_ref[c, k], dl_ref[c, k]
        row = (m * n_p + q) * nw
        c0 = tab_ref[row + lam] * (1 - wp) + tab_ref[row + nw + lam] * wp
        c1 = (tab_ref[row + n_p * nw + lam] * (1 - wp) +
              tab_ref[row + n_p * nw + nw + lam] * wp)
        kappa = jnp.power(jnp.float32(10.0), c0 * (1 - wt) + c1 * wt + sh)
        d = kappa * dl
        return (_clip(d, two_stream.DTAU_MIN, two_stream.DTAU_MAX),
                _clip(d, two_stream.DTAU_MIN, two_stream.DTAU_SLOPE_MAX))

    # The bottom layer's seed (two_stream._bottom_seed, mu = 1).
    d, d_slope = dtau_at(ntau - 1)
    b_lo = planck(tif_ref[c, ntau])
    b1 = (b_lo - planck(tif_ref[c, ntau - 1])) / d_slope
    b1 = jnp.where(d <= two_stream.DTAU_MIN, 0.0, b1) * jnp.expm1(-d)**2
    up = two_pi * (b1 + b_lo * 1.0)

    def layer(i, carry):
        # up = up * exp(-dtau) + source, from the bottom layer to the top.
        up, b_lo = carry
        d, d_slope = dtau_at(ntau - 1 - i)
        b_hi = planck(tif_ref[c, ntau - 1 - i])
        b1 = (b_lo - b_hi) / d_slope
        absorbed = -jnp.expm1(-d)
        series = d * d * (0.5 - d * (1.0 / 3.0 - d * (1.0 / 8.0 - d *
                                                       (1.0 / 30.0 - d / 144.0))))
        linear = jnp.where(d < _THIN_CUT, series, absorbed - d * jnp.exp(-d))
        source = two_pi * b_hi * absorbed + two_pi * b1 * 1.0 * linear
        return up * jnp.exp(-d) + source, b_hi

    up, _ = jax.lax.fori_loop(0, ntau, layer, (up, b_lo))
    out_ref[...] = jnp.abs(up * 0.5) / jnp.float32(np.pi)


@jax.jit
def intensities(bracket, dl, temperature_solve, tab):
    """Thermal intensity of every column at every wavelength of the table.

    Args:
        bracket: emission._pair_lookup of the cells: T and log P bracket
            indices (..., ntau), their weights and the low-pressure shift
            (..., ntau, 1).
        dl: (..., ntau) path length through each cell, m.
        temperature_solve: (..., ntau) cell temperatures, K; float32.
        tab: the opacity table on the device, float32: temperatures, log10
            pressures, wavelengths [m] (nw,) and log10 kappa (nT, nP, nw).

    Returns:
        (nw, ...) float32 thermal intensity, W m^-2 Hz^-1 sr^-1: as
        emission._block_intensity over all wavelengths.
    """
    # (Imported here: Pallas' Triton backend is only needed on a GPU.)
    from jax.experimental.pallas import triton as pl_triton

    m, q, wt, wp, shift = bracket
    shape, ntau = temperature_solve.shape[:-1], temperature_solve.shape[-1]
    _, n_p, nw = tab[3].shape

    def flat(x):
        return x.reshape(-1, ntau)

    t_iface = two_stream.interface_temperatures(temperature_solve)
    # two_stream.planck_nu's factors, formed in float64 from the float32
    # frequency, as the XLA path does.
    nu = jnp.asarray(constants.C / tab[2], jnp.float64)
    scale = (2.0 * constants.H * nu**3 / constants.C**2).astype(jnp.float32)
    x0 = (constants.H * nu / constants.K_B).astype(jnp.float32)
    ncol = flat(m).shape[0]
    nblock = -(-nw // BLOCK_WAVELENGTHS)
    whole = pl.BlockSpec(memory_space=pl.ANY)
    out = pl.pallas_call(
        functools.partial(_column, ntau=ntau, n_p=n_p, nw=nw),
        out_shape=jax.ShapeDtypeStruct((ncol, nblock * BLOCK_WAVELENGTHS),
                                       jnp.float32),
        grid=(ncol, nblock),
        in_specs=[whole] * 10,
        out_specs=pl.BlockSpec((None, BLOCK_WAVELENGTHS), lambda c, j: (c, j)),
        compiler_params=pl_triton.CompilerParams(num_warps=NUM_WARPS,
                                                 num_stages=1),
    )(*(flat(x).astype(jnp.int32) for x in (m, q)),
      *(flat(x[..., 0]).astype(jnp.float32) for x in (wt, wp, shift)),
      flat(dl).astype(jnp.float32), t_iface.reshape(ncol, ntau + 1),
      tab[3].reshape(-1), scale, x0)
    return out[:, :nw].T.reshape((nw,) + shape)
