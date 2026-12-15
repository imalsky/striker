"""The CUDA kernels of Emission3D's GPU path, on a call's own geometry.

For a float32 TableOpacity on a GPU, the disc's column solve
(rt.column_cuda.flux_ffi) and the limb's ray sums (rt.limb_cuda.sums_ffi) run
as XLA custom calls in place of plain JAX, with a gray deck and with Doppler
shifts too. The kernels are not
differentiable: Emission3D takes the gradient from its plain-JAX path. Each
launch's shared memory is sized for the table rows the call uses, up to a
limit that must fit in a block: row_budget computes it from the temperature
range the model is built for. Emission3D decides when the kernels run. See
docs/retrievals.rst.
"""
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.opacity import lookup as opacity_lookup
from striker.retrieval import emission_doppler
from striker.rt import column_cuda, limb_cuda
from striker.utils import constants

__all__ = ['check_temperature_range', 'row_budget',
           'temperature_outside_range', 'disc_flux', 'limb_sums']


def check_temperature_range(temperature_range):
    """Checks the temperature range a row budget is computed for.

    Args:
      temperature_range: (t_min, t_max) [K], or None.

    Raises:
      ValueError: Unless it is None or finite with 0 < t_min <= t_max.
    """
    if temperature_range is None:
        return
    low_high = np.asarray(temperature_range, float)
    if not (low_high.shape == (2,) and np.all(np.isfinite(low_high)) and
            0 < low_high[0] <= low_high[1]):
        raise ValueError(
            'temperature_range must be (t_min, t_max) [K], finite, with 0 < '
            f't_min <= t_max, not {temperature_range!r}')


def row_budget(temperature_nodes, n_pressure_nodes, temperature_range):
    """Counts the table rows a call with T inside the range can touch.

    A cell's lookup reads the four corners of its (T, log P) bracket, and
    the bracket index is monotone in T, so the cells with T in the range
    touch the temperature nodes from the range's lower bracket to the
    upper bracket's upper node. The pressure is part of the state and has no
    range here, so every pressure node counts.

    Args:
      temperature_nodes: (nT,) ascending table temperatures [K].
      n_pressure_nodes: Number of table pressure nodes.
      temperature_range: (t_min, t_max) [K].

    Returns:
      The most table rows (of nT x nP) such a call touches, an int.
    """
    nodes = jnp.asarray(temperature_nodes, jnp.float32)
    low, high = (int(opacity_lookup.bracket(nodes, jnp.float32(t)))
                 for t in temperature_range)
    return (high - low + 2) * int(n_pressure_nodes)


def temperature_outside_range(temperature, temperature_range):
    """Counts the cells whose temperature is outside the range.

    Args:
      temperature: (nlat, nlon, nlev) [K], float32 or float64; the range is
        compared in its dtype.
      temperature_range: (t_min, t_max) [K], or None for no range.

    Returns:
      int32 count of cells with T below t_min or above t_max, or not a
      number (0 without a range). The kernels' row budget holds only for a
      count of 0.
    """
    if temperature_range is None:
        return jnp.zeros((), jnp.int32)
    low, high = (jnp.asarray(t, temperature.dtype) for t in temperature_range)
    # Not (T < low) | (T > high): both are False for a NaN, which would count
    # as inside.
    return jnp.sum(~((temperature >= low) & (temperature <= high)),
                   dtype=jnp.int32)


def disc_flux(prep, temperature, tab, per_phase, nw, max_table_rows,
              sampled=None, deck=None, shifts=None):
    """Computes the thermal flux of the visible disc at each phase.

    Args:
      prep: TableOpacity.prepare of the cells, each (nlat, nlon, nlev).
      temperature: (nlat, nlon, nlev) [K], float32.
      tab: (T nodes, log10 P nodes, wavelengths [m] (nw_pad,), padded log10
        kappa table (nT, nP, nw_pad)); only the last two are read. With
        shifts the table has their pad more pixels on each side.
      per_phase: (columns (nphase, ncol) int, path (nphase, nlat, ncol,
        nlev) float32 line-of-sight lengths [m], weight (nphase, nlat, ncol),
        real (nphase, ncol), solid (nphase,)): the visible columns and
        weights of each phase, padded to one column count.
      nw: Number of wavelengths, at most nw_pad.
      max_table_rows: Most table rows a phase's columns may use, or None.
      sampled: With slant sampling, (TableOpacity.prepare, temperature
        [K] float32, gray kappa [1/m] or None) of the sampled cells, each
        (nphase, nlat, ncol, nlev); the grid's prep, temperature and deck
        are then not read. Else None.
      deck: None, or (nlat, nlon, nlev) gray-cloud kappa [1/m] of the
        grid's cells.
      shifts: None, or (the model's DopplerShifts, shift (nphase, nlat,
        ncol, nlev) [pixels] of the visible cells): each cell's kappa is
        read at its own shift, as emission_disc.Disc.flux reads it.

    Returns:
      (nphase, nw) float64 flux [W m^-2 Hz^-1], pi times the weighted mean
      intensity (the thermal flux of emission_disc.Disc.flux).
    """
    doppler, pixels = (None, None) if shifts is None else shifts

    def phase_flux(x):
        (columns, path, weight, real, solid), cells, blend = x
        if blend is not None:
            blend = (*doppler.disc_blend(blend), doppler.pad)
        if cells is None:
            brackets = tuple(a[:, columns] for a in prep)
            visible = temperature[:, columns]
            gray = None if deck is None else deck[:, columns]
        else:
            brackets, visible, gray = cells
        m, wt, q, wp, shift = brackets
        # The column kernel takes _pair_lookup's bracket: the shift in log10
        # (prepare's is ln) and a trailing axis on the weights and shift.
        bracket = (m, q, wt[..., None], wp[..., None],
                   (shift / constants.LN10)[..., None])
        flux = column_cuda.flux_ffi(bracket, path, visible, tab, weight, real,
                                    solid, max_table_rows=max_table_rows,
                                    gray=gray, shift=blend)
        return flux[:nw]

    return lax.map(phase_flux, (per_phase, sampled, pixels))


def limb_sums(prep, temperature, table, planck, crossings, first, nw,
              max_table_rows, deck=None, shifts=None):
    """Sums the limb rays' emission at each phase.

    Args:
      prep: As disc_flux's.
      temperature: As disc_flux's.
      table: (nT, nP, nw_pad) padded log10 kappa table, float32; with
        shifts it has their pad more pixels on each side.
      planck: (pref, x0): (nw,) float32 2 h nu^3 / c^2 and h nu / k [K]
        (fast_transit.limb_planck_factors).
      crossings: (idx (nphase, n_rows, width) int, wts (nphase, n_rows, width)
        float32 [m], area2 (nlat, 2, nf, 2) float64 ray areas / r_star^2):
        the crossings of each phase (emission_limb.Limb.layout), as indices
        into the flattened cells.
      first: (nf, nlev + 1) bool numpy array, the folded rows' first rays.
      nw: Number of wavelengths.
      max_table_rows: Most table rows a phase's crossings may use, or None.
      deck: As disc_flux's.
      shifts: None, or (pad, shift (nphase, n_rows, width) [pixels] of the
        crossings' cells): each cell's kappa is read at its own shift, as
        emission_limb.Limb.sums reads it.

    Returns:
      (nphase, nw) float64 sums of I * area / r_star^2 [W m^-2 Hz^-1 sr^-1].
    """
    idx, wts, area2 = crossings
    pad, pixels = (None, None) if shifts is None else shifts

    def phase_sums(x):
        shift = x[2]
        if shift is not None:
            shift = (*emission_doppler.split_shift(shift), pad)
        return limb_cuda.sums_ffi(table, prep, temperature, *planck, x[0],
                                  x[1], area2, first,
                                  max_table_rows=max_table_rows,
                                  gray=deck, shift=shift)[:nw]

    return lax.map(phase_sums, (idx, wts, pixels))
