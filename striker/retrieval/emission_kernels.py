"""The CUDA kernels of Emission3D's GPU path, on a call's own geometry.

For a float32 TableOpacity on a GPU, the disc's column solve
(rt.column_cuda.flux_ffi; rt.scatter_cuda.flux_ffi with clouds) and the
limb's ray sums (rt.limb_cuda.sums_ffi) run as XLA custom calls in place of
plain JAX, with a gray deck and with Doppler shifts too. Without clouds
their reverse mode runs adjoint kernels, for every input but the opacity
table; with clouds they have none. Each launch's shared memory is sized for
the table rows the call uses, up to a limit that must fit in a block:
row_budget computes it from the temperature range the model is built for.
Emission3D decides when the kernels run. See docs/retrievals.rst.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.opacity import lookup as opacity_lookup
from striker.retrieval import emission_doppler
from striker.rt import column_cuda, limb_cuda, scatter_cuda
from striker.utils import constants

__all__ = ['check_temperature_range', 'row_budget',
           'temperature_outside_range', 'DiscClouds', 'disc_flux',
           'cloudy_disc_flux', 'limb_sums']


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
        flux = column_cuda.flux_ffi(_bracket(brackets), path, visible, tab,
                                    weight, real, solid,
                                    max_table_rows=max_table_rows, gray=gray,
                                    shift=blend)
        return flux[:nw]

    return lax.map(phase_flux, (per_phase, sampled, pixels))


def _bracket(prepared):
    """TableOpacity.prepare's bracket as the column kernels take it
    (_pair_lookup's): the shift in log10 (prepare's is ln) and a trailing
    axis on the weights and the shift."""
    m, wt, q, wp, shift = prepared
    return (m, q, wt[..., None], wp[..., None],
            (shift / constants.LN10)[..., None])


class DiscClouds(NamedTuple):
    """A call's clouds for the disc's scattering kernels.

    Attributes:
      extinction: (nspecies, nlat, nlon, nlev) extinction at Q_ext = 1
        [1/m] on the grid's cells; with sampled cells, (nphase, nspecies,
        nlat, ncol, nlev) on them.
      row: (nlat, nlon, nlev) int, each cell's row of the tables; with
        sampled cells, (nphase, nlat, ncol, nlev).
      tables: dict(ext, albedo, asymmetry), each (nspecies, nrow, nw_pad)
        float32 (RMClouds.pad's arrays).
      starlight: None, or (mu_0, incident), each (nphase, nlat, ncol): the
        cosine of the star's zenith angle and the incident fraction on the
        visible columns.
      delta_eddington: Whether the solve takes the delta-Eddington scaling.
      g0_weighting: 'scattering' or 'extinction'.
    """
    extinction: jax.Array
    row: jax.Array
    tables: dict
    starlight: tuple | None
    delta_eddington: bool
    g0_weighting: str


def cloudy_disc_flux(prep, temperature, tab, per_phase, nw, max_table_rows,
                     clouds, sampled=None, deck=None, shifts=None):
    """Computes the thermal and reflected flux of the visible disc at each
    phase, with clouds that scatter.

    The float32 scattering kernels (rt.scatter_cuda) in place of
    emission_disc.Disc.flux's float64 scattering_solve. A gray deck is one
    more cloud there, which absorbs only. Forward only.

    Args:
      prep, temperature, tab, per_phase, nw, max_table_rows, deck, shifts:
        As disc_flux's.
      clouds: The call's DiscClouds.
      sampled: As disc_flux's, with a fourth entry: (extinction, row) of the
        sampled cells (DiscClouds' second forms); clouds.extinction and
        clouds.row are then not read.

    Returns:
      (thermal, reflected): (nphase, nw) float64 each. thermal is
      disc_flux's. reflected is the reflected flux over B_star (r_star /
      orbital distance)^2, or None without starlight.
    """
    doppler, pixels = (None, None) if shifts is None else shifts
    ext, albedo, asymmetry = (clouds.tables[k]
                              for k in ('ext', 'albedo', 'asymmetry'))
    nrow, n_wavelengths = ext.shape[1:]
    # (1 - albedo in float64, then rounded: the kernels sum each cloud's
    # absorption apart from its scattering.)
    optics = jnp.stack(
        [ext, albedo, 1.0 - albedo.astype(jnp.float64), asymmetry],
        -1).astype(jnp.float32).reshape(-1, n_wavelengths, 4)
    has_deck = deck is not None if sampled is None else sampled[2] is not None
    if has_deck:
        dark = jnp.asarray([1.0, 0.0, 1.0, 0.0], jnp.float32)
        optics = jnp.concatenate(
            [optics, jnp.broadcast_to(dark, (nrow, n_wavelengths, 4))])
    tables = scatter_cuda.CloudTables(optics, nrow)

    def phase_flux(x):
        (columns, path, weight, real, solid), cells, blend, star = x
        if blend is not None:
            blend = (*doppler.disc_blend(blend), doppler.pad)
        if cells is None:
            brackets = tuple(a[:, columns] for a in prep)
            visible = temperature[:, columns]
            gray = None if deck is None else deck[:, columns]
            fields = clouds.extinction[:, :, columns]
            rows = clouds.row[:, columns]
        else:
            brackets, visible, gray, (fields, rows) = cells
        fields = jnp.asarray(fields, jnp.float32)
        rows = jnp.broadcast_to(rows, fields.shape)
        if gray is not None:
            fields = jnp.concatenate([fields, gray[None]])
            rows = jnp.concatenate([rows, jnp.zeros_like(rows[:1])])
        ones = jnp.ones(fields.shape, jnp.float32)
        thermal, reflected = scatter_cuda.flux_ffi(
            _bracket(brackets), path, visible, tab, weight, real, solid,
            (fields, rows, ones, ones), tables, max_table_rows=max_table_rows,
            shift=blend, starlight=star,
            delta_eddington=clouds.delta_eddington,
            g0_weighting=clouds.g0_weighting)
        return thermal[:nw], None if reflected is None else reflected[:nw]

    return lax.map(phase_flux, (per_phase, sampled, pixels, clouds.starlight))


def limb_sums(prep, temperature, table, planck, crossings, first, nw,
              max_table_rows, deck=None, shifts=None, clouds=None,
              radius=None):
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
      clouds: None, or (extinction (nspecies, nlat, nlon, nlev) [1/m], row
        (nlat, nlon, nlev) int, ext (nspecies, nrow, >= nw), read as
        float32): the clouds' extinction, which blends linearly over a
        crossing's cells (emission_limb.Limb.sums' linear term). The clouds
        are not shifted.
        A call with clouds has no reverse mode.
      radius: None, or (r_level (nlev,) [m], band (nlat,) [rad], r_planet
        [m]), to also return the radius where the rays' chord optical depth
        reaches 2/3 (emission_limb.Limb.emitting_radius, from the same
        walk). The kernels then keep every ray's optical depth, 4 bytes per
        ray and wavelength of a phase. Such a call has no reverse mode.

    Returns:
      (nphase, nw) float64 sums of I * area / r_star^2 [W m^-2 Hz^-1 sr^-1];
      with radius, (sums, (nphase, nw) float64 radius [m]).
    """
    idx, wts, area2 = crossings
    pad, pixels = (None, None) if shifts is None else shifts
    if clouds is not None:
        extinction, row, ext = clouds
        nrow = ext.shape[1]
        species = jnp.arange(ext.shape[0], dtype=jnp.int32)
        clouds = (jnp.asarray(extinction, jnp.float32),
                  species[:, None, None, None] * nrow + row,
                  jnp.asarray(ext, jnp.float32).reshape(-1, ext.shape[2]))

    if radius is not None:
        # Without an opaque deck the core bounds the radius from below.
        radius = (*radius, radius[2])

    def phase_sums(x):
        shift = x[2]
        if shift is not None:
            shift = (*emission_doppler.split_shift(shift), pad)
        out = limb_cuda.sums_ffi(table, prep, temperature, *planck, x[0],
                                 x[1], area2, first,
                                 max_table_rows=max_table_rows, gray=deck,
                                 shift=shift, clouds=clouds, radius=radius)
        if radius is None:
            return out[:nw]
        return out[0][:nw], out[1][:nw]

    return lax.map(phase_sums, (idx, wts, pixels))
