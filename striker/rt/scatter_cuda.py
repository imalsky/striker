"""The column solve with scattering clouds and its disc sum as CUDA kernels.

emission's cloudy columns on a GPU in float32 (kernels/column_scatter.cu):
two_stream's equations as one sweep up each column, which float32 can carry
(docs/method_emission.rst, "The float32 solve with scattering"). flux_ffi
sums the disc's thermal and reflected light at every wavelength of the
table; layers solves columns given layer by layer. Both run inside jax.jit
(XLA custom calls, rt/_ffi.py) and have no reverse mode.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from striker.rt import _cuda, _ffi, column_cuda
from striker.utils import constants

__all__ = ['CloudTables', 'cloud_tables', 'flux_ffi', 'layers', 'row_limit']

_SOURCE = _cuda.KERNELS / 'column_scatter.cu'
_NAMES = ('scatter_partial', 'scatter_partial_shifted', 'scatter_layers')
_WAVE = 16  # the kernel file's kWave
_THREADS = 128  # columns per block
_REDUCE_THREADS = 256
_LAYER_THREADS = 128
# The kernel file's flags.
_DELTA_EDDINGTON, _BY_EXTINCTION, _STARLIGHT = 1, 2, 4
_G0_FLAGS = {'scattering': 0, 'extinction': _BY_EXTINCTION}


@dataclasses.dataclass(frozen=True)
class CloudTables:
    """The clouds' optics as the kernels read them.

    Attributes:
        optics: (ncloud x nbin, nw, 4) float32 on the device: extinction
            efficiency, single-scattering albedo, 1 - albedo and asymmetry
            parameter. 1 - albedo is formed in float64: near albedo = 1 a
            float32 albedo has lost the digits of the difference.
        nbin: Rows per cloud.
    """
    optics: jnp.ndarray
    nbin: int


def cloud_tables(ext, albedo, asymmetry):
    """The CloudTables of a CloudArrays' tables.

    Args:
        ext, albedo, asymmetry: (ncloud, nbin, nw) extinction efficiency,
            single-scattering albedo and asymmetry parameter.

    Returns:
        The CloudTables.

    Raises:
        ValueError: If the tables' shapes differ, or a value is not finite.
    """
    tables = [np.asarray(t, np.float64) for t in (ext, albedo, asymmetry)]
    shape = tables[0].shape
    if len(shape) != 3 or any(t.shape != shape for t in tables):
        raise ValueError(
            'the cloud tables must share one (ncloud, nbin, nw) shape; they '
            f'are {[t.shape for t in tables]}')
    for name, t in zip(('ext', 'albedo', 'asymmetry'), tables):
        if not np.all(np.isfinite(t)):
            raise ValueError(f'the cloud table {name} has values that are '
                             'not finite')
    ext, albedo, asymmetry = (t.reshape(-1, shape[2]) for t in tables)
    return CloudTables(
        jnp.asarray(np.stack([ext, albedo, 1.0 - albedo, asymmetry], -1),
                    jnp.float32), shape[1])


def _module(table):
    """The kernel file on the table's device (column_cuda's rules).

    Raises:
        column_cuda.Unsupported: If the table is not on one GPU or NVRTC is
            missing.
    """
    device = _cuda.device_of(table)
    if (device is None or device.platform != 'gpu' or
            not _cuda.nvrtc_available()):
        raise column_cuda.Unsupported(
            'the scattering kernels need NVRTC and a table on one GPU; the '
            f'table is on {device or "several devices"}')
    return _cuda.module(_SOURCE, _NAMES, device.local_hardware_id), device


def row_limit(table, pad=0):
    """Counts the table rows flux_ffi can stage in a block's shared memory.

    Args:
        table: The (nT, nP, nw + 2 pad) log10 kappa table.
        pad: Pixels the table is padded by on each side for Doppler shifts.

    Returns:
        The largest max_table_rows flux_ffi takes for this table, an int.

    Raises:
        column_cuda.Unsupported: If the table is not on one GPU or NVRTC is
            missing.
    """
    mod, _ = _module(table)
    name = 'scatter_partial' + ('_shifted' if pad else '')
    return min(table.shape[0] * table.shape[1],
               mod.max_dynamic_shared(name) // _cuda.tile_row_bytes(_WAVE, pad))


def _flags(delta_eddington, g0_weighting, starlight):
    if g0_weighting not in _G0_FLAGS:
        raise ValueError(f'g0_weighting must be one of {tuple(_G0_FLAGS)}, '
                         f'not {g0_weighting!r}')
    return (_DELTA_EDDINGTON * bool(delta_eddington) + _G0_FLAGS[g0_weighting] +
            _STARLIGHT * bool(starlight))


def layers(dtau, w0, co_albedo, g0, b0, mu_0=None, *, delta_eddington=True):
    """two_stream's thermal intensity and reflected light of columns given
    layer by layer, in float32.

    Args:
        dtau: (..., ntau) layer optical depths, top first.
        w0: (..., ntau) single-scattering albedo.
        co_albedo: (..., ntau) 1 - w0, with its own digits.
        g0: (..., ntau) asymmetry parameter.
        b0: (..., ntau + 1) Planck function on the interfaces, in any unit
            float32 holds.
        mu_0: None, or (...,) cosine of the star's zenith angle.
        delta_eddington: Apply the delta-Eddington scaling.

    Returns:
        (thermal, star): (...,) float32 each. thermal is two_stream's
        thermal intensity in b0's unit. star is its upward starlight at the
        top over pi times its flux_surface_quad (0 where mu_0 <= 0, and
        without mu_0): reflected_intensity is star times the incident
        factor times B_star (r_star / orb_sep)^2.

    Raises:
        column_cuda.Unsupported: If the default device is not a GPU or
            NVRTC is missing.
        ValueError: If the shapes do not fit.
    """
    dtau = jnp.asarray(dtau, jnp.float32)
    batch, ntau = dtau.shape[:-1], dtau.shape[-1]
    ncol = int(np.prod(batch))
    cells = [dtau] + [jnp.asarray(x, jnp.float32) for x in (w0, co_albedo, g0)]
    b0 = jnp.asarray(b0, jnp.float32)
    if any(x.shape != dtau.shape for x in cells) or b0.shape != batch + (
            ntau + 1,):
        raise ValueError(
            f'dtau, w0, co_albedo and g0 must share dtau\'s shape '
            f'{dtau.shape}, and b0 must be {batch + (ntau + 1,)}; they are '
            f'{[x.shape for x in cells]} and {b0.shape}')
    star = jnp.zeros(ncol, jnp.float32) if mu_0 is None else jnp.broadcast_to(
        jnp.asarray(mu_0, jnp.float32), batch).reshape(-1)
    mod, _ = _module(dtau)
    by_layer = [jnp.moveaxis(x.reshape(ncol, -1), -1, 0) for x in cells + [b0]]
    thermal, reflected = _ffi.launch(
        mod.fn['scatter_layers'], (-(-ncol // _LAYER_THREADS),),
        (_LAYER_THREADS,), (*by_layer, star),
        (jax.ShapeDtypeStruct((ncol,), jnp.float32),) * 2,
        scalars=(ncol, ntau, _flags(delta_eddington, 'scattering',
                                    mu_0 is not None)))
    return thermal.reshape(batch), reflected.reshape(batch)


def _cloud_cells(fields, bins, albedo_scale, asymmetry_scale, nbin, ntau):
    """The kernels' per-cell cloud arrays, [cloud, layer, column]: (field,
    albedo scale, 1 - albedo scale, asymmetry scale) and the table row."""

    def by_layer(x):
        return jnp.moveaxis(x.reshape(x.shape[0], -1, ntau), -1, 1)

    scale = jnp.asarray(albedo_scale, jnp.float64)
    cell = jnp.stack([
        by_layer(jnp.asarray(x, jnp.float64))
        for x in (fields, scale, 1.0 - scale, asymmetry_scale)
    ], -1).astype(jnp.float32)
    ncloud = cell.shape[0]
    row = (jnp.arange(ncloud, dtype=jnp.int32)[:, None, None] * nbin +
           by_layer(jnp.asarray(bins, jnp.int32)))
    return cell, row


# size-limit-ok: the argument checks, then the kernels' inputs, in order
def flux_ffi(bracket, dl, temperature, tab, weight, real, solid, clouds,
             tables, *, max_table_rows=None, shift=None, starlight=None,
             delta_eddington=True, g0_weighting='scattering'):
    """The thermal and reflected flux of the visible disc at every
    wavelength of the table, for columns with clouds that scatter.

    As column_cuda.flux_ffi, with emission.scattering_solve's cells: every
    cell's extinction is gas + clouds, the gas absorbs, and each cloud
    absorbs and scatters by its albedo. Forward only: a gradient through it
    raises.

    Args:
        bracket, dl, temperature, tab, weight, real, solid: As
            column_cuda.flux_ffi takes them (temperature is its
            temperature_solve).
        max_table_rows, shift: As column_cuda.flux_ffi takes them. The
            clouds are not Doppler shifted.
        clouds: (fields, bins, albedo_scale, asymmetry_scale), each
            (ncloud, ..., ntau) on the cells: a CloudArrays' spatial arrays.
        tables: The clouds' CloudTables (cloud_tables).
        starlight: None, or (mu_0, incident_frac): per column, the cosine
            of the star's zenith angle and the factor of the incident
            starlight.
        delta_eddington: Apply the delta-Eddington scaling.
        g0_weighting: 'scattering' or 'extinction' (clouds.cell_optics).

    Returns:
        (thermal, reflected): (nw,) float64 emission.visible_flux of the
        columns' thermal intensities [W m^-2 Hz^-1], and of their reflected
        intensities over B_star (r_star / orb_sep)^2 (None without
        starlight). NaN at every wavelength if the cells use more than
        max_table_rows table rows.

    Raises:
        column_cuda.Unsupported: If the table is not on a GPU, NVRTC is
            missing, or the rows do not fit in a block's shared memory.
        ValueError: If an argument does not fit the others.
    """
    pad = 0 if shift is None else int(shift[2])
    n_t, n_p, nw_table = tab[3].shape
    nw = nw_table - 2 * pad
    n_nodes, ntau = n_t * n_p, temperature.shape[-1]
    # pylint: disable=protected-access  # the clear kernels' input layout
    ncol = column_cuda._count_columns(temperature, weight, tab, pad)
    if temperature.dtype != jnp.float32 or tab[3].dtype != jnp.float32:
        raise ValueError('temperature and the table must be float32; they '
                         f'are {temperature.dtype} and {tab[3].dtype}')
    if tables.optics.shape[1] != nw:
        raise ValueError(f'the cloud tables have {tables.optics.shape[1]} '
                         f'wavelengths; the opacity table has {nw}')
    max_rows = n_nodes if max_table_rows is None else int(max_table_rows)
    if not 1 <= max_rows <= n_nodes:
        raise ValueError(f'max_table_rows is {max_table_rows}, must be in '
                         f'[1, {n_nodes}] (the table\'s rows)')
    mod, device = _module(tab[3])
    name = 'scatter_partial' + ('_shifted' if pad else '')
    smem = _cuda.tile_bytes(max_rows, _WAVE, _THREADS, pad)
    if smem > mod.max_dynamic_shared(name):
        raise column_cuda.Unsupported(
            f'{max_rows} table rows need {smem} bytes of shared memory, over '
            f'the {mod.max_dynamic_shared(name)} a block has: allow fewer '
            'table rows (max_table_rows)')
    mod.allow_shared(name, smem)
    corner, cell, iface, rows, n_used, disc_weight, _, x0 = column_cuda._inputs(
        bracket, dl, temperature, tab[2], weight, real, n_p=n_p,
        n_nodes=n_nodes, pad=pad)
    blend = jnp.zeros(1, jnp.float32)  # not read
    if shift is not None:
        pixel, blend = (jnp.asarray(x) for x in shift[:2])
        first = pad + jnp.clip(pixel, -pad, pad - 1).astype(jnp.int32)
        corner = corner + column_cuda._by_layer(first)[..., None]
        blend = column_cuda._by_layer(blend.astype(jnp.float32))
    # pylint: enable=protected-access
    fields, bins, albedo_scale, asymmetry_scale = clouds
    if jnp.shape(fields)[1:] != temperature.shape:
        raise ValueError(f'the cloud fields {jnp.shape(fields)} must be '
                         f'(ncloud,) + {temperature.shape}')
    cloud_cell, cloud_row = _cloud_cells(fields, bins, albedo_scale,
                                         asymmetry_scale, tables.nbin, ntau)
    nu = jnp.asarray(constants.C / tab[2], jnp.float64)
    scale = 2.0 * constants.H * nu**3 / constants.C**2
    hot = jnp.max(iface[..., 0], axis=0)
    hot = jnp.stack([hot, jnp.float32(1.0) / hot], -1)
    # Each column's highest and deepest layer with a cloud (a NaN field
    # counts, and gives NaN): (ntau, -1) for a column with none.
    has_cloud = jnp.any(cloud_cell[..., 0] != 0, axis=0)
    layer = jnp.arange(ntau, dtype=jnp.int32)[:, None]
    span = jnp.stack([jnp.min(jnp.where(has_cloud, layer, ntau), axis=0),
                      jnp.max(jnp.where(has_cloud, layer, -1), axis=0)], -1)
    mu_0 = jnp.zeros(1, jnp.float32)  # not read
    star_weight = jnp.zeros(1, jnp.float64)
    if starlight is not None:
        mu_0 = jnp.asarray(starlight[0], jnp.float32).reshape(-1)
        star_weight = jnp.where(
            mu_0 > 0,
            disc_weight * jnp.asarray(starlight[1], jnp.float64).reshape(-1),
            0.0)
        if mu_0.shape != (ncol,) or star_weight.shape != (ncol,):
            raise ValueError(
                f'starlight must hold one mu_0 and one incident factor per '
                f'column ({ncol}); they have {jnp.shape(starlight[0])} and '
                f'{jnp.shape(starlight[1])}')
    # A warp walks its 32 columns in step, each through its own cloud
    # layers: columns sorted by those layers keep a warp's lanes together
    # (unsorted, the production cloudy disc took 1.9 times as long).
    order = jnp.argsort(span[:, 1] * (ntau + 1) + span[:, 0])
    corner, cell, iface, cloud_cell, cloud_row = (
        jnp.take(x, order, axis=-2)
        for x in (corner, cell, iface, cloud_cell, cloud_row[..., None]))
    cloud_row = cloud_row[..., 0]
    if shift is not None:
        blend = blend[:, order]
    disc_weight, hot, span = disc_weight[order], hot[order], span[order]
    if starlight is not None:
        mu_0, star_weight = mu_0[order], star_weight[order]
    n_blocks = -(-ncol // _THREADS)
    tail = (pad,) if pad else ()
    partial = _ffi.launch(
        mod.fn[name], (-(-nw // _WAVE), n_blocks), (_THREADS,),
        (tab[3], rows, corner, cell, iface, blend, cloud_cell, cloud_row,
         tables.optics,
         disc_weight, hot, span, mu_0, star_weight, x0, scale, n_used),
        (jax.ShapeDtypeStruct((n_blocks, nw), jnp.float64),) * 2,
        scalars=(ncol, ntau, nw, nw_table, max_rows, cloud_cell.shape[0],
                 _flags(delta_eddington, g0_weighting, starlight is not None),
                 *tail),
        shared_bytes=smem,
        shared_count=(n_used, _cuda.tile_row_bytes(_WAVE, pad),
                      _cuda.tile_bytes(0, _WAVE, _THREADS, pad)))
    # pylint: disable-next=protected-access
    reduce = _cuda.module(column_cuda._SOURCE, column_cuda._NAMES,
                          device.local_hardware_id).fn['column_reduce']

    def total(part):
        out, = _ffi.launch(reduce, (-(-nw // _REDUCE_THREADS),),
                           (_REDUCE_THREADS,), (part,),
                           (jax.ShapeDtypeStruct((nw,), jnp.float64),),
                           scalars=(n_blocks, nw))
        return out * jnp.pi / solid

    return total(partial[0]), (None if starlight is None else
                               total(partial[1]))
