"""The GPU path of Emission3D: the forward code's CUDA kernels in a call.

KernelPath is the part of Emission3D that picks and runs them; it is mixed
into the model, whose methods it calls (_cast, _disc_path, _limb_layout,
_jax_flux) and whose arrays it reads.

For a float32 TableOpacity on a GPU, without Doppler shifts, the disc's column
solve (rt.column_cuda.flux_ffi) and the limb's ray sums (rt.limb_cuda.sums_ffi)
run as XLA custom calls on the call's own geometry, in place of plain JAX. The
kernels are not differentiable: Emission3D takes the gradient from its
plain-JAX path. A jit program cannot size the kernels' shared memory from the
table rows a call uses, so it is sized for a budget computed here from the
temperature range the model is built for. See docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.opacity import lookup as opacity_lookup
from striker.rt import _cuda, _ffi, column_cuda, fast_transit, limb_cuda
from striker.utils import constants, log

__all__ = ['KernelPath', 'row_budget', 'temperature_outside_range',
           'disc_flux', 'limb_sums']

_logger = log.get_logger(__name__)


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
      temperature: (nlat, nlon, nlev) [K], float32.
      temperature_range: (t_min, t_max) [K], or None for no range.

    Returns:
      int32 count of cells with T below t_min or above t_max (0 without a
      range). The kernels' row budget holds only for a count of 0.
    """
    if temperature_range is None:
        return jnp.zeros((), jnp.int32)
    low, high = (jnp.float32(t) for t in temperature_range)
    return jnp.sum((temperature < low) | (temperature > high),
                   dtype=jnp.int32)


def disc_flux(prep, temperature, tab, per_phase, nw, max_table_rows):
    """Computes the thermal flux of the visible disc at each phase.

    Args:
      prep: TableOpacity.prepare of the cells, each (nlat, nlon, nlev).
      temperature: (nlat, nlon, nlev) [K], float32.
      tab: (T nodes, log10 P nodes, wavelengths [m] (nw_pad,), padded log10
        kappa table (nT, nP, nw_pad)); only the last two are read.
      per_phase: (columns (nphase, ncol) int, path (nphase, nlat, ncol,
        nlev) float32 line-of-sight lengths [m], weight (nphase, nlat, ncol),
        real (nphase, ncol), solid (nphase,)): the visible columns and
        weights of each phase, padded to one column count.
      nw: Number of wavelengths, at most nw_pad.
      max_table_rows: Most table rows a phase's columns may use, or None.

    Returns:
      (nphase, nw) float64 flux [W m^-2 Hz^-1], pi times the weighted mean
      intensity (the thermal flux of Emission3D._disc).
    """

    def phase_flux(x):
        columns, path, weight, real, solid = x
        m, wt, q, wp, shift = (a[:, columns] for a in prep)
        # The column kernel takes _pair_lookup's bracket: the shift in log10
        # (prepare's is ln) and a trailing axis on the weights and shift.
        bracket = (m, q, wt[..., None], wp[..., None],
                   (shift / constants.LN10)[..., None])
        flux = column_cuda.flux_ffi(bracket, path, temperature[:, columns],
                                    tab, weight, real, solid,
                                    max_table_rows=max_table_rows)
        return flux[:nw]

    return lax.map(phase_flux, per_phase)


def limb_sums(prep, temperature, table, planck, layouts, first, nw,
              max_table_rows):
    """Sums the limb rays' emission at each phase.

    Args:
      prep: As disc_flux's.
      temperature: As disc_flux's.
      table: (nT, nP, nw_pad) padded log10 kappa table, float32.
      planck: (pref, x0): (nw,) float32 2 h nu^3 / c^2 and h nu / k [K]
        (fast_transit.limb_planck_factors).
      layouts: (idx (nphase, n_rows, width) int, wts (nphase, n_rows, width)
        float32 [m], area2 (nlat, 2, nf, 2) float64 ray areas / r_star^2):
        the crossings of each phase (Emission3D._limb_layout), as indices
        into the flattened cells.
      first: (nf, nlev + 1) bool numpy array, the folded rows' first rays.
      nw: Number of wavelengths.
      max_table_rows: Most table rows a phase's crossings may use, or None.

    Returns:
      (nphase, nw) float64 sums of I * area / r_star^2 [W m^-2 Hz^-1 sr^-1].
    """
    idx, wts, area2 = layouts

    def phase_sums(x):
        return limb_cuda.sums_ffi(table, prep, temperature, *planck, x[0],
                                  x[1], area2, first,
                                  max_table_rows=max_table_rows)[:nw]

    return lax.map(phase_sums, (idx, wts))


def _warn_no_kernels(reason):
    """Logs once why a float32 table on a GPU runs the plain-JAX path."""
    log.warn_once(
        _logger, 'Emission3D runs the plain-JAX path for its float32 table '
        'on a GPU, because the CUDA kernels are unavailable: %s', reason)


class KernelPath:
    """Emission3D's kernel path: the choice, the call, and its gradient.

    _choose_kernels sets uses_kernels and max_table_rows, which Emission3D
    documents.
    """

    @property
    def uses_kernels(self):
        """Whether model() runs the CUDA kernels."""
        return self._uses_kernels

    @uses_kernels.setter
    def uses_kernels(self, value):
        if value and self._kernels_unavailable is not None:
            raise ValueError(
                'uses_kernels cannot be set to True: the CUDA kernels are '
                f'unavailable for this model ({self._kernels_unavailable}); '
                'only False (the plain-JAX path) is possible')
        self._uses_kernels = bool(value)

    def temperature_outside_range(self, state):
        """Counts the cells of a state whose temperature is outside
        temperature_range.

        The kernel path's table-row budget holds for states inside the range
        only; a nonzero count means a call may have used more rows than the
        budget, which makes its kernel results NaN. The count can be nonzero
        without a NaN (the budget counts every pressure node).

        Args:
          state: An AtmosphereState on this model's grid and n_levels.

        Returns:
          int32 count of cells with T below t_min or above t_max; 0 if the
          model has no temperature_range.
        """
        return temperature_outside_range(
            jnp.asarray(state.temperature, self.dtype), self.temperature_range)

    def _kernel_flux(self, temperature, pressure_pa, altitude, r_planet, arrs):
        """Computes the disc and limb fluxes with the CUDA kernels.

        Args:
          temperature, pressure_pa, altitude, r_planet: The state's fields.
          arrs: The provider's padded arrays.

        Returns:
          (thermal, limb), each (nphase, nw) float64: _jax_flux's, to
          float32 rounding. NaN if the call uses more table rows than
          max_table_rows.
        """
        temperature, _, pressure, altitude, r_planet = self._cast(
            temperature, pressure_pa, altitude, r_planet)
        prep = self.opacity.prepare(temperature, pressure)
        tab = (self.opacity.T, self.opacity.logP, self._wavelength_pad,
               arrs['tab'])
        per_phase = (jnp.asarray(self._visible),
                     self._disc_path(altitude, r_planet), self._disc_weight,
                     self._disc_real, self._disc_solid)
        thermal = disc_flux(prep, temperature, tab, per_phase, self.nw,
                            self.max_table_rows)
        layouts = self._limb_layout(altitude, r_planet)
        crossings = (jnp.stack([c.idx for c in layouts]),
                     jnp.stack([c.wts for c in layouts]), layouts[0].area2)
        limb = limb_sums(prep, temperature, arrs['tab'], self._planck,
                         crossings, self._first, self.nw, self.max_table_rows)
        return thermal, limb

    def _kernel_flux_fwd(self, *args):
        return self._kernel_flux(*args), args

    def _kernel_flux_bwd(self, args, cotangent):
        """The gradient of the kernel path: jax.vjp of the plain-JAX path,
        recomputed here. The table gets no gradient (None)."""
        *fields, arrs = args

        def plain(*state):
            thermal, _, limb, _, _ = self._jax_flux(*state, arrs, None, None,
                                                    None, None)
            return thermal, limb

        _, pullback = jax.vjp(plain, *fields)
        return (*pullback(cotangent), None)

    def _choose_kernels(self):
        """Sets uses_kernels, max_table_rows and the kernel path's
        custom-gradient function, and logs once if a float32 table on a GPU
        cannot use the kernels."""
        self._uses_kernels, self.max_table_rows = False, None
        self._kernels_unavailable = (
            'they need a float32 TableOpacity on a GPU, without clouds and '
            'without Doppler shifts')
        if not (self.dtype == np.float32 and self.clouds is None and
                self.doppler.mode == 'off' and
                isinstance(self.opacity, fast_transit.TableOpacity) and
                _cuda.on_gpu(self.arrs['tab'])):
            return
        if not _cuda.nvrtc_available():
            self._kernels_unavailable = ('the NVRTC wheel (nvidia-cuda-nvrtc) '
                                         'is not importable')
            _warn_no_kernels(self._kernels_unavailable)
            return
        if self.temperature_range is not None:
            self.max_table_rows = row_budget(
                self.opacity.T, self.opacity.logP.size, self.temperature_range)
        self._planck = fast_transit.limb_planck_factors(
            self.wavelength_um, self.dtype)
        # The column kernel reads the padded table's whole wavelength axis.
        n_padded = self.nchunk * self.chunk
        self._wavelength_pad = self._wavelength_m[jnp.clip(
            jnp.arange(n_padded), 0, self.nw - 1)]
        self._kernel_flux_vjp = jax.custom_vjp(self._kernel_flux)
        self._kernel_flux_vjp.defvjp(self._kernel_flux_fwd,
                                     self._kernel_flux_bwd)
        shape = (self.nlat, self.nlon, self.nlev)
        cells = jax.ShapeDtypeStruct(shape, self.dtype)
        abstract = (
            cells, cells, jax.ShapeDtypeStruct((self.nlev,), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.float64),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype),
                         self.arrs))
        # Tracing builds the kernels and the launcher, and checks that the
        # budget fits a block's shared memory.
        try:
            jax.eval_shape(self._kernel_flux, *abstract)
        except (limb_cuda.Unsupported, column_cuda.Unsupported,
                _ffi.FFIError) as err:
            self._kernels_unavailable = str(err)
            _warn_no_kernels(err)
            return
        self._kernels_unavailable = None
        self._uses_kernels = True
