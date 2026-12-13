"""Opacity providers built from PCA-compressed cross sections, for retrievals.

PCAOpacity evaluates the compressed cross sections of every species at each
(T, P) it is asked for, weighted by per-call mixing ratios (abundances).
GridOpacity evaluates them once per call on a (T, P) node grid and
interpolates that small table, which is much cheaper when many cells share
the same composition. Both follow the provider protocol of the retrieval
models, as fast_transit.TableOpacity does: a callable (temperature,
pressure_pa, start, n, abundances=, arrs=) -> ln kappa [1/m], pad(lo, total),
and the attributes dtype and nw.

Units: T in K, P in Pa. The tables are interpolated in log10 of the pressure
in Pa. See docs/retrievals.rst.
"""
import jax
import numpy as np
import jax.numpy as jnp
from jax import lax

from striker.opacity.lookup import (blend_bilinear, bracket_weight,
                                    check_ascending)
from striker.utils import constants

__all__ = ['PCAOpacity', 'GridOpacity']

_K_B = float(constants.K_B)


@jax.custom_jvp
def _ln_number_density(pressure_pa, temperature):
    """ln of the number density P / (k T) [1/m^3]."""
    return jnp.log(pressure_pa / (_K_B * temperature))


@_ln_number_density.defjvp
def _ln_number_density_jvp(primals, tangents):
    # d ln n = dP / P - dT / T. The chain rule of ln(P / (k T)) can be
    # reassociated by XLA into a division by P k T, which underflows to 0 in
    # float32 below P ~ 1e-18 Pa (it does when the backward pass recomputes a
    # wavelength chunk).
    pressure_pa, temperature = primals
    d_pressure, d_temperature = tangents
    out = _ln_number_density(pressure_pa, temperature)
    # An integer input has a float0 tangent: it is not differentiated.
    d_out = jnp.zeros_like(out)
    if d_pressure.dtype != jax.dtypes.float0:
        d_out = d_out + d_pressure / pressure_pa
    if d_temperature.dtype != jax.dtypes.float0:
        d_out = d_out - d_temperature / temperature
    return out, d_out.astype(out.dtype)


def _check_abundance_rows(abundances, n_species, n_tonly):
    """Raises ValueError unless abundances has one row per species.

    The shapes are static under jit, so this also runs on tracers. A
    missing row would fail in the scan; an extra one would be ignored.
    """
    rows = jnp.shape(abundances)[:1]
    if rows != (n_species + n_tonly,):
        raise ValueError(
            f'abundances has shape {jnp.shape(abundances)}; the provider '
            f'needs one ln mixing ratio row per species: {n_species} PCA '
            f'species and {n_tonly} T-only ones, {n_species + n_tonly} in '
            'all')


def _check_tables(op, tonly):
    """Raises ValueError unless the PCA tables agree in shape and logT
    ascends: the lookups bracket logT by binary search and index the tables
    by position, so a mismatch gives wrong values, not an error."""
    coef, vec = np.shape(op['coefT']), np.shape(op['vec'])
    if len(coef) != 4:
        raise ValueError(f'op["coefT"] must be (S, c, nlay, nw), not {coef}')
    if len(vec) != 3 or (vec[0], vec[2]) != (coef[0], coef[1]):
        raise ValueError(
            f'op["vec"] must be (S, nT, c) = ({coef[0]}, nT, {coef[1]}) to '
            f'match op["coefT"] {coef}, not {vec}')
    check_ascending('op["logT"]', op['logT'], vec[1])
    if tonly is not None and np.shape(tonly)[1:] != (vec[1], coef[3]):
        raise ValueError(
            f'tonly must be (E, nT, nw) = (E, {vec[1]}, {coef[3]}) to match '
            f'op["logT"] and op["coefT"], not {np.shape(tonly)}')


class PCAOpacity:
    """Absorption from PCA-compressed cross sections and mixing ratios.

    ln kappa = ln(sum_s exp(ln sigma_s(T, P) + a_s)) + ln n, with n = P /
    (k T) and a_s the ln mixing ratio of species s (for the CIA
    pseudo-species, ln f_H2^2 and ln f_H2 f_He). ln sigma_s is the PCA
    expansion: per component c, a vector of log T times a coefficient
    spectrum on the layer pressures, both interpolated linearly (log T, log
    P), clipped to the tables.

    pad() moves the coefficients to the device, keeps them in arrs and
    drops the host copy (the tables can take GBs): pad a provider once, and
    build one provider per model. Calling it before pad() raises
    RuntimeError. Pass arrs (and abundances) to __call__ explicitly inside
    jitted functions, so they are arguments rather than compiled-in
    constants.

    Attributes:
      vec: (S, nT, c) component vectors on logT.
      logT: (nT,) log10 temperature nodes [K].
      layer_pressure_pa: (nlay,) layer pressures [Pa], ascending.
      log10_layer_pa: (nlay,) log10 of the layer pressures [Pa], the axis
        the tables are interpolated on.
      abundances: Default ln mixing ratios, (S [+ E],).
      nw: Number of wavelengths.
      dtype: Precision of the tables and the result.
      arrs: After pad(): dict(cs=(S, c, nlay, total), vec, tonly).
    """

    def __init__(self,
                 op,
                 layer_pressure_pa,
                 abundances,
                 dtype=np.float32,
                 tonly=None):
        """Initializes the provider.

        Args:
          op: dict with 'coefT' (S, c, nlay, nw) coefficients on the layer
            pressures, 'vec' (S, nT, c) and 'logT' (nT,) log10 T [K].
          layer_pressure_pa: (nlay,) layer pressures [Pa], ascending. A
            table whose layers are in bar needs them times
            constants.PA_PER_BAR.
          abundances: (S [+ E],) or (S [+ E],) + cell shape ln mixing
            ratios: one row per PCA species, then one per T-only one.
          dtype: Precision of the tables and the result.
          tonly: Optional (E, nT, nw) log10 cross sections [m^2] that
            depend on T only (on the same logT nodes), e.g. an analytic
            line table or a Rayleigh cross section; their abundances follow
            the S PCA ones.

        Raises:
          ValueError: If the tables' shapes do not agree (S species, c
            components, nT temperatures, nw wavelengths), logT is not
            finite and strictly ascending, the layer pressures are not
            finite, positive and ascending or do not match the coefficients'
            layers, or abundances does not have one row per species.
        """
        _check_tables(op, tonly)
        layer_pressure_pa = np.asarray(layer_pressure_pa, float)
        n_layer = np.shape(op['coefT'])[2]
        if layer_pressure_pa.shape != (n_layer,):
            raise ValueError(
                'layer_pressure_pa must have one value per layer of '
                f'op["coefT"] ({n_layer}), not shape '
                f'{layer_pressure_pa.shape}')
        if not (np.all(np.isfinite(layer_pressure_pa)) and
                np.all(layer_pressure_pa > 0.0) and
                np.all(np.diff(layer_pressure_pa) > 0.0)):
            raise ValueError(
                'layer_pressure_pa must be finite, positive and ascending '
                '[Pa]; check the unit (bar x 1e5): it runs from '
                f'{layer_pressure_pa[0]:.3g} to {layer_pressure_pa[-1]:.3g}')
        self.coef = np.asarray(op['coefT'], dtype)
        self.vec = jnp.asarray(op['vec'], dtype)
        self.logT = jnp.asarray(op['logT'], dtype)
        self.layer_pressure_pa = layer_pressure_pa
        self.log10_layer_pa = jnp.asarray(np.log10(layer_pressure_pa), dtype)
        self.abundances = jnp.asarray(abundances, dtype)
        self.tonly = None if tonly is None else np.asarray(tonly, dtype)
        _check_abundance_rows(self.abundances, self.coef.shape[0],
                              0 if tonly is None else np.shape(tonly)[0])
        self.nw = self.coef.shape[-1]
        self.dtype = dtype
        # The sum of the species' cross sections is floored here before its
        # log: where it underflows (float32 flushes below ~1e-38 to 0) kappa
        # is negligible, and log(0) = -inf has a NaN gradient.
        self._sum_floor = np.finfo(dtype).tiny
        self.arrs = None

    def pad(self, lo, total):
        """Pads the tables along wavelength with their edge values and moves
        them to the device.

        Args:
          lo: Pixels added before the first wavelength.
          total: Padded length.

        Returns:
          The arrays to pass as __call__'s arrs (also kept in self.arrs).

        Raises:
          RuntimeError: If the provider was already padded: the host tables
            are freed on the first call, so it cannot be repeated.
        """
        if self.coef is None:
            raise RuntimeError('this PCAOpacity was already padded (its host '
                               'tables are freed): build one per model')
        hi = max(total - lo - self.nw, 0)
        cs = jnp.asarray(
            np.pad(self.coef, ((0, 0), (0, 0), (0, 0), (lo, hi)),
                   mode='edge')[..., :total])
        self.coef = None  # keep one copy
        to = None
        if self.tonly is not None:
            to = jnp.asarray(
                np.pad(self.tonly, ((0, 0), (0, 0), (lo, hi)),
                       mode='edge')[..., :total])
        self.arrs = dict(cs=cs, vec=self.vec, tonly=to)
        return self.arrs

    @property
    def cs(self):
        """The padded coefficients, (S, c, nlay, total)."""
        return self.arrs['cs']

    def __call__(self,
                 temperature,
                 pressure_pa,
                 start,
                 n,
                 abundances=None,
                 arrs=None):
        """Computes ln kappa [1/m] of a wavelength batch.

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa], temperature's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths in the batch.
          abundances: ln mixing ratios, (S [+ E],) or (S [+ E],) +
            temperature.shape (default self.abundances).
          arrs: pad()'s arrays (default the ones pad() kept).

        Returns:
          ln kappa [1/m], shape temperature.shape + (n,).

        Raises:
          RuntimeError: If arrs is None and pad() has not been called.
          ValueError: If abundances does not have one row per species.
        """
        arrs = self.arrs if arrs is None else arrs
        if arrs is None:
            raise RuntimeError('PCAOpacity was called before pad(lo, total): '
                               'pad it (the retrieval models do), or pass '
                               'arrs=')
        temperature = jnp.asarray(temperature)
        pressure_pa = jnp.asarray(pressure_pa)
        abund = jnp.asarray(
            self.abundances if abundances is None else abundances)
        n_species = arrs['cs'].shape[0]
        n_tonly = 0 if arrs.get('tonly') is None else arrs['tonly'].shape[0]
        _check_abundance_rows(abund, n_species, n_tonly)
        lt = jnp.clip(jnp.log10(temperature), self.logT[0],
                      self.logT[-1]).astype(self.dtype)
        lp = jnp.clip(jnp.log10(pressure_pa), self.log10_layer_pa[0],
                      self.log10_layer_pa[-1]).astype(self.dtype)
        it, wt = bracket_weight(self.logT, lt)
        ip, wp = bracket_weight(self.log10_layer_pa, lp)
        if abund.ndim == 1:
            abund = abund.reshape(abund.shape + (1,) * temperature.ndim)
        abund = jnp.broadcast_to(abund, (abund.shape[0],) +
                                 temperature.shape).astype(self.dtype)

        def add(acc, xs):
            # (c, nlay, total), (nT, c), temperature.shape
            cs, vs, row = xs
            seg = lax.dynamic_slice_in_dim(cs, start, n, axis=2)
            v = (vs[it] * (1 - wt)[..., None] +
                 vs[it + 1] * wt[..., None]) * constants.LN10  # shape + (c,)
            lo, hi = seg[:, ip], seg[:, ip + 1]  # (c,) + shape + (n,)
            w1 = wp[..., None]
            lg = sum(v[..., c, None] * (lo[c] + (hi[c] - lo[c]) * w1)
                     for c in range(cs.shape[0]))
            return acc + jnp.exp(lg + row[..., None]), None

        acc, _ = lax.scan(add, jnp.zeros(temperature.shape + (n,), self.dtype),
                          (arrs['cs'], arrs['vec'], abund[:n_species]))
        if arrs.get('tonly') is not None:

            def add_t(acc, xs):
                tab, row = xs  # (nT, total), temperature.shape
                seg = lax.dynamic_slice_in_dim(tab, start, n, axis=1)
                lg = (seg[it] * (1 - wt)[..., None] +
                      seg[it + 1] * wt[..., None])
                return acc + jnp.exp(constants.LN10 * lg + row[..., None]), None

            acc, _ = lax.scan(add_t, acc, (arrs['tonly'], abund[n_species:]))
        lnn = _ln_number_density(pressure_pa, temperature).astype(self.dtype)
        return jnp.log(jnp.maximum(acc, self._sum_floor)) + lnn[..., None]


class GridOpacity:
    """A per-call (T, P) table of a base provider, interpolated per cell.

    The base (a PCAOpacity with spatially constant abundances, or abundances
    given per node) is evaluated on temperature_nodes x pressure_nodes_pa,
    then each cell takes the bilinear blend in (log T, log P) of ln(kappa /
    n), plus its own ln n. On the PCA's own T nodes each species' ln sigma
    is already bilinear, so the only approximation is interpolating the
    species' sum in log.

    Attributes:
      base: The provider evaluated on the nodes.
      dtype, nw: The base's precision and number of wavelengths.
      temperature_grid, pressure_grid_pa: (nT, nP) the node temperatures
        [K] and pressures [Pa] (where per-node abundances, e.g. equilibrium
        abundances, are evaluated).
    """

    def __init__(self, base, temperature_nodes, pressure_nodes_pa=None):
        """Initializes the grid.

        Args:
          base: A PCAOpacity.
          temperature_nodes: Ascending temperature nodes [K].
          pressure_nodes_pa: Ascending pressure nodes [Pa] (default the
            base's layer pressures). Nodes above the cross sections' top
            clamp the cross sections there, while per-node abundances
            still follow P.

        Raises:
          ValueError: If a node array is not 1-D, finite, positive and
            ascending.
        """
        if pressure_nodes_pa is None:
            pressure_nodes_pa = base.layer_pressure_pa
        nodes = []
        for name, x in (('temperature_nodes', temperature_nodes),
                        ('pressure_nodes_pa', pressure_nodes_pa)):
            x = np.asarray(x, float)
            if x.ndim != 1 or x.size < 2 or not (
                    np.all(np.isfinite(x)) and np.all(x > 0.0) and
                    np.all(np.diff(x) > 0.0)):
                raise ValueError(f'{name} must be 1-D (at least 2 values), '
                                 f'finite, positive and ascending, not {x}')
            nodes.append(x)
        self.base = base
        self.dtype = base.dtype
        self.lT = jnp.asarray(np.log10(nodes[0]), base.dtype)
        self.lP = jnp.asarray(np.log10(nodes[1]), base.dtype)
        shape = (nodes[0].size, nodes[1].size)
        self.temperature_grid = jnp.broadcast_to(
            jnp.asarray(nodes[0], base.dtype)[:, None], shape)
        self.pressure_grid_pa = jnp.broadcast_to(
            jnp.asarray(nodes[1], base.dtype)[None, :], shape)

    @property
    def nw(self):
        """The base's number of wavelengths."""
        return self.base.nw

    def pad(self, lo, total):
        """Pads the base's tables (PCAOpacity.pad, which cannot be repeated).

        Args:
          lo: Pixels added before the first wavelength.
          total: Padded length.

        Returns:
          The base's arrays, to pass as __call__'s arrs.

        Raises:
          RuntimeError: If the base was already padded.
        """
        return self.base.pad(lo, total)

    @property
    def arrs(self):
        """The base's padded arrays."""
        return self.base.arrs

    def __call__(self,
                 temperature,
                 pressure_pa,
                 start,
                 n,
                 abundances=None,
                 arrs=None):
        """Computes ln kappa [1/m] of a wavelength batch.

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa], temperature's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths in the batch.
          abundances: The base's ln mixing ratios, per node ((S [+ E], nT,
            nP)) or constant ((S [+ E],)) (default the base's own).
          arrs: The base's padded arrays (default the ones pad() kept).

        Returns:
          ln kappa [1/m], shape temperature.shape + (n,).

        Raises:
          RuntimeError: If arrs is None and pad() has not been called.
          ValueError: If abundances does not have one row per species.
        """
        temperature = jnp.asarray(temperature)
        pressure_pa = jnp.asarray(pressure_pa)
        tab = self.base(self.temperature_grid,
                        self.pressure_grid_pa,
                        start,
                        n,
                        abundances=abundances,
                        arrs=arrs)  # (nT, nP, n) ln kappa
        m, wt = bracket_weight(
            self.lT,
            jnp.clip(jnp.log10(temperature), self.lT[0],
                     self.lT[-1]).astype(self.lT.dtype))
        q, wp = bracket_weight(
            self.lP,
            jnp.clip(jnp.log10(pressure_pa), self.lP[0],
                     self.lP[-1]).astype(self.lP.dtype))
        # The node densities are inside tab: interpolate ln(kappa / n), then
        # add the cell's own.
        tab = tab - _ln_number_density(self.pressure_grid_pa,
                                       self.temperature_grid)[..., None]
        return (blend_bilinear(tab, m, wt, q, wp) +
                _ln_number_density(pressure_pa,
                                   temperature).astype(tab.dtype)[..., None])
