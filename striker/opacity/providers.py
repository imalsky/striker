"""Opacity providers built from PCA-compressed cross sections, for retrievals.

PCAOpacity evaluates the compressed cross sections of every species at each
(T, P) it is asked for, weighted by per-call mixing ratios (abundances).
GridOpacity evaluates them once per call on a (T, P) node grid and
interpolates that small table, which is much cheaper when many cells share
the same composition. Both follow the provider protocol of
retrieval.Transmission3D: a callable (temperature, pressure_pa, start, n,
abundances=, arrs=) -> ln kappa [1/m], and pad(lo, total).

Units: T in K, P in Pa. The tables are interpolated in log10 of the pressure
in bar (the PCA tables' own unit), converted once per call.
See docs/retrievals.rst.
"""
import numpy as np
import jax.numpy as jnp
from jax import lax

from striker.utils import constants

__all__ = ['PCAOpacity', 'GridOpacity']

LN10 = float(np.log(10.0))
# log10 of the pressure unit the PCA tables interpolate in (bar), in Pa.
_LOG10_PA_PER_BAR = float(np.log10(constants.PA_PER_BAR))
_K_B = float(constants.K_B)


def _bracket(grid, x):
    """Lower node index on grid and the linear weight of x (x inside the
    grid: callers clip it)."""
    i = jnp.clip(
        jnp.searchsorted(grid, x, side='right') - 1, 0, grid.shape[0] - 2)
    return i, (x - grid[i]) / (grid[i + 1] - grid[i])


def _log10_bar(pressure_pa):
    return jnp.log10(pressure_pa) - _LOG10_PA_PER_BAR


def _ln_number_density(pressure_pa, temperature):
    """ln of the number density P / (k T) [1/m^3]."""
    return jnp.log(pressure_pa / (_K_B * temperature))


class PCAOpacity:
    """Absorption from PCA-compressed cross sections and mixing ratios.

    ln kappa = ln(sum_s exp(ln sigma_s(T, P) + a_s)) + ln n, with n = P /
    (k T) and a_s the ln mixing ratio of species s (for the CIA
    pseudo-species, ln f_H2^2 and ln f_H2 f_He). ln sigma_s is the PCA
    expansion: per component c, a vector of log T times a coefficient
    spectrum on the layer pressures, both interpolated linearly (log T, log
    P), clipped to the tables.

    pad() moves the coefficients to the device, keeps them in arrs and
    drops the host copy (the tables can take GBs): pad a provider once.
    Pass arrs (and abundances) to __call__ explicitly inside jitted
    functions, so they are arguments rather than compiled-in constants.

    Attributes:
      vec: (S, nT, c) component vectors on logT.
      logT: (nT,) log10 temperature nodes [K].
      layer_pressure_pa: (nlay,) layer pressures [Pa], ascending.
      log10_layer_bar: (nlay,) log10 of the layer pressures in bar, the
        axis the tables are interpolated on.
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
          abundances: (S [+ E],) or (S [+ E],) + cell shape ln mixing ratios.
          dtype: Precision of the tables and the result.
          tonly: Optional (E, nT, nw) log10 cross sections [m^2] that
            depend on T only (on the same logT nodes), e.g. an analytic
            line table or a Rayleigh cross section; their abundances follow
            the S PCA ones.

        Raises:
          ValueError: If the layer pressures are not positive and
            ascending, or do not match the coefficients' layers.
        """
        layer_pressure_pa = np.asarray(layer_pressure_pa, float)
        n_layer = np.shape(op['coefT'])[2]
        if layer_pressure_pa.shape != (n_layer,):
            raise ValueError(
                'layer_pressure_pa must have one value per layer of '
                f'op["coefT"] ({n_layer}), not shape '
                f'{layer_pressure_pa.shape}')
        if not (np.all(layer_pressure_pa > 0.0) and
                np.all(np.diff(layer_pressure_pa) > 0.0)):
            raise ValueError('layer_pressure_pa must be positive and '
                             'ascending [Pa]; check the unit (bar x 1e5)')
        self.coef = np.asarray(op['coefT'], dtype)
        self.vec = jnp.asarray(op['vec'], dtype)
        self.logT = jnp.asarray(op['logT'], dtype)
        self.layer_pressure_pa = layer_pressure_pa
        self.log10_layer_bar = jnp.asarray(
            np.log10(layer_pressure_pa) - _LOG10_PA_PER_BAR, dtype)
        self.abundances = jnp.asarray(abundances, dtype)
        self.tonly = None if tonly is None else np.asarray(tonly, dtype)
        self.nw = self.coef.shape[-1]
        self.dtype = dtype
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
          RuntimeError: If the provider was already padded.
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
        """ln kappa [1/m] of a wavelength batch, shape temperature.shape + (n,).

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa], temperature's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths.
          abundances: ln mixing ratios (default self.abundances).
          arrs: pad()'s arrays (default self.arrs).
        """
        arrs = self.arrs if arrs is None else arrs
        abund = self.abundances if abundances is None else abundances
        lt = jnp.clip(jnp.log10(temperature), self.logT[0],
                      self.logT[-1]).astype(self.dtype)
        lp = jnp.clip(_log10_bar(pressure_pa), self.log10_layer_bar[0],
                      self.log10_layer_bar[-1]).astype(self.dtype)
        it, wt = _bracket(self.logT, lt)
        ip, wp = _bracket(self.log10_layer_bar, lp)
        if abund.ndim == 1:
            abund = abund.reshape(abund.shape + (1,) * temperature.ndim)
        abund = jnp.broadcast_to(abund, (abund.shape[0],) +
                                 temperature.shape).astype(self.dtype)
        n_species = arrs['cs'].shape[0]

        def add(acc, xs):
            # (c, nlay, total), (nT, c), temperature.shape
            cs, vs, row = xs
            seg = lax.dynamic_slice_in_dim(cs, start, n, axis=2)
            v = (vs[it] * (1 - wt)[..., None] +
                 vs[it + 1] * wt[..., None]) * LN10  # shape + (c,)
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
                return acc + jnp.exp(LN10 * lg + row[..., None]), None

            acc, _ = lax.scan(add_t, acc, (arrs['tonly'], abund[n_species:]))
        lnn = _ln_number_density(pressure_pa, temperature).astype(self.dtype)
        return jnp.log(acc) + lnn[..., None]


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
      dtype: The base's precision.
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
          ValueError: If a node array is not 1-D, positive and ascending.
        """
        if pressure_nodes_pa is None:
            pressure_nodes_pa = base.layer_pressure_pa
        nodes = []
        for name, x in (('temperature_nodes', temperature_nodes),
                        ('pressure_nodes_pa', pressure_nodes_pa)):
            x = np.asarray(x, float)
            if x.ndim != 1 or x.size < 2 or not (np.all(x > 0.0) and np.all(
                    np.diff(x) > 0.0)):
                raise ValueError(f'{name} must be 1-D (at least 2 values), '
                                 f'positive and ascending, not {x}')
            nodes.append(x)
        self.base = base
        self.dtype = base.dtype
        self.lT = jnp.asarray(np.log10(nodes[0]), base.dtype)
        self.lP = jnp.asarray(np.log10(nodes[1]) - _LOG10_PA_PER_BAR,
                              base.dtype)
        shape = (nodes[0].size, nodes[1].size)
        self.temperature_grid = jnp.broadcast_to(
            jnp.asarray(nodes[0], base.dtype)[:, None], shape)
        self.pressure_grid_pa = jnp.broadcast_to(
            jnp.asarray(nodes[1], base.dtype)[None, :], shape)

    def pad(self, lo, total):
        """The base's pad(lo, total)."""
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
        """ln kappa [1/m] of a wavelength batch, shape temperature.shape + (n,).

        Args:
          temperature: Temperatures [K].
          pressure_pa: Pressures [Pa], temperature's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths.
          abundances: The base's ln mixing ratios, per node ((R, nT, nP)) or
            constant.
          arrs: The base's padded arrays (default its own).
        """
        tab = self.base(self.temperature_grid,
                        self.pressure_grid_pa,
                        start,
                        n,
                        abundances=abundances,
                        arrs=arrs)  # (nT, nP, n) ln kappa
        m, wt = _bracket(
            self.lT,
            jnp.clip(jnp.log10(temperature), self.lT[0],
                     self.lT[-1]).astype(self.lT.dtype))
        q, wp = _bracket(
            self.lP,
            jnp.clip(_log10_bar(pressure_pa), self.lP[0],
                     self.lP[-1]).astype(self.lP.dtype))
        # The node densities are inside tab: interpolate ln(kappa / n), then
        # add the cell's own.
        tab = tab - _ln_number_density(self.pressure_grid_pa,
                                       self.temperature_grid)[..., None]
        wt, wp = wt[..., None], wp[..., None]
        c0 = tab[m, q] * (1 - wp) + tab[m, q + 1] * wp
        c1 = tab[m + 1, q] * (1 - wp) + tab[m + 1, q + 1] * wp
        return (c0 * (1 - wt) + c1 * wt +
                _ln_number_density(pressure_pa,
                                   temperature).astype(tab.dtype)[..., None])
