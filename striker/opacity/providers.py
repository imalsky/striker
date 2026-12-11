"""Opacity providers built from PCA-compressed cross sections, for retrievals.

PCAOpacity evaluates the compressed cross sections of every species at each
(T, P) it is asked for, weighted by per-call mixing ratios (rows).
GridOpacity evaluates them once per call on a (T, P) node grid and
interpolates that small table, which is much cheaper when many cells share
the same composition. Both follow the provider protocol of
rt.live_transit.Transit3DLive: a callable (tav, pav, start, n, rows=, arrs=)
-> ln kappa [1/m], and pad(lo, total).

Units: T in K, P in bar (the unit of the PCA tables' layer pressures).
See docs/retrievals.rst.
"""
import numpy as np
import jax.numpy as jnp
from jax import lax

from striker.utils import constants

__all__ = ['PCAOpacity', 'GridOpacity']

LN10 = float(np.log(10.0))
# Number density n = P / (k T) [1/m^3] of a pressure in bar.
_PA_PER_BAR = float(constants.PA_PER_BAR)
_K_B = float(constants.K_B)


def _bracket(grid, x):
    """Lower node index on grid and the linear weight of x (x inside the
    grid: callers clip it)."""
    i = jnp.clip(
        jnp.searchsorted(grid, x, side='right') - 1, 0, grid.shape[0] - 2)
    return i, (x - grid[i]) / (grid[i + 1] - grid[i])


def _ln_number_density(pressure_bar, temperature):
    return jnp.log(pressure_bar * _PA_PER_BAR / (_K_B * temperature))


class PCAOpacity:
    """Absorption from PCA-compressed cross sections and mixing ratios.

    ln kappa = ln(sum_s exp(ln sigma_s(T, P) + row_s)) + ln n, with n = P /
    (k T) and row_s the ln mixing ratio of species s (for the CIA
    pseudo-species, ln f_H2^2 and ln f_H2 f_He). ln sigma_s is the PCA
    expansion: per component c, a vector of log T times a coefficient
    spectrum on the layer pressures, both interpolated linearly (log T, log
    P), clipped to the tables.

    pad() moves the coefficients to the device, keeps them in arrs and
    drops the host copy (the tables can take GBs): pad a provider once.
    Pass arrs (and rows) to __call__ explicitly inside jitted functions,
    so they are arguments rather than compiled-in constants.

    Attributes:
      vec: (S, nT, c) component vectors on logT.
      logT: (nT,) log10 temperature nodes [K].
      lay: (nlay,) log10 layer pressures [bar].
      rows: Default rows, (S [+ E],).
      nw: Number of wavelengths.
      dtype: Precision of the tables and the result.
      arrs: After pad(): dict(cs=(S, c, nlay, total), vec, tonly).
    """

    def __init__(self, op, p_lay, rows, dtype=np.float32, tonly=None):
        """Initializes the provider.

        Args:
          op: dict with 'coefT' (S, c, nlay, nw) coefficients on the layer
            pressures, 'vec' (S, nT, c) and 'logT' (nT,) log10 T [K].
          p_lay: (nlay,) layer pressures [bar], ascending.
          rows: (S [+ E],) or (S [+ E],) + cell shape ln mixing ratios.
          dtype: Precision of the tables and the result.
          tonly: Optional (E, nT, nw) log10 cross sections [m^2] that
            depend on T only (on the same logT nodes), e.g. an analytic
            line table or a Rayleigh cross section; their rows follow the
            S PCA rows.
        """
        self.coef = np.asarray(op['coefT'], dtype)
        self.vec = jnp.asarray(op['vec'], dtype)
        self.logT = jnp.asarray(op['logT'], dtype)
        self.lay = jnp.asarray(np.log10(p_lay), dtype)
        self.rows = jnp.asarray(rows, dtype)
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

    def __call__(self, tav, pav, start, n, rows=None, arrs=None):
        """ln kappa [1/m] for a wavelength batch, shape tav.shape + (n,).

        Args:
          tav: Temperatures [K].
          pav: Pressures [bar], tav's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths.
          rows: ln mixing ratios (default self.rows).
          arrs: pad()'s arrays (default self.arrs).
        """
        arrs = self.arrs if arrs is None else arrs
        rows = self.rows if rows is None else rows
        lt = jnp.clip(jnp.log10(tav), self.logT[0],
                      self.logT[-1]).astype(self.dtype)
        lp = jnp.clip(jnp.log10(pav), self.lay[0],
                      self.lay[-1]).astype(self.dtype)
        it, wt = _bracket(self.logT, lt)
        ip, wp = _bracket(self.lay, lp)
        if rows.ndim == 1:
            rows = rows.reshape(rows.shape + (1,) * tav.ndim)
        rows = jnp.broadcast_to(rows,
                                (rows.shape[0],) + tav.shape).astype(self.dtype)
        n_species = arrs['cs'].shape[0]

        def add(acc, xs):
            # (c, nlay, total), (nT, c), tav.shape
            cs, vs, row = xs
            seg = lax.dynamic_slice_in_dim(cs, start, n, axis=2)
            v = (vs[it] * (1 - wt)[..., None] +
                 vs[it + 1] * wt[..., None]) * LN10  # tav.shape + (c,)
            lo, hi = seg[:, ip], seg[:, ip + 1]  # (c,) + tav.shape + (n,)
            w1 = wp[..., None]
            lg = sum(v[..., c, None] * (lo[c] + (hi[c] - lo[c]) * w1)
                     for c in range(cs.shape[0]))
            return acc + jnp.exp(lg + row[..., None]), None

        acc, _ = lax.scan(add, jnp.zeros(tav.shape + (n,), self.dtype),
                          (arrs['cs'], arrs['vec'], rows[:n_species]))
        if arrs.get('tonly') is not None:

            def add_t(acc, xs):
                tab, row = xs  # (nT, total), tav.shape
                seg = lax.dynamic_slice_in_dim(tab, start, n, axis=1)
                lg = (seg[it] * (1 - wt)[..., None] +
                      seg[it + 1] * wt[..., None])
                return acc + jnp.exp(LN10 * lg + row[..., None]), None

            acc, _ = lax.scan(add_t, acc, (arrs['tonly'], rows[n_species:]))
        lnn = _ln_number_density(pav, tav).astype(self.dtype)
        return jnp.log(acc) + lnn[..., None]


class GridOpacity:
    """A per-call (T, P) table of a base provider, interpolated per cell.

    The base (a PCAOpacity with spatially constant rows, or rows given per
    node) is evaluated on T_nodes x P_nodes, then each cell takes the
    bilinear blend in (log T, log P) of ln(kappa / n), plus its own ln n.
    On the PCA's own T nodes each species' ln sigma is already bilinear,
    so the only approximation is interpolating the species' sum in log.

    Attributes:
      base: The provider evaluated on the nodes.
      lT, lP: log10 T [K] and log10 P [bar] nodes.
      Tg, Pg: (nT, nP) the node temperatures [K] and pressures [bar] (where
        per-node rows, e.g. equilibrium abundances, are evaluated).
    """

    def __init__(self, base, T_nodes, P_nodes=None):
        """Initializes the grid.

        Args:
          base: A PCAOpacity.
          T_nodes: Ascending temperature nodes [K].
          P_nodes: Ascending pressure nodes [bar] (default the base's layer
            pressures). Nodes above the cross sections' top clamp the
            cross sections there, while per-node rows still follow P.
        """
        self.base = base
        self.lT = jnp.log10(jnp.asarray(T_nodes, base.dtype))
        self.lP = (base.lay if P_nodes is None else jnp.log10(
            jnp.asarray(P_nodes, base.dtype)))
        shape = (self.lT.size, self.lP.size)
        self.Tg = jnp.broadcast_to((10.0**self.lT)[:, None], shape)
        self.Pg = jnp.broadcast_to((10.0**self.lP)[None, :], shape)

    def pad(self, lo, total):
        """The base's pad(lo, total)."""
        return self.base.pad(lo, total)

    @property
    def arrs(self):
        """The base's padded arrays."""
        return self.base.arrs

    def __call__(self, tav, pav, start, n, rows=None, arrs=None):
        """ln kappa [1/m] for a wavelength batch, shape tav.shape + (n,).

        Args:
          tav: Temperatures [K].
          pav: Pressures [bar], tav's shape.
          start: First padded wavelength of the batch.
          n: Number of wavelengths.
          rows: The base's rows, per node ((R, nT, nP)) or constant.
          arrs: The base's padded arrays (default its own).
        """
        tab = self.base(self.Tg, self.Pg, start, n, rows=rows,
                        arrs=arrs)  # (nT, nP, n) ln kappa
        m, wt = _bracket(
            self.lT,
            jnp.clip(jnp.log10(tav), self.lT[0],
                     self.lT[-1]).astype(self.lT.dtype))
        q, wp = _bracket(
            self.lP,
            jnp.clip(jnp.log10(pav), self.lP[0],
                     self.lP[-1]).astype(self.lP.dtype))
        # The node densities are inside tab: interpolate ln(kappa / n), then
        # add the cell's own.
        tab = tab - _ln_number_density(self.Pg, self.Tg)[..., None]
        wt, wp = wt[..., None], wp[..., None]
        c0 = tab[m, q] * (1 - wp) + tab[m, q + 1] * wp
        c1 = tab[m + 1, q] * (1 - wp) + tab[m + 1, q + 1] * wp
        return (c0 * (1 - wt) + c1 * wt +
                _ln_number_density(pav, tav).astype(tab.dtype)[..., None])
