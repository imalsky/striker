"""3D transmission with the geometry rebuilt in every call, for retrievals.

Transit3DLive takes the level altitudes as an input of each call, so the
levels can follow each sample's hydrostatics (columns_on_levels), on a fixed
superset of (column, level) pairs. The optical depth of every ray is a dense
product of path weights and pair opacities, tau = W kappa, one batched
matrix product per wavelength batch. Its output is the absorbing area of
each limb sector (east / west, latitude band) at each phase node, from
which a retrieval builds per-exposure spectra through ingress and egress.

The vertical scheme is fast_transit's shell='linear' (kappa at the levels,
linear in radius, chords integrated exactly). Units: T in K, P in bar,
lengths in m, wavelengths in um (ln-uniform), phases in deg.
See docs/retrievals.rst.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from striker.opacity.providers import GridOpacity, PCAOpacity
from striker.rt.fast_transit import (TableOpacity, Transit3D, fine_lon,
                                     limb_centers, lon_bracket, los_velocity)
from striker.utils import constants

__all__ = [
    'Transit3DLive', 'columns_on_levels', 'level_weights_levels',
    'limb_weights_levels_j', 'fine_lon', 'PCAOpacity', 'GridOpacity',
    'TableOpacity', 'Transit3D'
]

C_M_S = float(constants.C)
DOPPLER_MODES = ('off', 'exact', 'first', 'second')
# A column whose hydrostatic radius would pass 20 r_planet (1 / r <= 0.05 /
# r_planet: unbound gas) is capped there.
_INV_R_FLOOR = 0.05
# Doppler padding beyond the largest shift [pixels]: the linear blend
# between pixels and the finite differences of 'first' / 'second' read
# neighbours of the shifted position.
_PAD_MARGIN = 3


def columns_on_levels(T_nat, P_nat, z_levels, r_planet, mass, mu):
    """Puts columns on common altitude levels by hydrostatic balance.

    Per column, gravity G M / r^2 and the layer means of T and mu between
    native levels give 1 / r_i+1 = 1 / r_i - k T ln(P_i / P_i+1) / (mu m_u
    G M). (T, ln P) are then interpolated onto z_levels, isothermal (at the
    top level's T and mu) above each column's own top.

    Args:
      T_nat: (..., nP) temperatures [K] on the native levels.
      P_nat: (nP,) native pressures [bar], deepest first; P_nat[0] is at
        radius r_planet.
      z_levels: (nlev,) altitudes [m] to put the columns on, descending.
      r_planet: Radius of P_nat[0] [m].
      mass: Planet mass [kg].
      mu: Mean molecular weight [amu], a scalar or (..., nP) per level.

    Returns:
      (T (..., nlev) [K], P (..., nlev) [bar], z (..., nP) [m]): the
      columns on the levels, and the native levels' altitudes.
    """
    k_b, amu, g = (float(constants.K_B), float(constants.AMU),
                   float(constants.G))
    lnP = jnp.log(jnp.asarray(P_nat))
    mu = jnp.broadcast_to(jnp.asarray(mu, T_nat.dtype), T_nat.shape)
    Tm = 0.5 * (T_nat[..., 1:] + T_nat[..., :-1])
    mum = 0.5 * (mu[..., 1:] + mu[..., :-1])
    c = k_b * Tm * (lnP[:-1] - lnP[1:]) / (mum * amu * g * mass)
    inv_r = 1.0 / r_planet - jnp.concatenate(
        [jnp.zeros(Tm.shape[:-1] + (1,)),
         jnp.cumsum(c, axis=-1)], axis=-1)
    inv_r = jnp.maximum(inv_r, _INV_R_FLOOR / r_planet)
    z = 1.0 / inv_r - r_planet  # (..., nP), increasing
    zq = jnp.asarray(z_levels)

    def col(zc, Tc, mc):
        lp = jnp.interp(zq, zc, lnP)
        t = jnp.interp(zq, zc, Tc)
        rt = r_planet + zc[-1]
        # Above the top: isothermal at T_top, ln P drops by (1 / rt - 1 / r)
        # mu m_u G M / (k T).
        above = zq > zc[-1]
        lp_up = lnP[-1] - (1.0 / rt - 1.0 /
                           (r_planet + zq)) * mc[-1] * amu * g * mass / (k_b *
                                                                         Tc[-1])
        return jnp.where(above, Tc[-1], t), jnp.exp(jnp.where(above, lp_up, lp))

    shp = T_nat.shape[:-1]
    n = T_nat.shape[-1]
    Tq, Pq = jax.vmap(col)(z.reshape(-1, n), T_nat.reshape(-1, n),
                           mu.reshape(-1, n))
    return Tq.reshape(shp + (zq.size,)), Pq.reshape(shp + (zq.size,)), z


def level_weights_levels(alt, r_planet, lat):
    """Path weights of shell='linear' that do not depend on longitude.

    kappa is taken at the levels and linear in radius between them; each
    chord segment is integrated exactly (int r ds = (s r + a^2 ln((s + r) /
    a)) / 2).

    Args:
      alt: (n,) level altitudes [m], descending (top first).
      r_planet: Radius of altitude 0 [m].
      lat: (nlat,) latitudes [deg].

    Returns:
      (wlev (n, n) [m], phi (nlat, n, n) [deg]): the weight of level i on
      the ray tangent at level j, and the angle from the limb centre at
      which that ray crosses level i.
    """
    r = r_planet + jnp.asarray(alt)
    n = r.shape[0]
    a = r[:, None]  # the tangent radius of ray j
    lo, up = r[None, 1:], r[None, :-1]  # shell i: levels i (lo), i - 1 (up)
    valid = jnp.arange(1, n)[None, :] <= jnp.arange(n)[:, None]

    def s_of(rr):
        return jnp.sqrt(jnp.maximum(rr**2 - a**2, 0.0))

    def F(rr, ss):
        return 0.5 * (ss * rr + a**2 * jnp.log((ss + rr) / a))

    s_lo, s_up = s_of(lo), s_of(up)
    L = s_up - s_lo
    I = F(up, s_up) - F(lo, s_lo) - lo * L  # int (r - r_lo) ds
    w_up = jnp.where(valid, I / (up - lo), 0.0)
    w_lo = jnp.where(valid, L, 0.0) - w_up
    wlev = jnp.zeros((n, n), r.dtype).at[:, 1:].add(w_lo).at[:, :-1].add(w_up)
    lr = jnp.radians(jnp.asarray(lat))
    s, c = jnp.sin(lr)[:, None, None], jnp.cos(lr)[:, None, None]
    den = jnp.sqrt(
        jnp.maximum(r[None, None, :]**2 - (r[None, :, None] * s)**2, 1e-30))
    phi = jnp.degrees(
        jnp.arccos(jnp.clip(r[None, :, None] * c / den, -1.0, 1.0)))
    return wlev, phi


def _reached_pairs(alt, lat, lon, phase):
    """(2, nlon, n): the (column, level) pairs some ray of each limb (east,
    west) reaches at this phase, with r_planet 1 and alt in its units."""
    wlev, phi = level_weights_levels(alt, 1.0, lat)
    used = []
    for center in limb_centers(phase):
        hit = np.zeros((lon.size, wlev.shape[1]), bool)
        for sgn in (1.0, -1.0):
            m, mn, w = (np.asarray(x) for x in lon_bracket(
                jnp.asarray(lon), (center + sgn * phi) % 360.0))
            # (nlat, j, i): the two bracketing columns and their weights.
            for col, wt in ((m, 1.0 - w), (mn, w)):
                on = (np.asarray(wlev)[None] * wt) != 0
                np.logical_or.at(hit, (col[on], np.nonzero(on)[2]), True)
        used.append(hit)
    return np.stack(used)


def limb_weights_levels_j(alt, r_planet, r_star, lat, dphi=None):
    """Disc weights of shell='linear' (trapezoid in r^2), without the core.

    Args:
      alt: (n,) level altitudes [m], descending.
      r_planet: Radius of altitude 0 [m].
      r_star: Stellar radius [m].
      lat: (nlat,) latitudes [deg].
      dphi: Optional (nlat,) limb-arc weight of each latitude [rad] (e.g.
        Gauss-Legendre); default the latitudes' Voronoi cells.

    Returns:
      (nlat, n) weights: depth = core + sum (1 - e^-tau) w / pi.
    """
    h2 = ((r_planet + jnp.asarray(alt)) / r_star)**2
    dA = 0.5 * (h2[:-1] - h2[1:])
    c = jnp.zeros_like(h2).at[:-1].add(0.5 * dA).at[1:].add(0.5 * dA)
    lat = np.radians(np.asarray(lat, float))
    if dphi is not None:
        return jnp.asarray(np.asarray(dphi, float))[:, None] * c[None, :]
    dphi = np.array([np.pi]) if lat.size == 1 else np.concatenate([
        [0.5 * (lat[0] + lat[1]) + np.pi / 2], 0.5 * (lat[2:] - lat[:-2]),
        [np.pi / 2 - 0.5 * (lat[-1] + lat[-2])]
    ])
    return jnp.asarray(dphi)[:, None] * c[None, :]


def _tent(target, lon_m, dlon):
    """Linear-interpolation weight of column lon_m (uniform periodic grid of
    spacing dlon) at longitude target [deg]."""
    d = (target - lon_m + 180.0) % 360.0 - 180.0
    return jnp.clip(1.0 - jnp.abs(d) / dlon, 0.0, 1.0)


class Transit3DLive:
    """3D transmission with the geometry computed in every call.

    Fixed at construction: the latitudes, a uniform periodic longitude grid
    (fine_lon), the number of levels, the phase nodes and the (column,
    level) pairs: every pair some ray reaches for any atmosphere with z_top
    / r_planet <= zmax_ratio. Each call takes the level altitudes and
    r_planet (channels).

    Doppler modes: 'off'; 'exact' (every phase shifted at its own
    velocities); 'first' (shifted exactly at the nearest reference phase,
    the phase-dependent part of the shift to first order: tau_q = W_q K0 +
    (W_q ds_q) dK0/ds) or 'second' (+ (W_q ds_q^2 / 2) d2K0/ds2). Make the
    reference phases nodes themselves (those need no expansion), about
    15 deg apart: 'second' is then within ~0.3% of 'exact' on the line
    signal.

    Attributes:
      lat, lon: Latitudes and longitude columns [deg].
      phases, ref_phases: Phase nodes and Doppler reference phases [deg].
      nh: Pairs per limb (both limbs padded to it).
      npair: 2 nh.
      pm, pk: (npair,) each pair's column and level (east limb first).
      pair_valid: (2, nh) False on the padding.
      cols: The columns any pair uses.
      arrs: The provider's padded arrays (opacity.pad's result).
    """

    def __init__(self,
                 lat,
                 lon,
                 nlev,
                 r_star,
                 phases,
                 wl,
                 opacity,
                 zmax_ratio,
                 chunk=2048,
                 doppler='first',
                 p_rot=None,
                 wind=True,
                 rotation=True,
                 vmax=30e3,
                 dtype=np.float32,
                 precision='highest',
                 ref_phases=(0.0,),
                 lat_weights=None):
        """Builds the pair superset and pads the opacity provider.

        Args:
          lat: (nlat,) latitudes [deg].
          lon: (nlon,) uniform periodic longitude grid [deg] (fine_lon).
          nlev: Number of altitude levels of each call.
          r_star: Stellar radius [m].
          phases: Phase nodes [deg] (0 = mid-transit).
          wl: (nw,) ln-uniform wavelengths [um].
          opacity: A provider: (tav, pav, start, n, **kw) -> ln kappa
            [1/m] with pad(lo, total) (PCAOpacity, GridOpacity, or
            fast_transit.TableOpacity).
          zmax_ratio: Largest z_top / r_planet a call may use.
          chunk: Wavelengths per batch.
          doppler: One of DOPPLER_MODES.
          p_rot: Rotation period [days] (with rotation).
          wind, rotation: Include the winds / solid-body rotation in the
            line-of-sight velocity.
          vmax: Largest line-of-sight speed [m/s] (sets the padding).
          dtype: Precision of the path weights and opacities.
          precision: Matrix-product precision ('highest', 'high' or
            'default'; jax.lax.Precision).
          ref_phases: Doppler reference phases [deg].
          lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
            Gauss-Legendre).

        Raises:
          ValueError: If lon is not uniform and periodic, wl is not
            ln-uniform, or doppler is unknown.
        """
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.lat_weights = (None if lat_weights is None else np.asarray(
            lat_weights, float))
        dl = np.diff(self.lon)
        if not (np.allclose(dl, dl[0]) and
                np.isclose(dl[0] * self.lon.size, 360.0)):
            raise ValueError('lon must be a uniform periodic grid (fine_lon)')
        if doppler not in DOPPLER_MODES:
            raise ValueError(f'doppler must be one of {DOPPLER_MODES}, not '
                             f'{doppler!r}')
        self.dlon = float(dl[0])
        self.nlat, self.nlon, self.nlev = self.lat.size, self.lon.size, int(
            nlev)
        self.r_star = float(r_star)
        self.phases = np.atleast_1d(np.asarray(phases, float))
        self.ref_phases = np.atleast_1d(np.asarray(ref_phases, float))
        # Each node's reference phase, and the nodes that are references.
        self.node_ref = np.argmin(np.abs(self.phases[:, None] -
                                         self.ref_phases[None, :]),
                                  axis=1)
        self.at_ref = np.isclose(self.phases,
                                 self.ref_phases[self.node_ref],
                                 atol=1e-9,
                                 rtol=0)
        self.q_ref = int(np.argmin(np.abs(self.phases)))  # the phase of rho
        self.wl = np.asarray(wl, float)
        dln = np.diff(np.log(self.wl))
        if not np.allclose(dln, dln.mean(), rtol=1e-5):
            raise ValueError('the wavelength grid must be ln-uniform')
        self.dlnlam = float(dln.mean())
        self.nw = self.wl.size
        self.doppler, self.p_rot = doppler, p_rot
        self.wind, self.rotation = wind, rotation
        self.dtype, self.precision = dtype, precision
        # The pair superset: the reach grows with z_top / r_planet. East
        # pairs, then west, each limb's rays multiplying only their own.
        alt_max = np.linspace(zmax_ratio, 0.0, self.nlev)
        used = np.zeros((2, self.nlon, self.nlev), bool)
        for p in self.phases:
            used |= _reached_pairs(alt_max, self.lat, self.lon, p)
        # (A pair both limbs reach is listed twice.)
        pe, pw = np.nonzero(used[0]), np.nonzero(used[1])
        # Both limbs padded to nh pairs (repeating the last with zero path
        # weight): the pair axis then splits into (limb, nh) without a copy
        # and both limbs go through one batched product.
        self.nh = max(pe[0].size, pw[0].size)

        def padded(p):
            k = self.nh - p[0].size
            return (np.concatenate([p[0], np.repeat(p[0][-1:], k)]),
                    np.concatenate([p[1], np.repeat(p[1][-1:], k)]),
                    np.arange(self.nh) < p[0].size)

        (me, ke, ve), (mw, kw, vw) = padded(pe), padded(pw)
        self.n_east = self.nh
        self.pm, self.pk = np.concatenate([me, mw]), np.concatenate([ke, kw])
        self.pair_valid = np.stack([ve, vw])
        self.npair = self.pm.size
        self.cols = np.unique(self.pm)
        self.pad = (int(np.ceil(np.log1p(vmax / C_M_S) / self.dlnlam)) +
                    _PAD_MARGIN if doppler != 'off' else 0)
        self.chunk = min(chunk, self.nw)
        self.nchunk = -(-self.nw // self.chunk)
        self.opacity = opacity
        self.arrs = opacity.pad(self.pad,
                                self.nchunk * self.chunk + 2 * self.pad)

    def weights(self, alt, r_planet):
        """Path weights of each limb's rays on that limb's pairs.

        Args:
          alt: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          W (nlat, 2, nphase, nlev, nh) [m], in dtype.
        """
        wlev, phi = level_weights_levels(alt, r_planet, self.lat)
        out = []
        for k, sl in enumerate((slice(0, self.nh), slice(self.nh,
                                                         self.npair))):
            lon_a = jnp.asarray(self.lon[self.pm[sl]])
            wl_a = wlev[:, self.pk[sl]] * jnp.asarray(self.pair_valid[k],
                                                      wlev.dtype)
            phi_a = phi[:, :, self.pk[sl]]  # (l, j, nh)
            per_phase = []
            for ph in self.phases:
                center = limb_centers(ph)[k]
                w = (_tent(center + phi_a, lon_a, self.dlon) +
                     _tent(center - phi_a, lon_a, self.dlon))
                per_phase.append(wl_a[None] * w)  # (l, j, nh)
            out.append(jnp.stack(per_phase, axis=1))  # (l, q, j, nh)
        return jnp.stack(out, axis=1).astype(self.dtype)

    def velocities(self, u, v, alt, r_planet, phases=None):
        """(nphase, nlat, npair) line-of-sight velocity [m/s] of each pair:
        u, v (nlat, nlon, nlev) winds [m/s]; phases default self.phases."""
        uc, vc = u[:, self.pm, self.pk], v[:, self.pm, self.pk]
        lon, lat = self.lon[self.pm][None], self.lat[:, None]
        a_alt = jnp.asarray(alt)[self.pk][None]  # the gas at the level
        return jnp.stack([
            los_velocity(uc, vc, lon, lat, a_alt, r_planet, self.p_rot, ph,
                         'obs', self.wind, self.rotation)
            for ph in (self.phases if phases is None else phases)
        ])

    def channels(self, T, P, u, v, alt, r_planet, p_cloud=None, **kw):
        """Absorbing area of each limb sector, per phase node.

        Pure JAX: it can be jitted and vmapped, with the provider's arrays
        passed as arrs=.

        Args:
          T: (nlat, nlon, nlev) temperatures [K] on the levels.
          P: (nlat, nlon, nlev) pressures [bar].
          u, v: (nlat, nlon, nlev) east and north winds [m/s].
          alt: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].
          p_cloud: Gray cloud top [bar] (opaque at P >= p_cloud), or None.
          **kw: Passed to the provider (rows=, arrs=; arrs default
            self.arrs).

        Returns:
          (S (nphase, 2, nlat, nw), rho (2, nlat, nlev)): S, the absorbing
          area of each sector (east = evening, west = morning; latitude
          band) in units of the stellar disc (transit depth = core + sum of
          S); rho, the wavelength-mean absorbing area per tangent level at
          the phase nearest 0 (to weight the sectors' on-star fractions over
          radius in ingress / egress).
        """
        kw.setdefault('arrs', self.arrs)
        n, pad, nh = self.chunk, self.pad, self.nh
        W = self.weights(alt, r_planet)  # (l, 2, q, j, nh)

        def mm(Wl, K, per_phase=False):
            # (l, 2, q, nlev, n): east rays on east pairs, west on west, as
            # one batched product. K (l, A, n) or, per_phase, (q, l, A, n).
            if per_phase:
                return jnp.einsum('lkqja,qlkaw->lkqjw',
                                  Wl,
                                  K.reshape(K.shape[:2] + (2, nh, n)),
                                  precision=self.precision)
            return jnp.einsum('lkqja,lkaw->lkqjw',
                              Wl,
                              K.reshape(K.shape[:1] + (2, nh, n)),
                              precision=self.precision)

        wgt = (limb_weights_levels_j(alt, r_planet, self.r_star, self.lat,
                                     self.lat_weights) / np.pi).astype(
                                         self.dtype)
        tav, pav = T[:, self.pm, self.pk], P[:, self.pm, self.pk]
        # Gray deck: kappa 1 / m on the pairs at P >= p_cloud (tau >> 1 on
        # any path), one product per call added to every batch.
        tau_cloud = None
        if p_cloud is not None:
            kc = (pav >= p_cloud).astype(self.dtype).reshape(self.nlat, 2, nh)
            tau_cloud = jnp.einsum('lkqja,lka->lkqj',
                                   W,
                                   kc,
                                   precision=self.precision)[..., None]
        if self.doppler != 'off':
            # (q, l, A) shifts [pixels]
            s = jnp.log1p(self.velocities(u, v, alt, r_planet) /
                          C_M_S) / self.dlnlam
            if self.doppler != 'exact':
                s_ref = jnp.log1p(
                    self.velocities(u, v, alt, r_planet, self.ref_phases) /
                    C_M_S) / self.dlnlam
                ds = (s - s_ref[self.node_ref]).astype(self.dtype)
                ds = jnp.moveaxis(ds.reshape(ds.shape[:2] + (2, nh)), 0,
                                  2)  # (l, 2, q, nh), as W

        def gather(rows, sq, lo, m):
            # rows (R, n + 2 pad) read at pad + lo + i + sq, i = 0..m-1,
            # linear in ln kappa between pixels.
            o = jnp.floor(sq).astype(jnp.int32).reshape(-1)
            fq = (sq - jnp.floor(sq)).astype(self.dtype).reshape(-1, 1)
            seg = jax.vmap(lambda r, oo: lax.dynamic_slice_in_dim(
                r, pad + lo + oo, m + 1))(rows, o)
            return seg[:, :-1] * (1 - fq) + seg[:, 1:] * fq

        sh = (self.nlat, -1, n)

        def expanded(rows):
            # 'first' / 'second': each node from its reference's shift.
            taus = [None] * len(self.phases)
            for r in range(len(self.ref_phases)):
                qs = np.nonzero(self.node_ref == r)[0]
                if qs.size == 0:
                    continue
                ls = gather(rows, s_ref[r], -1, n + 2)  # pixels i - 1 .. i + n
                K0 = jnp.exp(ls[:, 1:-1])
                g1 = 0.5 * (ls[:, 2:] - ls[:, :-2])  # d ln K / d pixel
                W_q, dq = W[:, :, qs], ds[:, :, qs]
                t = mm(W_q, K0.astype(self.dtype).reshape(sh))
                away = np.nonzero(~self.at_ref[qs])[0]
                if away.size:
                    W_s = W_q[:, :, away]
                    d_s = dq[:, :, away][:, :, :, None, :]
                    corr = mm(W_s * d_s,
                              (K0 * g1).astype(self.dtype).reshape(sh))
                    if self.doppler == 'second':
                        g2 = ls[:, 2:] - 2 * ls[:, 1:-1] + ls[:, :-2]
                        corr = corr + mm(
                            W_s * (0.5 * d_s**2),
                            (K0 * (g2 + g1**2)).astype(self.dtype).reshape(sh))
                    t = t.at[:, :, away].add(corr)
                for k, qq in enumerate(qs):
                    taus[qq] = t[:, :, k]
            return jnp.stack(taus, axis=2)

        def one(start):
            lnk = self.opacity(tav, pav, start, n + 2 * pad, **kw)
            if self.doppler == 'off':
                tau = mm(W, jnp.exp(lnk).astype(self.dtype))
            elif self.doppler == 'exact':
                rows = lnk.reshape(-1, n + 2 * pad)
                K = jax.vmap(lambda sq: jnp.exp(gather(rows, sq, 0, n)).astype(
                    self.dtype).reshape(sh))(s)
                tau = mm(W, K, per_phase=True)
            else:
                tau = expanded(lnk.reshape(-1, n + 2 * pad))
            if tau_cloud is not None:
                tau = tau + tau_cloud
            occ = -jnp.expm1(-jnp.maximum(tau, 0.0))  # (l, 2, q, j, n)
            S = jnp.einsum('lkqjw,lj->qklw', occ, wgt)
            rho = jnp.einsum('lkjw,lj->klj', occ[:, :, self.q_ref], wgt)
            return S, rho

        starts = jnp.arange(self.nchunk) * self.chunk
        S, rho = lax.map(one, starts)
        S = jnp.moveaxis(S, 0, 3).reshape(S.shape[1:4] + (-1,))[..., :self.nw]
        return S, rho.sum(0) / (self.nchunk * self.chunk)
