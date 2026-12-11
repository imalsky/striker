"""3D transmission with the geometry rebuilt in every call, for retrievals.

Transmission3D takes the level altitudes as part of each call's atmosphere
(AtmosphereState), so the levels can follow each sample's hydrostatics
(state.on_altitude_levels), on a fixed superset of (column, level) pairs.
The optical depth of every ray is a dense product of path weights and pair
opacities, tau = W kappa, one batched matrix product per wavelength batch.
The output is the absorbing area of each limb sector (east / west, latitude
band) at each phase node, from which a retrieval builds per-exposure spectra
through ingress and egress.

The vertical scheme is fast_transit's shell='linear'. Units: SI (K, Pa, m,
m/s); wavelengths in um (ln-uniform), phases in deg, rotation period in days.
See docs/retrievals.rst.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import geometry
from striker.retrieval.results import Diagnostics, TransmissionResult
from striker.rt.fast_transit import los_velocity
from striker.utils import constants

__all__ = ['Transmission3D', 'DOPPLER_MODES']

C_M_S = float(constants.C)
DOPPLER_MODES = ('off', 'exact', 'first', 'second')
PRECISIONS = ('default', 'high', 'highest')
DEFAULT_CHUNK = 2048  # wavelengths per batch
DEFAULT_VMAX_M_S = 30e3  # fastest line-of-sight speed of hot-Jupiter winds
# Doppler padding beyond the largest shift [pixels]: the linear blend
# between pixels and the finite differences of 'first' / 'second' read
# neighbours of the shifted position.
_PAD_MARGIN = 3


class Transmission3D:
    """3D transmission with the geometry computed in every call.

    Fixed at construction: the latitudes, a uniform periodic longitude grid
    (fine_lon), the number of levels, the phase nodes and the (column,
    level) pairs: every pair some ray reaches for any atmosphere with z_top
    / r_planet <= zmax_ratio. Each call takes an AtmosphereState.

    Doppler modes: 'off'; 'exact' (every phase shifted at its own
    velocities); 'first' (shifted exactly at the nearest reference phase,
    the phase-dependent part of the shift to first order: tau_q = W_q K0 +
    (W_q ds_q) dK0/ds) or 'second' (+ (W_q ds_q^2 / 2) d2K0/ds2). Make the
    reference phases nodes themselves (those need no expansion), about
    15 deg apart: 'second' is then within 0.3% of 'exact' on the line
    signal.

    Attributes:
      lat, lon: Latitudes and longitude columns [deg].
      phases_deg, ref_phases_deg: Phase nodes and Doppler reference
        phases [deg].
      pairs: The (column, level) pairs, a geometry.Pairs.
      cols: The columns any pair uses.
      arrs: The provider's padded arrays (opacity.pad's result).
    """

    def __init__(self,
                 lat,
                 lon,
                 n_levels,
                 r_star,
                 phases_deg,
                 wavelength_um,
                 opacity,
                 zmax_ratio,
                 *,
                 chunk=DEFAULT_CHUNK,
                 doppler='first',
                 ref_phases_deg=(0.0,),
                 rotation_period_days=None,
                 wind=True,
                 rotation=True,
                 vmax=DEFAULT_VMAX_M_S,
                 dtype=np.float32,
                 precision='highest',
                 lat_weights=None):
        """Builds the pair superset and pads the opacity provider.

        Args:
          lat: (nlat,) latitudes [deg].
          lon: (nlon,) uniform periodic longitude grid [deg] (fine_lon).
          n_levels: Number of altitude levels of each call.
          r_star: Stellar radius [m].
          phases_deg: Phase nodes [deg] (0 = mid-transit).
          wavelength_um: (nw,) ln-uniform wavelengths [um].
          opacity: A provider: (temperature, pressure_pa, start, n, **kw) ->
            ln kappa [1/m] with pad(lo, total) and dtype (PCAOpacity,
            GridOpacity, or fast_transit.TableOpacity), in the model's
            dtype.
          zmax_ratio: Largest z_top / r_planet a call may use.
          chunk: Wavelengths per batch.
          doppler: One of DOPPLER_MODES.
          ref_phases_deg: Doppler reference phases [deg] ('first' and
            'second').
          rotation_period_days: Rotation period [days] (with rotation).
          wind, rotation: Include the winds / solid-body rotation in the
            line-of-sight velocity.
          vmax: Largest line-of-sight speed [m/s] (sets the padding).
          dtype: Precision of the path weights and opacities.
          precision: Matrix-product precision ('highest', 'high' or
            'default'; jax.lax.Precision).
          lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
            Gauss-Legendre).

        Raises:
          ValueError: If an argument is out of range: lon not uniform and
            periodic, wavelength_um not ln-uniform, an unknown doppler or
            precision, a provider whose dtype is not dtype, or a Doppler
            run with rotation but no rotation_period_days.
        """
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.lat_weights = (None if lat_weights is None else np.asarray(
            lat_weights, float))
        self.wavelength_um = np.asarray(wavelength_um, float)
        self._check(n_levels, r_star, zmax_ratio, chunk, doppler, vmax,
                    precision, dtype, opacity, rotation, rotation_period_days)
        self.dlon = float(np.diff(self.lon)[0])
        self.nlat, self.nlon, self.nlev = (self.lat.size, self.lon.size,
                                           int(n_levels))
        self.r_star, self.zmax_ratio = float(r_star), float(zmax_ratio)
        self.phases_deg = np.atleast_1d(np.asarray(phases_deg, float))
        self.ref_phases_deg = np.atleast_1d(np.asarray(ref_phases_deg, float))
        # Each node's reference phase, and the nodes that are references.
        self.node_ref = np.argmin(np.abs(self.phases_deg[:, None] -
                                         self.ref_phases_deg[None, :]),
                                  axis=1)
        self.at_ref = np.isclose(self.phases_deg,
                                 self.ref_phases_deg[self.node_ref],
                                 atol=1e-9,
                                 rtol=0)
        self.q_ref = int(np.argmin(np.abs(self.phases_deg)))  # phase of rho
        self.dlnlam = float(np.diff(np.log(self.wavelength_um)).mean())
        self.nw = self.wavelength_um.size
        self.doppler, self.rotation_period_days = doppler, rotation_period_days
        self.wind, self.rotation, self.vmax = wind, rotation, float(vmax)
        self.dtype, self.precision = dtype, precision
        self.pairs = geometry.pair_superset(self.lat, self.lon, self.dlon,
                                            self.nlev, zmax_ratio,
                                            self.phases_deg)
        self.cols = np.unique(self.pairs.column)
        self.band_width = geometry.band_widths(self.lat, self.lat_weights)
        self.pad = (int(np.ceil(np.log1p(vmax / C_M_S) / self.dlnlam)) +
                    _PAD_MARGIN if doppler != 'off' else 0)
        self.chunk = min(int(chunk), self.nw)
        self.nchunk = -(-self.nw // self.chunk)
        self.opacity = opacity
        self.arrs = opacity.pad(self.pad,
                                self.nchunk * self.chunk + 2 * self.pad)

    def _check(self, n_levels, r_star, zmax_ratio, chunk, doppler, vmax,
               precision, dtype, opacity, rotation, rotation_period_days):
        """Raises ValueError for an argument outside its range."""
        dl = np.diff(self.lon)
        if (self.lat.ndim != 1 or self.lon.ndim != 1 or self.lon.size < 2 or
                not (np.allclose(dl, dl[0]) and
                     np.isclose(dl[0] * self.lon.size, 360.0))):
            raise ValueError('lat must be 1-D and lon a uniform periodic '
                             'grid [deg] (striker.rt.fast_transit.fine_lon)')
        if self.lat_weights is not None and (self.lat_weights.shape !=
                                             self.lat.shape):
            raise ValueError(
                f'lat_weights {self.lat_weights.shape} must match lat '
                f'{self.lat.shape}')
        wl = self.wavelength_um
        if wl.ndim != 1 or wl.size < 2 or not np.all(wl > 0.0):
            raise ValueError('wavelength_um must be 1-D, positive, with at '
                             f'least 2 values, not shape {wl.shape}')
        dln = np.diff(np.log(wl))
        if not np.allclose(dln, dln.mean(), rtol=1e-5):
            raise ValueError('the wavelength grid must be ln-uniform')
        if doppler not in DOPPLER_MODES:
            raise ValueError(f'doppler must be one of {DOPPLER_MODES}, not '
                             f'{doppler!r}')
        if precision not in PRECISIONS:
            raise ValueError(f'precision must be one of {PRECISIONS}, not '
                             f'{precision!r}')
        if int(n_levels) != n_levels or n_levels < 2:
            raise ValueError('n_levels must be an integer >= 2, not '
                             f'{n_levels!r}')
        for name, value in (('r_star [m]', r_star), ('zmax_ratio', zmax_ratio),
                            ('chunk', chunk), ('vmax [m/s]', vmax)):
            if not value > 0:
                raise ValueError(f'{name} must be positive, not {value!r}')
        provider_dtype = getattr(opacity, 'dtype', dtype)
        if np.dtype(dtype).kind != 'f' or np.dtype(provider_dtype) != np.dtype(
                dtype):
            raise ValueError(
                f'dtype {dtype} must be a float type equal to the opacity '
                f'provider\'s dtype ({provider_dtype}); build the provider '
                'with the same dtype')
        if doppler != 'off' and rotation and rotation_period_days is None:
            raise ValueError('the rotation term needs rotation_period_days '
                             "[days]; pass it, or rotation=False, or "
                             "doppler='off'")

    def weights(self, altitude, r_planet):
        """Path weights of each limb's rays on that limb's pairs.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          W (nlat, 2, nphase, nlev, nh) [m], in dtype.
        """
        return geometry.path_weights(altitude, r_planet, self.lat, self.lon,
                                     self.dlon, self.pairs, self.phases_deg,
                                     self.dtype)

    def velocities(self, state, phases_deg=None):
        """Line-of-sight velocity of each pair.

        Args:
          state: The AtmosphereState.
          phases_deg: Phases [deg] (default the model's nodes).

        Returns:
          (nphase, nlat, npair) velocities [m/s], positive toward the
          observer.
        """
        col, lev = self.pairs.column, self.pairs.level
        uc, vc = state.vel_ew[:, col, lev], state.vel_ns[:, col, lev]
        lon, lat = self.lon[col][None], self.lat[:, None]
        pair_alt = jnp.asarray(state.altitude)[lev][None]  # the gas there
        return jnp.stack([
            los_velocity(uc, vc, lon, lat, pair_alt, state.r_planet,
                         self.rotation_period_days, ph, 'obs', self.wind,
                         self.rotation)
            for ph in (self.phases_deg if phases_deg is None else phases_deg)
        ])

    def _check_state(self, state):
        """Raises ValueError if the state's shapes do not fit the model."""
        shape = (self.nlat, self.nlon, self.nlev)
        for name in ('temperature', 'pressure_pa', 'vel_ew', 'vel_ns'):
            got = jnp.shape(getattr(state, name))
            if got != shape:
                raise ValueError(f'state.{name} has shape {got}; this model '
                                 f'needs (nlat, nlon, n_levels) = {shape}')
        if jnp.shape(state.altitude) != (self.nlev,):
            raise ValueError(
                f'state.altitude has shape {jnp.shape(state.altitude)}; '
                f'this model needs ({self.nlev},)')

    def model(self, state, arrs=None, abundances=None, cloud_top_pa=None):
        """Absorbing area of each limb sector, per phase node.

        Pure JAX: it can be jitted and vmapped over samples, with the
        provider's arrays passed as arrs.

        Args:
          state: An AtmosphereState on this model's grid and n_levels.
          arrs: The provider's padded arrays (default self.arrs).
          abundances: The provider's ln mixing ratios (default the
            provider's own). Not passed to TableOpacity, which has none.
          cloud_top_pa: Gray cloud top [Pa] (opaque at P >= cloud_top_pa),
            or None.

        Returns:
          A TransmissionResult. sector_area (nphase, 2, nlat, nw) is the
          absorbing area of each sector in units of the stellar disc
          (transit depth = core_area + sum of the sectors); level_area (2,
          nlat, nlev) the wavelength-mean absorbing area per tangent level
          at the phase nearest 0.

        Raises:
          ValueError: If the state's shapes do not fit the model.
        """
        self._check_state(state)
        kw = dict(arrs=self.arrs if arrs is None else arrs)
        if abundances is not None:
            kw['abundances'] = abundances
        n, pad, nh = self.chunk, self.pad, self.pairs.nh
        altitude, r_planet = state.altitude, state.r_planet
        W = self.weights(altitude, r_planet)  # (l, 2, q, j, nh)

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

        disc, core = geometry.disc_weights(altitude, r_planet, self.r_star,
                                           self.band_width)
        wgt = (disc / np.pi).astype(self.dtype)
        col, lev = self.pairs.column, self.pairs.level
        tav, pav = (state.temperature[:, col, lev],
                    state.pressure_pa[:, col, lev])
        # Gray deck: kappa 1 / m on the pairs at P >= cloud_top_pa (tau >> 1
        # on any path), one product per call added to every batch.
        tau_cloud = None
        if cloud_top_pa is not None:
            kc = (pav >= cloud_top_pa).astype(self.dtype).reshape(
                self.nlat, 2, nh)
            tau_cloud = jnp.einsum('lkqja,lka->lkqj',
                                   W,
                                   kc,
                                   precision=self.precision)[..., None]
        over_vmax = jnp.zeros((), jnp.int32)
        if self.doppler != 'off':
            valid = jnp.asarray(self.pairs.valid.reshape(-1))
            v = self.velocities(state)  # (q, l, A) [m/s]
            over_vmax = jnp.sum((jnp.abs(v) > self.vmax) & valid,
                                dtype=jnp.int32)
            s = jnp.log1p(v / C_M_S) / self.dlnlam  # shifts [pixels]
            if self.doppler != 'exact':
                v_ref = self.velocities(state, self.ref_phases_deg)
                over_vmax += jnp.sum((jnp.abs(v_ref) > self.vmax) & valid,
                                     dtype=jnp.int32)
                s_ref = jnp.log1p(v_ref / C_M_S) / self.dlnlam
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
            taus = [None] * len(self.phases_deg)
            for r in range(len(self.ref_phases_deg)):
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
            # The last batch is padded past nw: those wavelengths stay out
            # of the mean.
            real = (start + jnp.arange(n) < self.nw).astype(self.dtype)
            rho = jnp.einsum('lkjw,lj,w->klj', occ[:, :, self.q_ref], wgt,
                             real)
            return S, rho

        starts = jnp.arange(self.nchunk) * self.chunk
        S, rho = lax.map(one, starts)
        S = jnp.moveaxis(S, 0, 3).reshape(S.shape[1:4] + (-1,))[..., :self.nw]
        top_above = (jnp.asarray(altitude)[0] >
                     self.zmax_ratio * r_planet).astype(jnp.int32)
        return TransmissionResult(S, rho.sum(0) / self.nw, core,
                                  Diagnostics(over_vmax, top_above))
