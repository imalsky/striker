"""3D transmission with the geometry rebuilt in every call, for retrievals.

Transmission3D takes the level altitudes as part of each call's atmosphere
(AtmosphereState), so the levels can follow each sample's hydrostatics
(state.on_altitude_levels), on a fixed superset of (column, level) pairs.
The optical depth of every ray is a dense product of path weights and pair
opacities, tau = W kappa, one batched matrix product per wavelength batch.
The output is the absorbing area of each limb sector (east / west, latitude
band) at each phase node, from which a retrieval builds per-exposure spectra
through ingress and egress.

The vertical scheme is fast_transit's shell='linear'. RM clouds (RMClouds)
add their extinction to the gas's. Units: SI (K, Pa, m, m/s); wavelengths in
um, phases in deg, rotation period in days. See
docs/retrievals.rst.
"""
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.retrieval import clouds as retrieval_clouds
from striker.retrieval import geometry
from striker.retrieval.results import Diagnostics, TransmissionResult
from striker.retrieval.settings import DopplerSettings, check_opacity
from striker.rt import fast_transit
from striker.rt import geometry as rt_geometry
from striker.rt.fast_transit import los_velocity
from striker.utils import constants

__all__ = ['Transmission3D']

PRECISIONS = ('default', 'high', 'highest')
DEFAULT_CHUNK = 2048  # wavelengths per batch
# Doppler padding beyond the largest shift [pixels]: the forward code's margin
# plus one, because the central differences of 'first' and 'second' read one
# pixel further on each side of the shifted window.
_PAD_MARGIN = fast_transit.DOPPLER_PAD_MARGIN + 1


class _Shifts(NamedTuple):
    """Doppler shifts of the pairs [pixels], in the modes that need them.

    Attributes:
      exact: (nphase, nlat, npair) shift of each pair at each phase node.
      ref: (nref, nlat, npair) shift at each reference phase, or None
        ('exact').
      delta: (nlat, 2, nphase, nh) shift at each node minus its reference's,
        in the model's dtype, or None ('exact').
    """
    exact: jax.Array
    ref: jax.Array | None
    delta: jax.Array | None


class _Call(NamedTuple):
    """The arrays of one model call that every wavelength batch uses.

    Attributes:
      path: (nlat, 2, nphase, nlev, nh) path weights [m].
      temperature, pressure_pa: (nlat, npair) values at the pairs [K, Pa].
      disc: (nlat, nlev) disc weight of each tangent level, divided by pi.
      deck_depth: (nlat, 2, nphase, nlev, 1) optical depth of the gray
        deck, or None.
      cloud_state: The RM clouds on the pairs (a CloudState whose extinction
        is (nspecies, nlat, npair) and row (nlat, npair)), or None.
      cloud_arrs: The RM clouds' padded arrays, or None.
      shifts: The Doppler shifts, or None ('off').
      opacity_kw: Keyword arguments of the provider (arrs, abundances).
    """
    path: jax.Array
    temperature: jax.Array
    pressure_pa: jax.Array
    disc: jax.Array
    deck_depth: jax.Array | None
    cloud_state: retrieval_clouds.CloudState | None
    cloud_arrs: dict | None
    shifts: _Shifts | None
    opacity_kw: dict


def _check_grid(lat, lon, lat_weights):
    """Raises ValueError unless lat is 1-D and ascending, lon a uniform
    periodic ascending grid, and lat_weights (if given) valid."""
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError('lat and lon must be 1-D, not shapes '
                         f'{lat.shape} and {lon.shape}')
    rt_geometry.check_lat_lon(lat, lon)
    dlon = np.diff(lon)
    if lon.size < 2 or not (np.allclose(dlon, dlon[0]) and
                            np.isclose(dlon[0] * lon.size, 360.0)):
        raise ValueError('lon must be a uniform periodic grid [deg] '
                         '(striker.rt.fast_transit.fine_lon)')
    if lat_weights is not None:
        geometry.check_lat_weights(lat_weights, lat)


def _check_wavelengths(wavelength_um, doppler):
    """Raises ValueError unless the wavelengths are 1-D and positive, and,
    with Doppler shifts, ln-uniform as the forward code accepts."""
    if wavelength_um.ndim != 1 or wavelength_um.size < 2 or not np.all(
            wavelength_um > 0.0):
        raise ValueError('wavelength_um must be 1-D, positive, with at '
                         f'least 2 values, not shape {wavelength_um.shape}')
    if doppler.mode == 'off':
        return
    deviation = fast_transit.ln_uniform_deviation(wavelength_um)
    if deviation > fast_transit.LN_UNIFORM_TOLERANCE:
        raise ValueError(
            'Doppler shifts need an ln-uniform wavelength grid: this one '
            f'deviates by {deviation:.2g} pixels, more than '
            f'{fast_transit.LN_UNIFORM_TOLERANCE}. Resample it (see '
            "opacity.OpacityTable.to_ln_uniform) or use mode 'off'")


class Transmission3D:
    """3D transmission with the geometry computed in every call.

    Fixed at construction: the latitudes, a uniform periodic longitude grid
    (fine_lon), the number of levels, the phase nodes and the (column,
    level) pairs: every pair some ray reaches for any atmosphere with z_top
    / r_planet <= zmax_ratio. Each call takes an AtmosphereState.

    Doppler shifts are set by a DopplerSettings. Make its reference phases
    nodes themselves (those need no expansion), about 15 deg apart: mode
    'second' is then within 0.3% of 'exact' on the line signal.

    Attributes:
      lat, lon: Latitudes and longitude columns [deg].
      phases_deg: Phase nodes [deg].
      doppler: The DopplerSettings.
      pairs: The (column, level) pairs, a geometry.Pairs.
      cols: The columns any pair uses.
      arrs: The provider's padded arrays (opacity.pad's result).
      clouds: The RMClouds, or None.
      cloud_arrs: The clouds' padded arrays (RMClouds.pad's result), or
        None.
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
                 doppler=DopplerSettings(),
                 dtype=np.float32,
                 precision='highest',
                 lat_weights=None,
                 clouds=None):
        """Builds the pair superset and pads the opacity provider.

        Args:
          lat: (nlat,) latitudes [deg].
          lon: (nlon,) uniform periodic longitude grid [deg] (fine_lon).
          n_levels: Number of altitude levels of each call.
          r_star: Stellar radius [m].
          phases_deg: Phase nodes [deg] (0 = mid-transit).
          wavelength_um: (nw,) wavelengths [um], the provider's grid;
            ln-uniform if there are Doppler shifts.
          opacity: A provider (PCAOpacity, GridOpacity or
            fast_transit.TableOpacity) in the model's dtype, with the same
            number of wavelengths.
          zmax_ratio: Largest z_top / r_planet a call may use.
          chunk: Wavelengths per batch (an integer).
          doppler: A DopplerSettings (default: no Doppler shifts).
          dtype: Precision of the path weights and opacities.
          precision: Matrix-product precision ('highest', 'high' or
            'default'; jax.lax.Precision). On a GPU, float32 products at
            'default' and 'high' use reduced-precision units.
          lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
            Gauss-Legendre).
          clouds: Optional RMClouds on the model's wavelengths, padded here
            (build one per model). On the limb only their extinction
            counts, added to the gas's as the forward transmission does,
            and it is not Doppler shifted.

        Raises:
          TypeError: If doppler is not a DopplerSettings, or the provider
            lacks dtype, nw or pad.
          ValueError: If an argument is out of range: lat not ascending,
            lon not uniform, ascending and periodic, lat_weights not
            positive and summing to pi, wavelength_um not as long as the
            provider's grid or, with Doppler shifts, not ln-uniform, a
            non-integer chunk, an unknown precision, a provider whose dtype
            is not dtype, or clouds on another number of wavelengths.
        """
        if not isinstance(doppler, DopplerSettings):
            raise TypeError('doppler must be a DopplerSettings, e.g. '
                            f"DopplerSettings(mode='exact', "
                            f'rotation_period_days=2.0), not {doppler!r}')
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        lat_weights = (None if lat_weights is None else np.asarray(
            lat_weights, float))
        _check_grid(self.lat, self.lon, lat_weights)
        wavelength_um = np.asarray(wavelength_um, float)
        _check_wavelengths(wavelength_um, doppler)
        if precision not in PRECISIONS:
            raise ValueError(f'precision must be one of {PRECISIONS}, not '
                             f'{precision!r}')
        if int(n_levels) != n_levels or n_levels < 2:
            raise ValueError('n_levels must be an integer >= 2, not '
                             f'{n_levels!r}')
        for name, value in (('r_star [m]', r_star), ('zmax_ratio', zmax_ratio)):
            if not value > 0:
                raise ValueError(f'{name} must be positive, not {value!r}')
        if not (np.isfinite(chunk) and chunk >= 1 and int(chunk) == chunk):
            raise ValueError(f'chunk must be a positive integer, not '
                             f'{chunk!r}')
        check_opacity(opacity, dtype, wavelength_um)
        if clouds is not None and clouds.nw != wavelength_um.size:
            raise ValueError(f'wavelength_um has {wavelength_um.size} values; '
                             f'the clouds have {clouds.nw}: build the '
                             'RMClouds on the same wavelengths')
        self.doppler = doppler
        self.nlat, self.nlon, self.nlev = (self.lat.size, self.lon.size,
                                           int(n_levels))
        self.r_star = float(r_star)
        self.phases_deg = np.atleast_1d(np.asarray(phases_deg, float))
        self.ref_phases_deg = np.atleast_1d(
            np.asarray(doppler.ref_phases_deg, float))
        # Each node's reference phase, and the nodes that are references.
        self.node_ref = np.argmin(np.abs(self.phases_deg[:, None] -
                                         self.ref_phases_deg[None, :]),
                                  axis=1)
        self.at_ref = np.isclose(self.phases_deg,
                                 self.ref_phases_deg[self.node_ref],
                                 atol=1e-9,
                                 rtol=0)
        self.q_ref = int(np.argmin(np.abs(self.phases_deg)))  # phase of level
        self.dlnlam = float(np.diff(np.log(wavelength_um)).mean())
        self.nw = wavelength_um.size
        self.dtype, self.precision = dtype, precision
        self.pairs = geometry.pair_superset(self.lat, self.lon,
                                            float(np.diff(self.lon)[0]),
                                            self.nlev, zmax_ratio,
                                            self.phases_deg)
        self.zmax_ratio = float(zmax_ratio)
        self.cols = np.unique(self.pairs.column)
        self.band_width = geometry.band_widths(self.lat, lat_weights)
        self.pad = (fast_transit.doppler_pad(doppler.vmax, self.dlnlam,
                                             _PAD_MARGIN)
                    if doppler.mode != 'off' else 0)
        self.chunk = min(int(chunk), self.nw)
        self.nchunk = -(-self.nw // self.chunk)
        self.opacity = opacity
        self.arrs = opacity.pad(self.pad,
                                self.nchunk * self.chunk + 2 * self.pad)
        # The clouds are not shifted, so their batches start at the
        # wavelength itself: no Doppler padding.
        self.clouds = clouds
        self.cloud_arrs = (None if clouds is None else clouds.pad(
            0, self.nchunk * self.chunk))

    def weights(self, altitude, r_planet):
        """Path weights of each limb's rays on that limb's pairs.

        Args:
          altitude: (nlev,) level altitudes [m], descending, last 0.
          r_planet: Radius of altitude 0 [m].

        Returns:
          (nlat, 2, nphase, nlev, nh) path weights [m], in dtype.
        """
        return geometry.path_weights(altitude, r_planet, self.lat, self.lon,
                                     self.pairs, self.phases_deg, self.dtype)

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
        # With neither wind nor rotation the speed is a scalar 0.
        return jnp.stack([
            jnp.broadcast_to(
                los_velocity(uc, vc, lon, lat, pair_alt, state.r_planet,
                             self.doppler.rotation_period_days, ph, 'obs',
                             self.doppler.wind, self.doppler.rotation),
                uc.shape)
            for ph in (self.phases_deg if phases_deg is None else phases_deg)
        ])

    def _check_state(self, state, cloud_state, cloud_arrs):
        """Raises ValueError if the state's or the clouds' shapes do not fit
        the model, or the clouds are given when the model has none (or the
        reverse)."""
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
        retrieval_clouds.check_cloud_state(self.clouds, cloud_state,
                                           cloud_arrs, shape)

    def model(self,
              state,
              arrs=None,
              abundances=None,
              cloud_top_pa=None,
              cloud_state=None,
              cloud_arrs=None):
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
          cloud_state: The sample's CloudState (RMClouds.state on the
            sample's native temperatures and these levels). Needed exactly
            when the model has clouds.
          cloud_arrs: The clouds' padded arrays (default self.cloud_arrs).

        Returns:
          A TransmissionResult. sector_area (nphase, 2, nlat, nw) is the
          absorbing area of each sector in units of the stellar disc
          (transit depth = core_area + sum of the sectors); level_area (2,
          nlat, nlev) the wavelength-mean absorbing area per tangent level
          at the phase nearest 0.

        Raises:
          ValueError: If the state's shapes do not fit the model, or
            cloud_state is missing or given without clouds.
        """
        self._check_state(state, cloud_state, cloud_arrs)
        call, core, over_vmax = self._call_arrays(state, arrs, abundances,
                                                  cloud_top_pa, cloud_state,
                                                  cloud_arrs)
        starts = jnp.arange(self.nchunk) * self.chunk
        sector, level = lax.map(functools.partial(self._batch, call), starts)
        sector = jnp.moveaxis(sector, 0, 3).reshape(sector.shape[1:4] +
                                                    (-1,))[..., :self.nw]
        top_above = (jnp.asarray(state.altitude)[0] >
                     self.zmax_ratio * state.r_planet).astype(jnp.int32)
        return TransmissionResult(
            sector, level.sum(0) / self.nw, core,
            Diagnostics(doppler_over_vmax=over_vmax, top_above_zmax=top_above,
                        temperature_outside_range=jnp.zeros((), jnp.int32)))

    def _call_arrays(self, state, arrs, abundances, cloud_top_pa, cloud_state,
                     cloud_arrs):
        """Builds the arrays every wavelength batch of a call uses.

        Returns:
          (call, core, over_vmax): a _Call, the opaque-core area, and the
          count of line-of-sight speeds above vmax.
        """
        opacity_kw = dict(arrs=self.arrs if arrs is None else arrs)
        if abundances is not None:
            opacity_kw['abundances'] = abundances
        path = self.weights(state.altitude, state.r_planet)
        disc, core = fast_transit.limb_weights_levels(
            state.altitude, state.r_planet, self.r_star, self.lat,
            self.band_width)
        column, level = self.pairs.column, self.pairs.level
        # The lookup runs in the model's precision whatever the state's (a
        # float64 state on a float32 model would run it in float64). The
        # geometry (altitude, radius) and the winds keep the state's.
        temperature = jnp.asarray(state.temperature,
                                  self.dtype)[:, column, level]
        pressure_pa = jnp.asarray(state.pressure_pa,
                                  self.dtype)[:, column, level]
        deck_depth = (None if cloud_top_pa is None else self._deck_depth(
            path, pressure_pa, cloud_top_pa))
        if self.clouds is not None:
            cloud_state = retrieval_clouds.CloudState(
                cloud_state.extinction[:, :, column, level],
                cloud_state.row[:, column, level])
            cloud_arrs = self.cloud_arrs if cloud_arrs is None else cloud_arrs
        shifts, over_vmax = None, jnp.zeros((), jnp.int32)
        if self.doppler.mode != 'off':
            shifts, over_vmax = self._doppler_shifts(state)
        call = _Call(path, temperature, pressure_pa,
                     (disc / np.pi).astype(self.dtype), deck_depth, cloud_state,
                     cloud_arrs, shifts, opacity_kw)
        return call, core, over_vmax

    def _deck_depth(self, path, pressure_pa, cloud_top_pa):
        """Optical depth of the gray deck along each ray (one product per
        call, added to every batch).

        Args:
          path: (nlat, 2, nphase, nlev, nh) path weights [m].
          pressure_pa: (nlat, npair) pressures at the pairs [Pa].
          cloud_top_pa: Cloud-top pressure [Pa].

        Returns:
          (nlat, 2, nphase, nlev, 1) optical depth.
        """
        opacity = retrieval_clouds.gray_deck_kappa(pressure_pa, cloud_top_pa,
                                         self.dtype).reshape(
                                             self.nlat, 2, self.pairs.nh)
        return jnp.einsum('lkqja,lka->lkqj',
                          path,
                          opacity,
                          precision=self.precision)[..., None]

    def _doppler_shifts(self, state):
        """Computes the Doppler shift of each pair [pixels].

        Returns:
          (_Shifts, over_vmax): the shifts ('first' and 'second' also have
          the reference phases' and the differences), and the count of
          line-of-sight speeds above vmax (their shifts read past the
          padded wavelength edge).
        """
        valid = jnp.asarray(self.pairs.valid.reshape(-1))
        velocity = self.velocities(state)  # (nphase, nlat, npair) [m/s]
        over_vmax = jnp.sum((jnp.abs(velocity) > self.doppler.vmax) & valid,
                            dtype=jnp.int32)
        exact = jnp.log1p(velocity / constants.C_M_S) / self.dlnlam
        if self.doppler.mode == 'exact':
            return _Shifts(exact, None, None), over_vmax
        ref_velocity = self.velocities(state, self.ref_phases_deg)
        over_vmax += jnp.sum((jnp.abs(ref_velocity) > self.doppler.vmax) &
                             valid,
                             dtype=jnp.int32)
        ref = jnp.log1p(ref_velocity / constants.C_M_S) / self.dlnlam
        delta = (exact - ref[self.node_ref]).astype(self.dtype)
        # (nlat, 2, nphase, nh), as the path weights
        delta = jnp.moveaxis(delta.reshape(delta.shape[:2] +
                                           (2, self.pairs.nh)), 0, 2)
        return _Shifts(exact, ref, delta), over_vmax

    def _batch(self, call, start):
        """Computes the areas of one wavelength batch.

        Args:
          call: The _Call of the model call.
          start: First padded wavelength of the batch.

        Returns:
          (sector, level): (nphase, 2, nlat, chunk) absorbing area of each
          sector, and (2, nlat, nlev) the batch's wavelength-summed area of
          each tangent level.
        """
        ln_kappa = self.opacity(call.temperature, call.pressure_pa, start,
                                self.chunk + 2 * self.pad, **call.opacity_kw)
        tau = self._optical_depth(call, ln_kappa)
        if call.deck_depth is not None:
            tau = tau + call.deck_depth
        if call.cloud_state is not None:
            # (nlat, npair, chunk) extinction [1/m], added to the gas's
            # linearly: the optical depth is linear in kappa.
            k_ext = self.clouds.cell_sums(call.cloud_state, start, self.chunk,
                                          call.cloud_arrs)[0]
            tau = tau + self._absorb(call.path, k_ext.astype(self.dtype))
        return self._reduce(call.disc, tau, start)

    def _optical_depth(self, call, ln_kappa):
        """Optical depth of every ray, tau = W kappa, with Doppler shifts.

        Args:
          call: The _Call of the model call.
          ln_kappa: (nlat, npair, chunk + 2 pad) ln kappa [1/m] of the
            batch, padded for the shifts.

        Returns:
          (nlat, 2, nphase, nlev, chunk) optical depth.
        """
        if self.doppler.mode == 'off':
            return self._absorb(call.path, jnp.exp(ln_kappa).astype(self.dtype))
        rows = ln_kappa.reshape(-1, self.chunk + 2 * self.pad)
        if self.doppler.mode == 'exact':
            kappa = jax.vmap(lambda shift: self._by_latitude(
                jnp.exp(self._shift_rows(rows, shift, 0, self.chunk)).astype(
                    self.dtype)))(call.shifts.exact)
            return self._absorb(call.path, kappa, per_phase=True)
        return self._expanded_depth(call, rows)

    def _by_latitude(self, kappa):
        """Reshapes (nlat * npair, chunk) rows to (nlat, npair, chunk)."""
        return kappa.reshape(self.nlat, -1, self.chunk)

    def _absorb(self, path, kappa, per_phase=False):
        """Contracts path weights with the pair opacities, east rays on east
        pairs and west on west.

        Args:
          path: (nlat, 2, nphase, nlev, nh) path weights [m].
          kappa: (nlat, npair, chunk) opacities [1/m], or with per_phase
            (nphase, nlat, npair, chunk).
          per_phase: Whether kappa has its own value at every phase.

        Returns:
          (nlat, 2, nphase, nlev, chunk) optical depth.
        """
        nh = self.pairs.nh
        if per_phase:
            return jnp.einsum('lkqja,qlkaw->lkqjw',
                              path,
                              kappa.reshape(kappa.shape[:2] +
                                            (2, nh, self.chunk)),
                              precision=self.precision)
        return jnp.einsum('lkqja,lkaw->lkqjw',
                          path,
                          kappa.reshape(kappa.shape[:1] +
                                        (2, nh, self.chunk)),
                          precision=self.precision)

    def _shift_rows(self, rows, shift, first, width):
        """Reads each row of ln kappa at its own Doppler shift.

        Args:
          rows: (R, chunk + 2 pad) ln kappa of the batch, padded.
          shift: Shift of each row [pixels], R values in any shape.
          first: First pixel read, relative to the batch's start (before
            the shift).
          width: Number of pixels read.

        Returns:
          (R, width) ln kappa, linear in ln kappa between pixels.
        """
        pixel = jnp.floor(shift).astype(jnp.int32)
        return fast_transit.doppler_rows(rows, pixel + first, shift - pixel,
                                         self.pad, width)

    def _expanded_depth(self, call, rows):
        """Optical depth for 'first' and 'second': each node from the
        shifted opacity at its reference phase, expanded in the shift
        difference ds: tau_q = W_q K0 + (W_q ds_q) dK0/ds (+ (W_q ds_q^2 / 2)
        d2K0/ds2).

        Args:
          call: The _Call of the model call.
          rows: (nlat * npair, chunk + 2 pad) ln kappa of the batch,
            padded.

        Returns:
          (nlat, 2, nphase, nlev, chunk) optical depth.
        """
        shifts, path, n = call.shifts, call.path, self.chunk
        taus = [None] * len(self.phases_deg)
        for r in range(len(self.ref_phases_deg)):
            nodes = np.nonzero(self.node_ref == r)[0]
            if nodes.size == 0:
                continue
            # pixels i - 1 .. i + n, one either side for the derivatives
            ln_k = self._shift_rows(rows, shifts.ref[r], -1, n + 2)
            kappa0 = jnp.exp(ln_k[:, 1:-1])
            slope = 0.5 * (ln_k[:, 2:] - ln_k[:, :-2])  # d ln K / d pixel
            path_r, delta_r = path[:, :, nodes], shifts.delta[:, :, nodes]
            tau = self._absorb(
                path_r,
                self._by_latitude(kappa0.astype(self.dtype)))
            away = np.nonzero(~self.at_ref[nodes])[0]
            if away.size:
                path_away = path_r[:, :, away]
                delta_away = delta_r[:, :, away][:, :, :, None, :]
                correction = self._absorb(
                    path_away * delta_away,
                    self._by_latitude((kappa0 * slope).astype(self.dtype)))
                if self.doppler.mode == 'second':
                    curve = ln_k[:, 2:] - 2 * ln_k[:, 1:-1] + ln_k[:, :-2]
                    correction = correction + self._absorb(
                        path_away * (0.5 * delta_away**2),
                        self._by_latitude(
                            (kappa0 * (curve + slope**2)).astype(self.dtype)))
                tau = tau.at[:, :, away].add(correction)
            for k, node in enumerate(nodes):
                taus[node] = tau[:, :, k]
        return jnp.stack(taus, axis=2)

    def _reduce(self, disc, tau, start):
        """Turns optical depths into absorbing areas.

        Args:
          disc: (nlat, nlev) disc weight of each tangent level / pi.
          tau: (nlat, 2, nphase, nlev, chunk) optical depth.
          start: First padded wavelength of the batch.

        Returns:
          (sector, level): (nphase, 2, nlat, chunk) area of each sector, and
          (2, nlat, nlev) the area of each tangent level at the phase
          nearest 0, summed over the batch's real wavelengths (the last
          batch is padded past nw: those stay out of the mean).
        """
        occulted = -jnp.expm1(-jnp.maximum(tau, 0.0))
        sector = jnp.einsum('lkqjw,lj->qklw', occulted, disc)
        real = (start + jnp.arange(self.chunk) < self.nw).astype(self.dtype)
        level = jnp.einsum('lkjw,lj,w->klj', occulted[:, :, self.q_ref], disc,
                           real)
        return sector, level
