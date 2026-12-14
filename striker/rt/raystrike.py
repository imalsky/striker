# size-limit-ok: the maintainer's module (924 lines upstream), kept whole.
"""Full "ray-strike" transmission geometry.

This is RAYSTRIKE==1 in rt_transmission_doppler.c: for a limb ray tangent at
level j, every shell k <= j it crosses is sampled at TWO different
longitudes (a near and a far crossing of that curved, non-axisymmetric
shell), for both the east and west limb, giving 4 sub-rays per (j, k)
pair. This replaces the simplification of picking ONE representative
longitude for the whole limb (RAYSTRIKE==0).

Reuses geometry.transmission_ray_strike_phi for the per-(lat, j, k)
day/night crossing angle phi: 90+phi/90-phi (east) and 270+phi/270-phi
(west) are the four sub-ray target longitudes.

Doppler (C-faithful, so biased away from phase 0): the line-of-sight
velocity of each sub-ray uses the ray's TANGENT latitude (not the latitude
where it actually crosses each shell) and the C code's projection u sin(lon),
which is the observer's only at phase 0. Rigid rotation at phase 0 comes out
~3% slow; by phase 45 deg the two line horns merge. The fast backend
(fast_transit, convention='obs', latitude_drift=True) is the accurate one.

Equilibrium chemistry only: disequilibrium (quenched) abundances have no C
reference for how they should be longitude-interpolated across a
ray-struck sub-ray (RAYSTRIKE==1 does not define it). Likewise there are no
clouds/hazes/gray cloud deck here (transmission.transmission rejects clouds
for backend='raystrike').

Memory note: kappa is only ever (nlat, nlambda) PER SUB-RAY PER SHELL
SLOT (jax.lax.map over folded tangent-level steps, jax.lax.scan over each
step's shell slots; see _scan_slots), never a (nlambda, nlat, ntau, ntau)
array (tens of GB at realistic grid sizes). This IS still ~ntau/2 x more
opacity lookups than a single-longitude approximation; that is the real
cost of not undersampling the day/night asymmetry, not something to
optimize away. The wavelengths are processed in batches sized to a memory
budget (raystrike_tau_batches), so the per-batch tables (the
wavelength-interpolated table, or with Doppler its candidate windows) and
the per-step outputs never span the whole wavelength grid at once.

Speed, measured at full resolution on a GCM grid
(64 lat x 128 lon x 53 levels x 11215 wavelengths, float64, CPU) against
the pre-speedup version of this module: 19.3s -> 5.8s without Doppler and
144.5s -> 10.6s with Doppler, spectra identical at output precision
(~1e-14 relative on tau). In order of payoff:

  - exp(x*ln10) instead of 10.0**x for the final log->linear step (see
    _blend): XLA's float64 pow is ~3x slower than exp on CPU and was the
    single biggest cost.
  - k>j shells (dl=0) are never computed: tangent level j is paired with
    level ntau-1-j into one fixed-size step of ntau+1 shell slots (see
    _folded_slots), so ~half the lookups, with shapes still static.
  - No Doppler: every point queries the same wavelengths, so the
    wavelength half of the trilinear lookup is done ONCE up front (see
    _step_nodop), leaving a bilinear T/P lookup of contiguous rows.
  - Doppler: v/c ~ 1e-5 << the grid's d(lambda)/lambda ~ 4e-4, so a
    shifted wavelength's bracket can only be a bin or so from the
    unshifted one. A provable window (see _doppler_bracket_window)
    replaces the full-grid searchsorted, giving the SAME bracket index.
  - Shells are accumulated slot by slot (_scan_slots), not by
    materializing kappa over all shells and reducing: XLA-CPU runs that
    reduction (or an equivalent einsum) single-threaded, and it cost more
    than the lookups themselves.

What is left is dominated by the ~4e9 unavoidable exp() calls, with
XLA-CPU only getting ~3.6 cores' worth of parallelism out of elementwise
fusions. All steps are MODULE-LEVEL jax.jit functions with every array
passed as an explicit argument, so each compiles once and is reused across
steps and across build_raystrike_tau() calls sharing a grid shape.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from striker.utils import constants
from striker.rt import doppler as doppler_lib
from striker.rt import geometry
from striker.opacity import lookup as opacity_lookup


def _lon_bracket_weight(lon, target_deg):
    """Returns bracketing longitude indices and weight on a periodic grid.

    Brackets `target_deg` (any shape) against the ascending 1-D `lon` grid,
    wrapping past the last point back to lon[0]+360. This matches Locate()'s
    behavior plus rt_transmission_doppler.c's explicit `m==NLON-1`
    wraparound case (`360.0 + atmos.lon[0]` as the upper bound), rather than
    holding the edge value as the (non-periodic) opacity brackets do, since
    longitude is periodic.

    The target is first expressed on the grid's OWN branch,
    [lon[0], lon[0]+360), not blindly on [0, 360). GCM grids here are not
    always 0-based (some run -178.6..178.6), and a plain
    `% 360` put every target above lon[-1] into the wraparound bracket with
    a weight far outside [0, 1], silently EXTRAPOLATING T/P/winds (by up to
    ~64 grid cells, ~2300 K in T on a 64 x 128 x 53 GCM grid, ~0.06%
    in transit depth). This is identical to plain `% 360` on 0-based grids.

    Args:
      lon: Ascending 1-D longitude grid [degrees].
      target_deg: Target longitudes [degrees], any shape.

    Returns:
      (m, m_next, weight): lower and upper bracketing indices and the
      interpolation weight of the upper one.
    """
    lon = jnp.asarray(lon)
    nlon = lon.shape[0]
    target = lon[0] + (jnp.asarray(target_deg) - lon[0]) % 360.0
    m = jnp.clip(jnp.searchsorted(lon, target, side='right') - 1, 0, nlon - 1)
    m_next = jnp.where(m == nlon - 1, 0, m + 1)
    lon_hi = jnp.where(m == nlon - 1, 360.0 + lon[0], lon[m_next])
    weight = opacity_lookup.interp_weight(lon[m], lon_hi, target)
    return m, m_next, weight


def _sample_sub_ray(pressure, temperature, vel_ew, vel_ns, lon, lat_idx, k_idx,
                    k_plus1_idx, target_deg):
    """Samples the level-averaged, longitude-interpolated shell state.

    Follows rt_transmission_doppler.c's per-sub-ray sampling exactly. At
    EACH of the two bracketing longitudes,

      pavg = sqrt(P[level k] * P[level k+1])           (geometric mean)
      tavg = lint(log10 P[k], T[k], log10 P[k+1], T[k+1], log10(pavg))
           = 0.5*(T[k] + T[k+1])

    and these are then interpolated across longitude to target_deg. Since
    log10(pavg) is exactly the midpoint of log10 P[k] / log10 P[k+1] by
    construction, the C code's general lint() call algebraically reduces to
    a plain average here, so it is computed directly rather than via a
    generic lerp. u_lon/v_lon (winds) are NOT level-averaged, matching the C
    reference (it samples atmos.vel_ew/vel_ns at level k only, interpolated
    across longitude).

    Args:
      pressure: (nlat, nlon, ntau), already filled by the caller (no masked
        cells); this module does no masking of its own.
      temperature: (nlat, nlon, ntau), likewise.
      vel_ew: (nlat, nlon, ntau) east-west wind, likewise.
      vel_ns: (nlat, nlon, ntau) north-south wind, likewise.
      lon: 1-D longitude grid [degrees].
      lat_idx: (nlat, 1) broadcastable row index array.
      k_idx: (1, ntau_k) broadcastable column index array.
      k_plus1_idx: (1, ntau_k) broadcastable column index array, already
        clamped to ntau-1.
      target_deg: (nlat, ntau_k) target longitudes [degrees].

    Returns:
      (t_lon, p_lon, u_lon, v_lon), each (nlat, ntau_k).
    """
    m, m_next, w = _lon_bracket_weight(lon, target_deg)

    P_m_k, P_m_kp1 = pressure[lat_idx, m, k_idx], pressure[lat_idx, m,
                                                           k_plus1_idx]
    P_mn_k, P_mn_kp1 = pressure[lat_idx, m_next,
                                k_idx], pressure[lat_idx, m_next, k_plus1_idx]
    T_m_k, T_m_kp1 = temperature[lat_idx, m, k_idx], temperature[lat_idx, m,
                                                                 k_plus1_idx]
    T_mn_k, T_mn_kp1 = temperature[lat_idx, m_next,
                                   k_idx], temperature[lat_idx, m_next,
                                                       k_plus1_idx]

    pavg_lo = jnp.sqrt(P_m_k * P_m_kp1)
    pavg_hi = jnp.sqrt(P_mn_k * P_mn_kp1)
    tavg_lo = 0.5 * (T_m_k + T_m_kp1)
    tavg_hi = 0.5 * (T_mn_k + T_mn_kp1)

    log_p_lo, log_p_hi = jnp.log10(pavg_lo), jnp.log10(pavg_hi)
    p_lon = 10.0**(log_p_lo + w * (log_p_hi - log_p_lo))
    t_lon = tavg_lo + w * (tavg_hi - tavg_lo)

    u_m, u_mn = vel_ew[lat_idx, m, k_idx], vel_ew[lat_idx, m_next, k_idx]
    v_m, v_mn = vel_ns[lat_idx, m, k_idx], vel_ns[lat_idx, m_next, k_idx]
    u_lon = u_m + w * (u_mn - u_m)
    v_lon = v_m + w * (v_mn - v_m)

    return t_lon, p_lon, u_lon, v_lon


def _folded_slots(ntau):
    """Packs pairs of tangent levels into fixed-size steps of shell slots.

    Tangent level ja=t (t+1 live shells) is packed with level jb=ntau-1-t
    (ntau-t live shells) into one step of exactly ntau+1 shell slots, so
    the k>j entries (dl=0) are never computed (~half the work). For odd
    ntau the middle level has no partner (jb == ja, and its partner slots
    stay unused).

    Args:
      ntau: Number of levels.

    Returns:
      (ja, jb, k, level): level[t, s] is ja[t], jb[t], or -1 (unused), and
      k[t, s] is the shell index of slot s.
    """
    nsteps = (ntau + 1) // 2
    S = ntau + 1
    ja = np.arange(nsteps)
    jb = ntau - 1 - ja
    k = np.zeros((nsteps, S), dtype=int)
    level = np.full((nsteps, S), -1, dtype=int)
    for t in range(nsteps):
        k[t, :ja[t] + 1] = np.arange(ja[t] + 1)
        level[t, :ja[t] + 1] = ja[t]
        if jb[t] != ja[t]:
            n_b = jb[t] + 1
            k[t, ja[t] + 1:ja[t] + 1 + n_b] = np.arange(n_b)
            level[t, ja[t] + 1:ja[t] + 1 + n_b] = jb[t]
    return ja, jb, k, level


def _slot_samples(phi_s,
                  k_s,
                  pressure,
                  temperature,
                  vel_ew,
                  vel_ns,
                  lon,
                  east_center,
                  west_center,
                  average=True):
    """Samples the 4 sub-rays of one shell slot k_s.

    Args:
      phi_s: (nlat,) crossing angles [degrees] for this slot.
      k_s: Shell (or level) index of this slot.
      pressure: (nlat, nlon, ntau) pressure.
      temperature: (nlat, nlon, ntau) temperature.
      vel_ew: (nlat, nlon, ntau) east-west wind.
      vel_ns: (nlat, nlon, ntau) north-south wind.
      lon: 1-D longitude grid [degrees].
      east_center: East limb fan centre [degrees].
      west_center: West limb fan centre [degrees].
      average: True gives the C code's level-averaged shell state (levels
        k and k+1); False gives the state at level k itself
        (shell='linear').

    Returns:
      A list of 4 tuples (target_deg, t, p, u, v), each entry (nlat,), in
      the order east+, east-, west+, west-.
    """
    nlat, _, ntau = pressure.shape
    lat_idx = jnp.arange(nlat)[:, None]
    k_idx = jnp.reshape(k_s, (1, 1))
    k_plus1 = jnp.minimum(k_idx + 1, ntau - 1) if average else k_idx
    targets = ((east_center + phi_s) % 360.0, (east_center - phi_s) % 360.0,
               (west_center + phi_s) % 360.0, (west_center - phi_s) % 360.0)
    out = []
    for tg in targets:
        t, p, u, v = _sample_sub_ray(pressure, temperature, vel_ew, vel_ns, lon,
                                     lat_idx, k_idx, k_plus1, tg[:, None])
        out.append((tg, t[:, 0], p[:, 0], u[:, 0], v[:, 0]))
    return out


def _tp_weights(opacity_temperatures, opacity_pressures_log10, t, p):
    """Computes the T/P half of opacity_lookup.query_indices_weights.

    Args:
      opacity_temperatures: Table temperature nodes [K].
      opacity_pressures_log10: Table log10 pressure nodes.
      t: (nlat,) temperatures [K].
      p: (nlat,) pressures.

    Returns:
      (m, n, wt, wp, shift): T and P bracket indices, the T and P weights,
      and opacity_lookup.low_pressure_log10_shift (the log10 kappa
      extrapolation below the table's lowest pressure), each of the last
      three shaped (nlat, 1).
    """
    log_p = jnp.log10(p)
    m = opacity_lookup.bracket(opacity_temperatures, t)
    n = opacity_lookup.bracket(opacity_pressures_log10, log_p)
    wt = opacity_lookup.interp_weight(opacity_temperatures[m],
                                      opacity_temperatures[m + 1], t)
    wp = opacity_lookup.interp_weight(opacity_pressures_log10[n],
                                      opacity_pressures_log10[n + 1], log_p)
    shift = opacity_lookup.low_pressure_log10_shift(opacity_pressures_log10,
                                                    log_p)
    return m, n, wt[:, None], wp[:, None], shift[:, None]


def _blend(c00, c01, c10, c11, wt, wp, shift=0.0):
    """Blends four log10 kappa corners and returns linear kappa.

    Uses the same P-then-T blend order as opacity_lookup.apply_lookup, then
    adds shift (log10 kappa; the low-pressure extrapolation).
    """
    c0 = c00 * (1 - wp) + c01 * wp
    c1 = c10 * (1 - wp) + c11 * wp
    # exp(x*ln10), not 10.0**x: XLA's float64 pow is ~3x slower than exp on
    # CPU and was the single biggest cost here; differs by ~1e-15 relative.
    return jnp.exp((c0 * (1 - wt) + c1 * wt + shift) * constants.LN10)


def _scan_slots(kappa_fn, xs, nlat, nlam):
    """Accumulates one folded step's two levels over its shell slots.

    Computes tau_a += wa*kappa and tau_b += wb*kappa slot by slot
    (lax.scan), rather than materializing (nlat, S, nlambda) kappa and
    reducing over S: XLA-CPU runs that reduction/dot single-threaded and it
    cost more than the lookups themselves.

    Args:
      kappa_fn: Maps slot_xs (xs without the last two entries, wa and wb)
        to (kappa_east, kappa_west), each (nlat, nlambda), already summed
        over the plus/minus sub-rays.
      xs: Per-slot scan inputs; the last two entries are wa and wb.
      nlat: Number of latitudes.
      nlam: Number of wavelengths.

    Returns:
      (tau_east, tau_west), each (2, nlat, nlambda): [level ja, level jb].
    """

    def body(acc, slot_xs):
        """Adds one slot's weighted kappa to the accumulators."""
        wa_s, wb_s = slot_xs[-2], slot_xs[-1]
        ke, kw = kappa_fn(slot_xs[:-2])
        ae, aw, be, bw = acc
        return (ae + wa_s * ke, aw + wa_s * kw, be + wb_s * ke,
                bw + wb_s * kw), None

    z = jnp.zeros((nlat, nlam))
    (ae, aw, be, bw), _ = jax.lax.scan(body, (z, z, z, z), xs)
    # Each (2, nlat, nlambda): [level ja, level jb].
    return jnp.stack([ae, be]), jnp.stack([aw, bw])


@functools.partial(jax.jit, static_argnames=('average',))
def _step_nodop(phi_t,
                k_t,
                wa_t,
                wb_t,
                pressure,
                temperature,
                vel_ew,
                vel_ns,
                lon,
                opacity_temperatures,
                opacity_pressures_log10,
                table_lam,
                east_center,
                west_center,
                average=True):
    """Computes one folded step without Doppler.

    table_lam (ntemp, npres, nlambda_query) is the log10 table ALREADY
    interpolated along wavelength: apply_lookup's first (wavelength) blend,
    done once up front, since without Doppler every point queries the same
    wavelengths. That leaves a bilinear T/P lookup of contiguous wavelength
    rows per point, with otherwise identical arithmetic.

    Returns:
      (tau_east, tau_west) for this step, as _scan_slots returns.
    """
    nlat = pressure.shape[0]

    def kappa_fn(slot_xs):
        """East and west kappa for one slot, summed over plus/minus."""
        phi_s, k_s = slot_xs
        ks = []
        for _, t, p, _, _ in _slot_samples(phi_s, k_s, pressure, temperature,
                                           vel_ew, vel_ns, lon, east_center,
                                           west_center, average):
            m, n, wt, wp, shift = _tp_weights(opacity_temperatures,
                                              opacity_pressures_log10, t, p)
            ks.append(
                _blend(table_lam[m, n], table_lam[m, n + 1],
                       table_lam[m + 1, n], table_lam[m + 1, n + 1], wt, wp,
                       shift))
        return ks[0] + ks[1], ks[2] + ks[3]

    return _scan_slots(kappa_fn, (phi_t.T, k_t, wa_t, wb_t), nlat,
                       table_lam.shape[-1])


@functools.partial(jax.jit, static_argnames=('wind', 'rotation', 'average'))
def _vlos_all(phi_steps,
              k,
              pressure,
              temperature,
              vel_ew,
              vel_ns,
              lon,
              east_center,
              west_center,
              lat_deg,
              alt,
              r_planet,
              p_rot,
              wind,
              rotation,
              average=True):
    """Computes the line-of-sight velocity of every step/slot/sub-ray.

    The result is wavelength-independent, so it is computed once, up front
    (it also sets _doppler_bracket_window's beta_max). Each sub-ray's
    target_deg IS the C reference's own v_los formula's phi here: each
    sub-ray uses its OWN crossing angle, not a fixed east/west constant (as
    a single-longitude approximation would).

    Returns:
      (T, S, 4, nlat) line-of-sight velocities [m/s].
    """

    def one(phi_s, k_s):
        """(4, nlat) velocities of one slot's sub-rays."""
        # (Broadcast: with neither wind nor rotation the velocity is a
        # scalar 0.)
        return jnp.stack([
            jnp.broadcast_to(
                doppler_lib.line_of_sight_velocity(u,
                                                   v,
                                                   tg,
                                                   lat_deg,
                                                   alt[k_s],
                                                   r_planet,
                                                   p_rot,
                                                   wind=wind,
                                                   rotation=rotation),
                jnp.shape(lat_deg)) for tg, _, _, u, v in _slot_samples(
                    phi_s, k_s, pressure, temperature, vel_ew, vel_ns, lon,
                    east_center, west_center, average)
        ])

    return jax.vmap(jax.vmap(one, in_axes=(1, 0)), in_axes=(0, 0))(phi_steps, k)


@functools.partial(jax.jit, static_argnames=('window', 'average'))
def _step_dop(phi_t,
              k_t,
              wa_t,
              wb_t,
              v_t,
              pressure,
              temperature,
              vel_ew,
              vel_ns,
              lon,
              opacity_temperatures,
              opacity_pressures_log10,
              table_win,
              lam_win,
              max_delta,
              wavelengths,
              east_center,
              west_center,
              window,
              average=True):
    """Computes one folded step with Doppler on.

    Every shifted query's wavelength bracket is provably in
    [base[q], base[q]+max_delta[q]] (see _doppler_bracket_window), so the
    full-grid searchsorted is replaced by `window` comparisons against
    lam_win[q, o] = lambdas[base[q]+o], yielding the SAME bracket index
    searchsorted would. table_win[m, n, q, o] = table[m, n, base[q]+o] keeps
    each point's candidate corners contiguous.

    Returns:
      (tau_east, tau_west) for this step, as _scan_slots returns.
    """
    nlat = pressure.shape[0]

    def pick(arr, delta, off):
        """Selects arr[..., delta + off] elementwise (one gather)."""
        arr = jnp.broadcast_to(arr, delta.shape + arr.shape[-1:])
        return jnp.take_along_axis(arr, (delta + off)[..., None], axis=-1)[...,
                                                                           0]

    def kappa_fn(slot_xs):
        """East and west kappa for one slot, summed over plus/minus."""
        # v_s: (4, nlat).
        phi_s, k_s, v_s = slot_xs
        ks = []
        for r, (_, t, p, _, _) in enumerate(
                _slot_samples(phi_s, k_s, pressure, temperature, vel_ew, vel_ns,
                              lon, east_center, west_center, average)):
            # (nlat, nlambda).
            wl = doppler_lib.doppler_shift_wavelength(wavelengths[None, :],
                                                      v_s[r][:, None])
            # How many of the window's candidate nodes 1..window lie at or
            # below each query: its bracket offset.
            delta = jnp.sum(lam_win[:, 1:window + 1] <= wl[..., None],
                            axis=-1,
                            dtype=jnp.int32)
            # opacity_lookup.bracket's clip at nlambda-2.
            delta = jnp.minimum(delta, max_delta)
            w_lam = opacity_lookup.interp_weight(pick(lam_win, delta, 0),
                                                 pick(lam_win, delta, 1), wl)

            m, n, wt, wp, shift = _tp_weights(opacity_temperatures,
                                              opacity_pressures_log10, t, p)

            # delta and w_lam are bound as defaults so each corner uses this
            # iteration's values explicitly (it is only called right here).
            def corner(mm, nn, delta=delta, w_lam=w_lam):
                """Wavelength-interpolated log10 kappa at one T/P corner."""
                # (nlat, nlambda, window+2).
                row = table_win[mm, nn]
                return pick(row, delta, 0) * (1 - w_lam) + pick(row, delta,
                                                                1) * w_lam

            ks.append(
                _blend(corner(m, n), corner(m, n + 1), corner(m + 1, n),
                       corner(m + 1, n + 1), wt, wp, shift))
        return ks[0] + ks[1], ks[2] + ks[3]

    return _scan_slots(kappa_fn, (phi_t.T, k_t, v_t, wa_t, wb_t), nlat,
                       wavelengths.shape[0])


@functools.partial(jax.jit, static_argnames=('average',))
def _batch_nodop(phi_steps, k_j, wa, wb, pressure, temperature, vel_ew, vel_ns,
                 lon, gtemp, gplog, glam, table, wl, east_center, west_center,
                 average):
    """Computes every folded step of one wavelength batch, without Doppler.

    One compiled function per configuration (shapes and average): the
    tables and wavelengths are arguments, not constants closed over, so
    batches and calls reuse the compile.

    Returns:
      (tau_east, tau_west), each (T, 2, nlat, n).
    """
    i = opacity_lookup.bracket(glam, wl)
    w_lam = opacity_lookup.interp_weight(glam[i], glam[i + 1], wl)
    table_lam = table[:, :, i] * (1 - w_lam) + table[:, :, i + 1] * w_lam

    def step(x):
        """One folded step."""
        return _step_nodop(*x,
                           pressure,
                           temperature,
                           vel_ew,
                           vel_ns,
                           lon,
                           gtemp,
                           gplog,
                           table_lam,
                           east_center,
                           west_center,
                           average=average)

    return jax.lax.map(step, (phi_steps, k_j, wa, wb))


@functools.partial(jax.jit, static_argnames=('window', 'average'))
def _batch_dop(phi_steps, k_j, wa, wb, v_all, pressure, temperature, vel_ew,
               vel_ns, lon, gtemp, gplog, table_win, lam_win, max_delta, wl,
               east_center, west_center, window, average):
    """Computes every folded step of one wavelength batch, with Doppler.

    As _batch_nodop: one compile per configuration (shapes, window,
    average).

    Returns:
      (tau_east, tau_west), each (T, 2, nlat, n).
    """

    def step(x):
        """One folded step."""
        phi_t, k_t, wa_t, wb_t, v_t = x
        return _step_dop(phi_t,
                         k_t,
                         wa_t,
                         wb_t,
                         v_t,
                         pressure,
                         temperature,
                         vel_ew,
                         vel_ns,
                         lon,
                         gtemp,
                         gplog,
                         table_win,
                         lam_win,
                         max_delta,
                         wl,
                         east_center,
                         west_center,
                         window,
                         average=average)

    return jax.lax.map(step, (phi_steps, k_j, wa, wb, v_all))


def _doppler_bracket_window(lambdas, wavelengths, beta_max):
    """Bounds the wavelength bracket of every Doppler-shifted query.

    opacity_lookup.bracket is monotone in the query, so for any
    |v/c| <= beta_max the shifted query's bracket lies in
    [bracket(wl*(1-beta_max)), bracket(wl*(1+beta_max))].

    Args:
      lambdas: Table wavelength grid.
      wavelengths: Rest-frame query wavelengths.
      beta_max: Upper bound on |v/c|.

    Returns:
      (base, max_delta, window): the lowest possible bracket per query, the
      per-query bracket range, and the largest range over all queries.
    """
    glam = jnp.asarray(lambdas)
    lo = np.asarray(
        opacity_lookup.bracket(glam,
                               jnp.asarray(wavelengths * (1.0 - beta_max))))
    hi = np.asarray(
        opacity_lookup.bracket(glam,
                               jnp.asarray(wavelengths * (1.0 + beta_max))))
    return lo, hi - lo, int((hi - lo).max())


def _bucket(window):
    """Rounds a Doppler bracket window up to a power of 2 (0 stays 0).

    window is a static argument of _batch_dop and _step_dop; bucketing it
    means a sweep over winds or rotation rates compiles once per bucket
    rather than once per call. A wider window gives the same brackets (the
    extra candidates lie beyond each query's provable range; see
    _step_dop).
    """
    return 0 if window <= 0 else max(4, 1 << (int(window) - 1).bit_length())


def _bytes_per_wavelength(ntemp, npres, nlat, ntau, window, doppler):
    """Estimates the working set of one query wavelength [bytes].

    Counts the per-batch opacity table (wavelength-interpolated, or the
    Doppler candidate windows), each lookup's corner rows, the scan
    accumulators and the per-step outputs with their reassembly copies.
    """
    w2 = window + 2 if doppler else 1
    return 8 * (ntemp * npres *
                (w2 + 1) + 16 * nlat * w2 + 8 * ntau * nlat + 40 * nlat)


def build_raystrike_tau(pressure,
                        temperature,
                        vel_ew,
                        vel_ns,
                        lat,
                        lon,
                        r_planet,
                        ds,
                        wavelengths,
                        grid_ref,
                        log10_table,
                        east_center,
                        west_center,
                        p_rot=None,
                        doppler=False,
                        wind=True,
                        rotation=True,
                        shell='c',
                        max_memory_gb=2.0):
    """Builds the east and west limb optical depths with full ray-strike.

    Follows RAYSTRIKE==1's
    `tau_tr_east[i][j][l] += (kappa_plus_e[k] + kappa_minus_e[k]) * dl[k]`
    (summed over k<=j), and the west-limb analog with kappa_plus_w/minus_w.

    east_center and west_center are the fan CENTERS each limb's 4 sub-rays
    (east_center +- phi[j,k], west_center +- phi[j,k]) spread around. The C
    reference hardcodes these at 90/270; making them parameters is a real,
    DELIBERATE generalization, not a literal port. For an eccentric-orbit
    system, transit does NOT occur at phase=0, so the true east/west limb
    center is phase-dependent (`(90-phase)%360` / `(270-phase)%360`, as
    fast_transit.limb_centers computes and transmission._raystrike passes
    in, the same boundary formula as emission's visible hemisphere). Porting the
    C reference's fixed 90/270 literally would silently regress that
    phase-correctness fix. Pass 90.0/270.0 here to reproduce the C
    reference's literal (phase=0-only) assumption.

    The wavelengths are processed in batches sized to max_memory_gb (see
    raystrike_tau_batches, which yields them one at a time); this function
    collects them into the full arrays.

    Args:
      pressure: (nlat, nlon, ntau), already filled/masked by the caller
        (see _sample_sub_ray's docstring).
      temperature: (nlat, nlon, ntau), likewise.
      vel_ew: (nlat, nlon, ntau) east-west wind, likewise.
      vel_ns: (nlat, nlon, ntau) north-south wind, likewise.
      lat: 1-D latitude grid [degrees], strictly ascending.
      lon: 1-D longitude grid [degrees], strictly ascending.
      r_planet: Planet radius [m].
      ds: Shell thicknesses (top of atmosphere at index 0), same convention
        as geometry.transmission_path_length.
      wavelengths: (nlambda,) [m], rest-frame.
      grid_ref: Object with the opacity table's temperatures,
        pressures_log10 and lambdas (e.g. an opacity.OpacityTable).
      log10_table: (ntemp, npres, nlambda_table) log10 kappa table.
      east_center: East limb fan centre [degrees].
      west_center: West limb fan centre [degrees].
      p_rot: Rotation period [days]; required with doppler and rotation.
      doppler: Shift each lookup by the line-of-sight velocity (wind and /
        or rotation); False skips every Doppler computation (the fast
        path).
      wind: Include the wind term in the line-of-sight velocity.
      rotation: Include the rotation term in the line-of-sight velocity.
      shell: One of:

        - 'c' (default): the C code's first-order scheme. Shell k gets the
          level-averaged state of levels k and k+1 (the layer BELOW it)
          and path length dl[j, k]; use flux.transmission_spectrum for the
          depth.
        - 'mid': the same scheme with shell k given the state of the gas it
          actually contains, levels k-1 and k (above the top level:
          isothermal, P extrapolated in log, winds copied). This removes
          most of 'c''s bias, but the disc integral (each ray stands for
          the annulus above it) keeps it first order.
        - 'linear': second order. kappa at the levels themselves, linear in
          radius between them, segments integrated exactly
          (geometry.transmission_level_weights), each level sampled where
          the ray crosses it; use flux.transmission_depth_levels for the
          depth.

        The tangent radii are the same in all schemes (R - cumsum(ds),
        i.e. the levels).
      max_memory_gb: Memory budget for one wavelength batch [GB] (the
        returned arrays, 2 x nlambda x nlat x ntau float64, come on top).

    Returns:
      (tau_east, tau_west), each (nlambda, nlat, ntau), ready for
      flux.transmission_spectrum (or flux.transmission_depth_levels with
      shell='linear').

    Raises:
      ValueError: If shell is not 'c', 'mid' or 'linear'; if lat or lon is
        not strictly ascending; with doppler and rotation, if p_rot is
        missing or not positive; or, with doppler, if the line-of-sight
        speeds are not finite or reach 0.01 c.
    """
    nlam = np.shape(wavelengths)[0]
    nlat, _, ntau = np.shape(pressure)
    tau_east = np.empty((nlam, nlat, ntau))
    tau_west = np.empty((nlam, nlat, ntau))
    for sl, te, tw in raystrike_tau_batches(pressure,
                                            temperature,
                                            vel_ew,
                                            vel_ns,
                                            lat,
                                            lon,
                                            r_planet,
                                            ds,
                                            wavelengths,
                                            grid_ref,
                                            log10_table,
                                            east_center,
                                            west_center,
                                            p_rot=p_rot,
                                            doppler=doppler,
                                            wind=wind,
                                            rotation=rotation,
                                            shell=shell,
                                            max_memory_gb=max_memory_gb):
        tau_east[sl], tau_west[sl] = te, tw
    return tau_east, tau_west


# size-limit-ok: the batched ray-strike sum in order (162 upstream)
def raystrike_tau_batches(pressure,
                          temperature,
                          vel_ew,
                          vel_ns,
                          lat,
                          lon,
                          r_planet,
                          ds,
                          wavelengths,
                          grid_ref,
                          log10_table,
                          east_center,
                          west_center,
                          p_rot=None,
                          doppler=False,
                          wind=True,
                          rotation=True,
                          shell='c',
                          max_memory_gb=2.0):
    """Yields build_raystrike_tau's optical depths, batch by batch.

    Takes build_raystrike_tau's arguments. Every batch has the same padded
    size (the last one is padded with its final wavelength and trimmed), so
    the step functions compile once; each wavelength's result does not
    depend on the batching. With Doppler, the bracket window is computed
    over all wavelengths and rounded up to a power of 2 (_bucket), so it is
    the same for every batch and, across calls, changes only in steps.

    Yields:
      (slice, tau_east, tau_west): the batch's wavelength slice and its
      (n, nlat, ntau) optical depths.

    Raises:
      ValueError: As build_raystrike_tau.
      RuntimeError: If JAX's float64 support is off.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            'raystrike needs float64: jax_enable_x64 was turned off after '
            'importing striker')
    geometry.check_lat_lon(lat, lon)
    if doppler and rotation:
        if p_rot is None:
            raise ValueError(
                'doppler with rotation needs the rotation period p_rot '
                '[days] (or pass rotation=False)')
        if not np.isfinite(p_rot) or p_rot <= 0:
            raise ValueError(f'p_rot must be a positive number of days, not '
                             f'{p_rot!r}')
    _, _, ntau = np.shape(pressure)
    ds_arr = jnp.asarray(ds)
    R = geometry.radius_of_atmosphere(ds_arr, r_planet)
    if shell in ('c', 'mid'):
        _, dl = geometry.transmission_path_length(ds, r_planet)
        # (nlat, j, k).
        phi = geometry.transmission_ray_strike_phi(ds, r_planet, lat)
        # Top of shell k (rotation altitude).
        alt = (R - (jnp.cumsum(ds_arr) - ds_arr)) - r_planet
    elif shell == 'linear':
        r_levels = R - jnp.cumsum(ds_arr)
        # dl[j, i]: level i's weight for ray j.
        dl, phi = geometry.transmission_level_weights(r_levels, lat)
        # Level i's own altitude.
        alt = r_levels - r_planet
    else:
        raise ValueError(f"shell must be 'c', 'mid' or 'linear', not {shell!r}")
    average = shell != 'linear'
    # float64: the shells' geometric means sqrt(P_k P_k+1), and P0^2 below,
    # underflow float32 below about 1e-19 Pa.
    pressure = np.asarray(pressure, float)
    if shell == 'mid':
        # Prepend a level above the top, so the C averaging of "levels k and
        # k+1" on the padded arrays is levels k-1 and k of the real ones
        # (winds: level k-1, the upper level of the pair, as 'c' takes
        # level k).
        temperature = np.asarray(temperature)
        vel_ew, vel_ns = np.asarray(vel_ew), np.asarray(vel_ns)
        p_top = pressure[..., :1]**2 / pressure[..., 1:2]
        pressure = np.concatenate([p_top, pressure], axis=-1)
        temperature = np.concatenate([temperature[..., :1], temperature],
                                     axis=-1)
        vel_ew = np.concatenate([vel_ew[..., :1], vel_ew], axis=-1)
        vel_ns = np.concatenate([vel_ns[..., :1], vel_ns], axis=-1)
    dl, phi = np.asarray(dl), np.asarray(phi)

    ja, jb, k, level = _folded_slots(ntau)
    lvl = np.maximum(level, 0)
    # (T, nlat, S).
    phi_steps = np.stack([phi[:, lvl[t], k[t]] for t in range(len(ja))])
    wa = np.where(level == ja[:, None], dl[lvl, k], 0.0)
    wb = np.where((level == jb[:, None]) & (jb[:, None] != ja[:, None]),
                  dl[lvl, k], 0.0)

    pressure, temperature = jnp.asarray(pressure), jnp.asarray(temperature)
    vel_ew, vel_ns, lon = jnp.asarray(vel_ew), jnp.asarray(vel_ns), jnp.asarray(
        lon)
    nlat = pressure.shape[0]
    gtemp = jnp.asarray(grid_ref.temperatures)
    gplog = jnp.asarray(grid_ref.pressures_log10)
    glam = jnp.asarray(grid_ref.lambdas)
    table = jnp.asarray(log10_table)
    ntemp, npres, ntab = table.shape
    wavelengths = np.asarray(wavelengths)
    nlam = wavelengths.shape[0]
    phi_steps, k_j, wa, wb = jnp.asarray(phi_steps), jnp.asarray(
        k), jnp.asarray(wa), jnp.asarray(wb)

    window, base_all, max_delta_all = 0, None, None
    if doppler:
        # (T, S, 4, nlat).
        v_all = _vlos_all(phi_steps, k_j, pressure, temperature,
                          vel_ew, vel_ns, lon, east_center, west_center,
                          jnp.asarray(lat), alt, r_planet,
                          0.0 if p_rot is None else p_rot, bool(wind),
                          bool(rotation), average)
        # The host-side bound gets a small safety margin; the bracket itself
        # stays exact.
        v_max = float(np.abs(np.asarray(v_all)).max())
        # Speeds of 0.01 c or more (or NaN) are a unit mistake; the caller
        # (spectra.transmission) warns about merely large ones.
        doppler_lib.check_line_of_sight_speed(v_max, warn=False)
        beta_max = v_max / constants.C * (1 + 1e-6) + 1e-15
        base_all, max_delta_all, window = _doppler_bracket_window(
            np.asarray(glam), wavelengths, beta_max)
        window = _bucket(window)

    # ---- wavelength batches of one fixed size
    per_wl = _bytes_per_wavelength(ntemp, npres, nlat, ntau, window, doppler)
    n = int(min(nlam, max(1, max_memory_gb * 1e9 // per_wl)))
    order = np.concatenate([ja, jb])
    # The odd middle level: keep its ja copy (index < T).
    _, first = np.unique(order, return_index=True)
    for s0 in range(0, nlam, n):
        m = min(n, nlam - s0)
        # This batch's wavelengths, padded with the last one to n.
        idx = np.minimum(np.arange(s0, s0 + n), s0 + m - 1)
        wl = jnp.asarray(wavelengths[idx])
        if not doppler:
            tau_e_s, tau_w_s = _batch_nodop(phi_steps, k_j, wa, wb, pressure,
                                            temperature, vel_ew, vel_ns, lon,
                                            gtemp, gplog, glam, table, wl,
                                            east_center, west_center, average)
        else:
            # (n, window+2) candidate indices; these can run past the grid
            # end, where the wavelength is +inf and the table repeats its
            # last value.
            offs = base_all[idx][:, None] + np.arange(window + 2)[None, :]
            inside = jnp.asarray(offs < ntab)
            offs = jnp.asarray(np.minimum(offs, ntab - 1))
            lam_win = jnp.where(inside, glam[offs], jnp.inf)
            table_win = table[:, :, offs]
            max_delta = jnp.asarray(max_delta_all[idx], dtype=jnp.int32)
            tau_e_s, tau_w_s = _batch_dop(phi_steps, k_j, wa, wb, v_all,
                                          pressure, temperature, vel_ew, vel_ns,
                                          lon, gtemp, gplog, table_win, lam_win,
                                          max_delta, wl, east_center,
                                          west_center, window, average)

        # (T, 2, nlat, n) -> (n, nlat, ntau): scatter folded levels back.
        # (2T, nlat, n), level = order.
        tau_e_s = jnp.concatenate([tau_e_s[:, 0], tau_e_s[:, 1]])
        tau_w_s = jnp.concatenate([tau_w_s[:, 0], tau_w_s[:, 1]])
        tau_east = np.asarray(jnp.transpose(tau_e_s[first], (2, 1, 0)))[:m]
        tau_west = np.asarray(jnp.transpose(tau_w_s[first], (2, 1, 0)))[:m]
        yield slice(s0, s0 + m), tau_east, tau_west
