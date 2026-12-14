# size-limit-ok: one method (Toon et al. 1989) with its Planck,
# delta-Eddington and thin-layer helpers, which the column kernels share.
"""The two-stream emission solver.

Toon et al. (1989); a port of the C code's two_stream.h. Works per column,
vectorized over any leading batch shape (latitude, longitude, wavelength)::

  two_stream                the full solve: thermal emission and reflected
                            starlight, with scattering (w0, g0)
  delta_eddington_scale     the forward-peak rescaling of (dtau, w0, g0)
                            that two_stream applies by default
  thermal_pure_absorption   the thermal intensity when nothing scatters
                            (w0 = 0): the same result, no tridiagonal solve
  planck_nu                 the Planck function

Only the layer-to-layer recursions (the tridiagonal Thomas solve over
2 ntau rows, and the upward intensity recursion) are sequential, as
jax.lax.scan; everything else is array arithmetic, so the solver jits, vmaps
and differentiates.

Attributes:
    MU_1_LONGWAVE: The longwave two-stream quadrature cosine (hemispheric
        mean).
    DTAU_MIN: Smallest per-layer optical depth passed to the solve.
    DTAU_MAX: Largest per-layer optical depth in the solve's exponentials
        for a layer that does not scatter (w0 == 0).
    DTAU_MAX_SCATTERING: The same for a scattering layer (w0 > 0).
    DTAU_SLOPE_MAX: Largest per-layer optical depth in the source slope
        Delta B / dtau, which otherwise takes the layer's own depth.
"""
import jax
import jax.numpy as jnp

from striker.utils import constants

MU_1_LONGWAVE = 0.5

# Per-layer dtau outside this range makes the two-stream Thomas-algorithm
# matrix ill-conditioned regardless of whether dtau is real physics or a
# degenerate layer (found via a genuinely pathological test case: a synthetic
# opacity table queried far outside its grid produced per-layer dtau
# spanning 44 orders of magnitude in one column, and the resulting Thomas
# solve gave a *different*, equally unphysical answer under JAX's compiled
# scan than under a plain Python loop -- both wrong, just wrong
# differently, because the underlying matrix was numerically singular).
# DTAU_MAX = 30 bounds the exponentials and the thin-layer series only:
# exp(-30) =~ 1e-13, already opaque. The source slope b1 = Delta B / dtau
# takes the layer's own dtau (floored at DTAU_MIN, capped at
# DTAU_SLOPE_MAX). From the clipped dtau, an opaque layer emitted
# B_top + Delta B / 30 instead of B_top + Delta B / dtau: 4e-3 too much at
# dtau 100 on a 800-1600 K column at 2 um, and a black deck's emitting
# layer (dtau ~4e11) is such a layer. DTAU_MIN = 1e-8 is far below the
# smallest per-layer optical depth any real opacity calculation should
# produce.
DTAU_MIN = 1e-8
DTAU_MAX = 30.0
# The cap of the slope's dtau, so that b1 is finite for any finite or
# infinite dtau (in float32 it underflows to 0, the right limit), and the
# CUDA kernel's fast reciprocal (valid below 2^126 =~ 8.5e37) gives the same
# value. At 1e30 the slope term is nothing.
DTAU_SLOPE_MAX = 1e30
# A scattering layer is not opaque at dtau = 30: diffuse light leaks through
# a conservative scatterer as ~1 / dtau, so with the cap at 30 per layer an
# "opaque" white deck passed the hot interior's light through ~750 optical
# depths instead of ~1e6 (T_b 1277 K at 0.5 um over a 975 K deck). For
# scattering layers the cap is far higher; their lambda (~sqrt(1 - w0)) is
# small, and the exp(lambda dtau) terms are capped at exp(35) anyway.
DTAU_MAX_SCATTERING = 1e6

# Cap on the single-scattering albedo: w0 = 1 makes the two-stream formulas
# singular (lambda = 0).
W0_MAX = 1.0 - 1e-6


def _solve_dtype(x):
    """float32 for a float32 array, float64 for anything else."""
    return jnp.float32 if jnp.asarray(x).dtype == jnp.float32 else jnp.float64


def planck_nu(nu, temperature):
    """The Planck function B_nu.

    Args:
        nu: Frequency [Hz]. The factors 2 h nu^3 / c^2 and h nu / k are
            formed in float64 whatever its dtype (in float32, nu^3
            overflows below ~43 um).
        temperature: Temperature [K]; floored at 1 K to guard exp() against
            masked or junk values. Its precision is the result's: float32
            for a float32 array, float64 otherwise.

    Returns:
        Spectral radiance [W/m^2/sr/Hz], nu and temperature broadcast.
    """
    dtype = _solve_dtype(temperature)
    nu = jnp.asarray(nu, jnp.float64)
    scale = (2.0 * constants.H * nu**3 / constants.C**2).astype(dtype)
    x0 = (constants.H * nu / constants.K_B).astype(dtype)
    # Guard exp() below for masked/junk T.
    x = x0 / jnp.maximum(jnp.asarray(temperature, dtype), 1.0)
    # exp(-x) / (1 - exp(-x)) rather than 1 / expm1(x): expm1(x) overflows
    # float32 above x = 88.7 (below ~325 K at 0.5 um), which made the
    # gradient NaN there; this form goes to 0 with a 0 gradient.
    return scale * jnp.exp(-x) / -jnp.expm1(-x)


def _thin_layer_terms(dtau):
    """1 - exp(-dtau) and 1 - (1 + dtau) exp(-dtau), without cancellation.

    The linear-in-tau source integrates to (Delta B / dtau) times the second
    term, ~dtau^2 / 2 for a thin layer. Written out directly both terms
    cancel there, and in float32 that cost up to 1% of a column's intensity
    on a GCM grid. Below the cut the second term is its series
    sum_{n>=2} (-1)^n (n - 1) dtau^n / n! to dtau^6, whose first omitted
    term, dtau^7 / 840, is then under eps dtau^2 / 2.

    Args:
        dtau: (..., ntau) layer optical depths, > 0.

    Returns:
        (absorbed, linear): each dtau's shape and dtype.
    """
    cut = (420.0 * jnp.finfo(dtau.dtype).eps)**0.2
    series = dtau * dtau * (0.5 - dtau * (1.0 / 3.0 - dtau * (
        1.0 / 8.0 - dtau * (1.0 / 30.0 - dtau / 144.0))))
    absorbed = -jnp.expm1(-dtau)
    linear = jnp.where(dtau < cut, series, absorbed - dtau * jnp.exp(-dtau))
    return absorbed, linear


def _gather(array, index):
    """Returns array[..., index[..., 0]], keeping array's batch shape.

    Drops the gathered axis instead of leaving a trailing length-1 dim.
    """
    return jnp.take_along_axis(array, index, axis=-1)[..., 0]


def _thomas_solve(A, B, D, E):
    """Tridiagonal (Thomas algorithm) solve of two_stream's block system.

    Follows the AS/DS backward sweep + Y forward sweep in two_stream.h.

    Both sweeps are jax.lax.scan over the last axis (moved to axis 0, which
    is what scan walks) rather than a Python loop: the backward sweep is a
    reverse scan (each step needs the *next* index's result), the forward
    sweep a normal one.

    Args:
        A: (..., 2*ntau) matrix coefficients.
        B: (..., 2*ntau) matrix coefficients.
        D: (..., 2*ntau) matrix coefficients.
        E: (..., 2*ntau) right-hand side.

    Returns:
        Y, the solution, of the same shape.
    """
    AS_last = A[..., -1] / B[..., -1]
    DS_last = E[..., -1] / B[..., -1]

    def backward_step(carry, xs):
        AS_next, DS_next = carry
        A_i, B_i, D_i, E_i = xs
        X = 1.0 / (B_i - D_i * AS_next)
        AS_i = A_i * X
        DS_i = (E_i - D_i * DS_next) * X
        return (AS_i, DS_i), (AS_i, DS_i)

    xs = tuple(jnp.moveaxis(arr[..., :-1], -1, 0) for arr in (A, B, D, E))
    _, (AS_rest, DS_rest) = jax.lax.scan(backward_step, (AS_last, DS_last),
                                         xs,
                                         reverse=True,
                                         unroll=2)
    AS = jnp.concatenate([jnp.moveaxis(AS_rest, 0, -1), AS_last[..., None]],
                         axis=-1)
    DS = jnp.concatenate([jnp.moveaxis(DS_rest, 0, -1), DS_last[..., None]],
                         axis=-1)

    Y0 = DS[..., 0]

    def forward_step(Y_prev, xs):
        AS_i, DS_i = xs
        Y_i = DS_i - AS_i * Y_prev
        return Y_i, Y_i

    xs2 = (jnp.moveaxis(AS[..., 1:], -1, 0), jnp.moveaxis(DS[..., 1:], -1, 0))
    _, Y_rest = jax.lax.scan(forward_step, Y0, xs2, unroll=2)
    Y = jnp.concatenate([Y0[..., None], jnp.moveaxis(Y_rest, 0, -1)], axis=-1)

    return Y


def _tridiag_rows(top, odd, even, batch_shape, m):
    """Builds one length-m row array of the tridiagonal system.

    The layout is `top` at index 0, odd[j] at 2j+1, even[j] at 2(j+1), and
    zero at m-1. It is built by a pure interleave rather than scatters into
    the odd / even positions: XLA-CPU scatter was ~half of the solver's
    runtime, and scatter is slow on GPU too. Compared with the scatter
    version the row formulas are the same, but the final intensities can
    differ at ~1e-11 relative (realistic dtau), since XLA fuses / contracts
    the arithmetic differently; that is well inside the solve's own
    conditioning (a 1-ulp nudge to dtau moves the output by more).

    Args:
        top: The row-0 value, broadcastable to batch_shape.
        odd: (*batch_shape, ntau - 1) values for the odd rows.
        even: (*batch_shape, ntau - 1) values for the even rows.
        batch_shape: The leading batch shape.
        m: The row length, 2 * ntau.

    Returns:
        (*batch_shape, m) row array.
    """
    top = jnp.broadcast_to(top, batch_shape)[..., None]
    body = jnp.stack([odd, even], axis=-1).reshape(batch_shape + (m - 2,))
    return jnp.concatenate(
        [top, body, jnp.zeros(batch_shape + (1,), body.dtype)], axis=-1)


def _layer_optics(dtau, y1, y2):
    """Per-layer two-stream quantities from the Toon coefficients y1, y2.

    Returns:
        (lambdas, gamma, temp_e_val, exptrm_positive, exptrm_negative), each
        dtau's shape; the exponent of exptrm_positive is capped at 35.
    """
    lambdas = jnp.sqrt(jnp.abs(y1**2 - y2**2))
    gamma = y2 / (y1 + lambdas)
    temp_e_val = jnp.exp(-lambdas * dtau)
    exptrm_positive = jnp.exp(jnp.minimum(lambdas * dtau, 35.0))
    exptrm_negative = 1.0 / exptrm_positive
    return lambdas, gamma, temp_e_val, exptrm_positive, exptrm_negative


def delta_eddington_scale(dtau, w0, g0):
    """Delta-Eddington scaling (Joseph, Wiscombe & Weinman 1976).

    Particles comparable to or larger than the wavelength scatter most light
    into a narrow forward peak, which two broad streams can't represent
    (uncorrected, the shortwave coefficient y3 = (1 - sqrt(3) g mu_0) / 2
    goes negative for g mu_0 > 1/sqrt(3), and a thin forward-scattering
    layer can reflect negative light). The fraction f = g^2 of scattering
    into the peak is treated as unscattered:

        dtau' = (1 - w0 f) dtau
        w0'   = (1 - f) w0 / (1 - w0 f)
        g'    = (g - f) / (1 - f) = g / (1 + g)

    The scaling leaves (1 - w0) dtau (the absorption) and (1 - w0 g) dtau
    unchanged. It is the identity wherever w0 = 0 or g = 0, so pure
    absorption and isotropic scattering are untouched. Back-scattering
    (g < 0) has no forward peak and is left unscaled (f = 0).

    Args:
        dtau, w0, g0: Broadcastable arrays, w0 < 1 and -1 <= g0 <= 1.

    Returns:
        The scaled (dtau, w0, g0).
    """
    gp = jnp.maximum(g0, 0.0)
    f = gp * gp
    wf = w0 * f
    # An infinite dtau stays infinite. Scaled as a product, its derivative
    # -f inf in w0 and g0 met the clip's 0 in two_stream, and gave NaN.
    infinite = jnp.isinf(dtau)
    scaled = jnp.where(infinite, dtau,
                       (1.0 - wf) * jnp.where(infinite, 1.0, dtau))
    return (scaled, w0 * (1.0 - f) / (1.0 - wf),
            jnp.where(g0 > 0.0, gp / (1.0 + gp), g0))


def _apply_boundary_overrides(A, B, D, E, e1_bottom, e2_bottom, is_boundary,
                              is_filler):
    """Applies the bottom-boundary row and inert rows below it.

    The row at the bottom boundary (is_boundary) becomes the e1/e2 boundary
    formula, and any row past it (is_filler) becomes an inert identity row.
    two_stream solves columns whose every layer takes part, so is_filler is
    all False there; the masking keeps the form of the original
    variable-depth version. Returns new arrays (jnp is immutable; no
    mutation happens).

    Args:
        A: (..., m) tridiagonal coefficients.
        B: (..., m) tridiagonal coefficients.
        D: (..., m) tridiagonal coefficients.
        E: (..., m) right-hand side.
        e1_bottom: (...,) e1 of the bottom layer.
        e2_bottom: (...,) e2 of the bottom layer.
        is_boundary: (..., m) True at the bottom-boundary row.
        is_filler: (..., m) True at rows past the boundary.

    Returns:
        The updated (A, B, D, E).
    """
    A = jnp.where(is_filler, 0.0, A)
    B = jnp.where(is_filler, 1.0, B)
    D = jnp.where(is_filler, 0.0, D)
    E = jnp.where(is_filler, 0.0, E)

    A = jnp.where(is_boundary, e1_bottom[..., None], A)
    B = jnp.where(is_boundary, e2_bottom[..., None], B)
    D = jnp.where(is_boundary, 0.0, D)
    E = jnp.where(is_boundary, 0.0, E)
    return A, B, D, E


def interface_temperatures(temperature):
    """Interface temperatures of a column of layers.

    Args:
        temperature: (..., ntau) layer temperatures [K]; kept in float32,
            cast to float64 otherwise.

    Returns:
        (..., ntau + 1) interface temperatures: the top and bottom layers'
        own, and the means of adjacent layers in between.
    """
    temperature = jnp.asarray(temperature, _solve_dtype(temperature))
    return jnp.concatenate([
        temperature[..., :1],
        0.5 * (temperature[..., :-1] + temperature[..., 1:]),
        temperature[..., -1:],
    ],
                           axis=-1)


def _bottom_seed(b0_bottom, b1_bottom, dtau_bottom, mu):
    """The upward intensity at the bottom boundary, times pi / 0.5.

    2 pi (B + mu dB/dtau), the diffusion approximation, from the bottom
    layer's B and gradient. When the bottom layer's dtau is at the DTAU_MIN
    floor (a layer removed by emission_contribution, by='level', or one
    with no optical depth), its gradient b1 = Delta B / dtau is meaningless
    and would dominate the seed (~Delta B * 1e8), so it is dropped: the
    boundary emits B of the bottom layer. Real bottom layers sit far above
    the floor, and give bit-identical results.

    Args:
        b0_bottom: (...,) Planck function at the bottom interface.
        b1_bottom: (...,) the bottom layer's dB/dtau, from its own dtau.
        dtau_bottom: (...,) the bottom layer's (clipped) dtau.
        mu: The emergent-intensity cosine.

    Returns:
        (...,) the seed.
    """
    b1_bottom = jnp.where(dtau_bottom <= DTAU_MIN, 0.0, b1_bottom)
    # The gradient term mu dB/dtau = mu Delta B / dtau is damped by
    # (1 - exp(-dtau))^2: unchanged (to ~2 exp(-dtau)) for an optically thick
    # bottom layer, and going smoothly to 0 as it thins, where it used to
    # diverge (T_b of millions of K). A thin bottom layer then emits B of its
    # bottom, as an opaque surface would, continuous with the DTAU_MIN case.
    b1_bottom = b1_bottom * jnp.expm1(-dtau_bottom)**2
    return 2.0 * jnp.pi * (b1_bottom + b0_bottom * mu)


def thermal_pure_absorption(dtau, temperature, nu, b0=None):
    """two_stream's thermal intensity when nothing scatters (w0 == 0).

    The terms that are then exactly zero are left out. With w0 = 0: y1 = 2,
    y2 = 0, lambda = 2 = 1 / MU_1_LONGWAVE and gamma = 0, so the scattering
    source terms source_g = (Y1 + Y2) (1 / MU_1 - lambda) and
    source_h ~ gamma vanish whatever the tridiagonal solution Y: no solve is
    needed, and the upward recursion keeps only its Planck terms. Agrees
    with the full path to ~1e-15 relative (the source terms are summed in a
    different order).

    Args:
        dtau: (..., ntau) layer optical depths, top of the atmosphere at
            index 0.
        temperature: (..., ntau) layer temperatures [K]. The Planck
            functions are in its precision (float32 for a float32 array,
            float64 otherwise), and the rest of the solve in that of dtau
            and the Planck functions together: float32 only when both are.
        nu: Frequency [Hz].
        b0: The interface Planck functions, (..., ntau + 1), if already
            computed (they depend on temperature and nu only, so a phase
            curve shares them across phases).

    Returns:
        Thermal intensity, shape dtau.shape[:-1].
    """
    dtau = jnp.asarray(dtau)
    # The slope Delta B / dtau takes the layer's own dtau; the exponentials
    # and the thin-layer terms take the clipped one (see DTAU_MAX).
    dtau_slope = jnp.clip(dtau, DTAU_MIN, DTAU_SLOPE_MAX)
    dtau = jnp.clip(dtau, DTAU_MIN, DTAU_MAX)
    if b0 is None:
        b0 = planck_nu(nu, interface_temperatures(temperature))
    dtau_safe = jnp.where(dtau_slope > 0, dtau_slope, 1.0)
    b1 = jnp.where(dtau_slope > 0, (b0[..., 1:] - b0[..., :-1]) / dtau_safe,
                   0.0)
    # b0 + b1 * (1 / (y1 + y2) - MU_1), and that bracket is 0.
    alpha_1 = 2.0 * jnp.pi * b0[..., :-1]
    alpha_2 = 2.0 * jnp.pi * b1
    mu = 1.0
    seed = _bottom_seed(b0[..., -1], b1[..., -1], dtau[..., -1], mu)

    # The layer factors and source terms are computed for every layer at once
    # (vectorized), so the sequential recursion up the column is just
    # up = up * e + S (1.4x faster than evaluating them inside the scan; the
    # grouping of the sum differs, ~1e-15 relative).
    e_mu = jnp.exp(-dtau / mu)
    absorbed, linear = _thin_layer_terms(dtau / mu)
    source = alpha_1 * absorbed + alpha_2 * mu * linear

    def intensity_step(up_next, xs):
        e_z, s_z = xs
        return up_next * e_z + s_z, None

    xs = (jnp.moveaxis(e_mu, -1, 0), jnp.moveaxis(source, -1, 0))
    # Unrolled: as a GPU loop each layer was a separate step, and the scan
    # took ~1.5x as long over a whole spectrum.
    intensity_up_0, _ = jax.lax.scan(intensity_step,
                                     seed,
                                     xs,
                                     reverse=True,
                                     unroll=True)
    return jnp.abs(intensity_up_0 * 0.5) / jnp.pi


def _shortwave_system(dtau,
                      w0,
                      g0,
                      taucs,
                      nu,
                      phase,
                      incident_frac,
                      stellar_temperature,
                      r_star,
                      orb_sep,
                      batch_shape,
                      ntau,
                      m,
                      last_valid_idx,
                      is_boundary,
                      is_filler,
                      mu_0=None):
    """Builds the reflected-light tridiagonal system of two_stream.

    This is two_stream.h's shortwave block. mu_0 (per column) is the cosine
    of the star's zenith angle; None takes the C code's single value for
    the whole disc, cos(180 deg - phase).

    Returns:
        (A2, B2, D2, E2, (e3_sw, e4_sw, cp_sw)): the system, and the
        pieces its emergent flux needs.
    """
    # ---------------- shortwave (reflected) ----------------
    # mu_0, incident_frac, flux_surface_quad are per-column (batch-shape
    # only, no ntau axis) -- broadcast a trailing axis onto the "_safe"
    # copies used against (..., ntau) layer arrays below.
    dtype = dtau.dtype
    if mu_0 is None:
        mu_0 = jnp.cos(jnp.radians(180.0 - phase))
    mu_0 = jnp.asarray(mu_0, dtype)
    incident_frac = jnp.where(mu_0 <= 0.0, 0.0,
                              jnp.asarray(incident_frac, dtype))
    mu_0 = jnp.maximum(mu_0, 0.0)
    mu_0_safe = jnp.broadcast_to(
        jnp.broadcast_to(jnp.where(mu_0 > 0.0, mu_0, 1.0),
                         batch_shape)[..., None], batch_shape + (ntau,))

    stellar_bb = planck_nu(nu, jnp.asarray(stellar_temperature,
                                           jnp.float64)).astype(dtype)
    flux_surface_quad = (incident_frac * jnp.pi * stellar_bb *
                         (r_star / orb_sep)**2).astype(dtype)
    flux_surface_quad = jnp.broadcast_to(
        jnp.broadcast_to(flux_surface_quad, batch_shape)[..., None],
        batch_shape + (ntau,))

    y1_sw = 0.86602540378 * (2.0 - w0 * (1.0 + g0))
    y2_sw = 0.86602540378 * (w0 * (1.0 - g0))
    y3 = 0.5 * (1.0 - 1.73205 * mu_0_safe * g0)
    y4 = 1.0 - y3
    lambdas_sw = jnp.sqrt(jnp.abs(y1_sw**2 - y2_sw**2))
    gamma_sw = y2_sw / (y1_sw + lambdas_sw)
    temp_e_sw = jnp.exp(-lambdas_sw * dtau)

    e1_sw = 1.0 + gamma_sw * temp_e_sw
    e2_sw = 1.0 - gamma_sw * temp_e_sw
    e3_sw = gamma_sw + temp_e_sw
    e4_sw = gamma_sw - temp_e_sw

    denom = lambdas_sw**2 - 1.0 / mu_0_safe**2
    denom_safe = jnp.where(denom != 0.0, denom, 1.0)
    common_num_p = (y1_sw - 1.0 / mu_0_safe) * y3 + y4 * y2_sw
    common_num_m = (y1_sw + 1.0 / mu_0_safe) * y4 + y2_sw * y3
    prefac = w0 * jnp.pi * flux_surface_quad

    cp_sw = prefac * jnp.exp(
        -taucs[..., :-1] / mu_0_safe) * common_num_p / denom_safe
    cpb_sw = prefac * jnp.exp(
        -(taucs[..., :-1] + dtau) / mu_0_safe) * common_num_p / denom_safe
    cm_sw = prefac * jnp.exp(
        -taucs[..., :-1] / mu_0_safe) * common_num_m / denom_safe
    cmb_sw = prefac * jnp.exp(
        -(taucs[..., :-1] + dtau) / mu_0_safe) * common_num_m / denom_safe

    # The top boundary is at index 0; interior rows are interleaved odd
    # (2j+1) / even (2(j+1)), see _tridiag_rows.
    A2 = _tridiag_rows(
        0.0,
        e2_sw[..., 1:] * e1_sw[..., :-1] - e3_sw[..., :-1] * e4_sw[..., 1:],
        e2_sw[..., :-1] * e3_sw[..., :-1] - e1_sw[..., :-1] * e4_sw[..., :-1],
        batch_shape, m)
    B2 = _tridiag_rows(
        e1_sw[..., 0],
        e2_sw[..., :-1] * e2_sw[..., 1:] - e4_sw[..., 1:] * e4_sw[..., :-1],
        e1_sw[..., :-1] * e1_sw[..., 1:] - e3_sw[..., 1:] * e3_sw[..., :-1],
        batch_shape, m)
    D2 = _tridiag_rows(
        -e2_sw[..., 0],
        e1_sw[..., 1:] * e4_sw[..., 1:] - e3_sw[..., 1:] * e2_sw[..., 1:],
        e3_sw[..., :-1] * e4_sw[..., 1:] - e1_sw[..., :-1] * e2_sw[..., 1:],
        batch_shape, m)
    E2 = _tridiag_rows(
        -cm_sw[..., 0], e2_sw[..., 1:] * (cp_sw[..., 1:] - cpb_sw[..., :-1]) +
        (cmb_sw[..., :-1] - cm_sw[..., 1:]) * e4_sw[..., 1:],
        e3_sw[..., :-1] * (cp_sw[..., 1:] - cpb_sw[..., :-1]) +
        e1_sw[..., :-1] * (cmb_sw[..., :-1] - cm_sw[..., 1:]), batch_shape, m)

    e1_sw_bottom = _gather(e1_sw, last_valid_idx)
    e2_sw_bottom = _gather(e2_sw, last_valid_idx)
    A2, B2, D2, E2 = _apply_boundary_overrides(A2, B2, D2, E2, e1_sw_bottom,
                                               e2_sw_bottom, is_boundary,
                                               is_filler)
    # A black lower boundary for the starlight: F+(bottom) = 0, i.e.
    # Y1 e1 + Y2 e2 = -C+(bottom). _apply_boundary_overrides sets the
    # thermal system's 0 there, which dropped the direct beam's term: a
    # scattering bottom layer under a column that is not opaque then
    # reflected a fake upward source (a thin slab's albedo 670x too high).
    E2 = jnp.where(is_boundary, -_gather(cpb_sw, last_valid_idx)[..., None], E2)
    return A2, B2, D2, E2, (e3_sw, e4_sw, cp_sw)


def _growing_term(source_g, lambdas, dtau, exptrm_positive, e_mu, mu):
    """source_g (exp((lambda mu - 1) dtau / mu) - 1) / (lambda mu - 1).

    The upward recursion's source_g term. At lambda mu = 1 (e.g. w0 = 0.75,
    g0 = 0) it is 0 / 0; its limit there is source_g dtau / mu, and that is
    used where |lambda mu - 1| < 1e-6, with the next order of the series
    (relative error ~ x^2 dtau^2 / 6, i.e. < 1e-9 for dtau <= DTAU_MAX),
    where the direct form would lose ~1e-16 / |x| to cancellation. The
    jnp.where keeps the value and gradient elsewhere bit-identical.

    Args:
        source_g: (..., ntau) the source_g coefficients.
        lambdas: (..., ntau) the longwave lambdas.
        dtau: (..., ntau) layer optical depths.
        exptrm_positive: (..., ntau) exp(min(lambda dtau, 35)).
        e_mu: (..., ntau) exp(-dtau / mu).
        mu: The emergent-intensity cosine.

    Returns:
        (..., ntau) the term.
    """
    x = lambdas * mu - 1.0
    near = jnp.abs(x) < 1e-6
    x_safe = jnp.where(near, 1.0, x)
    direct = source_g / x_safe * (exptrm_positive * e_mu - 1.0)
    t = dtau / mu
    limit = source_g * t * (1.0 + 0.5 * x * t)
    return jnp.where(near, limit, direct)


# size-limit-ok: the Toon et al. (1989) solve as one ordered step
def two_stream(dtau,
               w0,
               g0,
               temperature,
               wavelength,
               phase,
               incident_frac,
               stellar_temperature,
               r_star,
               orb_sep,
               reflected=True,
               mu_0=None,
               delta_eddington=True):
    """Toon et al. two-stream emission + reflected-light solve.

    Ported from two_stream.h's two_stream(), for columns whose every layer
    takes part. With reflected light, the thermal and reflected tridiagonal
    systems are solved together (stacked), which halves the sequential
    steps. Without scattering (w0 == 0 everywhere) use
    thermal_pure_absorption: the same thermal intensity, with no tridiagonal
    solve at all.

    Args:
        dtau: (..., ntau) layer optical depths, top of the atmosphere at
            index 0.
        w0: Single-scattering albedo, broadcastable to dtau.
        g0: Asymmetry parameter, broadcastable to dtau.
        temperature: Layer temperatures [K], broadcastable to dtau. The
            solve runs in dtau's precision (float32 or float64), and w0, g0,
            temperature and the boundary inputs are cast to it. With
            scattering, pass float64: in float32 this solve lost 2-5% on
            some columns (emission() keeps it float64 with clouds).
        wavelength: Wavelength [m] (a scalar).
        phase: Orbital phase [deg].
        incident_frac: The incident-flux factor in the shortwave boundary
            condition, in [0, 1] (emission.emission checks it; a negative
            value would give a negative upward flux, clipped to 0).
        stellar_temperature: Stellar temperature [K].
        r_star: Stellar radius [m].
        orb_sep: Star-planet separation [m].
        reflected: False skips the shortwave (reflected-light) system and
            returns zeros for it -- for problems with no star (its source is
            proportional to (r_star / orb_sep)^2).
        mu_0: Cosine of the star's zenith angle, per column (broadcastable
            to dtau.shape[:-1]); columns with mu_0 <= 0 get no starlight.
            None (default) uses the C code's single value for every column,
            cos(180 deg - phase), which leaves no reflected light at all at
            quadrature.
        delta_eddington: Rescale (dtau, w0, g0) for the forward-scattering
            peak first (see delta_eddington_scale; default). False solves the
            unscaled values, as the C code does. Without scattering
            (w0 = 0) or with isotropic scattering (g0 = 0) both give the
            same result.

    Returns:
        (thermal_intensity, reflected_intensity), each dtau.shape[:-1].
    """
    dtau = jnp.asarray(dtau)
    dtype = _solve_dtype(dtau)
    dtau = dtau.astype(dtype)
    w0 = jnp.broadcast_to(jnp.minimum(jnp.asarray(w0, dtype), W0_MAX),
                          dtau.shape)
    g0 = jnp.broadcast_to(jnp.clip(jnp.asarray(g0, dtype), -1.0, 1.0),
                          dtau.shape)
    if delta_eddington:
        dtau, w0, g0 = delta_eddington_scale(dtau, w0, g0)
    # The slope Delta B / dtau takes the layer's own (scaled) dtau; every
    # exponential (the layer optics, taucs and the starlight, e_mu, the
    # thin-layer and growing terms) the clipped one (see DTAU_MAX).
    dtau_slope = jnp.clip(dtau, DTAU_MIN, DTAU_SLOPE_MAX)
    dtau = jnp.clip(dtau, DTAU_MIN,
                    jnp.where(w0 > 0, DTAU_MAX_SCATTERING, DTAU_MAX))
    ntau = dtau.shape[-1]
    batch_shape = dtau.shape[:-1]
    temperature = jnp.broadcast_to(jnp.asarray(temperature, dtype),
                                   dtau.shape)
    n_valid = jnp.full(batch_shape, ntau)

    nu = constants.C / wavelength

    # Interface temperatures: TEMPS[0] = top layer, TEMPS[ntau] = bottom
    # layer, interior interfaces the means of the adjacent layers.
    # (n_valid = ntau: every layer takes part. The bottom-row bookkeeping
    # below keeps the form of the original's variable-depth version, which
    # gives identical numbers.)
    temps_iface = jnp.concatenate([
        temperature[..., :1],
        0.5 * (temperature[..., :-1] + temperature[..., 1:]),
        temperature[..., -1:],
    ],
                                  axis=-1)
    last_valid_temp = _gather(temperature, (n_valid - 1)[..., None])
    iface_position = jnp.arange(ntau + 1)
    temps_iface = jnp.where(iface_position == n_valid[..., None],
                            last_valid_temp[..., None], temps_iface)

    b0 = planck_nu(nu, temps_iface)  # (..., ntau+1)
    dtau_safe = jnp.where(dtau_slope > 0, dtau_slope, 1.0)
    # (..., ntau)
    b1 = jnp.where(dtau_slope > 0, (b0[..., 1:] - b0[..., :-1]) / dtau_safe,
                   0.0)

    # The top boundary is at index 0, with empty space above it: no
    # downward diffuse light. (The C code added (1 - exp(-dtau_0 / mu_1))
    # pi B(T_top), an isothermal slab above the grid with the top layer's
    # own optical depth, counted twice: a thick scattering top then made
    # the planet a blackbody cavity, F = pi B for any albedo. Without
    # scattering this boundary term has no effect on the emergent light.)
    b_top = jnp.zeros(batch_shape, dtype)

    taucs = jnp.concatenate(
        [jnp.zeros(batch_shape + (1,), dtype),
         jnp.cumsum(dtau, axis=-1)], axis=-1)

    # Shared position-based row overrides for both the longwave and
    # shortwave tridiagonal systems: the row at `boundary_pos` becomes the
    # bottom boundary, and any row past it is inert (none here, since every
    # layer takes part).
    m = 2 * ntau
    position = jnp.arange(m)
    boundary_pos = 2 * n_valid - 1  # (*batch,)
    is_boundary = position == boundary_pos[..., None]
    is_filler = position > boundary_pos[..., None]
    last_valid_idx = (n_valid - 1)[..., None]

    # ---------------- longwave (thermal) ----------------
    y1_lw = 2.0 - w0 * (1.0 + g0)
    y2_lw = w0 * (1.0 - g0)
    lambdas_lw, gamma_lw, temp_e_lw, exptrm_p_lw, exptrm_n_lw = _layer_optics(
        dtau, y1_lw, y2_lw)

    e1_lw = exptrm_p_lw + gamma_lw * temp_e_lw
    e2_lw = exptrm_p_lw - gamma_lw * temp_e_lw
    e3_lw = gamma_lw * exptrm_p_lw + temp_e_lw
    e4_lw = gamma_lw * exptrm_p_lw - temp_e_lw

    temp_gamma = 1.0 / (y1_lw + y2_lw)
    # The bottom layer's gradient b1 = Delta B / dtau diverges as that
    # layer thins; damped as in _bottom_seed ((1 - exp(-dtau))^2: unchanged
    # for an optically thick bottom layer), or a thin scattering bottom
    # layer brings back the blow-up _bottom_seed removes.
    bottom_damping = jnp.expm1(-dtau[..., -1])**2
    b1_cp = b1.at[..., -1].multiply(bottom_damping)
    cp = (b0[..., :-1] + b1_cp * temp_gamma) * 2.0 * jnp.pi * MU_1_LONGWAVE
    cm = (b0[..., :-1] - b1_cp * temp_gamma) * 2.0 * jnp.pi * MU_1_LONGWAVE
    # C+- at the layer's bottom add b1_cp times the layer's dtau, i.e. its
    # Delta B (damped the same at the bottom layer); b1_cp times the clipped
    # dtau would fall short for an opaque layer. The bottom boundary row
    # below adds what the damping leaves out of the bottom layer's.
    delta_b = (b0[..., 1:] - b0[..., :-1]).at[..., -1].multiply(bottom_damping)
    cpb = cp + delta_b * 2.0 * jnp.pi * MU_1_LONGWAVE
    cmb = cm + delta_b * 2.0 * jnp.pi * MU_1_LONGWAVE

    # The top boundary is at index 0; interior rows are interleaved odd
    # (2j+1) / even (2(j+1)), see _tridiag_rows.
    A = _tridiag_rows(0.0, (e1_lw[..., :-1] + e3_lw[..., :-1]) *
                      (gamma_lw[..., 1:] - 1.0),
                      2.0 * (1.0 - gamma_lw[..., :-1]**2), batch_shape, m)
    B = _tridiag_rows(
        gamma_lw[..., 0] + 1.0,
        (e2_lw[..., :-1] + e4_lw[..., :-1]) * (gamma_lw[..., 1:] - 1.0),
        (e1_lw[..., :-1] - e3_lw[..., :-1]) * (gamma_lw[..., 1:] + 1.0),
        batch_shape, m)
    D = _tridiag_rows(
        gamma_lw[..., 0] - 1.0, 2.0 * (1.0 - gamma_lw[..., 1:]**2),
        (e1_lw[..., :-1] + e3_lw[..., :-1]) * (gamma_lw[..., 1:] - 1.0),
        batch_shape, m)
    E = _tridiag_rows(
        b_top - cm[..., 0],
        (gamma_lw[..., 1:] - 1.0) * (cp[..., 1:] - cpb[..., :-1]) +
        (1.0 - gamma_lw[..., 1:]) * (cmb[..., :-1] - cm[..., 1:]),
        e3_lw[..., :-1] * (cp[..., 1:] - cpb[..., :-1]) + e1_lw[..., :-1] *
        (cmb[..., :-1] - cm[..., 1:]), batch_shape, m)

    e1_lw_bottom = _gather(e1_lw, last_valid_idx)
    e2_lw_bottom = _gather(e2_lw, last_valid_idx)
    A, B, D, E = _apply_boundary_overrides(A, B, D, E, e1_lw_bottom,
                                           e2_lw_bottom, is_boundary, is_filler)
    # The lower boundary emits what _bottom_seed does: the diffusion field of
    # B at the bottom interface, F+ = pi (B_bottom + b1_cp / (y1 + y2)). The
    # row is F+ - C+(bottom), and C+ at the bottom adds only the damped
    # Delta B to B of the layer's top, so the row carries the rest: 0 for a
    # thick bottom layer, the whole Delta B for a thin one. With 0 here a thin
    # bottom layer's fluxes would see B of its top, and the light scattered
    # above it would be 16 to 66 % too dim in the black-layer test columns of
    # tests/test_bottom_layer_slope.py.
    delta_b_rest = (b0[..., -1] - b0[..., -2]) - delta_b[..., -1]
    E = jnp.where(is_boundary,
                  (delta_b_rest * 2.0 * jnp.pi * MU_1_LONGWAVE)[..., None], E)

    sw_extra, Y2 = None, None
    if reflected:
        A2, B2, D2, E2, sw_extra = _shortwave_system(dtau,
                                                     w0,
                                                     g0,
                                                     taucs,
                                                     nu,
                                                     phase,
                                                     incident_frac,
                                                     stellar_temperature,
                                                     r_star,
                                                     orb_sep,
                                                     batch_shape,
                                                     ntau,
                                                     m,
                                                     last_valid_idx,
                                                     is_boundary,
                                                     is_filler,
                                                     mu_0=mu_0)
        # The two systems are independent: one solve of both, stacked on a
        # new leading axis.
        Ys = _thomas_solve(*(
            jnp.stack([x, y]) for x, y in ((A, A2), (B, B2), (D, D2), (E, E2))))
        Y, Y2 = Ys[0], Ys[1]
    else:
        Y = _thomas_solve(A, B, D, E)
    source_y1 = Y[..., 0::2]
    source_y2 = Y[..., 1::2]

    # (source_j/source_k/sigma_1/sigma_2 from two_stream.h feed only
    # INTENSITY_DOWN there, which itself feeds nothing the C code returns --
    # dropped here along with the rest of that dead computation.)
    source_g = (source_y1 + source_y2) * (1.0 / MU_1_LONGWAVE - lambdas_lw)
    source_h = (source_y1 - source_y2) * gamma_lw * (1.0 / MU_1_LONGWAVE +
                                                     lambdas_lw)
    source_temp = temp_gamma - MU_1_LONGWAVE
    # The bottom layer's sources: the scattered light (alpha_1's slope term,
    # and the w0 part of alpha_2) comes from the fluxes, which were solved
    # with the damped slope b1_cp; the layer's own emission (the 1 - w0
    # part) has its real slope b1. With b1 in both, a thin scattering bottom
    # layer added light that should vanish with it (4.6e-2 at dtau 1e-8,
    # w0 0.9, g 0.9); with b1_cp in both, w0 -> 0 missed
    # thermal_pure_absorption by up to 3.7e-3. b1 + w0 (b1_cp - b1) is
    # w0 b1_cp + (1 - w0) b1, and exactly b1 where b1_cp = b1.
    alpha_1 = 2.0 * jnp.pi * (b0[..., :-1] + b1_cp * source_temp)
    alpha_2 = 2.0 * jnp.pi * (b1 + w0 * (b1_cp - b1))

    # Seed the recursion at the bottom boundary (gathered at n_valid - 1,
    # which with every layer taking part is the last layer).
    #
    # Only intensity_up[..., 0] is ever used (thermal_intensity below), so
    # this scan (reverse, over z=ntau-1..0) only needs its final carry, not
    # the full per-z stack -- the last step processed is z=0.
    mu = 1.0  # single-angle (Hemispheric Mean) quadrature, weight 0.5
    b1_bottom = _gather(b1, last_valid_idx)
    b0_bottom = _gather(b0, n_valid[..., None])
    seed = _bottom_seed(b0_bottom, b1_bottom, _gather(dtau, last_valid_idx), mu)

    # Every layer's factor and source term at once (vectorized); the
    # sequential recursion up the column is then just up = up * e + S (the
    # terms are summed in a different order than the per-step form: ~1e-15
    # relative).
    e_mu = jnp.exp(-dtau / mu)
    absorbed, linear = _thin_layer_terms(dtau / mu)
    source = (_growing_term(source_g, lambdas_lw, dtau, exptrm_p_lw, e_mu, mu) +
              source_h / (lambdas_lw * mu + 1.0) * (1.0 - exptrm_n_lw * e_mu) +
              alpha_1 * absorbed + alpha_2 * mu * linear)

    def intensity_step(up_next, xs):
        e_z, s_z = xs
        return up_next * e_z + s_z, None

    xs = (jnp.moveaxis(e_mu, -1, 0), jnp.moveaxis(source, -1, 0))
    intensity_up_0, _ = jax.lax.scan(intensity_step, seed, xs, reverse=True)

    # gweight=0.5, single gauss angle
    hemispheric_source_fnc_top = intensity_up_0 * 0.5
    thermal_intensity = jnp.abs(hemispheric_source_fnc_top) / jnp.pi

    if not reflected:
        return thermal_intensity, jnp.zeros_like(thermal_intensity)
    e3_sw, e4_sw, cp_sw = sw_extra
    y2_0 = Y2[..., 0::2]
    y2_1 = Y2[..., 1::2]

    # The upward flux at the top of layer 0 (tau = 0; Toon et al. 1989):
    # Y1 (Gamma + e) + Y2 (e - Gamma) + C+(0) = Y1 e3 - Y2 e4 + C+(0). (The
    # C code's expression was the flux at the layer's bottom, with a stale
    # exponential: a whole-column cloud reflected nothing, and a plane
    # albedo could exceed 1.)
    flux_up = (y2_0[..., :1] * e3_sw[..., :1] - y2_1[..., :1] * e4_sw[..., :1] +
               cp_sw[..., :1])

    # The C code takes abs() here, which hid sign errors (a negative
    # incident_frac gave the same light as a positive one). With
    # incident_frac >= 0 the upward flux is >= 0 (identical bit for bit on
    # the tutorial cloudy runs at 7 phases); the clip only keeps rounding
    # noise from going negative.
    # The shortwave sources carry pi x the incident flux (prefac multiplies
    # flux_surface_quad, itself the incident flux pi B* (R*/a)^2, by another
    # pi: Toon et al.'s pi F_s already is the incident flux), so flux_up is
    # pi x the upward flux. The emergent intensity of a Lambert reflector is
    # the upward flux / pi: flux_up / pi^2. (The C code divides by 4 pi,
    # pi / 4 of that: a conservative deck lit at normal incidence then had
    # Ag = 0.78 instead of a Lambert disc's 1.)
    reflected_intensity = jnp.maximum(flux_up[..., 0], 0.0) / jnp.pi**2

    return thermal_intensity, reflected_intensity
