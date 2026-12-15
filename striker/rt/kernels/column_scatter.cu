// Thermal emission and reflected starlight of the visible columns with clouds that scatter, summed over the disc
// (driven by scatter_cuda.py). Kernels: scatter_partial (scatter_partial_shifted with Doppler shifts), then
// column_emission.cu's column_reduce; scatter_layers solves columns given layer by layer (for the tests).
//
// The equations are two_stream.two_stream's (Toon et al. 1989, hemispheric mean, with its clips, its bottom
// boundary and its source-function intensity at mu = 1). The arithmetic is another: one sweep up the column that
// adds positive terms only (but for the sign of a layer's Delta B), so float32 keeps its digits where the
// tridiagonal solve loses them. docs/method_emission.rst derives it. In short:
//   - a layer is its reflection R, transmission T and absorption A = 1 - R - T, from t = exp(-lambda dtau);
//   - the co-albedo c = 1 - w0 is an input beside w0, each with its own digits;
//   - the interface relation F+ = rho F- + sigma and the intensity seen from above, I = U F- + V, are carried up
//     together: five numbers per wavelength for the thermal light, three for the starlight.
// A layer that does not scatter takes column_emission.cu's terms. No floating-point atomics, so results repeat
// bit for bit. The device helpers repeat column_emission.cu's: a kernel file is compiled alone.

constexpr int kWave = 16;  // wavelengths per block
constexpr int kChunk = 4;  // of them a lane walks at once (divides kWave): see scatter_block
constexpr int kWarp = 32;
constexpr float kDtauMin = 1.0e-8f;            // two_stream.DTAU_MIN
constexpr float kDtauMax = 30.0f;              // two_stream.DTAU_MAX: a layer that does not scatter
constexpr float kDtauMaxScattering = 1.0e6f;   // two_stream.DTAU_MAX_SCATTERING
constexpr float kDtauSlopeMax = 1.0e30f;       // two_stream.DTAU_SLOPE_MAX
constexpr float kCoAlbedoMin = 1.0e-6f;        // 1 - two_stream.W0_MAX
constexpr float kWhite = 0.3f;        // below this lambda the weights are formed to relative accuracy
constexpr float kPi = 3.14159265358979324f;
constexpr float kTwoPi = 6.28318530717958648f;
constexpr float kSqrt3Half = 0.86602540378f;   // two_stream's literals of the starlight's quadrature
constexpr float kSqrt3 = 1.73205f;
// A star lower than this cosine counts as set: 1 / mu_0 overflows float32 below 3e-39, and the column reflects
// under mu_0 of the beam.
constexpr float kMuMin = 1.0e-30f;
constexpr long long kQuietNan = 0x7ff8000000000000LL;  // float64 bits
constexpr int kDeltaEddington = 1;  // flags: apply the delta-Eddington scaling
constexpr int kByExtinction = 2;    // flags: weight each cloud's g by its extinction, not its scattering
constexpr int kStarlight = 4;       // flags: also the reflected starlight

// expm1(y) for |y| < 1 from its Taylor series to y^11: truncation under 4e-9 relative.
__device__ __forceinline__ float expm1_series(float y) {
  float p = 1.0f / 39916800.0f;
  p = fmaf(p, y, 1.0f / 3628800.0f);
  p = fmaf(p, y, 1.0f / 362880.0f);
  p = fmaf(p, y, 1.0f / 40320.0f);
  p = fmaf(p, y, 1.0f / 5040.0f);
  p = fmaf(p, y, 1.0f / 720.0f);
  p = fmaf(p, y, 1.0f / 120.0f);
  p = fmaf(p, y, 1.0f / 24.0f);
  p = fmaf(p, y, 1.0f / 6.0f);
  p = fmaf(p, y, 0.5f);
  p = fmaf(p, y, 1.0f);
  return p * y;
}

// (1 - (1 + d) e^-d) / d for 0 <= d < 1, from its series to d^12: truncation under 1e-9 relative.
__device__ __forceinline__ float linear_series(float d) {
  float p = -1.0f / 518918400.0f;
  p = fmaf(p, d, 1.0f / 43545600.0f);
  p = fmaf(p, d, -1.0f / 3991680.0f);
  p = fmaf(p, d, 1.0f / 403200.0f);
  p = fmaf(p, d, -1.0f / 45360.0f);
  p = fmaf(p, d, 1.0f / 5760.0f);
  p = fmaf(p, d, -1.0f / 840.0f);
  p = fmaf(p, d, 1.0f / 144.0f);
  p = fmaf(p, d, -1.0f / 30.0f);
  p = fmaf(p, d, 1.0f / 8.0f);
  p = fmaf(p, d, -1.0f / 3.0f);
  p = fmaf(p, d, 0.5f);
  return p * d;
}

// 1 / y for normal |y| < 2^126: the hardware's approximation and one Newton step, within 1 ulp.
__device__ __forceinline__ float recip(float y) {
  const float r = __fdividef(1.0f, y);
  return fmaf(r, fmaf(-y, r, 1.0f), r);
}

// x clipped to [lo, hi]; keeps a NaN, as jnp.clip does (fmaxf and fminf would return the bound).
__device__ __forceinline__ float clip(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

// (1 + e^-x) - 2 (1 - e^-x) / x for 0 <= x < 1, from its series sum_{n>=2} (-1)^n (n - 1) x^n / (n + 1)! to
// n = 13: truncation under 1e-10 relative. (Written out, it cancels.)
__device__ __forceinline__ float psi_series(float x) {
  float p = -1.0f / 7264857600.0f;
  p = fmaf(p, x, 1.0f / 566092800.0f);
  p = fmaf(p, x, -1.0f / 47900160.0f);
  p = fmaf(p, x, 1.0f / 4435200.0f);
  p = fmaf(p, x, -1.0f / 453600.0f);
  p = fmaf(p, x, 1.0f / 51840.0f);
  p = fmaf(p, x, -1.0f / 6720.0f);
  p = fmaf(p, x, 1.0f / 1008.0f);
  p = fmaf(p, x, -1.0f / 180.0f);
  p = fmaf(p, x, 1.0f / 40.0f);
  p = fmaf(p, x, -1.0f / 12.0f);
  p = fmaf(p, x, 1.0f / 6.0f);
  return p * x * x;
}

// (1 - e^-x, e^-x) for x >= 0: the first from its series below x = 1, where it would cancel.
__device__ __forceinline__ float2 decay(float x) {
  if (x < 1.0f) {
    const float gone = -expm1_series(-x);
    return make_float2(gone, 1.0f - gone);
  }
  const float e = expf(-x);
  return make_float2(1.0f - e, e);
}

// (1 - e^-x) / x for x >= 0.
__device__ __forceinline__ float phi(float x) {
  return x < 1.0e-3f ? 1.0f - 0.5f * x * (1.0f - x * (1.0f / 3.0f)) : decay(x).x * recip(x);
}

// (1 - e^-d, 1 - (1 + d) e^-d, e^-d) for d >= 0, the first two from their series below d = 1.
__device__ __forceinline__ float3 thin_terms(float d) {
  if (d < 1.0f) {
    const float absorbed = -expm1_series(-d);
    return make_float3(absorbed, linear_series(d) * d, 1.0f - absorbed);
  }
  const float e = expf(-d);
  return make_float3(1.0f - e, (1.0f - e) - d * e, e);
}

// A layer after two_stream's caps and its delta-Eddington scaling.
struct Layer {
  float dtau;        // clipped for the exponentials: at kDtauMax, or kDtauMaxScattering if it scatters
  float dtau_slope;  // the slope Delta B / dtau takes the layer's own dtau
  float w0;          // single-scattering albedo, 0 exactly for a layer that does not scatter
  float co;          // 1 - w0, with its own digits
  float g;           // asymmetry
};

// dtau, w0, co = 1 - w0 and g as scattering_solve forms them. w0 is capped at 1 - kCoAlbedoMin, the scaling takes
// the forward peak g^2 out, and a layer with w0 = 0 stays exactly so (its clip is kDtauMax, not the scattering
// one). 1 - g^2 is (1 - g)(1 + g), which keeps its digits at g -> 1.
__device__ __forceinline__ Layer scale_layer(float dtau, float w0, float co, float g, int flags) {
  Layer ly;
  const bool scatters = !(w0 <= 0.0f);  // a NaN w0 scatters, and so reaches the result
  ly.co = scatters ? clip(co, kCoAlbedoMin, 1.0f) : 1.0f;
  ly.w0 = scatters ? clip(w0, 0.0f, 1.0f - kCoAlbedoMin) : 0.0f;
  ly.g = clip(g, -1.0f, 1.0f);
  if ((flags & kDeltaEddington) && ly.g > 0.0f) {
    const float peak = ly.g * ly.g;
    const float co_peak = (1.0f - ly.g) * (1.0f + ly.g);
    const float keep = co_peak + ly.co * peak;  // 1 - w0 g^2
    if (scatters) {
      const float inv_keep = recip(keep);
      dtau *= keep;
      ly.co *= inv_keep;
      ly.w0 = ly.w0 * co_peak * inv_keep;
    }
    ly.g *= recip(1.0f + ly.g);
  }
  ly.dtau = clip(dtau, kDtauMin, scatters ? kDtauMaxScattering : kDtauMax);
  ly.dtau_slope = clip(dtau, kDtauMin, kDtauSlopeMax);
  return ly;
}

// A layer's reflection, transmission and absorption for diffuse light from either side, from its eigenvalue lam,
// Gamma and 1 - Gamma: A = 1 - R - T = (1 - Gamma)(1 - t) / (1 + Gamma t), t = exp(-lam dtau).
struct Slab {
  float refl, tran, absorb;
  float t, co_t;     // exp(-lam dtau) and 1 - it
  float den_m;       // 1 - Gamma t
};

__device__ __forceinline__ Slab slab(float lam, float gamma, float co_gamma, float dtau) {
  Slab s;
  const float2 gone = decay(lam * dtau);
  s.t = gone.y;
  s.co_t = gone.x;
  s.den_m = co_gamma + gamma * s.co_t;
  const float den_p = 1.0f + gamma * s.t;
  const float inv_p = recip(den_p);
  const float inv = recip(s.den_m) * inv_p;
  s.refl = gamma * s.co_t * (1.0f + s.t) * inv;
  s.tran = s.t * co_gamma * (1.0f + gamma) * inv;
  s.absorb = co_gamma * s.co_t * inv_p;
  return s;
}

// The weights of a layer's integral of F(tau) exp(-tau), tau from 0 at its top to dtau, for F = f + C with
// f = a exp(lam tau) + b exp(-lam tau) and C linear in tau:
//   int F exp(-tau) = F(0) top + F(dtau) bot + C(0) m_top + C(dtau) m_bot.
// top and bot integrate the hyperbolic interpolants sinh(lam (dtau - tau)) / sinh(lam dtau) and
// sinh(lam tau) / sinh(lam dtau); m_top and m_bot those of the linear interpolants less them (~lam^2). All are
// >= 0 and none is singular at lam = 1. Three forms: a series in dtau / 2 for a thin layer, closed forms with
// 1 / (1 - lam^2) for a small lam, and (1 - e^-x) / x forms otherwise.
struct Weights {
  float top, bot, m_top, m_bot;
};

// t = exp(-lam dtau), co_t = 1 - t and thin = thin_terms(dtau) come from the caller, which has them.
__device__ __forceinline__ Weights layer_weights(float lam, float dtau, float t, float co_t, const float3& thin) {
  Weights w;
  const float x = lam * dtau;
  const float h = 0.5f * dtau;
  const float lam2 = lam * lam;
  // int exp(-lam tau) exp(-tau) = (1 - t e^-dtau) / (lam + 1), as a sum
  const float e_decay = (co_t + t * thin.x) * recip(lam + 1.0f);
  // int exp(-lam (dtau - tau)) exp(-tau)
  const float e_grow = (lam < 1.0f ? t : thin.z) * dtau * phi(fabsf(lam - 1.0f) * dtau);
  const float inv_sum = recip(1.0f + t);
  const float even = (e_grow + e_decay) * inv_sum;  // top + bot
  float m_sum;
  if (h < 0.5f && lam * h < 0.2f) {
    // To h^6 relative: the closed forms cancel in a thin layer.
    const float h2 = h * h;
    const float scale = 2.0f * sqrtf(thin.z);  // 2 exp(-h)
    const float odd = -scale * h2 * (1.0f / 3.0f - h2 * ((2.0f * lam2 - 3.0f) / 90.0f -
                                                           h2 * (16.0f * lam2 * lam2 - 12.0f * lam2 + 9.0f) / 7560.0f));
    const float g_sum = scale * h2 * h * (1.0f / 3.0f + h2 * ((1.0f - 4.0f * lam2) / 30.0f + h2 * (
        (3.0f - 32.0f * lam2 + 136.0f * lam2 * lam2) / 2520.0f + h2 / 45360.0f)));
    const float g_dif = -scale * h2 * h2 * (1.0f / 45.0f + h2 * (1.0f / 630.0f - 2.0f * lam2 / 945.0f + h2 / 22680.0f));
    w.bot = 0.5f * (even + odd);
    m_sum = lam2 * g_sum;
    w.m_bot = 0.5f * (m_sum + lam2 * g_dif);
  } else {
    const float inv_den = co_t > 0.0f ? recip(co_t) * inv_sum : 1.0f;  // 1 / (1 - t^2)
    const float den = co_t > 0.0f ? co_t * (1.0f + t) : 1.0f;
    const float ramp = thin.y * recip(dtau);  // int (tau / dtau) exp(-tau)
    if (lam < kWhite) {
      const float inv_safe = recip(1.0f - lam2);
      const float a = thin.z;
      w.bot = dtau >= 1.0f ? (2.0f * lam * t - a * den - lam * a * (1.0f + t * t)) * inv_safe * inv_den
                           : (e_grow - t * e_decay) * inv_den;
      const float tau_lam = dtau * phi(x) * inv_sum;  // tanh(lam h) / lam
      m_sum = lam2 * (tau_lam * (1.0f + a) - thin.x) * inv_safe;
      if (x < 1.0f) {
        const float y = lam * h;
        const float y2 = y * y;
        const float kappa = y < 0.2f
            ? h * h * (1.0f / 3.0f - y2 * (1.0f / 45.0f - y2 * (2.0f / 945.0f - y2 / 4725.0f)))
            : (y * (1.0f + t) * recip(co_t > 0.0f ? co_t : 1.0f) - 1.0f) * recip(lam2 > 0.0f ? lam2 : 1.0f);
        const float g_dif = ((1.0f + a) - thin.x * recip(h) * (1.0f + kappa)) * inv_safe;
        w.m_bot = 0.5f * (m_sum + lam2 * g_dif);
      } else {
        w.m_bot = ramp - w.bot;
      }
    } else {
      w.bot = (e_grow - t * e_decay) * inv_den;
      m_sum = thin.x - even;
      w.m_bot = ramp - w.bot;
    }
  }
  w.top = even - w.bot;
  w.m_top = m_sum - w.m_bot;
  return w;
}

// One wavelength's state on the way up a column. Thermal light: above the interface reached, the upward flux is
// F+ = rho F- + sigma and the intensity seen from the top is I = big_u F- + big_v. Starlight: the same relation,
// per unit of the direct beam at the interface.
struct Sweep {
  float rho, co_rho, sigma, big_u, big_v;
  float star_rho, star_co_rho, star_sigma;
};

// The state at the bottom boundary, from the bottom interface's Planck function b_bottom, the bottom layer and
// its Delta B: F+ = pi (B + the damped slope / (y1 + y2)), and two_stream._bottom_seed for the intensity. No
// starlight comes up through the boundary.
__device__ __forceinline__ Sweep seed(float b_bottom, float delta_b, const Layer& ly, float damping) {
  Sweep s;
  const float b1 = delta_b / ly.dtau_slope;
  const float half_sum = 1.0f - ly.g + ly.co * ly.g;  // (y1 + y2) / 2 = 1 - w0 g
  s.rho = 0.0f;
  s.co_rho = 1.0f;
  s.sigma = kPi * (b_bottom + b1 * damping / (2.0f * half_sum));
  s.big_u = 0.0f;
  s.big_v = kTwoPi * ((ly.dtau <= kDtauMin ? 0.0f : b1) * damping + b_bottom);
  s.star_rho = 0.0f;
  s.star_co_rho = 1.0f;
  s.star_sigma = 0.0f;
  return s;
}

// A layer that does not scatter (lam = 2, Gamma = 0, R = 0, T = t = exp(-2 dtau)): e = exp(-dtau), 1 - e,
// (1 - (1 + dtau) e) / dtau_slope as column_emission.cu forms them, t, 1 - t, and with fluxes the s+ and s- of its
// thermal sources (see thermal_layer).
struct Clear {
  float e, absorbed, linear_d, t, co_t, s_plus, s_minus;
};

__device__ __forceinline__ Clear clear_terms(float d, float d_slope, bool fluxes) {
  Clear c;
  const float inv_slope = recip(d_slope);
  if (d < 1.0f) {
    c.absorbed = -expm1_series(-d);
    c.e = 1.0f - c.absorbed;
    c.linear_d = linear_series(d);
  } else {
    c.e = expf(-d);
    c.absorbed = 1.0f - c.e;
    c.linear_d = (c.absorbed - d * c.e) * inv_slope;
  }
  c.t = c.e * c.e;
  c.co_t = c.absorbed * (1.0f + c.e);
  c.s_plus = c.s_minus = 0.0f;
  if (fluxes) {
    if (d < 0.5f) {
      const float psi = psi_series(2.0f * d);
      c.s_plus = 0.5f * (c.co_t - psi);
      c.s_minus = 0.5f * (c.co_t + psi);
    } else {
      const float q = 0.5f * c.co_t * inv_slope;
      c.s_plus = q - c.t;
      c.s_minus = (c.co_t + c.t) - q;
    }
  }
  return c;
}

// Adds a layer to the thermal state. b_top, b_bottom: the Planck function at its top and its bottom. damping:
// the factor on the slope of the fluxes' Planck ramp, 1 but in the bottom layer (two_stream's b1_cp), and
// co_damping = 1 - damping. The layer's thermal sources, what leaves its top (+) and its bottom (-), are
//   S+- = pi (B_top A + damping Delta B s+-) = pi (B_top (s-+ + co_damping s+-) + B_bottom damping s+-),
// positive terms only, since s+ + s- = A.
// size-limit-ok: one layer's step, in the order of the derivation.
__device__ __forceinline__ void thermal_layer(Sweep& s, const Layer& ly, float b_top, float b_bottom, float damping,
                                              float co_damping) {
  const float d = ly.dtau;
  const float delta_b = b_bottom - b_top;
  const float ramp_b = delta_b * damping;
  if (ly.w0 == 0.0f) {
    const Clear c = clear_terms(d, ly.dtau_slope, true);
    const float down_0 = kPi * (b_top * (c.s_plus + co_damping * c.s_minus) + b_bottom * damping * c.s_minus);
    const float upb_0 = s.rho * down_0 + s.sigma;
    s.big_v = fmaf(c.e, s.big_u * down_0 + s.big_v, kTwoPi * (b_top * c.absorbed + delta_b * c.linear_d));
    s.big_u = c.e * s.big_u * c.t;
    s.co_rho = c.co_t + c.t * (s.co_rho + s.rho * c.co_t);
    s.sigma = kPi * (b_top * (c.s_minus + co_damping * c.s_plus) + b_bottom * damping * c.s_plus) + c.t * upb_0;
    s.rho = s.rho * c.t * c.t;
    return;
  }
  const float half_sum = 1.0f - ly.g + ly.co * ly.g;
  const float lam = 2.0f * sqrtf(ly.co * half_sum);
  const float y1 = 1.0f - ly.g + ly.co * (1.0f + ly.g);
  const float inv_y = recip(y1 + lam);
  const float gamma = ly.w0 * (1.0f - ly.g) * inv_y;
  const float co_gamma = (2.0f * ly.co + lam) * inv_y;
  const Slab sl = slab(lam, gamma, co_gamma, d);
  const float x = lam * d;
  float s_plus, s_minus;
  if (x < 1.0f) {  // (then dtau is not clipped: the slope's dtau is the layer's)
    const float asym = co_gamma * psi_series(x) * recip(sl.den_m);
    s_plus = 0.5f * (sl.absorb - asym);
    s_minus = 0.5f * (sl.absorb + asym);
  } else {
    const float q = co_gamma * sl.co_t * recip(lam * ly.dtau_slope * sl.den_m);
    s_plus = q - sl.tran;
    s_minus = (sl.absorb + sl.tran) - q;
  }
  const float flux_plus = kPi * (b_top * (s_minus + co_damping * s_plus) + b_bottom * damping * s_plus);
  const float flux_minus = kPi * (b_top * (s_plus + co_damping * s_minus) + b_bottom * damping * s_minus);
  // The layer's own part of int S exp(-tau): the emission 2 pi c B with the real slope, and what the Planck ramp
  // adds to the scattered fluxes between the layer's boundaries.
  const float3 thin = thin_terms(d);
  const Weights w = layer_weights(lam, d, sl.t, sl.co_t, thin);
  const float inv_slope = recip(ly.dtau_slope);
  const float ramp = thin.y * recip(d);
  const float m_sum = w.m_top + w.m_bot;
  const float emission = kTwoPi * ly.co * (b_top * (thin.x - ramp) + (b_top + delta_b * d * inv_slope) * ramp);
  const float ramp_part = ly.dtau_slope == d ? ramp_b * w.m_bot : ramp_b * (thin.y * inv_slope - w.bot);
  const float scattered = kTwoPi * ly.w0 * (b_top * m_sum + ramp_part);
  const float slope_part = kTwoPi * ly.w0 * ly.g * ramp_b * (0.5f * recip(half_sum) * inv_slope) * m_sum;
  const float up_w = ly.w0 * (1.0f + ly.g);
  const float down_w = ly.w0 * (1.0f - ly.g);
  // With x = F-(top): F-(bottom) = down_x x + down_0, F+(bottom) = upb_x x + upb_0, F+(top) = rho_n x + sigma_n.
  const float inv = recip((sl.absorb + sl.tran) + sl.refl * s.co_rho);  // 1 / (1 - R rho)
  const float down_x = sl.tran * inv;
  const float down_0 = (sl.refl * s.sigma + flux_minus) * inv;
  const float upb_x = s.rho * down_x;
  const float upb_0 = s.rho * down_0 + s.sigma;
  const float rho_n = sl.refl + sl.tran * upb_x;
  const float sigma_n = flux_plus + sl.tran * upb_0;
  const float u = up_w * (rho_n * w.top + upb_x * w.bot) + down_w * (w.top + down_x * w.bot);
  const float v = up_w * (sigma_n * w.top + upb_0 * w.bot) + down_w * down_0 * w.bot +
                  (emission + scattered + slope_part);
  s.big_v = fmaf(thin.z, s.big_u * down_0 + s.big_v, v);
  s.big_u = u + thin.z * s.big_u * down_x;
  s.co_rho = sl.absorb + sl.tran * (s.co_rho + s.rho * sl.absorb) * inv;
  s.rho = rho_n;
  s.sigma = sigma_n;
}

// Adds a layer to the starlight's state; mu_0 > kMuMin is the cosine of the star's zenith angle. A layer's sources of
// the direct beam are integrals of the beam with the slab's positive Green's functions, so they are not singular
// at lam mu_0 = 1:
//   S+ = w0 [y3 int E(dtau - s) b(s) + y4 2 Gamma int sinh(lam (dtau - s)) b(s)] / E(dtau)
//   S- = w0 [y3 2 Gamma int sinh(lam s) b(s) + y4 int E(s) b(s)] / E(dtau)
// with E(u) = exp(lam u) - Gamma^2 exp(-lam u) and b(s) = exp(-s / mu_0), per unit of the beam at the layer's top.
__device__ __forceinline__ void star_layer(Sweep& s, const Layer& ly, float mu_0) {
  const float d = ly.dtau;
  const float alpha = 1.0f / mu_0;
  // The beam's depth through the layer; capped, so that a grazing star gives 0 and not inf x 0.
  const float beam_depth = fminf(alpha * d, kDtauSlopeMax);
  if (ly.w0 == 0.0f) {
    if (s.star_sigma == 0.0f && s.star_rho == 0.0f) return;  // below every cloud
    const float2 gone = decay(2.0f * kSqrt3Half * d);
    const float t = gone.y, co_t = gone.x;
    s.star_sigma = t * s.star_sigma * expf(-beam_depth);
    s.star_co_rho = co_t + t * (s.star_co_rho + s.star_rho * co_t);
    s.star_rho = s.star_rho * t * t;
    return;
  }
  const float half_sum = 1.0f - ly.g + ly.co * ly.g;
  const float lam = 2.0f * kSqrt3Half * sqrtf(ly.co * half_sum);
  const float y1 = kSqrt3Half * (1.0f - ly.g + ly.co * (1.0f + ly.g));
  const float inv_y = recip(y1 + lam);
  const float gamma = kSqrt3Half * ly.w0 * (1.0f - ly.g) * inv_y;
  const float co_gamma = (2.0f * kSqrt3Half * ly.co + lam) * inv_y;
  const Slab sl = slab(lam, gamma, co_gamma, d);
  const float y3 = 0.5f * (1.0f - kSqrt3 * mu_0 * ly.g);
  const float y4 = 1.0f - y3;
  const float3 thin = thin_terms(beam_depth);
  const float beam = thin.z;  // the direct beam through the layer
  const float i_decay = (sl.co_t + sl.t * thin.x) / (alpha + lam);  // (1 - t beam) / (alpha + lam), as a sum
  const float i_grow = (alpha < lam ? beam : sl.t) * d * phi(fabsf(lam - alpha) * d);
  // (lam mu_0 times the beam's depth is lam dtau: the slab's t.)
  const Weights w = layer_weights(lam * mu_0, beam_depth, sl.t, sl.co_t, thin);
  const float w_top = w.top * mu_0, w_bot = w.bot * mu_0;
  const float co_t2 = sl.co_t * (1.0f + sl.t);        // 1 - t^2
  const float co_gamma2 = co_gamma * (1.0f + gamma);  // 1 - Gamma^2
  const float gamma2 = gamma * gamma;
  const float den = co_gamma2 + gamma2 * co_t2;       // 1 - Gamma^2 t^2
  const float w0_den = ly.w0 * recip(den);
  const float s_plus = w0_den * (y3 * (co_gamma2 * i_decay + gamma2 * co_t2 * w_top) + y4 * gamma * co_t2 * w_top);
  const float s_minus = w0_den * (y3 * gamma * co_t2 * w_bot + y4 * (co_gamma2 * i_grow + gamma2 * co_t2 * w_bot));
  const float inv = recip((sl.absorb + sl.tran) + sl.refl * s.star_co_rho);
  s.star_sigma = s_plus + sl.tran * (s.star_sigma * beam + s.star_rho * s_minus) * inv;
  const float rho_n = sl.refl + sl.tran * sl.tran * s.star_rho * inv;
  s.star_co_rho = sl.absorb + sl.tran * (s.star_co_rho + s.star_rho * sl.absorb) * inv;
  s.star_rho = rho_n;
}

// Per-call values of every (layer, column), laid out [layer, column] (column_emission.cu's, without its gray).
struct Layers {
  const int4* corner;   // tile offsets of the cell's four table rows; with Doppler shifts, of its first pixel
  const float4* cell;   // (w_temp, w_pres, log10 kappa shift, path length [m])
  const float2* iface;  // [ntau + 1, column] interface (T [K], 1 / T) with T floored at 1 K
  const float* blend;   // weight of the next pixel in the cell's log10 kappa; read only with Doppler shifts
};

// The clouds of every cell, [cloud, layer, column], and their optics, [row, wavelength] (CloudArrays).
struct Clouds {
  const float4* cell;    // (extinction field [1/m], albedo scale, 1 - albedo scale, asymmetry scale)
  const int* row;        // the cloud's row of the optics table in this cell
  const float4* optics;  // (extinction efficiency, albedo, 1 - albedo formed in float64, asymmetry parameter)
};

// Per-column values, [column].
struct Columns {
  const double* weight;       // disc weight, 0 for a padding column
  const float2* hot;          // (T, 1 / T) of the column's hottest interface [K]
  const int2* span;           // the highest and the deepest layer with a cloud; (ntau, -1) for a column with none
  const float* mu_0;          // cosine of the star's zenith angle; read only with kStarlight
  const double* star_weight;  // weight x the factor of the incident starlight, 0 where mu_0 <= 0
                              // (a lit column with mu_0 <= kMuMin adds 0)
};

// A block's shared memory: the dynamic part and the static [kWave] Planck x0 of its wavelengths.
struct Shared {
  float* dynamic;
  float* x0;
};

// partial[blockIdx.y, lam] = sum over the block's columns of weight x thermal intensity [W m^-2 Hz^-1 sr^-1], and
// partial_star likewise of star_weight x (upward starlight at the top per unit incident flux factor) with
// kStarlight. Each block stages the used table rows of its kWave wavelengths in shared memory, as
// column_emission.cu's column_block; each lane walks one column from the bottom up, in three parts:
//   1. below its deepest cloud layer only sigma and big_v change (rho = big_u = 0);
//   2. from its deepest to its highest cloud layer the full step;
//   3. above its highest cloud layer only big_u and big_v matter. The starlight there is attenuated only, by the
//      layers' summed depth.
// Parts 1 and 3 are thermal_layer's step for a layer that does not scatter, with the terms that are 0 or unused
// left out (a noted repeat, for speed: the full step for every layer took 2.9 times as long on clear columns;
// tests/test_scatter_cuda.py checks the full step against a known answer, and
// tests/test_emission_kernel_features.py the three parts against the float64 model, with a thin cloud in the
// middle of the columns). The Planck function is taken over exp(-x) of the column's hottest
// interface, so that float32 holds it at any temperature; the block's float64 sums put the factor back.
// A lane walks its column once per kChunk wavelengths, not once for all kWave: the kernel then needs about 125
// registers a thread, not 231, and more blocks fit on a multiprocessor (production cloudy disc, RTX 6000 Ada:
// 42 to 35 ms a call on the day side, 66 to 53 ms on the night side).
// size-limit-ok: one kernel's body; split, its steps would share the tile and the per-lane sums by pointer.
template <bool kShifted>
__device__ __forceinline__ void scatter_block(const float* __restrict__ table, const int* __restrict__ list,
                                              Layers ly, Clouds cloud, Columns col,
                                              const float* __restrict__ x0_all, const double* __restrict__ scale_all,
                                              const int* __restrict__ n_used_ptr, double* __restrict__ partial,
                                              double* __restrict__ partial_star, int ncol, int ntau, int nw,
                                              int nw_pad, int max_rows, int ncloud, int flags, int pad, Shared shared) {
  const int width = kShifted ? kWave + 2 * pad : kWave;  // wavelengths staged per table row
  const int stride = width + 1;  // the row's stride in floats, odd against bank conflicts
  float* tile = shared.dynamic;  // [n_used, stride] log10 kappa
  float* x0 = shared.x0;
  const int tid = threadIdx.x;
  const int lam0 = blockIdx.x * kWave;
  const int n_used = n_used_ptr[0];
  const bool starlight = (flags & kStarlight) != 0;
  if (n_used > max_rows) {  // the same for every thread of the block
    if (tid < kWave && lam0 + tid < nw) {
      const long long at = static_cast<long long>(blockIdx.y) * nw + lam0 + tid;
      partial[at] = __longlong_as_double(kQuietNan);
      if (starlight) partial_star[at] = __longlong_as_double(kQuietNan);
    }
    return;
  }
  for (int i = tid; i < n_used * width; i += blockDim.x) {
    const int u = i / width, j = i % width;
    tile[u * stride + j] = table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw + width - kWave - 1)];
  }
  if (tid < kWave) x0[tid] = x0_all[min(lam0 + tid, nw - 1)];
  __syncthreads();
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < ncol;
  const int c = live ? g : ncol - 1;
  const float2 hot = col.hot[c];
  const int2 span = col.span[c];  // the column's highest and deepest cloud layers
  const bool cloudy = span.y >= 0;
  const float mu_0 = starlight ? col.mu_0[c] : 0.0f;
  const bool lit = starlight && cloudy && mu_0 > kMuMin;

  // The cell's log10 kappa at wavelength j of the tile, before its shift: bilinear, P first, then T.
  auto log_kappa = [&](const int4& at, const float4& cl, int j) {
    const float c0 = tile[at.x + j] * (1.0f - cl.y) + tile[at.y + j] * cl.y;
    const float c1 = tile[at.z + j] * (1.0f - cl.y) + tile[at.w + j] * cl.y;
    return c0 * (1.0f - cl.x) + c1 * cl.x;
  };
  // The cell's log10 kappa at the lane's wavelengths; i is the cell's place in the Layers.
  auto log_kappas = [&](int i, const int4& at, const float4& cl, int j0, float* lk) {
    if (kShifted) {
      const float next = ly.blend[i];
      float lo = log_kappa(at, cl, j0);
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const float hi = log_kappa(at, cl, j0 + j + 1);
        lk[j] = lo * (1.0f - next) + hi * next;
        lo = hi;
      }
    } else {
#pragma unroll
      for (int j = 0; j < kChunk; ++j) lk[j] = log_kappa(at, cl, j0 + j);
    }
  };
  // x = x0 / T as the correctly rounded quotient.
  auto planck_x = [&](float x0_j, const float2& t) {
    const float x = x0_j * t.y;
    return fmaf(fmaf(-x, t.x, x0_j), t.y, x);
  };
  // B over exp(-x_hot): exp(x_hot - x) / (1 - exp(-x)), with exp(-x) = exp(x_hot - x) exp(-x_hot).
  auto planck = [&](float x0_j, float x_hot, float e_hot, const float2& t) {
    const float x = planck_x(x0_j, t);
    const float e1 = expf(x_hot - x);
    const float e = e1 * e_hot;
    return e1 * recip(x < 1.0f ? e * expm1_series(x) : 1.0f - e);
  };
  // A layer of gas alone: its clipped dtau and the slope's.
  auto gas_layer = [&](float lk_j, const float4& cl) {
    Layer layer;
    const float raw = exp10f(lk_j + cl.z) * cl.w;
    layer.dtau = clip(raw, kDtauMin, kDtauMax);
    layer.dtau_slope = clip(raw, kDtauMin, kDtauSlopeMax);
    layer.w0 = 0.0f;
    layer.co = 1.0f;
    layer.g = 0.0f;
    return layer;
  };

  // A lane holds kChunk wavelengths in registers at a time; the tile's results wait in memory.
  float result[kWave], star_result[kWave], x_hot_all[kWave];
  for (int j0 = 0; j0 < kWave; j0 += kChunk) {
    float up[kChunk], other[kChunk], b_lo[kChunk], lk[kChunk], x_hot[kChunk], e_hot[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      x_hot[j] = planck_x(x0[j0 + j], hot);
      e_hot[j] = expf(-x_hot[j]);
      b_lo[j] = planck(x0[j0 + j], x_hot[j], e_hot[j], ly.iface[ntau * ncol + c]);
      up[j] = other[j] = 0.0f;
    }
    // 1. Below the clouds: up is big_v and other is sigma (kept only in a column with clouds).
    for (int k = ntau - 1; k > span.y; --k) {
      const int i = k * ncol + c;
      const int4 at = ly.corner[i];
      const float4 cl = ly.cell[i];
      const float2 hi = ly.iface[i];
      log_kappas(i, at, cl, j0, lk);
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const Layer layer = gas_layer(lk[j], cl);
        const float b_hi = planck(x0[j0 + j], x_hot[j], e_hot[j], hi);
        const Clear t = clear_terms(layer.dtau, layer.dtau_slope, cloudy);
        float damping = 1.0f, co_damping = 0.0f;
        if (k == ntau - 1) {
          damping = t.absorbed * t.absorbed;
          co_damping = t.e * (1.0f + t.absorbed);  // 1 - (1 - e)^2
          const Sweep s = seed(b_lo[j], b_lo[j] - b_hi, layer, damping);
          up[j] = s.big_v;
          other[j] = s.sigma;
        }
        up[j] = fmaf(t.e, up[j], kTwoPi * (b_hi * t.absorbed + (b_lo[j] - b_hi) * t.linear_d));
        if (cloudy) {
          other[j] = kPi * (b_hi * (t.s_minus + co_damping * t.s_plus) + b_lo[j] * damping * t.s_plus) + t.t * other[j];
        }
        b_lo[j] = b_hi;
      }
    }
    float star[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) star[j] = 0.0f;
    if (cloudy) {
      // 2. The cloud layers, with the full state.
      Sweep state[kChunk];
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        state[j].rho = 0.0f;
        state[j].co_rho = 1.0f;
        state[j].sigma = other[j];
        state[j].big_u = 0.0f;
        state[j].big_v = up[j];
        state[j].star_rho = 0.0f;
        state[j].star_co_rho = 1.0f;
        state[j].star_sigma = 0.0f;
      }
      for (int k = span.y; k >= span.x; --k) {
        const int i = k * ncol + c;
        const int4 at = ly.corner[i];
        const float4 cl = ly.cell[i];
        const float2 hi = ly.iface[i];
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          const int lam = min(lam0 + j0 + j, nw - 1);
          float lk_j = log_kappa(at, cl, j0 + j);
          if (kShifted) {
            const float next = ly.blend[i];
            lk_j = lk_j * (1.0f - next) + log_kappa(at, cl, j0 + j + 1) * next;
          }
          // The cell's absorption and scattering [1/m]: the gas absorbs, each cloud does both.
          float k_abs = exp10f(lk_j + cl.z), k_sca = 0.0f, g_sum = 0.0f;
          for (int n = 0; n < ncloud; ++n) {
            const float4 cc = cloud.cell[static_cast<long long>(n) * ntau * ncol + i];
            if (cc.x == 0.0f) continue;
            const long long row =
                static_cast<long long>(cloud.row[static_cast<long long>(n) * ntau * ncol + i]) * nw + lam;
            const float4 op = cloud.optics[row];
            const float k_cloud = cc.x * op.x;
            const float albedo = clip(op.y * cc.y, 0.0f, 1.0f);
            // 1 - scale x albedo = (1 - scale) + scale (1 - albedo)
            const float co_albedo = clip(cc.z + cc.y * op.z, 0.0f, 1.0f);
            const float asymmetry = clip(op.w * cc.w, -1.0f, 1.0f);
            k_sca += k_cloud * albedo;
            k_abs += k_cloud * co_albedo;
            g_sum += ((flags & kByExtinction) ? k_cloud : k_cloud * albedo) * asymmetry;
          }
          const float k_tot = k_abs + k_sca;
          const bool scatters = k_sca > 0.0f;
          const float g_weight = (flags & kByExtinction) ? k_tot : k_sca;
          const Layer layer = scale_layer(k_tot * cl.w, scatters ? k_sca / k_tot : 0.0f,
                                          scatters ? k_abs / k_tot : 1.0f, g_weight > 0.0f ? g_sum / g_weight : 0.0f,
                                          flags);
          const float b_hi = planck(x0[j0 + j], x_hot[j], e_hot[j], hi);
          float damping = 1.0f, co_damping = 0.0f;
          if (k == ntau - 1) {
            const float3 thin = thin_terms(layer.dtau);
            damping = thin.x * thin.x;
            co_damping = thin.z * (1.0f + thin.x);  // 1 - (1 - e)^2
            state[j] = seed(b_lo[j], b_lo[j] - b_hi, layer, damping);
          }
          thermal_layer(state[j], layer, b_hi, b_lo[j], damping, co_damping);
          if (lit) star_layer(state[j], layer, mu_0);
          b_lo[j] = b_hi;
        }
      }
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        up[j] = state[j].big_v;
        other[j] = state[j].big_u;
        star[j] = state[j].star_sigma;
      }
      // 3. Above the clouds: up is big_v and other is big_u; depth sums the layers' dtau for the starlight.
      float depth[kChunk];
#pragma unroll
      for (int j = 0; j < kChunk; ++j) depth[j] = 0.0f;
      for (int k = span.x - 1; k >= 0; --k) {
        const int i = k * ncol + c;
        const int4 at = ly.corner[i];
        const float4 cl = ly.cell[i];
        const float2 hi = ly.iface[i];
        log_kappas(i, at, cl, j0, lk);
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          const Layer layer = gas_layer(lk[j], cl);
          const float b_hi = planck(x0[j0 + j], x_hot[j], e_hot[j], hi);
          const Clear t = clear_terms(layer.dtau, layer.dtau_slope, true);
          const float down_0 = kPi * (b_hi * t.s_plus + b_lo[j] * t.s_minus);
          up[j] = fmaf(t.e, other[j] * down_0 + up[j], kTwoPi * (b_hi * t.absorbed + (b_lo[j] - b_hi) * t.linear_d));
          other[j] = t.e * other[j] * t.t;
          depth[j] += layer.dtau;
          b_lo[j] = b_hi;
        }
      }
      if (lit) {
        // Each layer above takes exp(-2 kSqrt3Half dtau) of the diffuse light and exp(-dtau / mu_0) of the beam.
        const float rate = 2.0f * kSqrt3Half + 1.0f / mu_0;
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          const float passed = star[j] * expf(-clip(rate * depth[j], 0.0f, kDtauSlopeMax));
          star[j] = passed < 0.0f ? 0.0f : passed;  // keeps a NaN, as jnp.maximum does
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      result[j0 + j] = up[j];
      star_result[j0 + j] = star[j];
      x_hot_all[j0 + j] = x_hot[j];
    }
  }
  // Fixed-order sums over the block's columns: across a warp by shuffles, then across warps.
  // (exp in float64: x_hot is beyond float32's exp for a cold column at a short wavelength.)
  __syncthreads();
  double* warp_sum = reinterpret_cast<double*>(shared.dynamic);  // [warps, kWave], reusing the tile
  for (int pass = 0; pass < (starlight ? 2 : 1); ++pass) {
    const double w = !live ? 0.0 : (pass ? col.star_weight[g] : col.weight[g]);
#pragma unroll 1
    for (int j = 0; j < kWave; ++j) {
      // (result - result: a column whose thermal light is NaN reflects NaN, lit or not, as in two_stream.)
      double v = pass ? static_cast<double>((lit ? star_result[j] : 0.0f) + (result[j] - result[j])) * w
                      : static_cast<double>(fabsf(result[j] * 0.5f) / kPi) * exp(-static_cast<double>(x_hot_all[j])) *
                            scale_all[min(lam0 + j, nw - 1)] * w;
      for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (tid % kWarp == 0) warp_sum[(tid / kWarp) * kWave + j] = v;
    }
    __syncthreads();
    if (tid < kWave && lam0 + tid < nw) {
      double sum = 0.0;
      for (int wp = 0; wp < static_cast<int>(blockDim.x / kWarp); ++wp) sum += warp_sum[wp * kWave + tid];
      (pass ? partial_star : partial)[static_cast<long long>(blockIdx.y) * nw + lam0 + tid] = sum;
    }
    __syncthreads();
  }
}

// scatter_block without Doppler shifts.
// Grid (ceil(nw / kWave), ceil(ncol / blockDim.x)); blockDim.x a multiple of 32; dynamic shared memory
// max(n_used * (kWave + 1) * 4, blockDim.x / 32 * kWave * 8) bytes, n_used[0] being the count of rows in list.
// partial (and partial_star with kStarlight) is NaN if n_used[0] is more than max_rows.
extern "C" __global__ void scatter_partial(const float* __restrict__ table, const int* __restrict__ list, Layers ly,
                                           Clouds cloud, Columns col, const float* __restrict__ x0_all,
                                           const double* __restrict__ scale_all, const int* __restrict__ n_used_ptr,
                                           double* __restrict__ partial, double* __restrict__ partial_star, int ncol,
                                           int ntau, int nw, int nw_pad, int max_rows, int ncloud, int flags) {
  extern __shared__ float smem[];
  __shared__ float x0[kWave];
  scatter_block<false>(table, list, ly, cloud, col, x0_all, scale_all, n_used_ptr, partial, partial_star, ncol, ntau,
                       nw, nw_pad, max_rows, ncloud, flags, 0, Shared{smem, x0});
}

// scatter_block with Doppler shifts of the gas: table has nw + 2 pad wavelengths a row (nw_pad at least that), and
// a staged row takes (kWave + 2 pad + 1) * 4 bytes. The clouds are not shifted. Otherwise as scatter_partial.
extern "C" __global__ void scatter_partial_shifted(const float* __restrict__ table, const int* __restrict__ list,
                                                   Layers ly, Clouds cloud, Columns col,
                                                   const float* __restrict__ x0_all,
                                                   const double* __restrict__ scale_all,
                                                   const int* __restrict__ n_used_ptr, double* __restrict__ partial,
                                                   double* __restrict__ partial_star, int ncol, int ntau, int nw,
                                                   int nw_pad, int max_rows, int ncloud, int flags, int pad) {
  extern __shared__ float smem[];
  __shared__ float x0[kWave];
  scatter_block<true>(table, list, ly, cloud, col, x0_all, scale_all, n_used_ptr, partial, partial_star, ncol, ntau,
                      nw, nw_pad, max_rows, ncloud, flags, pad, Shared{smem, x0});
}

// The solve of columns given layer by layer: thermal[column] is two_stream's thermal intensity for interface
// Planck functions b0 [ntau + 1, column], and star[column] its upward starlight at the top per unit incident flux
// factor (0 where mu_0 <= kMuMin, and without kStarlight). dtau, w0, co = 1 - w0 and g are [layer, column], before
// two_stream's caps and scaling. One thread per column; grid ceil(ncol / blockDim.x).
extern "C" __global__ void scatter_layers(const float* __restrict__ dtau, const float* __restrict__ w0,
                                          const float* __restrict__ co, const float* __restrict__ g,
                                          const float* __restrict__ b0, const float* __restrict__ mu_0,
                                          float* __restrict__ thermal, float* __restrict__ star, int ncol, int ntau,
                                          int flags) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const bool lit = (flags & kStarlight) && mu_0[c] > kMuMin;
  float b_lo = b0[ntau * ncol + c];
  Sweep s;
  for (int k = ntau - 1; k >= 0; --k) {
    const int i = k * ncol + c;
    const Layer layer = scale_layer(dtau[i], w0[i], co[i], g[i], flags);
    const float b_hi = b0[i];
    float damping = 1.0f, co_damping = 0.0f;
    if (k == ntau - 1) {
      const float3 thin = thin_terms(layer.dtau);
      damping = thin.x * thin.x;
      co_damping = thin.z * (1.0f + thin.x);  // 1 - (1 - e)^2 = e (2 - e)
      s = seed(b_lo, b_lo - b_hi, layer, damping);
    }
    thermal_layer(s, layer, b_hi, b_lo, damping, co_damping);
    if (lit) star_layer(s, layer, mu_0[c]);
    b_lo = b_hi;
  }
  thermal[c] = fabsf(s.big_v * 0.5f) / kPi;
  star[c] = !lit || s.star_sigma < 0.0f ? 0.0f : s.star_sigma;  // keeps a NaN, as jnp.maximum does
}
