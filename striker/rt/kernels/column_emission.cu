// Clear-sky thermal emission of the visible columns, summed over the disc (driven by column_cuda.py).
// Kernels in launch order: column_partial (column_partial_shifted with Doppler shifts), column_reduce. For reverse
// mode: column_adjoint (column_adjoint_shifted), column_adjoint_reduce. No floating-point atomics, so results
// repeat bit for bit.
// emission() validates T and P; a NaN that reaches the kernels under jit gives NaN, as on the XLA path. Pointer
// parameters come before the int ones, as the FFI launcher (rt/_ffi.py) passes them.

constexpr int kWave = 16;           // wavelengths per lane
constexpr int kWarp = 32;
constexpr float kDtauMin = 1.0e-8f;       // two_stream.DTAU_MIN
constexpr float kDtauMax = 30.0f;         // two_stream.DTAU_MAX: the exponentials' dtau
constexpr float kDtauSlopeMax = 1.0e30f;  // two_stream.DTAU_SLOPE_MAX: the slope's dtau, inside recip()'s range
constexpr float kTwoPi = 6.28318530717958648f;
constexpr long long kQuietNan = 0x7ff8000000000000LL;  // float64 bits

// expm1(y) for |y| < 1 from its Taylor series to y^11: truncation under 4e-9 relative, and cheaper than expm1f.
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

// (1 - (1 + d) e^-d) / d for 0 <= d < 1, from its series sum_{n>=2} (-1)^n (n - 1) d^(n-1) / n! to n = 13:
// truncation under 1e-9 relative. (Written out, it cancels for a thin layer.)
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

// 1 / y for normal |y| < 2^126: the hardware's approximation and one Newton step, within 1 ulp; no slow path.
__device__ __forceinline__ float recip(float y) {
  const float r = __fdividef(1.0f, y);
  return fmaf(r, fmaf(-y, r, 1.0f), r);
}

// B_nu(T) = scale / expm1(x), x = x0 / T: x as the correctly rounded quotient (one Newton step on x0 * (1 / T)),
// then from x = 1 on as scale e / (1 - e), e = exp(-x). W m^-2 Hz^-1 sr^-1.
__device__ __forceinline__ float planck(float scale, float x0, float temp, float inv_temp) {
  float x = x0 * inv_temp;
  x = fmaf(fmaf(-x, temp, x0), inv_temp, x);
  // B = scale e / (1 - e), e = exp(-x), with 1 - e as e expm1(x) below x = 1, where it would cancel.
  const float e = expf(-x);
  const float q = x < 1.0f ? e * expm1_series(x) : 1.0f - e;
  return scale * e * recip(q);
}

// Per-call values of every (layer, column), laid out [layer, column].
struct Layers {
  const int4* corner;   // tile offsets of the table rows (m, q), (m, q + 1), (m + 1, q), (m + 1, q + 1); with
                        // Doppler shifts, of the first pixel the cell reads in each
  const float4* cell;   // (w_temp, w_pres, log10 kappa shift, path length [m])
  const float2* iface;  // [ntau + 1, column] interface (T [K], 1 / T) with T floored at 1 K
  const float* gray;    // gray kappa added to the table's [1/m]; read only with has_gray
  const float* blend;   // weight of the next pixel in the cell's log10 kappa; read only with Doppler shifts
};

// A block's shared memory: the dynamic part and the static [kWave] Planck factors of its wavelengths.
struct Shared {
  float* dynamic;
  float* scale;
  float* x0;
};

// partial[blockIdx.y, lam] = sum over the block's columns of weight x I_up(top), in the weights' unit times
// W m^-2 Hz^-1 sr^-1: two_stream.thermal_pure_absorption (mu = 1) with emission._block_kappa's lookup. Each block
// stages the used table rows for its wavelengths in shared memory; each lane walks one column from the bottom up.
// has_gray: add ly.gray (a gray cloud deck) to each cell's kappa.
// kShifted (Doppler shifts): the table has pad more wavelengths on each side, the block stages kWave + 2 pad of
// them, and a cell's log10 kappa at wavelength j blends the pixels j and j + 1 from the cell's first
// (ly.corner holds pad + the cell's whole-pixel shift, in [0, 2 pad - 1]) by ly.blend, as
// fast_transit.doppler_rows does. Without it pad is 0 and ly.blend is not read.
// Three ordered steps: stage the used table rows, walk each column, then sum over the block.
// size-limit-ok: one kernel's body; split, its steps would share the tile and the per-lane sums by pointer.
template <bool kShifted>
__device__ __forceinline__ void column_block(const float* __restrict__ table, const int* __restrict__ list,
                                             Layers ly, const double* __restrict__ weight,
                                             const float* __restrict__ scale_all, const float* __restrict__ x0_all,
                                             const int* __restrict__ n_used_ptr, double* __restrict__ partial,
                                             int ncol, int ntau, int nw, int nw_pad, int max_rows, int has_gray,
                                             int pad, Shared shared) {
  const int width = kShifted ? kWave + 2 * pad : kWave;  // wavelengths staged per table row
  const int stride = width + 1;  // the row's stride in floats, odd against bank conflicts
  float* tile = shared.dynamic;  // [n_used, stride] log10 kappa
  float* scale = shared.scale;
  float* x0 = shared.x0;
  const int tid = threadIdx.x;
  const int lam0 = blockIdx.x * kWave;
  const int n_used = n_used_ptr[0];
  if (n_used > max_rows) {  // the same for every thread of the block
    if (tid < kWave && lam0 + tid < nw) {
      partial[static_cast<long long>(blockIdx.y) * nw + lam0 + tid] = __longlong_as_double(kQuietNan);
    }
    return;
  }
  for (int i = tid; i < n_used * width; i += blockDim.x) {
    const int u = i / width, j = i % width;
    tile[u * stride + j] = table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw + width - kWave - 1)];
  }
  if (tid < kWave) {
    const int lam = min(lam0 + tid, nw - 1);
    scale[tid] = scale_all[lam];
    x0[tid] = x0_all[lam];
  }
  __syncthreads();
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < ncol;
  const int c = live ? g : ncol - 1;

  // The cell's log10 kappa at wavelength j of the tile, before its shift: bilinear, P first, then T.
  auto log_kappa = [&](const int4& at, const float4& cl, int j) {
    const float c0 = tile[at.x + j] * (1.0f - cl.y) + tile[at.y + j] * cl.y;
    const float c1 = tile[at.z + j] * (1.0f - cl.y) + tile[at.w + j] * cl.y;
    return c0 * (1.0f - cl.x) + c1 * cl.x;
  };
  // The layer's dtau from its log10 kappa: 10^ with the shift, plus the gray kappa, times the path. x: clipped
  // for the exponentials; y: for the slope b1 = Delta B / dtau, the layer's own dtau (both floored at kDtauMin).
  // The clips keep a NaN, as jnp.clip does (fmaxf and fminf would return the bound).
  // The cell's log10 kappa at the lane's wavelengths; i is the cell's place in the Layers.
  auto log_kappas = [&](int i, const int4& at, const float4& cl, float* lk) {
    if (kShifted) {
      const float next = ly.blend[i];
      float lo = log_kappa(at, cl, 0);
#pragma unroll
      for (int j = 0; j < kWave; ++j) {
        const float hi = log_kappa(at, cl, j + 1);
        lk[j] = lo * (1.0f - next) + hi * next;
        lo = hi;
      }
    } else {
#pragma unroll
      for (int j = 0; j < kWave; ++j) lk[j] = log_kappa(at, cl, j);
    }
  };
  auto dtau = [&](float lk, const float4& cl, float gray) {
    const float gas = exp10f(lk + cl.z);
    const float raw = (has_gray ? gas + gray : gas) * cl.w;
    const float d = raw < kDtauMin ? kDtauMin : raw;
    return make_float2(d > kDtauMax ? kDtauMax : d, d > kDtauSlopeMax ? kDtauSlopeMax : d);
  };

  float up[kWave], b_lo[kWave], lk[kWave];
  // The bottom layer's seed, two_stream._bottom_seed: 2 pi (B + b1 (1 - e^-d)^2), b1 = 0 at the dtau floor.
  {
    const int4 at = ly.corner[(ntau - 1) * ncol + c];
    const float4 cl = ly.cell[(ntau - 1) * ncol + c];
    const float gray = has_gray ? ly.gray[(ntau - 1) * ncol + c] : 0.0f;
    const float2 lo = ly.iface[ntau * ncol + c], hi = ly.iface[(ntau - 1) * ncol + c];
    log_kappas((ntau - 1) * ncol + c, at, cl, lk);
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float2 dd = dtau(lk[j], cl, gray);
      const float d = dd.x;
      b_lo[j] = planck(scale[j], x0[j], lo.x, lo.y);
      const float b_hi = planck(scale[j], x0[j], hi.x, hi.y);
      const float b1 = d <= kDtauMin ? 0.0f : (b_lo[j] - b_hi) / dd.y;
      const float absorbed = d < 1.0f ? -expm1_series(-d) : 1.0f - expf(-d);
      up[j] = kTwoPi * (b1 * (absorbed * absorbed) + b_lo[j]);
    }
  }
  // up = up e^-d + 2 pi (B_hi (1 - e^-d) + b1 (1 - (1 + d) e^-d)), b1 = (B_lo - B_hi) / d_slope, bottom to top
  // (d clipped at kDtauMax, d_slope at kDtauSlopeMax; equal below 30).
  for (int k = ntau - 1; k >= 0; --k) {
    const int4 at = ly.corner[k * ncol + c];
    const float4 cl = ly.cell[k * ncol + c];
    const float gray = has_gray ? ly.gray[k * ncol + c] : 0.0f;
    const float2 hi = ly.iface[k * ncol + c];
    log_kappas(k * ncol + c, at, cl, lk);
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float2 dd = dtau(lk[j], cl, gray);
      const float d = dd.x;
      const float b_hi = planck(scale[j], x0[j], hi.x, hi.y);
      // e^-d, 1 - e^-d and (1 - (1 + d) e^-d) / d_slope; the last two from their series below d = 1, where they
      // would cancel (and d_slope = d).
      float e, absorbed, linear_d;
      if (d < 1.0f) {
        absorbed = -expm1_series(-d);
        e = 1.0f - absorbed;
        linear_d = linear_series(d);
      } else {
        e = expf(-d);
        absorbed = 1.0f - e;
        linear_d = (absorbed - d * e) * recip(dd.y);
      }
      up[j] = up[j] * e + (kTwoPi * b_hi * absorbed + kTwoPi * (b_lo[j] - b_hi) * linear_d);
      b_lo[j] = b_hi;
    }
  }
  // Fixed-order sums over the block's columns: across a warp by shuffles, then across warps.
  __syncthreads();
  double* warp_sum = reinterpret_cast<double*>(shared.dynamic);  // [warps, kWave], reusing the tile
  const double w = live ? weight[g] : 0.0;
#pragma unroll
  for (int j = 0; j < kWave; ++j) {
    double v = static_cast<double>(fabsf(up[j] * 0.5f) / 3.14159265358979324f) * w;
    for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid % kWarp == 0) warp_sum[(tid / kWarp) * kWave + j] = v;
  }
  __syncthreads();
  if (tid < kWave && lam0 + tid < nw) {
    double sum = 0.0;
    for (int wp = 0; wp < static_cast<int>(blockDim.x / kWarp); ++wp) sum += warp_sum[wp * kWave + tid];
    partial[static_cast<long long>(blockIdx.y) * nw + lam0 + tid] = sum;
  }
}

// column_block without Doppler shifts.
// Grid (ceil(nw / kWave), ceil(ncol / blockDim.x)); blockDim.x a multiple of 32; dynamic shared memory
// max(n_used * (kWave + 1) * 4, blockDim.x / 32 * kWave * 8) bytes, n_used[0] being the count of rows in list.
// max_rows is the most rows the launch may have memory for (the FFI launcher's limit): partial is NaN instead if
// n_used[0] is more.
extern "C" __global__ void column_partial(const float* __restrict__ table, const int* __restrict__ list, Layers ly,
                                          const double* __restrict__ weight, const float* __restrict__ scale_all,
                                          const float* __restrict__ x0_all, const int* __restrict__ n_used_ptr,
                                          double* __restrict__ partial, int ncol, int ntau, int nw, int nw_pad,
                                          int max_rows, int has_gray) {
  extern __shared__ float smem[];
  __shared__ float scale[kWave], x0[kWave];
  column_block<false>(table, list, ly, weight, scale_all, x0_all, n_used_ptr, partial, ncol, ntau, nw, nw_pad,
                      max_rows, has_gray, 0, Shared{smem, scale, x0});
}

// column_block with Doppler shifts: table has nw + 2 pad wavelengths a row (nw_pad at least that), and a staged
// row takes (kWave + 2 pad + 1) * 4 bytes of the dynamic shared memory. Otherwise as column_partial.
extern "C" __global__ void column_partial_shifted(const float* __restrict__ table, const int* __restrict__ list,
                                                  Layers ly, const double* __restrict__ weight,
                                                  const float* __restrict__ scale_all,
                                                  const float* __restrict__ x0_all,
                                                  const int* __restrict__ n_used_ptr, double* __restrict__ partial,
                                                  int ncol, int ntau, int nw, int nw_pad, int max_rows,
                                                  int has_gray, int pad) {
  extern __shared__ float smem[];
  __shared__ float scale[kWave], x0[kWave];
  column_block<true>(table, list, ly, weight, scale_all, x0_all, n_used_ptr, partial, ncol, ntau, nw, nw_pad,
                     max_rows, has_gray, pad, Shared{smem, scale, x0});
}

// total[lam] = sum over b of partial[b, lam], in order. Grid: ceil(nw / blockDim.x) blocks.
extern "C" __global__ void column_reduce(const double* __restrict__ partial, double* __restrict__ total, int n_blocks,
                                         int nw) {
  const int lam = blockIdx.x * blockDim.x + threadIdx.x;
  if (lam >= nw) return;
  double sum = 0.0;
  for (int b = 0; b < n_blocks; ++b) sum += partial[static_cast<long long>(b) * nw + lam];
  total[lam] = sum;
}

// A cell's log10 kappa at wavelength j of the tile, before its shift, with its derivatives with respect to the T
// and the P weight: (value, d / d w_temp, d / d w_pres). The value is column_block's log_kappa.
__device__ __forceinline__ float3 log_kappa_slopes(const float* tile, const int4& at, const float4& cl, int j) {
  const float c0 = tile[at.x + j] * (1.0f - cl.y) + tile[at.y + j] * cl.y;
  const float c1 = tile[at.z + j] * (1.0f - cl.y) + tile[at.w + j] * cl.y;
  const float by_pres = (tile[at.y + j] - tile[at.x + j]) * (1.0f - cl.x) + (tile[at.w + j] - tile[at.z + j]) * cl.x;
  return make_float3(c0 * (1.0f - cl.x) + c1 * cl.x, c1 - c0, by_pres);
}

// planck() and its derivative with respect to T: (B, dB/dT), dB/dT = B x / (T (1 - e^-x)).
__device__ __forceinline__ float2 planck_slope(float scale, float x0, float temp, float inv_temp) {
  float x = x0 * inv_temp;
  x = fmaf(fmaf(-x, temp, x0), inv_temp, x);
  const float e = expf(-x);
  const float inv_q = recip(x < 1.0f ? e * expm1_series(x) : 1.0f - e);  // 1 / (1 - e^-x)
  const float b = scale * e * inv_q;
  return make_float2(b, b * x * inv_temp * inv_q);
}

// A block's shared memory in column_adjoint: Shared, and the static [kWave] cotangents of its wavelengths' flux.
struct AdjointShared {
  float* dynamic;
  float* scale;
  float* x0;
  float* cot;
};

// The cotangents of column_block's per-call values, for cot[lam], the cotangent of its total[lam] (the sum over
// the columns of weight x I_up(top)). partial[blockIdx.x, row, lane] is the sum over the block's wavelengths
// (group_tiles tiles of kWave from tile blockIdx.x * group_tiles) of the lane's column's cotangents, in rows of
// [ntau] (layer) unless noted:
//   0 w_temp, 1 w_pres, 2 the log10 kappa shift, 3 the path length, then [ntau + 1] the interface temperature,
//   then [1] the column's weight, then the gray kappa (with has_gray), then the Doppler blend weight (kShifted).
// The cotangent of the table is not computed.
//
// The emergent intensity is I = sum_k T_k S_k + T_N seed: T_k = exp(-tau_k) the transmission of the layers above
// layer k, S_k = 2 pi (B_hi A + (B_lo - B_hi) L) its source term (column_block's, with its clips and series), seed
// the bottom layer's. A lane walks its column top-down twice with the same arithmetic. The first walk gives I. The
// second carries the prefix P_k of the sum, so I - P_k is what lies below layer k as seen from the top:
//   dI/dd_k = T_k dS_k/dd - (I - P_k)   through the layer's clipped dtau (and the seed's terms on the last layer),
// and dI/dB at the layer's two interfaces. No per-layer value is stored. I - P_k cancels: its error is a few
// ulp of I, which bounds the error of each cotangent at about 1e-6 of the column's largest term (dtau <= 30).
// Below an opaque layer (T_k = 0 in float32) every term is exactly 0.
// Grid (ceil(tiles / group_tiles), ceil(ncol / blockDim.x)); shared memory as column_block; partial starts at 0.
// size-limit-ok: one kernel's body, as column_block.
template <bool kShifted>
__device__ __forceinline__ void column_adjoint_block(const float* __restrict__ table, const int* __restrict__ list,
                                                     Layers ly, const double* __restrict__ weight,
                                                     const float* __restrict__ scale_all,
                                                     const float* __restrict__ x0_all,
                                                     const double* __restrict__ cot_all,
                                                     const int* __restrict__ n_used_ptr, float* __restrict__ partial,
                                                     int ncol, int ntau, int nw, int nw_pad, int max_rows,
                                                     int has_gray, int group_tiles, int pad, AdjointShared shared) {
  const int width = kShifted ? kWave + 2 * pad : kWave;
  const int stride = width + 1;
  float* tile = shared.dynamic;
  const int tid = threadIdx.x;
  const int lanes = gridDim.y * blockDim.x;
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < ncol;
  const int row_gray = 5 * ntau + 2;
  const int row_blend = row_gray + (has_gray ? ntau : 0);
  const int n_rows = row_blend + (kShifted ? ntau : 0);
  // The lane's value of row r is mine[r * lanes].
  float* mine = partial + static_cast<long long>(blockIdx.x) * n_rows * lanes + g;
  const int n_used = n_used_ptr[0];
  if (n_used > max_rows) {  // the same for every thread of the block
    const float nan = __int_as_float(0x7fc00000);
    for (int r = 0; r < n_rows; ++r) mine[static_cast<long long>(r) * lanes] = nan;
    return;
  }
  const int n_tiles = (nw + kWave - 1) / kWave;
  const int t_end = min((static_cast<int>(blockIdx.x) + 1) * group_tiles, n_tiles);
  const double w = live ? weight[g] : 0.0;
  for (int t = blockIdx.x * group_tiles; t < t_end; ++t) {
    const int lam0 = t * kWave;
    for (int i = tid; i < n_used * width; i += blockDim.x) {
      const int u = i / width, j = i % width;
      tile[u * stride + j] =
          table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw + width - kWave - 1)];
    }
    if (tid < kWave) {
      const int lam = min(lam0 + tid, nw - 1);
      shared.scale[tid] = scale_all[lam];
      shared.x0[tid] = x0_all[lam];
      shared.cot[tid] = lam0 + tid < nw ? static_cast<float>(cot_all[lam]) : 0.0f;
    }
    __syncthreads();
    if (live) {
      float total[kWave], sum[kWave], tau[kWave], b_hi[kWave], slope_hi[kWave], seed[kWave];
      for (int pass = 0; pass < 2; ++pass) {
        const float2 top = ly.iface[g];
#pragma unroll
        for (int j = 0; j < kWave; ++j) {
          const float2 b = planck_slope(shared.scale[j], shared.x0[j], top.x, top.y);
          b_hi[j] = b.x;
          slope_hi[j] = b.y;
          sum[j] = tau[j] = 0.0f;
        }
        float above = 0.0f;  // the cotangent of this layer's upper interface from the layer above
        for (int k = 0; k < ntau; ++k) {
          const int i = k * ncol + g;
          const int4 at = ly.corner[i];
          const float4 cl = ly.cell[i];
          const float gray = has_gray ? ly.gray[i] : 0.0f;
          const float next = kShifted ? ly.blend[i] : 0.0f;
          const float2 lo = ly.iface[(k + 1) * ncol + g];
          const bool bottom = k == ntau - 1;
          float by_temp = 0.0f, by_pres = 0.0f, by_shift = 0.0f, by_path = 0.0f, by_gray = 0.0f, by_blend = 0.0f;
          float by_hi = 0.0f, by_lo = 0.0f;
          float3 here = log_kappa_slopes(tile, at, cl, 0);
#pragma unroll
          for (int j = 0; j < kWave; ++j) {
            float3 lk = here;
            float across = 0.0f;  // d log10 kappa / d blend
            if (kShifted) {
              const float3 there = log_kappa_slopes(tile, at, cl, j + 1);
              lk = make_float3(here.x * (1.0f - next) + there.x * next, here.y * (1.0f - next) + there.y * next,
                               here.z * (1.0f - next) + there.z * next);
              across = there.x - here.x;
              here = there;
            } else if (j > 0) {
              lk = log_kappa_slopes(tile, at, cl, j);
            }
            const float gas = exp10f(lk.x + cl.z);
            const float raw = (has_gray ? gas + gray : gas) * cl.w;
            const float d_slope = raw < kDtauMin ? kDtauMin : (raw > kDtauSlopeMax ? kDtauSlopeMax : raw);
            const float d = d_slope > kDtauMax ? kDtauMax : d_slope;
            const float inv_slope = recip(d_slope);
            const float2 b_lo = planck_slope(shared.scale[j], shared.x0[j], lo.x, lo.y);
            float e, absorbed, linear_d;
            if (d < 1.0f) {
              absorbed = -expm1_series(-d);
              e = 1.0f - absorbed;
              linear_d = linear_series(d);
            } else {
              e = expf(-d);
              absorbed = 1.0f - e;
              linear_d = (absorbed - d * e) * inv_slope;
            }
            const float tr = expf(-tau[j]);
            const float db = b_lo.x - b_hi[j];
            sum[j] += tr * (kTwoPi * b_hi[j] * absorbed + kTwoPi * db * linear_d);
            // The bottom layer's seed, seen through every layer.
            const float b1 = d <= kDtauMin ? 0.0f : db * inv_slope;
            const float tr_seed = bottom ? expf(-(tau[j] + d)) : 0.0f;
            if (pass == 0) {
              if (bottom) total[j] = sum[j] + tr_seed * (kTwoPi * (b1 * (absorbed * absorbed) + b_lo.x));
            } else if (tr != 0.0f) {  // (a NaN goes on, as on the XLA path)
              const float behind = total[j] - sum[j];
              const bool clipped_s = raw <= kDtauMin || raw >= kDtauSlopeMax;
              const bool clipped_e = clipped_s || raw >= kDtauMax;
              // d I / d (the exponentials' dtau) and d I / d (the slope's dtau).
              float by_e = tr * (kTwoPi * (b_hi[j] * e + db * (d * e) * inv_slope)) - behind;
              float by_s = -tr * (kTwoPi * db * linear_d * inv_slope);
              float to_hi = tr * (kTwoPi * (absorbed - linear_d));
              float to_lo = tr * (kTwoPi * linear_d);
              if (bottom) {
                const float damp = absorbed * absorbed;
                by_e += tr_seed * (kTwoPi * b1 * 2.0f * absorbed * e);
                by_s -= tr_seed * (kTwoPi * b1 * damp * inv_slope);
                const float slope = d <= kDtauMin ? 0.0f : damp * inv_slope;
                to_hi -= tr_seed * (kTwoPi * slope);
                to_lo += tr_seed * (kTwoPi * (1.0f + slope));
              }
              const float x = seed[j] * ((clipped_e ? 0.0f : by_e) + (clipped_s ? 0.0f : by_s));  // d / d raw
              // d / d log10 kappa. (Past the slope's clip x is 0 and the gas's depth may be inf: 0 x inf.)
              const float in_gas = clipped_s ? 0.0f : x * (2.30258509299404568f * gas * cl.w);
              by_temp += in_gas * lk.y;
              by_pres += in_gas * lk.z;
              by_shift += in_gas;
              by_blend += in_gas * across;
              by_path += clipped_s ? 0.0f : x * (has_gray ? gas + gray : gas);
              by_gray += x * cl.w;
              by_hi += seed[j] * to_hi * slope_hi[j];
              by_lo += seed[j] * to_lo * b_lo.y;
            }
            tau[j] += d;
            b_hi[j] = b_lo.x;
            slope_hi[j] = b_lo.y;
          }
          if (pass == 1) {
            const long long r = static_cast<long long>(lanes);
            mine[(0 * ntau + k) * r] += by_temp;
            mine[(1 * ntau + k) * r] += by_pres;
            mine[(2 * ntau + k) * r] += by_shift;
            mine[(3 * ntau + k) * r] += by_path;
            mine[(4 * ntau + k) * r] += above + by_hi;
            if (has_gray) mine[(row_gray + k) * r] += by_gray;
            if (kShifted) mine[(row_blend + k) * r] += by_blend;
            above = by_lo;
          }
        }
        if (pass == 0) {
          // The flux is the sum of weight x |I / 2| / pi: the seeds of the second walk, and the weight's cotangent.
          float by_weight = 0.0f;
#pragma unroll
          for (int j = 0; j < kWave; ++j) {
            const float half = 0.5f / 3.14159265358979324f;
            by_weight += shared.cot[j] * (fabsf(total[j] * 0.5f) / 3.14159265358979324f);
            // (sign(0) = 0, as jnp.abs's derivative; a NaN stays one.)
            const float sign = total[j] > 0.0f ? half : (total[j] < 0.0f ? -half : total[j] * 0.0f);
            seed[j] = static_cast<float>(static_cast<double>(shared.cot[j]) * w) * sign;
          }
          mine[static_cast<long long>(5 * ntau + 1) * lanes] += by_weight;
        } else {
          mine[static_cast<long long>(5 * ntau) * lanes] += above;
        }
      }
    }
    __syncthreads();
  }
}

// column_adjoint_block without Doppler shifts. Parameters as column_partial's, with cot [nw] float64 before
// n_used, partial [groups, rows, lanes] float32, and group_tiles after has_gray.
extern "C" __global__ void column_adjoint(const float* __restrict__ table, const int* __restrict__ list, Layers ly,
                                          const double* __restrict__ weight, const float* __restrict__ scale_all,
                                          const float* __restrict__ x0_all, const double* __restrict__ cot,
                                          const int* __restrict__ n_used_ptr, float* __restrict__ partial, int ncol,
                                          int ntau, int nw, int nw_pad, int max_rows, int has_gray,
                                          int group_tiles) {
  extern __shared__ float smem[];
  __shared__ float scale[kWave], x0[kWave], cot_tile[kWave];
  column_adjoint_block<false>(table, list, ly, weight, scale_all, x0_all, cot, n_used_ptr, partial, ncol, ntau, nw,
                              nw_pad, max_rows, has_gray, group_tiles, 0, AdjointShared{smem, scale, x0, cot_tile});
}

// column_adjoint_block with Doppler shifts, as column_partial_shifted.
extern "C" __global__ void column_adjoint_shifted(const float* __restrict__ table, const int* __restrict__ list,
                                                  Layers ly, const double* __restrict__ weight,
                                                  const float* __restrict__ scale_all,
                                                  const float* __restrict__ x0_all, const double* __restrict__ cot,
                                                  const int* __restrict__ n_used_ptr, float* __restrict__ partial,
                                                  int ncol, int ntau, int nw, int nw_pad, int max_rows, int has_gray,
                                                  int group_tiles, int pad) {
  extern __shared__ float smem[];
  __shared__ float scale[kWave], x0[kWave], cot_tile[kWave];
  column_adjoint_block<true>(table, list, ly, weight, scale_all, x0_all, cot, n_used_ptr, partial, ncol, ntau, nw,
                             nw_pad, max_rows, has_gray, group_tiles, pad, AdjointShared{smem, scale, x0, cot_tile});
}

// out[row, lane] = sum over the groups of partial[group, row, lane], in order. Grid: ceil(n / blockDim.x) blocks,
// n = rows x lanes.
extern "C" __global__ void column_adjoint_reduce(const float* __restrict__ partial, double* __restrict__ out,
                                                 int n_groups, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double sum = 0.0;
  for (int b = 0; b < n_groups; ++b) sum += static_cast<double>(partial[static_cast<long long>(b) * n + i]);
  out[i] = sum;
}
