// Clear-sky thermal emission of the visible columns, summed over the disc (driven by column_cuda.py).
// Kernels in launch order: column_partial (column_partial_shifted with Doppler shifts), column_reduce. No
// floating-point atomics, so results repeat bit for bit.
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
