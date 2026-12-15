// Clear-sky thermal emission of the limb rays, summed over the rays (driven by limb_cuda.py).
// Kernels in launch order: limb_stencils, limb_compact, limb_pack, limb_partial, limb_reduce. No floating-point atomics, so
// results repeat bit for bit. emission() validates T and P; a NaN that reaches the kernels under jit gives NaN, as on
// the XLA path.

constexpr int kWidth = 4;              // cells blended per crossing
constexpr int kSlots = 4 * kWidth;     // table nodes per crossing before merging: 4 corners per cell
constexpr int kMaxSlots = 2 * kSlots;  // with Doppler shifts: each node at two pixels
constexpr int kWave = 16;              // wavelengths per lane in limb_partial
constexpr int kWarp = 32;
constexpr float kDtauMax = 1.0e30f;    // fast_transit's clip of dtau: keeps 0 x inf out of the products
constexpr float kTempFloor = 1.0f;     // K, fast_transit's floor of the crossing temperature in B(T)
constexpr double kLn10 = 2.302585092994045684;
constexpr long long kQuietNan = 0x7ff8000000000000LL;  // float64 bits
constexpr float kPlanckXMax = 88.7228f;  // expm1f(x) overflows above it, so fast_transit's B is 0 there
constexpr float kNegligible = 1.4901161193847656e-8f;  // 2^-26: s x 2^-26 is under a quarter of float32 s's ulp

// Doppler shifts (pad > 0 in every kernel; pad = 0 is none): the table has pad more wavelengths on each side, a
// staged table row holds kWave + 2 pad of them, and a cell's ln kappa at wavelength j blends the row's pixels
// j + pixel and j + pixel + 1 by the cell's fraction, as fast_transit.doppler_rows does. A crossing's slot is then a
// table row at one pixel, and a crossing has up to kMaxSlots of them instead of kSlots.
__device__ __forceinline__ int slot_count(int pad) { return pad > 0 ? kMaxSlots : kSlots; }

// Per-call values of every crossing, laid out [step, ray] (and [step, slot, ray]), step = the crossing's place along
// its ray: the near side of the limb top-down, then the far side back up.
struct Stencils {
  int* count;       // slots in the crossing's sum
  int* node;        // [slot_count] table row (m * n_p + q) x (2 pad + 1) + the slot's first pixel in the staged row
  float* weight;    // [slot_count] their weights, ln 10 folded in
  float* offset;    // sum of the cells' ln kappa shifts plus ln(path length); -inf for an empty crossing
  float* inv_temp;  // 1 / max(T, 1 K) [1/K]
};

// Geometry of the crossings, the same every call: [step, ray, cell] (and [step, ray]).
struct Layout {
  const int* cell;    // the cells blended (index into the cell arrays)
  const float* what;  // their normalized weights
  const float* wsum;  // [step, ray] total weight: the path length [m]
};

// Per-call table brackets of every cell (TableOpacity.prepare).
struct Cells {
  const int* m;          // T index of the lower corner
  const int* q;          // log P index of the lower corner
  const float* w_temp;   // weight toward m + 1
  const float* w_pres;   // weight toward q + 1
  const float* shift;    // ln kappa shift below the table's lowest pressure
  const float* temp;     // temperature [K]
};

// Per-call Doppler shifts of every crossing's cells, [step, ray, cell]; read only with pad > 0.
struct Shifts {
  const int* pixel;   // whole pixels the cell's kappa is shifted by, in [-pad, pad - 1]
  const float* frac;  // weight of the next pixel
};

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

// 1 / y for normal |y| < 2^126: the hardware's approximation and one Newton step, within 1 ulp, without the
// slow path of a division.
__device__ __forceinline__ float recip(float y) {
  const float r = __fdividef(1.0f, y);
  return fmaf(r, fmaf(-y, r, 1.0f), r);
}

// One thread per crossing x = step * n_rays + ray: merge its cells' 16 corner nodes (each at two pixels with
// Doppler shifts) into distinct slots with float64 weights, and mark their table rows used. The weights compose
// each cell's bilinear (T, log P) corner weights with the crossing's normalized cell weights and ln 10 (and the
// two pixels' weights), so limb_partial forms ln dtau as one weighted sum of table rows plus an offset (the cells'
// low-pressure shifts and ln of the path length). fast_transit._limb_kernel blends the same terms in another
// order: the results differ by float32 rounding only, unless kappa itself leaves float32's range (exp(mix) over-
// or underflows in _limb_kernel, exp(mix + ln path) may not).
// Grid: ceil(n_crossings / blockDim.x) blocks.
extern "C" __global__ void limb_stencils(Layout lay, Cells cells, Shifts sh, Stencils out, int* used,
                                         int n_crossings, int n_rays, int n_p, int pad) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n_crossings) return;
  const int n_slots = slot_count(pad);
  const int span = 2 * pad + 1;         // first pixels a slot can have in a staged row
  const int pixels = pad > 0 ? 2 : 1;   // pixels a cell's kappa blends
  int node[kMaxSlots];
  double weight[kMaxSlots];
  int n = 0;
  double shift = 0.0;
  float temp = 0.0f;
  for (int w = 0; w < kWidth; ++w) {
    const int c = lay.cell[x * kWidth + w];
    const float what = lay.what[x * kWidth + w];
    const double wt = cells.w_temp[c];
    const double wp = cells.w_pres[c];
    const int lo = cells.m[c] * n_p + cells.q[c];
    const int corner[4] = {lo, lo + 1, lo + n_p, lo + n_p + 1};
    const double share[4] = {(1.0 - wt) * (1.0 - wp), (1.0 - wt) * wp, wt * (1.0 - wp), wt * wp};
    const int first = pad > 0 ? pad + sh.pixel[x * kWidth + w] : 0;
    const double next = pad > 0 ? static_cast<double>(sh.frac[x * kWidth + w]) : 0.0;
    for (int k = 0; k < 4; ++k) {
      const double both = static_cast<double>(what) * share[k] * kLn10;
      for (int e = 0; e < pixels; ++e) {
        const double v = pad > 0 ? both * (e == 0 ? 1.0 - next : next) : both;
        if (v == 0.0) continue;
        const int key = corner[k] * span + first + e;
        int j = 0;
        while (j < n && node[j] != key) ++j;
        if (j == n) {
          node[n] = key;
          weight[n] = 0.0;
          ++n;
        }
        weight[j] += v;
      }
    }
    shift += static_cast<double>(what) * cells.shift[c];
    temp += what * cells.temp[c];
  }
  const float neg_inf = __uint_as_float(0xff800000u);  // NVRTC has no math.h INFINITY
  const float wsum = lay.wsum[x];
  // A NaN path length or temperature is kept, as on the XLA path (fmaxf would return the floor).
  const bool empty = wsum <= 0.0f;
  out.count[x] = empty ? 0 : n;
  out.offset[x] = empty ? neg_inf : static_cast<float>(shift + log(static_cast<double>(wsum)));
  const float t = empty ? kTempFloor : temp;
  out.inv_temp[x] = static_cast<float>(1.0 / static_cast<double>(t < kTempFloor ? kTempFloor : t));
  const int step = x / n_rays, ray = x % n_rays;
  for (int j = 0; j < n; ++j) {
    out.node[(step * n_slots + j) * n_rays + ray] = node[j];
    out.weight[(step * n_slots + j) * n_rays + ray] = static_cast<float>(weight[j]);
    used[node[j] / span] = 1;
  }
}

// Numbers the used table rows in order: remap[row] (or -1) and list[k]; n_used[0] their count. One thread: a table
// has ~1400 rows.
extern "C" __global__ void limb_compact(const int* used, int* remap, int* list, int* n_used, int n_nodes) {
  int k = 0;
  for (int r = 0; r < n_nodes; ++r) {
    remap[r] = used[r] ? k : -1;
    if (used[r]) list[k++] = r;
  }
  n_used[0] = k;
}

// Packs each crossing for limb_partial: heads[x] = (offset, 1 / T, count, gray) and its slots (offset of the slot's
// first pixel in the tile, weight), the table rows renumbered as the tile's. gray[x] is an optical depth added to
// the gas's (a gray cloud); it is read only with has_gray, and is 0 without. One thread per crossing
// x = step * n_rays + ray.
extern "C" __global__ void limb_pack(Stencils s, const float* __restrict__ gray, const int* __restrict__ remap,
                                     int4* __restrict__ heads, int2* __restrict__ slots, int n_crossings,
                                     int n_rays, int has_gray, int pad) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n_crossings) return;
  const int n_slots = slot_count(pad);
  const int span = 2 * pad + 1;
  const int stride = kWave + span;  // limb_partial's row stride
  const int n = s.count[x];
  heads[x] = make_int4(__float_as_int(s.offset[x]), __float_as_int(s.inv_temp[x]), n,
                       __float_as_int(has_gray ? gray[x] : 0.0f));
  const int step = x / n_rays, ray = x % n_rays;
  for (int c = 0; c < n; ++c) {
    const int k = (step * n_slots + c) * n_rays + ray;
    slots[k] = make_int2(remap[s.node[k] / span] * stride + s.node[k] % span, __float_as_int(s.weight[k]));
  }
}

// partial[blockIdx.y, lam] = sum over the block's rays of I area, in r_star^2 (the areas' unit) times
// W m^-2 Hz^-1 sr^-1. Each block stages the used table rows for its wavelengths in shared memory; each lane
// walks one ray's crossings, the near side of the limb top-down and then the far side back up, carrying its optical
// depth so far: its transmission is exp(-tau), as in _limb_kernel. (A running product of 1 + expm1(-dtau) is exactly 0
// in float32 from dtau ~ 17 on, and one of exp(-dtau) drifts by its roundings.)
// Grid (ceil(nw / kWave), ceil(n_rays / blockDim.x)); blockDim.x a multiple of 32; dynamic shared memory
// max(n_used * (kWave + 2 pad + 1) * 4, blockDim.x / 32 * kWave * 8) bytes, n_used[0] being the count of rows in
// list. max_rows is the most rows the launch may have memory for (the FFI launcher's limit): partial is NaN instead
// if n_used[0] is more. The table has nw + 2 pad wavelengths a row (nw_pad at least that).
// Pointer parameters come before the int ones, as the FFI launcher (rt/_ffi.py) passes them.
// Three ordered steps: stage the used table rows, walk each ray's crossings, then sum over the block.
// size-limit-ok: one kernel; split, its steps would share the tile and the per-lane sums by pointer.
extern "C" __global__ void limb_partial(const float* __restrict__ table, const int* __restrict__ list,
                                        const int4* __restrict__ heads, const int2* __restrict__ slots,
                                        const int* __restrict__ steps, const double* __restrict__ area,
                                        const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                        const float* __restrict__ b_max_all, const int* __restrict__ n_used_ptr,
                                        double* __restrict__ partial, int n_rays, int nw, int nw_pad, int max_rows,
                                        int pad) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  const int n_slots = slot_count(pad);
  const int width = kWave + 2 * pad;  // wavelengths staged per table row
  const int stride = width + 1;       // the row's stride in floats, odd against bank conflicts
  float* tile = smem;  // [n_used, stride] log10 kappa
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
    tile[u * stride + j] = table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw + 2 * pad - 1)];
  }
  if (tid < kWave) {
    const int lam = min(lam0 + tid, nw - 1);
    pref[tid] = pref_all[lam];
    x0[tid] = x0_all[lam];
    b_max[tid] = b_max_all[lam];
  }
  __syncthreads();
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < n_rays;
  float sum[kWave], tau[kWave];
#pragma unroll
  for (int j = 0; j < kWave; ++j) sum[j] = tau[j] = 0.0f;
  // The ray's later terms are each at most b_max x its transmission now (tau only grows; b_max bounds B over the
  // call's crossings, with margin). Once that is under a quarter of its sum's ulp (sum x 2^-26), or 0, at all of the
  // lane's wavelengths, adding them cannot change the float32 sum: the ray's remaining crossings are skipped. An
  // infinite or NaN b_max (the call has an inf or NaN input; inf x 0 is NaN) or a NaN sum never skips, so an inf or
  // NaN behind an opaque crossing still reaches the sum.
  const int n_steps = live ? steps[g] : 0;
  for (int st = 0; st < n_steps; ++st) {
    const int at = st * n_rays + g;
    const int4 head = heads[at];
    float mix[kWave];
#pragma unroll
    for (int j = 0; j < kWave; ++j) mix[j] = 0.0f;
    for (int c = 0; c < head.z; ++c) {
      const int2 slot = slots[(st * n_slots + c) * n_rays + g];
      const float* row = tile + slot.x;
      const float w = __int_as_float(slot.y);
#pragma unroll
      for (int j = 0; j < kWave; ++j) mix[j] += w * row[j];
    }
    const float off = __int_as_float(head.x);
    const float inv_t = __int_as_float(head.y);
    const float gray = __int_as_float(head.w);  // 0 without a gray cloud: the sum below is then the gas's bits
    bool still = false;
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float raw = expf(mix[j] + off) + gray;
      const float d = raw > kDtauMax ? kDtauMax : raw;  // NaN stays NaN, as in jnp.minimum (not so fminf)
      // B = pref / expm1(x), x = h nu / k T; from x = 1 on as pref e / (1 - e), e = exp(-x), whose 1 - e
      // keeps float32 accuracy there (as 1 - exp(-d) below).
      const float x = x0[j] * inv_t;
      const float ex = expf(-x);
      const bool small = x < 1.0f;
      const float b = x > kPlanckXMax ? 0.0f
                                      : pref[j] * (small ? 1.0f : ex) * recip(small ? expm1_series(x) : 1.0f - ex);
      const float tr = expf(-tau[j]);
      const float absorbed = d < 1.0f ? -expm1_series(-d) : 1.0f - expf(-d);  // 1 - exp(-d)
      sum[j] += b * absorbed * tr;
      tau[j] += d;
      still = still || !(b_max[j] * tr <= sum[j] * kNegligible);
    }
    if (!still) break;
  }
  // Fixed-order sums over the block's rays: across a warp by shuffles, then across warps.
  __syncthreads();
  double* warp_sum = reinterpret_cast<double*>(smem);  // [warps, kWave], reusing the tile
  const double a = live ? area[g] : 0.0;
#pragma unroll
  for (int j = 0; j < kWave; ++j) {
    double v = static_cast<double>(sum[j]) * a;
    for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid % kWarp == 0) warp_sum[(tid / kWarp) * kWave + j] = v;
  }
  __syncthreads();
  if (tid < kWave && lam0 + tid < nw) {
    double total = 0.0;
    for (int w = 0; w < static_cast<int>(blockDim.x / kWarp); ++w) total += warp_sum[w * kWave + tid];
    partial[static_cast<long long>(blockIdx.y) * nw + lam0 + tid] = total;
  }
}

// total[lam] = sum over b of partial[b, lam], in order. Grid: ceil(nw / blockDim.x) blocks.
extern "C" __global__ void limb_reduce(const double* __restrict__ partial, double* __restrict__ total, int n_blocks,
                                       int nw) {
  const int lam = blockIdx.x * blockDim.x + threadIdx.x;
  if (lam >= nw) return;
  double sum = 0.0;
  for (int b = 0; b < n_blocks; ++b) sum += partial[static_cast<long long>(b) * nw + lam];
  total[lam] = sum;
}
