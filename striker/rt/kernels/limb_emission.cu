// Clear-sky thermal emission of the limb rays, summed over the rays (driven by limb_cuda.py).
// Kernels in launch order: limb_stencils, limb_compact, limb_partial, limb_reduce. No floating-point atomics, so
// results repeat bit for bit. Inputs are finite (emission() validates T and P).

constexpr int kWidth = 4;              // cells blended per crossing
constexpr int kSlots = 4 * kWidth;     // table nodes per crossing before merging: 4 corners per cell
constexpr int kWave = 16;              // wavelengths per lane in limb_partial
constexpr int kStride = kWave + 1;     // shared-memory row stride in floats, odd against bank conflicts
constexpr int kWarp = 32;
constexpr float kDtauMax = 1.0e30f;    // fast_transit's clip of dtau: keeps 0 x inf out of the products
constexpr float kTempFloor = 1.0f;     // K, fast_transit's floor of the crossing temperature in B(T)
constexpr double kLn10 = 2.302585092994045684;

// Per-call values of every crossing, laid out [row, pair] (and [row, slot, pair]), row = the crossing's place along
// its ray pair: the near side top-down, then the far side back up.
struct Stencils {
  int* count;       // table nodes in the crossing's sum
  int* node;        // [kSlots] table rows (m * n_p + q)
  float* weight;    // [kSlots] their weights, ln 10 folded in
  float* offset;    // sum of the cells' ln kappa shifts plus ln(path length); -inf for an empty crossing
  float* inv_temp;  // 1 / max(T, 1 K) [1/K]
};

// Geometry of the crossings, the same every call: [row, pair, cell] (and [row, pair]).
struct Layout {
  const int* cell;    // the cells blended (index into the cell arrays)
  const float* what;  // their normalized weights
  const float* wsum;  // [row, pair] total weight: the path length [m]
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

// One thread per crossing x = row * n_pairs + pair: merge its cells' 16 corner nodes into distinct table rows with
// float64 weights, and mark those rows used. The weights compose each cell's bilinear (T, log P) corner weights with
// the crossing's normalized cell weights and ln 10, so limb_partial forms ln dtau as one weighted sum of table rows
// plus an offset (the cells' low-pressure shifts and ln of the path length). fast_transit._limb_kernel blends the
// same terms in another order: the results differ by float32 rounding only, unless kappa itself leaves float32's
// range (exp(mix) over- or underflows in _limb_kernel, exp(mix + ln path) may not).
// Grid: ceil(n_crossings / blockDim.x) blocks.
extern "C" __global__ void limb_stencils(Layout lay, Cells cells, Stencils out, int* used, int n_crossings,
                                         int n_pairs, int n_p) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n_crossings) return;
  int node[kSlots];
  double weight[kSlots];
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
    for (int k = 0; k < 4; ++k) {
      const double v = static_cast<double>(what) * share[k] * kLn10;
      if (v == 0.0) continue;
      int j = 0;
      while (j < n && node[j] != corner[k]) ++j;
      if (j == n) {
        node[n] = corner[k];
        weight[n] = 0.0;
        ++n;
      }
      weight[j] += v;
    }
    shift += static_cast<double>(what) * cells.shift[c];
    temp += what * cells.temp[c];
  }
  const float neg_inf = __uint_as_float(0xff800000u);  // NVRTC has no math.h INFINITY
  const float wsum = lay.wsum[x];
  const bool empty = !(wsum > 0.0f);
  out.count[x] = empty ? 0 : n;
  out.offset[x] = empty ? neg_inf : static_cast<float>(shift + log(static_cast<double>(wsum)));
  out.inv_temp[x] = static_cast<float>(1.0 / static_cast<double>(fmaxf(empty ? kTempFloor : temp, kTempFloor)));
  const int row = x / n_pairs, pair = x % n_pairs;
  for (int j = 0; j < n; ++j) {
    out.node[(row * kSlots + j) * n_pairs + pair] = node[j];
    out.weight[(row * kSlots + j) * n_pairs + pair] = static_cast<float>(weight[j]);
    used[node[j]] = 1;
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

// partial[blockIdx.y, lam] = sum over the block's ray pairs of I_a area_a + I_b area_b, in r_star^2 (the areas'
// unit) times W m^-2 Hz^-1 sr^-1. Each block stages the used table rows for its kWave wavelengths in shared memory;
// each lane walks one ray pair's crossings, the near side of the limb top-down and then the far side back up,
// carrying each ray's optical depth so far: its transmission is exp(-tau), as in _limb_kernel. (A running product of
// 1 + expm1(-dtau) is exactly 0 in float32 from dtau ~ 17 on, and one of exp(-dtau) drifts by its roundings.)
// Grid (ceil(nw / kWave), ceil(pairs / blockDim.x)); blockDim.x a multiple of 32; dynamic shared memory
// max(n_used * kStride * 4, blockDim.x / 32 * kWave * 8) bytes.
extern "C" __global__ void limb_partial(const float* __restrict__ table, const int* __restrict__ list,
                                        const int* __restrict__ remap, Stencils s, const int* __restrict__ on_ray_a,
                                        const double* __restrict__ area, const float* __restrict__ pref_all,
                                        const float* __restrict__ x0_all, double* __restrict__ partial, int n_used,
                                        int n_pairs, int rows, int nw, int nw_pad) {
  extern __shared__ float smem[];
  float* tile = smem;  // [n_used, kStride] log10 kappa
  const int tid = threadIdx.x;
  const int lam0 = blockIdx.x * kWave;
  for (int i = tid; i < n_used * kWave; i += blockDim.x) {
    const int u = i / kWave, j = i % kWave;
    tile[u * kStride + j] = table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw - 1)];
  }
  __syncthreads();
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < n_pairs;
  const int gc = live ? g : n_pairs - 1;
  float pref[kWave], x0[kWave], ia[kWave], ib[kWave], taua[kWave], taub[kWave];
#pragma unroll
  for (int j = 0; j < kWave; ++j) {
    const int lam = min(lam0 + j, nw - 1);
    pref[j] = pref_all[lam];
    x0[j] = x0_all[lam];
    ia[j] = ib[j] = 0.0f;
    taua[j] = taub[j] = 0.0f;
  }
  // Once a ray's transmission exp(-tau) is exactly 0 at all of the lane's wavelengths it stays 0 (tau only grows),
  // and its remaining crossings add exactly 0 if B is finite (limb_cuda checks it is): they are skipped.
  bool open_a = true, open_b = true;
  for (int r = 0; r < rows; ++r) {
    const int at = r * n_pairs + gc;
    const bool a = on_ray_a[at] != 0;
    if (!(a ? open_a : open_b)) continue;
    float mix[kWave];
#pragma unroll
    for (int j = 0; j < kWave; ++j) mix[j] = 0.0f;
    const int n = s.count[at];
    for (int c = 0; c < n; ++c) {
      const int k = (r * kSlots + c) * n_pairs + gc;
      const float* row = tile + remap[s.node[k]] * kStride;
      const float w = s.weight[k];
#pragma unroll
      for (int j = 0; j < kWave; ++j) mix[j] += w * row[j];
    }
    const float off = s.offset[at];
    const float inv_t = s.inv_temp[at];
    float still = 0.0f;
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float d = fminf(expf(mix[j] + off), kDtauMax);
      const float b = pref[j] / expm1f(x0[j] * inv_t);
      const float tau = a ? taua[j] : taub[j];
      const float tr = expf(-tau);
      const float term = b * -expm1f(-d) * tr;
      still = fmaxf(still, tr);
      if (a) {
        ia[j] += term;
        taua[j] = tau + d;
      } else {
        ib[j] += term;
        taub[j] = tau + d;
      }
    }
    if (a) {
      open_a = still > 0.0f;
    } else {
      open_b = still > 0.0f;
    }
  }
  // Fixed-order sums over the block's pairs: across a warp by shuffles, then across warps.
  __syncthreads();
  double* warp_sum = reinterpret_cast<double*>(smem);  // [warps, kWave], reusing the tile
  const double a0 = live ? area[g * 2] : 0.0;
  const double a1 = live ? area[g * 2 + 1] : 0.0;
#pragma unroll
  for (int j = 0; j < kWave; ++j) {
    double v = static_cast<double>(ia[j]) * a0 + static_cast<double>(ib[j]) * a1;
    for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid % kWarp == 0) warp_sum[(tid / kWarp) * kWave + j] = v;
  }
  __syncthreads();
  if (tid < kWave && lam0 + tid < nw) {
    double sum = 0.0;
    for (int w = 0; w < static_cast<int>(blockDim.x / kWarp); ++w) sum += warp_sum[w * kWave + tid];
    partial[static_cast<long long>(blockIdx.y) * nw + lam0 + tid] = sum;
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
