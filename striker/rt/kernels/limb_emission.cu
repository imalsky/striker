// Clear-sky thermal emission of the limb rays, summed over the rays (driven by limb_cuda.py).
// Kernels in launch order: limb_stencils, limb_compact, limb_pack, limb_partial, limb_reduce (and limb_chord_radius
// after a limb_partial that keeps the rays' optical depths). Reverse mode runs the first three again, then
// limb_adjoint and limb_adjoint_cells. No floating-point atomics, so results repeat bit for
// bit. emission() validates T and P; a NaN that reaches the kernels under jit gives NaN, as on the XLA path.

constexpr int kWidth = 4;              // cells blended per crossing
constexpr int kSlots = 4 * kWidth;     // table nodes per crossing before merging: 4 corners per cell
constexpr int kMaxSlots = 2 * kSlots;  // with Doppler shifts: each node at two pixels
constexpr int kWave = 16;              // wavelengths per lane in limb_partial
constexpr int kWarp = 32;
// Rays a row of limb_block's partial sums holds. The sums' order is fixed by it, not by the block's size:
// a block of blockDim.x rays writes blockDim.x / kSumRays rows.
constexpr int kSumRays = 128;
constexpr float kDtauMax = 1.0e30f;    // fast_transit's clip of dtau: keeps 0 x inf out of the products
constexpr float kTempFloor = 1.0f;     // K, fast_transit's floor of the crossing temperature in B(T)
constexpr double kLn10 = 2.302585092994045684;
constexpr long long kQuietNan = 0x7ff8000000000000LL;  // float64 bits
constexpr float kPlanckXMax = 88.7228f;  // expm1f(x) overflows above it, so fast_transit's B is 0 there
constexpr float kNegligible = 1.4901161193847656e-8f;  // 2^-26: s x 2^-26 is under a quarter of float32 s's ulp
constexpr float kTauEmit = 2.0f / 3.0f;  // rt.emission.TAU_EMIT: the optical depth of the emitting radius
constexpr int kHeadRows = 3;  // limb_adjoint's sums per crossing before its slots': offset, 1 / T, gray depth
// In reverse mode a slot carries, above these bits of its table node (and then of its offset in the tile), the
// crossing's first slot at the same pixel: limb_adjoint sums it against that one. 0 in a forward call.
constexpr int kRefShift = 24;
constexpr int kKeyMask = (1 << kRefShift) - 1;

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

// The slot of table node `key` among a crossing's n so far; a new node takes the next slot.
__device__ __forceinline__ int slot_of(int* node, int& n, int key) {
  int j = 0;
  while (j < n && node[j] != key) ++j;
  if (j == n) node[n++] = key;
  return j;
}

// One thread per crossing x = step * n_rays + ray: merge its cells' 16 corner nodes (each at two pixels with
// Doppler shifts) into distinct slots with float64 weights, and mark their table rows used. The weights compose
// each cell's bilinear (T, log P) corner weights with the crossing's normalized cell weights and ln 10 (and the
// two pixels' weights), so limb_partial forms ln dtau as one weighted sum of table rows plus an offset (the cells'
// low-pressure shifts and ln of the path length). fast_transit._limb_kernel blends the same terms in another
// order: the results differ by float32 rounding only, unless kappa itself leaves float32's range (exp(mix) over-
// or underflows in _limb_kernel, exp(mix + ln path) may not).
// A node of weight 0 gets no slot, unless keep: reverse mode needs them, since the derivative in such a weight is
// not 0 (a cell on a table node, a Doppler fraction of 0). So a call with keep can use more table rows. With keep
// a slot's node also carries the crossing's first slot at the same pixel (kRefShift). A crossing with no path takes
// no slot and marks no row.
// Grid: ceil(n_crossings / blockDim.x) blocks.
extern "C" __global__ void limb_stencils(Layout lay, Cells cells, Shifts sh, Stencils out, int* used,
                                         int n_crossings, int n_rays, int n_p, int pad, int keep) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n_crossings) return;
  const int n_slots = slot_count(pad);
  const int span = 2 * pad + 1;         // first pixels a slot can have in a staged row
  const int pixels = pad > 0 ? 2 : 1;   // pixels a cell's kappa blends
  int node[kMaxSlots];
  double weight[kMaxSlots];
#pragma unroll
  for (int j = 0; j < kMaxSlots; ++j) weight[j] = 0.0;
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
        if (v == 0.0 && !keep) continue;
        weight[slot_of(node, n, corner[k] * span + first + e)] += v;
      }
    }
    shift += static_cast<double>(what) * cells.shift[c];
    temp += what * cells.temp[c];
  }
  const float neg_inf = __uint_as_float(0xff800000u);  // NVRTC has no math.h INFINITY
  const float wsum = lay.wsum[x];
  // A NaN path length or temperature is kept, as on the XLA path (fmaxf would return the floor).
  const bool empty = wsum <= 0.0f;
  if (empty) n = 0;
  out.count[x] = n;
  out.offset[x] = empty ? neg_inf : static_cast<float>(shift + log(static_cast<double>(wsum)));
  const float t = empty ? kTempFloor : temp;
  out.inv_temp[x] = static_cast<float>(1.0 / static_cast<double>(t < kTempFloor ? kTempFloor : t));
  const int step = x / n_rays, ray = x % n_rays;
  for (int j = 0; j < n; ++j) {
    int ref = 0;
    if (keep) {
      while (node[ref] % span != node[j] % span) ++ref;
    }
    out.node[(step * n_slots + j) * n_rays + ray] = node[j] | (ref << kRefShift);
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
    const int key = s.node[k] & kKeyMask;
    const int ref = s.node[k] >> kRefShift;
    slots[k] = make_int2((remap[key / span] * stride + key % span) | (ref << kRefShift),
                         __float_as_int(s.weight[k]));
  }
}

// The cloud extinction of the crossings, for limb_partial_clouds. A crossing's cloud optical depth at a wavelength
// is the sum over its slots of weight x table[row, wavelength].
struct CloudSlots {
  const int* count;    // [step, ray] the crossing's slots to read: those after are empty
  const int2* slot;    // [step, slot, ray] (row of the table, weight [m] x the cloud's field [1/m] as float bits)
  const float* table;  // [row, wavelength] extinction per unit field
};

// partial[row, lam] = sum over the row's kSumRays rays of I area, in r_star^2 (the areas' unit) times
// W m^-2 Hz^-1 sr^-1; the block's rows are blockIdx.y * blockDim.x / kSumRays on. Each block stages the used table rows for its wavelengths in shared memory; each lane
// walks one ray's crossings, the near side of the limb top-down and then the far side back up, carrying its optical
// depth so far: its transmission is exp(-tau), as in _limb_kernel. (A running product of 1 + expm1(-dtau) is exactly 0
// in float32 from dtau ~ 17 on, and one of exp(-dtau) drifts by its roundings.)
// n_used[0] is the count of rows in list; max_rows is the most rows the launch may have memory for (the FFI
// launcher's limit): partial is NaN instead if n_used[0] is more. The table has nw + 2 pad wavelengths a row
// (nw_pad at least that). smem is the block's dynamic shared memory; pref, x0 and b_max its static [kWave] arrays.
// kClouds: each crossing also adds the extinction of its clouds, which depends on the wavelength: the sum over its
// cloud slots of weight x the slot's row of the clouds' table (_limb_kernel's klin term).
// kChord: the ray's whole optical depth is kept too, chord[(l2 * nt + level), lam], l2 = latitude x 2 + limb and
// level counted from the top (fast_transit.ray_sums' order), for limb_chord_radius. A ray whose emission is
// complete then goes on to its end, adding optical depths only: the sums' bits are those without kChord. n_l2 is
// the count of l2 and nt that of levels; with nt odd the middle pair's second ray is its first's copy (of weight
// 0 in a model's layout) and writes nothing.
// kBare (with kChord): the kept optical depth leaves out the heads' gray depths, which are then a hard surface's
// (an opaque deck): rt.emission.tau_radius takes the gas's and the clouds' depths and bounds the radius by the
// surface's own. The sums keep the gray depths.
// chord is not written if n_used[0] is over max_rows.
// Three ordered steps: stage the used table rows, walk each ray's crossings, then sum over the block.
// size-limit-ok: one kernel's body; split, its steps would share the tile and the per-lane sums by pointer.
template <bool kClouds, bool kChord, bool kBare>
__device__ __forceinline__ void limb_block(const float* __restrict__ table, const int* __restrict__ list,
                                           const int4* __restrict__ heads, const int2* __restrict__ slots,
                                           const int* __restrict__ steps, const double* __restrict__ area,
                                           const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                           const float* __restrict__ b_max_all, const int* __restrict__ n_used_ptr,
                                           CloudSlots cloud, double* __restrict__ partial,
                                           float* __restrict__ chord, int n_rays, int nw, int nw_pad, int max_rows,
                                           int pad, int n_cloud_slots, int nw_cloud, int nt, int n_l2, float* smem,
                                           float* pref, float* x0, float* b_max) {
  const int n_slots = slot_count(pad);
  const int width = kWave + 2 * pad;  // wavelengths staged per table row
  const int stride = width + 1;       // the row's stride in floats, odd against bank conflicts
  float* tile = smem;  // [n_used, stride] log10 kappa
  const int tid = threadIdx.x;
  const int lam0 = blockIdx.x * kWave;
  const int n_used = n_used_ptr[0];
  const int rows = blockDim.x / kSumRays;  // rows of partial the block writes
  double* mine = partial + (static_cast<long long>(blockIdx.y) * rows) * nw + lam0 + tid;  // [row] with stride nw
  if (n_used > max_rows) {  // the same for every thread of the block
    if (tid < kWave && lam0 + tid < nw) {
      for (int s = 0; s < rows; ++s) mine[static_cast<long long>(s) * nw] = __longlong_as_double(kQuietNan);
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
  float bare[kWave];  // kBare: the ray's optical depth without the heads' gray depths
#pragma unroll
  for (int j = 0; j < kWave; ++j) sum[j] = tau[j] = bare[j] = 0.0f;
  // The ray's later terms are each at most b_max x its transmission now (tau only grows; b_max bounds B over the
  // call's crossings, with margin). Once that is under a quarter of its sum's ulp (sum x 2^-26), or 0, at all of the
  // lane's wavelengths, adding them cannot change the float32 sum: the ray's remaining crossings are skipped. An
  // infinite or NaN b_max (the call has an inf or NaN input; inf x 0 is NaN) or a NaN sum never skips, so an inf or
  // NaN behind an opaque crossing still reaches the sum.
  const int n_steps = live ? steps[g] : 0;
  bool emitted = false;  // kChord: the ray's sum is complete, its optical depth is not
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
    float thin[kWave];  // kBare: the crossing's optical depth without the gray one
    if (kBare) {
#pragma unroll
      for (int j = 0; j < kWave; ++j) thin[j] = expf(mix[j] + off);
    }
    if (kClouds) {
      // mix becomes the crossing's optical depth: the gas's and the gray one, then each cloud slot's.
#pragma unroll
      for (int j = 0; j < kWave; ++j) mix[j] = expf(mix[j] + off) + gray;
      const int n_cloud = cloud.count[at];
      for (int c = 0; c < n_cloud; ++c) {
        const int2 slot = cloud.slot[(st * n_cloud_slots + c) * n_rays + g];
        const float w = __int_as_float(slot.y);
        if (w == 0.0f) continue;
        const float* row = cloud.table + static_cast<long long>(slot.x) * nw_cloud;
#pragma unroll
        for (int j = 0; j < kWave; ++j) mix[j] += w * row[min(lam0 + j, nw - 1)];
        if (kBare) {
#pragma unroll
          for (int j = 0; j < kWave; ++j) thin[j] += w * row[min(lam0 + j, nw - 1)];
        }
      }
    }
    if (kBare) {
#pragma unroll
      for (int j = 0; j < kWave; ++j) bare[j] += thin[j] > kDtauMax ? kDtauMax : thin[j];
    }
    if (kChord && emitted) {
      if (kBare) continue;  // the kept depth is bare's: tau has no reader left
#pragma unroll
      for (int j = 0; j < kWave; ++j) {
        const float raw = kClouds ? mix[j] : expf(mix[j] + off) + gray;
        tau[j] += raw > kDtauMax ? kDtauMax : raw;
      }
      continue;
    }
    bool still = false;
#pragma unroll
    for (int j = 0; j < kWave; ++j) {
      const float raw = kClouds ? mix[j] : expf(mix[j] + off) + gray;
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
    if (!still) {
      if (!kChord) break;
      emitted = true;
    }
  }
  if (kChord && live) {
    // Lanes take the rays (f, first or second ray of the pair, l2): the first ray is level f, the second nt - 1 - f.
    const int l2 = g % n_l2, f = g / (2 * n_l2);
    const int level = (g / n_l2) % 2 == 0 ? f : nt - 1 - f;
    if ((g / n_l2) % 2 == 0 || level > f) {
      float* out = chord + (static_cast<long long>(l2) * nt + level) * nw + lam0;
#pragma unroll
      for (int j = 0; j < kWave; ++j) {
        if (lam0 + j < nw) out[j] = kBare ? bare[j] : tau[j];
      }
    }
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
    const int warps = kSumRays / kWarp;
    for (int s = 0; s < rows; ++s) {
      double total = 0.0;
      for (int w = s * warps; w < (s + 1) * warps; ++w) total += warp_sum[w * kWave + tid];
      mine[static_cast<long long>(s) * nw] = total;
    }
  }
}

// The limb's sums without clouds: see limb_block.
// Grid (ceil(nw / kWave), ceil(n_rays / blockDim.x)); blockDim.x a multiple of kSumRays; partial has
// ceil(n_rays / blockDim.x) * blockDim.x / kSumRays rows; dynamic shared memory
// max(n_used * (kWave + 2 pad + 1) * 4, blockDim.x / 32 * kWave * 8) bytes, n_used[0] being the count of rows in
// list. Pointer parameters come before the int ones, as the FFI launcher (rt/_ffi.py) passes them.
extern "C" __global__ void limb_partial(const float* __restrict__ table, const int* __restrict__ list,
                                        const int4* __restrict__ heads, const int2* __restrict__ slots,
                                        const int* __restrict__ steps, const double* __restrict__ area,
                                        const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                        const float* __restrict__ b_max_all, const int* __restrict__ n_used_ptr,
                                        double* __restrict__ partial, int n_rays, int nw, int nw_pad, int max_rows,
                                        int pad) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<false, false, false>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr,
                                  CloudSlots{}, partial, nullptr, n_rays, nw, nw_pad, max_rows, pad, 0, 0, 0, 0, smem,
                                  pref, x0, b_max);
}

// As limb_partial, and chord keeps each ray's optical depth (limb_block's kChord): [n_l2 * nt, nw].
extern "C" __global__ void limb_partial_chord(const float* __restrict__ table, const int* __restrict__ list,
                                              const int4* __restrict__ heads, const int2* __restrict__ slots,
                                              const int* __restrict__ steps, const double* __restrict__ area,
                                              const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                              const float* __restrict__ b_max_all, const int* __restrict__ n_used_ptr,
                                              double* __restrict__ partial, float* __restrict__ chord, int n_rays,
                                              int nw, int nw_pad, int max_rows, int pad, int nt, int n_l2) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<false, true, false>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr,
                                 CloudSlots{}, partial, chord, n_rays, nw, nw_pad, max_rows, pad, 0, 0, nt, n_l2, smem,
                                 pref, x0, b_max);
}

// The limb's sums with clouds: as limb_partial, and each crossing adds its cloud slots (see CloudSlots).
// n_cloud_slots: the slots a crossing has room for; nw_cloud: the wavelengths a row of the clouds' table has
// (at least nw).
extern "C" __global__ void limb_partial_clouds(const float* __restrict__ table, const int* __restrict__ list,
                                               const int4* __restrict__ heads, const int2* __restrict__ slots,
                                               const int* __restrict__ steps, const double* __restrict__ area,
                                               const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                               const float* __restrict__ b_max_all,
                                               const int* __restrict__ n_used_ptr, CloudSlots cloud,
                                               double* __restrict__ partial, int n_rays, int nw, int nw_pad,
                                               int max_rows, int pad, int n_cloud_slots, int nw_cloud) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<true, false, false>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr,
                                 cloud, partial, nullptr, n_rays, nw, nw_pad, max_rows, pad, n_cloud_slots, nw_cloud,
                                 0, 0, smem, pref, x0, b_max);
}

// As limb_partial_clouds, and chord keeps each ray's optical depth (limb_block's kChord): [n_l2 * nt, nw].
extern "C" __global__ void limb_partial_clouds_chord(const float* __restrict__ table, const int* __restrict__ list,
                                                     const int4* __restrict__ heads, const int2* __restrict__ slots,
                                                     const int* __restrict__ steps, const double* __restrict__ area,
                                                     const float* __restrict__ pref_all,
                                                     const float* __restrict__ x0_all,
                                                     const float* __restrict__ b_max_all,
                                                     const int* __restrict__ n_used_ptr, CloudSlots cloud,
                                                     double* __restrict__ partial, float* __restrict__ chord,
                                                     int n_rays, int nw, int nw_pad, int max_rows, int pad,
                                                     int n_cloud_slots, int nw_cloud, int nt, int n_l2) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<true, true, false>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr, cloud,
                                partial, chord, n_rays, nw, nw_pad, max_rows, pad, n_cloud_slots, nw_cloud, nt, n_l2,
                                smem, pref, x0, b_max);
}

// As limb_partial_chord, and chord leaves out the heads' gray depths (limb_block's kBare).
extern "C" __global__ void limb_partial_bare(const float* __restrict__ table, const int* __restrict__ list,
                                             const int4* __restrict__ heads, const int2* __restrict__ slots,
                                             const int* __restrict__ steps, const double* __restrict__ area,
                                             const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                             const float* __restrict__ b_max_all, const int* __restrict__ n_used_ptr,
                                             double* __restrict__ partial, float* __restrict__ chord, int n_rays,
                                             int nw, int nw_pad, int max_rows, int pad, int nt, int n_l2) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<false, true, true>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr,
                                CloudSlots{}, partial, chord, n_rays, nw, nw_pad, max_rows, pad, 0, 0, nt, n_l2, smem,
                                pref, x0, b_max);
}

// As limb_partial_clouds_chord, and chord leaves out the heads' gray depths (limb_block's kBare).
extern "C" __global__ void limb_partial_clouds_bare(const float* __restrict__ table, const int* __restrict__ list,
                                                    const int4* __restrict__ heads, const int2* __restrict__ slots,
                                                    const int* __restrict__ steps, const double* __restrict__ area,
                                                    const float* __restrict__ pref_all,
                                                    const float* __restrict__ x0_all,
                                                    const float* __restrict__ b_max_all,
                                                    const int* __restrict__ n_used_ptr, CloudSlots cloud,
                                                    double* __restrict__ partial, float* __restrict__ chord,
                                                    int n_rays, int nw, int nw_pad, int max_rows, int pad,
                                                    int n_cloud_slots, int nw_cloud, int nt, int n_l2) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave];
  limb_block<true, true, true>(table, list, heads, slots, steps, area, pref_all, x0_all, b_max_all, n_used_ptr, cloud,
                               partial, chord, n_rays, nw, nw_pad, max_rows, pad, n_cloud_slots, nw_cloud, nt, n_l2,
                               smem, pref, x0, b_max);
}

// radius[lam] = the radius where the limb rays' optical depth reaches kTauEmit [m], as rt.emission.tau_radius forms
// it from chord (limb_block's kChord): per latitude and limb, between the last ray under kTauEmit and the next one
// (by the count of rays under it), log-linear in the optical depth, then the mean of r^2 around the limb.
// r_level: [nt] the levels' radii [m], top first. band: [n_l2 / 2] the limb arc of each latitude [rad].
// floor: [n_l2 + 1] the radius that bounds each (latitude, limb) from below (an opaque deck, or the core), then the
// core's own, taken where no ray reaches kTauEmit [m]. NaN if n_used[0] is over max_rows (chord is not written then).
// Grid: ceil(nw / blockDim.x) blocks; nt at least 2.
extern "C" __global__ void limb_chord_radius(const float* __restrict__ chord, const double* __restrict__ r_level,
                                             const double* __restrict__ band, const double* __restrict__ floor,
                                             const int* __restrict__ n_used_ptr, double* __restrict__ radius, int nw,
                                             int nt, int n_l2, int max_rows) {
  const int lam = blockIdx.x * blockDim.x + threadIdx.x;
  if (lam >= nw) return;
  if (n_used_ptr[0] > max_rows) {
    radius[lam] = __longlong_as_double(kQuietNan);
    return;
  }
  const double ln_emit = log(static_cast<double>(kTauEmit));
  double total = 0.0;
  for (int l2 = 0; l2 < n_l2; ++l2) {
    const float* tau = chord + static_cast<long long>(l2) * nt * nw + lam;  // the levels are nw apart
    int k = 0;
    for (int i = 0; i < nt; ++i) k += tau[static_cast<long long>(i) * nw] < kTauEmit ? 1 : 0;
    const int k1 = min(max(k, 1), nt - 1);
    const double t0 = static_cast<double>(tau[static_cast<long long>(k1 - 1) * nw]);
    const double t1 = static_cast<double>(tau[static_cast<long long>(k1) * nw]);
    const double l0 = log(t0 > 0.0 ? t0 : 1.0), l1 = log(t1 > 0.0 ? t1 : 1.0);
    // Linear where the upper ray is empty. A NaN stays one through the clip, as in jnp.clip.
    double f = t0 > 0.0 ? (ln_emit - l0) / (l1 > l0 ? l1 - l0 : 1.0) : static_cast<double>(kTauEmit) /
                                                                       (t1 > 0.0 ? t1 : 1.0);
    f = f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
    double r = r_level[k1 - 1] + f * (r_level[k1] - r_level[k1 - 1]);
    if (k >= nt) r = floor[n_l2];
    if (floor[l2] > r) r = floor[l2];
    total += r * r * band[l2 / 2];
  }
  radius[lam] = sqrt(total / 6.283185307179586477);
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

// One crossing at one wavelength, with limb_partial's arithmetic (its bits are fixed by saved results, so it keeps
// its own copy; the gradient tests compare the two through a float64 reference).
struct CrossingTerm {
  float gas;       // the gas's optical depth
  float depth;     // the crossing's: the gas's plus the gray one, clipped at kDtauMax
  bool clipped;    // whether the clip acted, so depth does not depend on the crossing
  float planck;    // B(T)
  float slope;     // dB / d(1 / T)
  float absorbed;  // 1 - exp(-depth)
  float passed;    // exp(-depth)
};

__device__ __forceinline__ CrossingTerm crossing_term(float ln_gas, float gray, float pref, float x0, float inv_t) {
  CrossingTerm t;
  t.gas = expf(ln_gas);
  const float raw = t.gas + gray;
  t.clipped = raw > kDtauMax;
  t.depth = t.clipped ? kDtauMax : raw;
  const float x = x0 * inv_t;
  const float ex = expf(-x);
  const bool small = x < 1.0f;
  const float r = recip(small ? expm1_series(x) : 1.0f - ex);
  const bool dark = x > kPlanckXMax;
  t.planck = dark ? 0.0f : pref * (small ? 1.0f : ex) * r;
  // dB/dx = -B / (1 - exp(-x)), and 1 / (1 - exp(-x)) = 1 + 1 / expm1(x).
  t.slope = dark ? 0.0f : -t.planck * x0 * (small ? r + 1.0f : r);
  // Each from the other where that keeps its relative accuracy.
  if (t.depth < 1.0f) {
    t.absorbed = -expm1_series(-t.depth);
    t.passed = 1.0f - t.absorbed;
  } else {
    t.passed = expf(-t.depth);
    t.absorbed = 1.0f - t.passed;
  }
  return t;
}

// Reverse mode of limb_partial and limb_reduce: for the cotangent cot [nw] of the limb sums, the cotangents of every
// crossing's packed values and of the rays' areas.
//   partial[group, step, row, ray] float32: row 0 the crossing's offset, 1 its 1 / T, 2 its gray depth, then one row
//     per slot's weight. Summed over the wavelengths of the group's tiles; limb_adjoint_cells sums the groups.
//     A slot that is the crossing's first at its pixel has the cotangent of its weight. Another has its cotangent
//     less that slot's, summed as that difference of the two table rows: the cotangents of the bracket weights
//     are differences between slots at one pixel, which would cancel in float32 where the table is smooth in T
//     and P.
//   by_ray[group, ray] float64: the area's.
// The heads and slots are limb_pack's of stencils made with keep, so a slot of weight 0 gets its cotangent.
//
// A ray's sum is I = sum_k B_k (1 - exp(-d_k)) T_k, T_k = exp(-tau_k) the transmission in front of crossing k. A
// lane walks its ray twice with the same arithmetic, as limb_partial walks it once. The first walk gives I and the
// crossing it stops at. The second takes each crossing's term off I again, which leaves what lies behind the
// crossing, I - P_k (P_k the sum through crossing k):
//   dI/dd_k = B_k T_{k+1} - (I - P_k),   dI/dB_k = (1 - exp(-d_k)) T_k.
// No per-crossing value is stored. I - P_k cancels, with an error of a few ulp of I, where the true value is at most
// b_max T_{k+1}: it is capped there, which keeps the error of d_k dI/dd_k under about 1e-6 of I. The crossings that
// limb_partial skips get 0: their cotangents are below b_max T_k, as their terms are.
// A lane keeps limb_partial's three arrays in registers and no more (the second walk reuses the sum's and mix's):
// with more registers fewer blocks fit a multiprocessor at once, and the walks take twice as long.
// Grid (ceil(tiles / group_tiles), ceil(n_rays / blockDim.x)); shared memory as limb_partial; partial starts at 0;
// n_steps is the longest ray's count of crossings.
// size-limit-ok: one kernel; split, its two walks would share the tile and every per-lane array by pointer.
extern "C" __global__ void limb_adjoint(const float* __restrict__ table, const int* __restrict__ list,
                                        const int4* __restrict__ heads, const int2* __restrict__ slots,
                                        const int* __restrict__ steps, const double* __restrict__ area,
                                        const float* __restrict__ pref_all, const float* __restrict__ x0_all,
                                        const float* __restrict__ b_max_all, const double* __restrict__ cot_all,
                                        const int* __restrict__ n_used_ptr, float* __restrict__ partial,
                                        double* __restrict__ by_ray, int n_rays, int nw, int nw_pad, int max_rows,
                                        int pad, int n_steps, int group_tiles) {
  extern __shared__ float smem[];
  __shared__ float pref[kWave], x0[kWave], b_max[kWave], cot[kWave];
  const int n_slots = slot_count(pad);
  const int per = kHeadRows + n_slots;  // rows of partial per crossing
  const int width = kWave + 2 * pad;
  const int stride = width + 1;
  float* tile = smem;
  const int tid = threadIdx.x;
  const int g = blockIdx.y * blockDim.x + tid;
  const bool live = g < n_rays;
  const long long rays = n_rays;
  const long long lane_rows = static_cast<long long>(n_steps) * per;
  // The lane's value of row r of crossing st is mine[(st * per + r) * rays].
  float* mine = partial + blockIdx.x * lane_rows * rays + g;
  const int n_used = n_used_ptr[0];
  if (n_used > max_rows) {  // the same for every thread of the block
    if (live) {
      for (long long r = 0; r < lane_rows; ++r) mine[r * rays] = __int_as_float(0x7fc00000);
      by_ray[blockIdx.x * rays + g] = __longlong_as_double(kQuietNan);
    }
    return;
  }
  const int my_steps = live ? steps[g] : 0;
  const float my_area = live ? static_cast<float>(area[g]) : 0.0f;
  const int n_tiles = (nw + kWave - 1) / kWave;
  const int t_end = min((static_cast<int>(blockIdx.x) + 1) * group_tiles, n_tiles);
  double to_area = 0.0;
  for (int t = blockIdx.x * group_tiles; t < t_end; ++t) {
    const int lam0 = t * kWave;
    for (int i = tid; i < n_used * width; i += blockDim.x) {
      const int u = i / width, j = i % width;
      tile[u * stride + j] = table[static_cast<long long>(list[u]) * nw_pad + min(lam0 + j, nw + 2 * pad - 1)];
    }
    if (tid < kWave) {
      const int lam = min(lam0 + tid, nw - 1);
      pref[tid] = pref_all[lam];
      x0[tid] = x0_all[lam];
      b_max[tid] = b_max_all[lam];
      cot[tid] = lam0 + tid < nw ? static_cast<float>(cot_all[lam]) : 0.0f;
    }
    __syncthreads();
    // The first walk: the ray's sum so far. The second: what is left of it behind the crossing.
    float sum[kWave], tau[kWave];
    int n_done = my_steps;  // the crossings the first walk takes before it stops
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
      for (int j = 0; j < kWave; ++j) {
        tau[j] = 0.0f;
        if (pass == 0) sum[j] = 0.0f;
      }
      for (int st = 0; st < n_done; ++st) {
        const int4 head = heads[st * n_rays + g];
        float mix[kWave];  // after a wavelength's term in the second walk: d / d ln(the gas's optical depth)
#pragma unroll
        for (int j = 0; j < kWave; ++j) mix[j] = 0.0f;
        for (int c = 0; c < head.z; ++c) {
          const int2 slot = slots[(st * n_slots + c) * n_rays + g];
          const float* row = tile + (slot.x & kKeyMask);
          const float w = __int_as_float(slot.y);
#pragma unroll
          for (int j = 0; j < kWave; ++j) mix[j] += w * row[j];
        }
        const float off = __int_as_float(head.x);
        const float inv_t = __int_as_float(head.y);
        const float gray = __int_as_float(head.w);
        float by_off = 0.0f, by_inv_t = 0.0f, by_gray = 0.0f;
        bool still = false;
#pragma unroll
        for (int j = 0; j < kWave; ++j) {
          const CrossingTerm term = crossing_term(mix[j] + off, gray, pref[j], x0[j], inv_t);
          const float tr = expf(-tau[j]);
          const float emitted = term.planck * term.absorbed * tr;
          tau[j] += term.depth;
          if (pass == 0) {
            sum[j] += emitted;
            still = still || !(b_max[j] * tr <= sum[j] * kNegligible);
          } else {
            sum[j] -= emitted;
            const float next = tr * term.passed;  // the transmission behind the crossing
            const float cap = b_max[j] * next;
            // (A NaN fails both comparisons and goes on, as on the XLA path.)
            const float behind = sum[j] > cap ? cap : (sum[j] < 0.0f ? 0.0f : sum[j]);
            const float seed = cot[j] * my_area;
            const float in_depth = term.clipped ? 0.0f : seed * (term.planck * next - behind);
            mix[j] = term.clipped ? 0.0f : in_depth * term.gas;
            by_gray += in_depth;
            by_off += mix[j];
            by_inv_t += seed * (term.absorbed * tr) * term.slope;
          }
        }
        if (pass == 0) {
          if (!still) {
            n_done = st + 1;
            break;
          }
          continue;
        }
        float* here = mine + static_cast<long long>(st) * per * rays;
        here[0] += by_off;
        here[rays] += by_inv_t;
        here[2 * rays] += by_gray;
        for (int c = 0; c < head.z; ++c) {
          const int at = slots[(st * n_slots + c) * n_rays + g].x;
          const float* row = tile + (at & kKeyMask);
          const int ref = at >> kRefShift;
          float by_weight = 0.0f;
          if (ref == c) {
#pragma unroll
            for (int j = 0; j < kWave; ++j) by_weight += mix[j] * row[j];
          } else {
            const float* first = tile + (slots[(st * n_slots + ref) * n_rays + g].x & kKeyMask);
#pragma unroll
            for (int j = 0; j < kWave; ++j) by_weight += mix[j] * (row[j] - first[j]);
          }
          here[(kHeadRows + c) * rays] += by_weight;
        }
      }
      if (pass == 0) {
        float in_area = 0.0f;
#pragma unroll
        for (int j = 0; j < kWave; ++j) in_area += cot[j] * sum[j];
        to_area += static_cast<double>(in_area);
      }
    }
    __syncthreads();
  }
  if (live) by_ray[blockIdx.x * rays + g] = to_area;
}

// The sum over the groups of one of limb_adjoint's sums, in order.
__device__ __forceinline__ double group_sum(const float* first, int n_groups, long long group_floats) {
  double sum = 0.0;
  for (int b = 0; b < n_groups; ++b) sum += static_cast<double>(first[b * group_floats]);
  return sum;
}

// limb_adjoint_cells' results: the cotangents of limb_stencils' float inputs, per crossing.
struct Cotangents {
  double* what;    // [step, ray, cell] the normalized weights'
  double* w_temp;  // [step, ray, cell] the cell's bracket weights', low-pressure shift's and temperature's: a cell's
  double* w_pres;  //   cotangent is the sum over the crossings it is in
  double* shift;
  double* temp;
  double* frac;    // [step, ray, cell] the Doppler fractions'; written only with pad > 0
  double* wsum;    // [step, ray] the path lengths'
  double* gray;    // [step, ray] the gray depths'
};

// Reverse mode of limb_stencils (with keep): from limb_adjoint's sums, the cotangents of each crossing's inputs.
// One thread per crossing x = step * n_rays + ray; it takes limb_stencils' slots in the same order.
// At each of a cell's pixels its shares of the four nodes sum to 1, and their derivatives in a bracket weight sum
// to 0. So a bracket weight's cotangent takes the slots' cotangents only less their pixel's first slot's, as
// limb_adjoint sums them; a normalized weight's and a Doppler fraction's also take the first slots' own.
// An empty crossing (no path) gives 0, except to its path length: _limb_kernel's optical depth there is that of a
// kappa of 1 / m times the path, whose derivative in the path is 1.
// Grid: ceil(n_crossings / blockDim.x) blocks.
extern "C" __global__ void limb_adjoint_cells(Layout lay, Cells cells, Shifts sh, const float* __restrict__ partial,
                                              Cotangents out, int n_crossings, int n_rays, int n_p, int pad,
                                              int n_groups, int n_steps) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n_crossings) return;
  const int per = kHeadRows + slot_count(pad);
  const int span = 2 * pad + 1;
  const int pixels = pad > 0 ? 2 : 1;
  const long long rays = n_rays;
  const long long group_floats = static_cast<long long>(n_steps) * per * rays;
  const float* mine = partial + static_cast<long long>(x / n_rays) * per * rays + x % n_rays;
  const double by_off = group_sum(mine, n_groups, group_floats);
  const double by_inv_t = group_sum(mine + rays, n_groups, group_floats);
  const double by_gray = group_sum(mine + 2 * rays, n_groups, group_floats);
  const float wsum = lay.wsum[x];
  const bool empty = wsum <= 0.0f;
  out.gray[x] = by_gray;
  out.wsum[x] = empty ? by_gray : by_off / static_cast<double>(wsum);
  float temp = 0.0f;
  for (int w = 0; w < kWidth; ++w) temp += lay.what[x * kWidth + w] * cells.temp[lay.cell[x * kWidth + w]];
  // 1 / max(T, 1 K): no slope below the floor.
  const double inv = 1.0 / static_cast<double>(temp < kTempFloor ? kTempFloor : temp);
  const double by_temp = temp < kTempFloor ? 0.0 : -by_inv_t * inv * inv;
  int node[kMaxSlots];
  int ref[kMaxSlots];     // the crossing's first slot at the slot's pixel
  double sum[kMaxSlots];  // limb_adjoint's sum for the slot: its cotangent, less its first slot's if it has one
  int n = 0;
  for (int w = 0; w < kWidth; ++w) {
    const int i = x * kWidth + w;
    if (empty) {
      out.what[i] = out.w_temp[i] = out.w_pres[i] = out.shift[i] = out.temp[i] = 0.0;
      if (pad > 0) out.frac[i] = 0.0;
      continue;
    }
    const int c = lay.cell[i];
    const double what = lay.what[i];
    const double wt = cells.w_temp[c];
    const double wp = cells.w_pres[c];
    const int lo = cells.m[c] * n_p + cells.q[c];
    const int corner[4] = {lo, lo + 1, lo + n_p, lo + n_p + 1};
    const double share[4] = {(1.0 - wt) * (1.0 - wp), (1.0 - wt) * wp, wt * (1.0 - wp), wt * wp};
    const double share_wt[4] = {-(1.0 - wp), -wp, 1.0 - wp, wp};
    const double share_wp[4] = {-(1.0 - wt), 1.0 - wt, -wt, wt};
    const int first = pad > 0 ? pad + sh.pixel[i] : 0;
    const double next = pad > 0 ? static_cast<double>(sh.frac[i]) : 0.0;
    double to_what = by_off * cells.shift[c] + by_temp * cells.temp[c];
    double to_wt = 0.0, to_wp = 0.0, to_frac = 0.0;
    for (int k = 0; k < 4; ++k) {
      for (int e = 0; e < pixels; ++e) {
        const int known = n;
        const int j = slot_of(node, n, corner[k] * span + first + e);
        if (j == known) {
          ref[j] = 0;
          while (node[ref[j]] % span != node[j] % span) ++ref[j];
          sum[j] = kLn10 * group_sum(mine + (kHeadRows + j) * rays, n_groups, group_floats);
        }
        const double past_first = ref[j] == j ? 0.0 : sum[j];
        const double whole = sum[ref[j]] + past_first;
        const double pixel = pad > 0 ? (e == 0 ? 1.0 - next : next) : 1.0;
        to_what += whole * share[k] * pixel;
        to_wt += past_first * share_wt[k] * pixel;
        to_wp += past_first * share_wp[k] * pixel;
        to_frac += whole * share[k] * (e == 0 ? -1.0 : 1.0);
      }
    }
    out.what[i] = to_what;
    out.w_temp[i] = what * to_wt;
    out.w_pres[i] = what * to_wp;
    out.shift[i] = what * by_off;
    out.temp[i] = what * by_temp;
    if (pad > 0) out.frac[i] = what * to_frac;
  }
}
