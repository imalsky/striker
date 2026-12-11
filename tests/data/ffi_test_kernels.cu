// Small kernels for tests/test_ffi_launch.py.

// out[i] = a[i] * w[0] + b[i]; one int32 scalar.
extern "C" __global__ void axpy(const float* __restrict__ a,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                float* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * w[0] + b[i];
}

// Two results, no scalars: one block of exactly as many threads as elements.
extern "C" __global__ void double_and_shift(const float* __restrict__ a,
                                            float* __restrict__ twice,
                                            float* __restrict__ shifted) {
  const int i = threadIdx.x;
  twice[i] = 2.0f * a[i];
  shifted[i] = a[i] + 1.0f;
}

// out[0] += sum_i p.a[i] * scale; the pointers come as a struct by value,
// and the result must start at zero.
struct Pair {
  const float* a;
  float* out;
};
extern "C" __global__ void accumulate(Pair p, int n, int scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(p.out, p.a[i] * static_cast<float>(scale));
}
