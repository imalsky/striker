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

// count[0] = value[0], after a delay: a launch that sizes its shared memory
// from count must wait for this write. count[1] is the delay loop's result
// (a linear congruential sequence), which keeps the loop in the kernel.
extern "C" __global__ void slow_count(const int* __restrict__ value,
                                      int* __restrict__ count, int spins) {
  unsigned x = static_cast<unsigned>(value[0]);
  for (int i = 0; i < spins; ++i) x = x * 1664525u + 1013904223u;
  count[1] = static_cast<int>(x);
  count[0] = value[0];
}

// out = (the dynamic shared memory of this launch [bytes], tag[0]). count is
// the operand the launcher sizes the memory from; the kernel does not read
// it.
extern "C" __global__ void shared_size(const int* __restrict__ count,
                                       const int* __restrict__ tag,
                                       int* __restrict__ out) {
  if (threadIdx.x != 0) return;
  unsigned bytes;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
  out[0] = static_cast<int>(bytes);
  out[1] = tag[0];
}
