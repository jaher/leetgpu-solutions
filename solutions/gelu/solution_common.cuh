// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Exact (non-approximate) GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
// Bulk + tail (T59): the float4 path ALWAYS runs over the first N/4*4
// elements; when N % 4 != 0 a tiny tail kernel handles the remaining <4
// elements — the all-or-nothing `if (N % 4 == 0)` gate is gone (one
// leftover element never downgrades the whole array to scalar).
__global__ void gelu_f4_kernel(const float4* __restrict__ X, float4* __restrict__ Y, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = X[i];
        Y[i] = make_float4(0.5f * v.x * (1.0f + erff(v.x * 0.70710678118654752440f)),
                           0.5f * v.y * (1.0f + erff(v.y * 0.70710678118654752440f)),
                           0.5f * v.z * (1.0f + erff(v.z * 0.70710678118654752440f)),
                           0.5f * v.w * (1.0f + erff(v.w * 0.70710678118654752440f)));
    }
}

// scalar tail: at most 3 elements
__global__ void gelu_tail_kernel(const float* __restrict__ X, float* __restrict__ Y, int n4,
                                 int N) {
    int i = n4 * 4 + threadIdx.x;
    if (i < N) Y[i] = 0.5f * X[i] * (1.0f + erff(X[i] * 0.70710678118654752440f));
}

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    int n4 = N / 4;
    gelu_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)X, (float4*)Y, n4);
    int rem = N - n4 * 4;
    if (rem > 0)
        gelu_tail_kernel<<<1, 4>>>(X, Y, n4, N);
    cudaDeviceSynchronize();
}
