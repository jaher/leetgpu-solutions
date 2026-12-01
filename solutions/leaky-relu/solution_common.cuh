// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Leaky ReLU with alpha = 0.01: f(x) = x if x > 0, else 0.01 * x.
// Bulk + tail (T59): the float4 path ALWAYS runs over the first N/4*4
// elements; when N % 4 != 0 a tiny tail kernel handles the remaining <4
// elements — the all-or-nothing `if (N % 4 == 0)` gate is gone (one
// leftover element never downgrades the whole array to scalar).
__global__ void leaky_relu_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                                     int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = input[i];
        output[i] = make_float4(v.x > 0.0f ? v.x : 0.01f * v.x, v.y > 0.0f ? v.y : 0.01f * v.y,
                                v.z > 0.0f ? v.z : 0.01f * v.z, v.w > 0.0f ? v.w : 0.01f * v.w);
    }
}

// scalar tail: at most 3 elements
__global__ void leaky_relu_tail_kernel(const float* __restrict__ input, float* __restrict__ output,
                                       int n4, int N) {
    int i = n4 * 4 + threadIdx.x;
    if (i < N) output[i] = input[i] > 0.0f ? input[i] : 0.01f * input[i];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int n4 = N / 4;
    leaky_relu_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, n4);
    int rem = N - n4 * 4;
    if (rem > 0)
        leaky_relu_tail_kernel<<<1, 4>>>(input, output, n4, N);
    cudaDeviceSynchronize();
}
