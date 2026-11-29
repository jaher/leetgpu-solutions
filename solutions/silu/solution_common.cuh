// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// SiLU (LeetGPU #52): output = x * sigmoid(x) = x / (1 + exp(-x)).
// Vectorized: float4 when N % 4 == 0; scalar fallback otherwise.
__global__ void silu_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                               int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = input[i];
        output[i] = make_float4(v.x / (1.0f + expf(-v.x)), v.y / (1.0f + expf(-v.y)),
                                v.z / (1.0f + expf(-v.z)), v.w / (1.0f + expf(-v.w)));
    }
}

__global__ void silu_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) output[i] = input[i] / (1.0f + expf(-input[i]));
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N % 4 == 0) {
        int n4 = N / 4;
        silu_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, n4);
    } else {
        silu_kernel<<<(N + 255) / 256, 256>>>(input, output, N);
    }
    cudaDeviceSynchronize();
}
