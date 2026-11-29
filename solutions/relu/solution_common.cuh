// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// ReLU (LeetGPU #21): output[i] = max(input[i], 0). Vectorized: float4
// loads/stores when N % 4 == 0; scalar fallback otherwise.
__global__ void relu_f4_kernel(const float4* __restrict__ input, float4* __restrict__ output,
                               int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = input[i];
        output[i] = make_float4(v.x > 0.0f ? v.x : 0.0f, v.y > 0.0f ? v.y : 0.0f,
                                v.z > 0.0f ? v.z : 0.0f, v.w > 0.0f ? v.w : 0.0f);
    }
}

__global__ void relu_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) output[i] = input[i] > 0.0f ? input[i] : 0.0f;
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N % 4 == 0) {
        int n4 = N / 4;
        relu_f4_kernel<<<(n4 + 255) / 256, 256>>>((const float4*)input, (float4*)output, n4);
    } else {
        relu_kernel<<<(N + 255) / 256, 256>>>(input, output, N);
    }
    cudaDeviceSynchronize();
}
