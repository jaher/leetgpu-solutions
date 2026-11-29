// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Vector Addition (LeetGPU #1): C = A + B elementwise, fp32.
// Vectorized: float4 loads/stores when N % 4 == 0 (128-bit transactions,
// 4x fewer issued loads); scalar grid-stride fallback otherwise.
__global__ void vector_add_f4(const float4* __restrict__ A, const float4* __restrict__ B,
                              float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void vector_add(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    if (N % 4 == 0) {
        int n4 = N / 4;
        int threadsPerBlock = 256;
        int blocksPerGrid = (n4 + threadsPerBlock - 1) / threadsPerBlock;
        vector_add_f4<<<blocksPerGrid, threadsPerBlock>>>((const float4*)A, (const float4*)B,
                                                          (float4*)C, n4);
    } else {
        int threadsPerBlock = 256;
        int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
        vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    }
    cudaDeviceSynchronize();
}
