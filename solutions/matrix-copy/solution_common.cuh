// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Copy an N x N matrix (row-major, contiguous = flat N*N).
// Vectorized: float4 when total % 4 == 0; scalar fallback otherwise.
__global__ void copy_matrix_f4(const float4* __restrict__ A, float4* __restrict__ B, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) B[i] = A[i];
}

__global__ void copy_matrix_kernel(const float* __restrict__ A, float* __restrict__ B, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) B[i] = A[i];
}

// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
    int total = N * N;
    if (total % 4 == 0) {
        int n4 = total / 4;
        copy_matrix_f4<<<(n4 + 255) / 256, 256>>>((const float4*)A, (float4*)B, n4);
    } else {
        copy_matrix_kernel<<<(total + 255) / 256, 256>>>(A, B, total);
    }
    cudaDeviceSynchronize();
}
