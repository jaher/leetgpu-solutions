// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// C[i] = A[i] + B[i] over an N x N matrix (row-major, contiguous = flat N*N).
// Vectorized: float4 loads/stores when total % 4 == 0; scalar fallback otherwise.
__global__ void matrix_add_f4(const float4* __restrict__ A, const float4* __restrict__ B,
                              float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void matrix_add(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int total = N * N;
    if (total % 4 == 0) {
        int n4 = total / 4;
        matrix_add_f4<<<(n4 + 255) / 256, 256>>>((const float4*)A, (const float4*)B,
                                                 (float4*)C, n4);
    } else {
        matrix_add<<<(total + 255) / 256, 256>>>(A, B, C, total);
    }
    cudaDeviceSynchronize();
}
