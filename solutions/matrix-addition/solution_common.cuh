// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// C[i] = A[i] + B[i] over an N x N matrix (row-major, contiguous = flat N*N).
// Bulk + tail (T59): the float4 path ALWAYS runs over the first total/4*4
// elements (the flat stream is 1-D even though the matrix is 2-D); when
// total % 4 != 0 a tiny tail kernel handles the remaining <4 elements —
// the all-or-nothing `if (total % 4 == 0)` gate is gone (one leftover
// element never downgrades the whole matrix to scalar).
__global__ void matrix_add_f4(const float4* __restrict__ A, const float4* __restrict__ B,
                              float4* __restrict__ C, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = A[i], b = B[i];
        C[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// scalar tail: at most 3 elements
__global__ void matrix_add_tail(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int n4, int total) {
    int i = n4 * 4 + threadIdx.x;
    if (i < total) C[i] = A[i] + B[i];
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int total = N * N;
    int n4 = total / 4;
    matrix_add_f4<<<(n4 + 255) / 256, 256>>>((const float4*)A, (const float4*)B, (float4*)C,
                                             n4);
    int rem = total - n4 * 4;
    if (rem > 0)
        matrix_add_tail<<<1, 4>>>(A, B, C, n4, total);
    cudaDeviceSynchronize();
}
