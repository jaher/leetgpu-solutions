// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Sparse matrix-vector multiply (LeetGPU #18): A is passed as a DENSE M*N
// row-major buffer (nnz is informational only — the reference does a dense
// torch.matmul on the view). y[m] = sum_n A[m*N + n] * x[n].
//
// Design: one warp per row. Threads in a warp stride the row's N elements
// (coalesced), products reduced with warp shuffles (T37), lane 0 writes.
// Handles the perf shape (M=1000 rows x N=10000, 350k nnz) and tiny shapes.
__global__ void spmv_warp_kernel(const float* A, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= M) return;

    const float* a = A + (size_t)row * N;
    float acc = 0.0f;
    for (int i = lane; i < N; i += 32) acc += a[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// A, x, y are device pointers
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz) {
    (void)nnz;  // dense buffer; nnz is a hint only
    int warps_per_block = 8;
    int blocks = (M + warps_per_block - 1) / warps_per_block;
    spmv_warp_kernel<<<blocks, warps_per_block * 32>>>(A, x, y, M, N);
    cudaDeviceSynchronize();
}
