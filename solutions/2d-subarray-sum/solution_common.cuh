// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Sum input[S_ROW..E_ROW][S_COL..E_COL] — one warp per row, warp-shuffle reduce,
// lane-0 atomicAdd into the zeroed output.
// Vectorized: int4 row loads when the column span is a multiple of 4 and the row
// segment starts 16B-aligned; scalar fallback otherwise.
__global__ void subarray_2d_f4_kernel(const int4* __restrict__ input, int* __restrict__ output,
                                      int M, int S_ROW, int E_ROW, int c4base, int c4n) {
    int row = S_ROW + blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row > E_ROW) return;
    int lane = threadIdx.x & 31;
    const int4* r = (const int4*)((const int*)input + (size_t)row * M) + c4base;
    int count = 0;
    for (int i = lane; i < c4n; i += 32) {
        int4 v = r[i];
        count += v.x + v.y + v.z + v.w;
    }
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if (lane == 0) atomicAdd(output, count);
}

__global__ void subarray_sum_2d_kernel(const int* __restrict__ input, int* __restrict__ output,
                                       int M, int S_ROW, int E_ROW, int S_COL, int E_COL) {
    int row = S_ROW + blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row > E_ROW) return;
    int lane = threadIdx.x & 31;
    const int* r = input + (size_t)row * M + S_COL;
    int count = 0;
    for (int c = lane; c <= E_COL - S_COL; c += 32) count += r[c];
    for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
    if (lane == 0) atomicAdd(output, count);
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int S_ROW, int E_ROW,
                      int S_COL, int E_COL) {
    long long span = (long long)E_COL - S_COL + 1;
    bool aligned = ((((uintptr_t)input) + ((size_t)S_ROW * M + S_COL) * 4) % 16) == 0;
    // every row segment must be 16B-aligned: requires M % 4 == 0 so row starts
    // stay aligned across rows, plus the checked first-row alignment
    if (span >= 4 && span % 4 == 0 && M % 4 == 0 && aligned) {
        int c4n = (int)(span / 4);
        int c4base = S_COL / 4;
        subarray_2d_f4_kernel<<<(E_ROW - S_ROW + 1 + 7), 256>>>((const int4*)input, output,
                                                                M, S_ROW, E_ROW, c4base, c4n);
    } else {
        subarray_sum_2d_kernel<<<(E_ROW - S_ROW + 1 + 7), 256>>>(input, output, M, S_ROW,
                                                                 E_ROW, S_COL, E_COL);
    }
    cudaDeviceSynchronize();
}
