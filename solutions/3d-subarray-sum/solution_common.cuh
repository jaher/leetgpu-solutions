// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Sum input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL] — one warp per (depth,row) pair,
// warp-shuffle reduce, lane-0 atomicAdd into the zeroed output.
// Vectorized: int4 row-slice loads when the column span is a multiple of 4, K % 4 == 0
// (so every row start stays 16B-aligned), and the first slice is aligned; scalar
// fallback otherwise.
__global__ void subarray_3d_f4_kernel(const int4* __restrict__ input4, int* __restrict__ output,
                                      int M, int K, int plane_rows, int S_DEP, int E_DEP,
                                      int S_ROW, int c4base, int c4n) {
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int stride = gridDim.x * (blockDim.x / 32);
    int total = (E_DEP - S_DEP + 1) * plane_rows;
    const int* input = (const int*)input4;
    for (int w = idx; w < total; w += stride) {
        int d = w / plane_rows;
        int r = w % plane_rows;
        const int4* p = (const int4*)(input + ((size_t)(S_DEP + d) * M + (S_ROW + r)) * K) + c4base;
        int count = 0;
        for (int i = lane; i < c4n; i += 32) {
            int4 v = p[i];
            count += v.x + v.y + v.z + v.w;
        }
        for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
        if (lane == 0) atomicAdd(output, count);
    }
}

__global__ void subarray_sum_3d_kernel(const int* __restrict__ input, int* __restrict__ output,
                                       int M, int K, int S_DEP, int E_DEP, int S_ROW, int E_ROW,
                                       int S_COL, int E_COL) {
    int plane_rows = E_ROW - S_ROW + 1;
    int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int stride = gridDim.x * (blockDim.x / 32);
    int total = (E_DEP - S_DEP + 1) * plane_rows;
    for (int w = idx; w < total; w += stride) {
        int d = w / plane_rows;
        int r = w % plane_rows;
        const int* p = input + ((size_t)(S_DEP + d) * M + (S_ROW + r)) * K + S_COL;
        int lane = threadIdx.x & 31;
        int count = 0;
        for (int c = lane; c <= E_COL - S_COL; c += 32) count += p[c];
        for (int off = 16; off > 0; off >>= 1) count += __shfl_down_sync(0xffffffffu, count, off);
        if (lane == 0) atomicAdd(output, count);
    }
}

// input, output are device pointers. Platform zeroes output.
extern "C" void solve(const int* input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                      int S_ROW, int E_ROW, int S_COL, int E_COL) {
    long long span = (long long)E_COL - S_COL + 1;
    bool aligned = ((((uintptr_t)input) + (((size_t)S_DEP * M + S_ROW) * K + S_COL) * 4) % 16) == 0;
    int plane_rows = E_ROW - S_ROW + 1;
    int pairs = (E_DEP - S_DEP + 1) * plane_rows;
    if (span >= 4 && span % 4 == 0 && K % 4 == 0 && aligned) {
        int c4n = (int)(span / 4);
        int c4base = S_COL / 4;
        subarray_3d_f4_kernel<<<(pairs + 7) / 8, 256>>>((const int4*)input, output, M, K,
                                                        plane_rows, S_DEP, E_DEP, S_ROW,
                                                        c4base, c4n);
    } else {
        subarray_sum_3d_kernel<<<(pairs + 7) / 8, 256>>>(input, output, M, K, S_DEP, E_DEP,
                                                         S_ROW, E_ROW, S_COL, E_COL);
    }
    cudaDeviceSynchronize();
}
