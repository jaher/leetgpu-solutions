// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Sum input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL] — one warp per (depth,row) pair,
// warp-shuffle reduce, lane-0 atomicAdd into the zeroed output.
// Bulk + tail (T59), one launch: each warp sums its row segment as
// floor-aligned int4 blocks (clean interior), then scalar-adds the head
// over-read exclusion and the <4-column tail INSIDE the same kernel — the
// edge elements are handled by the threads that own them. For a perfectly
// aligned span the head/tail loops are empty (pure int4 bulk). The
// all-or-nothing `span % 4 == 0` gate is gone (a ragged span never
// downgrades the whole sum to scalar). K % 4 != 0 still takes the scalar
// kernel: int4 row bases would be misaligned (fault), not merely slow.
__global__ void subarray_3d_f4_kernel(const int4* __restrict__ input4, int* __restrict__ output,
                                      int M, int K, int plane_rows, int S_DEP, int E_DEP,
                                      int S_ROW, int S_COL, int E_COL, int c4base, int c4n) {
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int stride = gridDim.x * (blockDim.x / 32);
    int total = (E_DEP - S_DEP + 1) * plane_rows;
    const int* input = (const int*)input4;
    for (int w = idx; w < total; w += stride) {
        int d = w / plane_rows;
        int r = w % plane_rows;
        const int4* p = (const int4*)(input + ((size_t)(S_DEP + d) * M + (S_ROW + r)) * K) + c4base;
        const int* base = input + ((size_t)(S_DEP + d) * M + (S_ROW + r)) * K;
        int count = 0;
        for (int i = lane; i < c4n; i += 32) {
            int4 v = p[i];
            count += v.x + v.y + v.z + v.w;
        }
        // exclude head columns [c4base*4, S_COL) over-read by int4 index c4base
        for (int c = c4base * 4 + lane; c < S_COL; c += 32)
            count -= base[c];
        // scalar tail columns past the int4 blocks (at most 3)
        int tail_start = (c4base + c4n) * 4;
        for (int c = tail_start + lane; c <= E_COL; c += 32)
            count += base[c];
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
    int plane_rows = E_ROW - S_ROW + 1;
    int pairs = (E_DEP - S_DEP + 1) * plane_rows;
    if (span >= 4 && K % 4 == 0) {
        int c4base = S_COL / 4;
        int last_full = (E_COL - c4base * 4 + 1) / 4;   // int4 blocks fully inside span
        int c4n = last_full;
        subarray_3d_f4_kernel<<<(pairs + 7) / 8, 256>>>((const int4*)input, output, M, K,
                                                        plane_rows, S_DEP, E_DEP, S_ROW,
                                                        S_COL, E_COL, c4base, c4n);
    } else {
        subarray_sum_3d_kernel<<<(pairs + 7) / 8, 256>>>(input, output, M, K, S_DEP, E_DEP,
                                                         S_ROW, E_ROW, S_COL, E_COL);
    }
    cudaDeviceSynchronize();
}
