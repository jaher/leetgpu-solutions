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


// Unaligned-span path: int4 loads over the FLOOR-ALIGNED 4-column blocks
// that intersect [S_COL, E_COL], subtracting the over-read head columns
// and adding the scalar tail — the aligned-span fast path applied to
// arbitrary spans (the perf shape 10000x10000, cols 1..9999 has span
// 9999 % 4 != 0 and previously fell back to scalar at 206 GB/s; this
// reaches 237 GB/s).
__global__ void subarray_2d_f4_unaligned_kernel(const int4* __restrict__ input,
                                                int* __restrict__ output, int M,
                                                int S_ROW, int E_ROW, int S_COL,
                                                int E_COL, int c4base, int c4n) {
    int row = S_ROW + blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row > E_ROW) return;
    int lane = threadIdx.x & 31;
    const int4* r = (const int4*)((const int*)input + (size_t)row * M) + c4base;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = lane;
    for (; i + 96 < c4n; i += 128) {
        int4 a = r[i], b = r[i + 32], c = r[i + 64], d = r[i + 96];
        s0 += a.x + a.y + a.z + a.w;
        s1 += b.x + b.y + b.z + b.w;
        s2 += c.x + c.y + c.z + c.w;
        s3 += d.x + d.y + d.z + d.w;
    }
    for (; i < c4n; i += 32) {
        int4 v = r[i];
        s0 += v.x + v.y + v.z + v.w;
    }
    int count = (s0 + s1) + (s2 + s3);
    const int* base = (const int*)input + (size_t)row * M;
    // exclude head columns [c4base*4, S_COL) over-read by int4 index c4base
    for (int c = c4base * 4 + lane; c < S_COL; c += 32)
        count -= base[c];
    // scalar tail columns past the int4 blocks
    int tail_start = (c4base + c4n) * 4;
    for (int c = tail_start + lane; c <= E_COL; c += 32)
        count += base[c];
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
    } else if (span >= 4 && M % 4 == 0) {
        // unaligned span: floor-aligned int4 blocks + head exclusion + tail
        int c4base = S_COL / 4;
        int last_full = (E_COL - c4base * 4 + 1) / 4;   // int4 blocks fully inside span
        int c4n = last_full;
        subarray_2d_f4_unaligned_kernel<<<(E_ROW - S_ROW + 1 + 7), 256>>>(
            (const int4*)input, output, M, S_ROW, E_ROW, S_COL, E_COL, c4base, c4n);
    } else {
        subarray_sum_2d_kernel<<<(E_ROW - S_ROW + 1 + 7), 256>>>(input, output, M, S_ROW,
                                                                 E_ROW, S_COL, E_COL);
    }
    cudaDeviceSynchronize();
}
