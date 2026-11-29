// Integral Image / Summed Area Table (LeetGPU #77, medium): output[i][j] = sum of
// input[0..i][0..j]. H, W up to 16384; perf shape 8192 x 8192 (64M floats, 256 MB).
//
// Design: two coalesced passes.
//   1. row scan: one WARP per row (8 rows per 256-thread block); lanes stride the row
//      by 32 (coalesced 128 B per step), a 5-round __shfl_up_sync inclusive scan plus a
//      running carry writes each element. No smem, no __syncthreads. (The first cut —
//      one block per row with a 20-round Hillis-Steele over 256 per-thread partial
//      sums — measured 5.9 ms; the warp version 2.7 ms.)
//   2. column scan: one thread per column; the block's threads read CONSECUTIVE
//      columns of the same row each step (fully coalesced 1 KB lines), each thread
//      keeping a sequential running sum down its column. Measured 2.5 ms (205 GB/s).
#include <cuda_runtime.h>
#include <cuda_runtime.h>

#define II_THREADS 256

// row-wise inclusive scan; warp per row
__global__ void __launch_bounds__(256)
ii_rowscan_kernel(const float* __restrict__ input, float* __restrict__ output,
                  int H, int W) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row = warp;
    if (row >= H) return;
    const float* in = input + (size_t)row * W;
    float* out = output + (size_t)row * W;
    float run = 0.0f;
    // uniform tile loop: the tile condition depends only on the tile base, so all
    // lanes iterate together (a per-lane `j + 31 < W` test desyncs the final partial
    // tile — lanes skip their own columns and the carry diverges)
    for (int base = 0; base + 32 <= W; base += 32) {
        int j = base + lane;
        float incl = in[j];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float o = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += o;
        }
        out[j] = run + incl;
        run += __shfl_sync(0xffffffffu, incl, 31);
    }
    int tail = W & ~31;                // partial tile: one element per lane
    if (tail + lane < W) {
        float incl = in[tail + lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float o = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += o;
        }
        out[tail + lane] = run + incl;
    }
}

// column scan: one thread per column, block reads consecutive columns per row step
__global__ void __launch_bounds__(II_THREADS)
ii_colscan_kernel(const float* __restrict__ rowscanned, float* __restrict__ output,
                  int H, int W) {
    int c = blockIdx.x * II_THREADS + threadIdx.x;
    if (c >= W) return;
    float run = 0.0f;
    for (int i = 0; i < H; i++) {
        run += rowscanned[(size_t)i * W + c];
        output[(size_t)i * W + c] = run;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int H, int W) {
    ii_rowscan_kernel<<<(H + 7) / 8, II_THREADS>>>(input, output, H, W);
    ii_colscan_kernel<<<(W + II_THREADS - 1) / II_THREADS, II_THREADS>>>(output, output, H, W);
    cudaDeviceSynchronize();
}
