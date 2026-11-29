// Arch-independent implementation: warp-per-row argmax has no arch-specific
// path (memory-bound scan + shuffle fold); compiled for all three targets.
#include <cuda_runtime.h>

// Row-wise Argmax (LeetGPU #126, medium): per-row argmax of (B, V) fp32;
// ties resolve to the SMALLEST column index; output int32.
//
// Design: one warp per row, lane-strided scan (coalesced), per-lane running
// (value, index) with strict > so the smallest index wins ties, then a
// 5-round shuffle fold carrying the pair (compare value; on equal values
// take the smaller index). Perf shape B=256, V=128000 -> 400 elements/lane.
__global__ void __launch_bounds__(256)
row_argmax_kernel(const float* __restrict__ logits, int* __restrict__ output, int B, int V) {
    int warps_per_block = blockDim.x / 32;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    long long idx = (long long)blockIdx.x * warps_per_block + warp;
    long long stride = (long long)gridDim.x * warps_per_block;
    for (; idx < B; idx += stride) {
        int b = (int)idx;
        const float* row = logits + (size_t)b * V;
        float best = -INFINITY;
        int besti = -1;
        for (int v = lane; v < V; v += 32) {
            float x = row[v];
            if (x > best) { best = x; besti = v; }   // strict >: smallest index wins ties
        }
        // pair fold: prefer larger value; on equality prefer smaller index
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, off);
            int oi = __shfl_down_sync(0xffffffffu, besti, off);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
        }
        if (lane == 0) output[b] = besti;
    }
}

// logits, output are device pointers
extern "C" void solve(const float* logits, int* output, int B, int V) {
    int threads = 256;
    int warps = threads / 32;
    int blocks = (int)(((long long)B + warps - 1) / warps);
    if (blocks < 8) blocks = 8;
    if (blocks > 4096) blocks = 4096;
    row_argmax_kernel<<<blocks, threads>>>(logits, output, B, V);
    cudaDeviceSynchronize();
}
