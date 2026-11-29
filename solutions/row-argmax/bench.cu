#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>

// v1: one thread per row (scalar, uncoalesced-ish)
__global__ void argmax_thread_per_row(const float* __restrict__ logits, int* __restrict__ output,
                                      int B, int V) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * V;
    float best = row[0];
    int bi = 0;
    for (int v = 1; v < V; v++)
        if (row[v] > best) { best = row[v]; bi = v; }
    output[b] = bi;
}

// v2 (shipped): warp per row, lane-strided, pair shuffle fold
__global__ void __launch_bounds__(256)
argmax_warp_per_row(const float* __restrict__ logits, int* __restrict__ output, int B, int V) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    long long idx = (long long)blockIdx.x * (blockDim.x / 32) + warp;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (; idx < B; idx += stride) {
        int b = (int)idx;
        const float* row = logits + (size_t)b * V;
        float best = -INFINITY;
        int besti = -1;
        for (int v = lane; v < V; v += 32) {
            float x = row[v];
            if (x > best) { best = x; besti = v; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, off);
            int oi = __shfl_down_sync(0xffffffffu, besti, off);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
        }
        if (lane == 0) output[b] = besti;
    }
}

int main() {
    int B = 256, V = 128000;
    size_t n = (size_t)B * V;
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) h[i] = ((i * 2654435761u) % 2000) / 100.0f - 10.0f;
    float* d; int* o;
    cudaMalloc(&d, n * 4); cudaMalloc(&o, B * 4);
    cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int ITERS = 50;
    argmax_thread_per_row<<<(B + 255) / 256, 256>>>(d, o, B, V); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int t = 0; t < ITERS; t++) argmax_thread_per_row<<<(B + 255) / 256, 256>>>(d, o, B, V);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms1; cudaEventElapsedTime(&ms1, a, b); ms1 /= ITERS;
    argmax_warp_per_row<<<64, 256>>>(d, o, B, V); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int t = 0; t < ITERS; t++) argmax_warp_per_row<<<64, 256>>>(d, o, B, V);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms2; cudaEventElapsedTime(&ms2, a, b); ms2 /= ITERS;
    double gb = (double)n * 4 / 1e9;
    printf("row-argmax 256x128000: thread-per-row %.3f ms (%.0f GB/s) | warp-per-row %.3f ms (%.0f GB/s) | %.2fx\n",
           ms1, gb / ms1 * 1000, ms2, gb / ms2 * 1000, ms1 / ms2);
    return 0;
}
