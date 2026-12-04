// Variant bench for histogramming (measurement harness, not shipped).
//   v0: shipped (grid-stride, 1024-block cap, 256 thr, block-privatized smem)
//   v1..v3: block-cap sweep 512 / 2048 / 4096 (SM-waves)
//   v4: threads=512 sweep
//   v5: int4 vectorized loads (bulk path, N%4==0)
//   v6: warp-privatized (32 histograms in smem, atomicAdd within warp's own)
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>

__global__ void v0_kernel(const int* input, int* histogram, int N, int num_bins) {
    extern __shared__ int local_hist[];
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) local_hist[i] = 0;
    __syncthreads();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) {
        int v = input[i];
        if (v >= 0 && v < num_bins) atomicAdd(&local_hist[v], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x)
        atomicAdd(&histogram[i], local_hist[i]);
}

__global__ void v5_kernel(const int4* __restrict__ input4, int* histogram, int N4, int num_bins) {
    extern __shared__ int local_hist[];
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) local_hist[i] = 0;
    __syncthreads();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        int4 v = input4[i];
        if (v.x >= 0 && v.x < num_bins) atomicAdd(&local_hist[v.x], 1);
        if (v.y >= 0 && v.y < num_bins) atomicAdd(&local_hist[v.y], 1);
        if (v.z >= 0 && v.z < num_bins) atomicAdd(&local_hist[v.z], 1);
        if (v.w >= 0 && v.w < num_bins) atomicAdd(&local_hist[v.w], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x)
        atomicAdd(&histogram[i], local_hist[i]);
}

// v6: warp-privatized — 32 copies of the histogram in smem (bins<=256 → 32 KB),
// each warp atomics into its OWN copy (conflicts only within the warp), then
// the block folds the 32 copies into global.
__global__ void v6_kernel(const int* input, int* histogram, int N, int num_bins) {
    extern __shared__ int whist[];   // 32 * num_bins
    int tid = threadIdx.x, warp = tid >> 5;
    for (int i = tid; i < 32 * num_bins; i += blockDim.x) whist[i] = 0;
    __syncthreads();
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int* my = whist + warp * num_bins;
    for (int i = idx; i < N; i += stride) {
        int v = input[i];
        if (v >= 0 && v < num_bins) atomicAdd(&my[v], 1);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < num_bins; b += blockDim.x) {
        int s = 0;
        for (int w = 0; w < 32; w++) s += whist[w * num_bins + b];
        atomicAdd(&histogram[b], s);
    }
}

static void run(const char* name, void (*launch)(const int*, int*, int, int, cudaStream_t),
                const int* d_in, int* d_hist, int N, int bins) {
    cudaMemset(d_hist, 0, bins * 4);
    launch(d_in, d_hist, N, bins, 0);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_hist, 0, bins * 4);
            cudaEventRecord(t0);
            launch(d_in, d_hist, N, bins, 0);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  %-34s FAIL: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("  %-34s %8.4f ms  (%7.2f Gitems/s)\n", name, best, N / best / 1e6);
}

template<int BLOCKS>
static void cap_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    blocks = blocks < BLOCKS ? blocks : BLOCKS;
    v0_kernel<<<blocks, threads, bins * 4>>>(in, h, N, bins);
}
static void t512_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    int threads = 512;
    int blocks = (N + threads - 1) / threads;
    blocks = blocks < 1024 ? blocks : 1024;
    v0_kernel<<<blocks, threads, bins * 4>>>(in, h, N, bins);
}
static void t128_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    blocks = blocks < 1024 ? blocks : 1024;
    v0_kernel<<<blocks, threads, bins * 4>>>(in, h, N, bins);
}
static void v5_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    int threads = 256;
    int blocks = (N / 4 + threads - 1) / threads;
    blocks = blocks < 1024 ? blocks : 1024;
    v5_kernel<<<blocks, threads, bins * 4>>>(reinterpret_cast<const int4*>(in), h, N / 4, bins);
}
static void v7_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    // combo: int4 loads + 4096-block cap
    int threads = 256;
    int blocks = (N / 4 + threads - 1) / threads;
    blocks = blocks < 4096 ? blocks : 4096;
    v5_kernel<<<blocks, threads, bins * 4>>>(reinterpret_cast<const int4*>(in), h, N / 4, bins);
}
static void v6_launch(const int* in, int* h, int N, int bins, cudaStream_t) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    blocks = blocks < 1024 ? blocks : 1024;
    v6_kernel<<<blocks, threads, 32 * bins * 4>>>(in, h, N, bins);
}
int main() {
    int N = 50000000, bins = 256;
    std::mt19937 rng(13);
    std::uniform_int_distribution<int> ud(0, 255);
    std::vector<int> in(N);
    for (auto& v : in) v = ud(rng);
    int *d_in, *d_hist;
    cudaMalloc(&d_in, N * 4); cudaMalloc(&d_hist, bins * 4);
    cudaMemcpy(d_in, in.data(), N * 4, cudaMemcpyHostToDevice);
    run("v0 shipped (1024 cap, 256thr)", cap_launch<1024>, d_in, d_hist, N, bins);
    run("v1 cap 512", cap_launch<512>, d_in, d_hist, N, bins);
    run("v2 cap 2048", cap_launch<2048>, d_in, d_hist, N, bins);
    run("v3 cap 4096", cap_launch<4096>, d_in, d_hist, N, bins);
    run("v4 threads 512", t512_launch, d_in, d_hist, N, bins);
    run("v4b threads 128", t128_launch, d_in, d_hist, N, bins);
    run("v5 int4 loads", v5_launch, d_in, d_hist, N, bins);
    run("v6 warp-privatized 32 copies", v6_launch, d_in, d_hist, N, bins);
    run("v7 int4 + cap 4096 (combo)", v7_launch, d_in, d_hist, N, bins);
    // correctness spot-check (v0 vs v6)
    {
        std::vector<int> h0(bins, 0), h6(bins, 0), ref(bins, 0);
        int *hh0, *hh6;
        cudaMalloc(&hh0, bins * 4); cudaMalloc(&hh6, bins * 4);
        cudaMemset(hh0, 0, bins * 4); cudaMemset(hh6, 0, bins * 4);
        cap_launch<1024>(d_in, hh0, N, bins, 0);
        v6_launch(d_in, hh6, N, bins, 0);
        cudaMemcpy(h0.data(), hh0, bins * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h6.data(), hh6, bins * 4, cudaMemcpyDeviceToHost);
        for (int v : in) if (v >= 0 && v < bins) ref[v]++;
        int bad = 0;
        for (int b = 0; b < bins; b++) if (h0[b] != ref[b] || h6[b] != ref[b]) bad++;
        printf("  correctness: %d bad bins (of %d)\n", bad, bins);
        cudaFree(hh0); cudaFree(hh6);
    }
    cudaFree(d_in); cudaFree(d_hist);
    return 0;
}
