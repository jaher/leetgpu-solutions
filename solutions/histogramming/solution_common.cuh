// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Histogram: count input values in [0, num_bins), ignore out-of-range.
// Design (2026-12-04 variant sweep, see transcript): privatized per-block
// smem histograms; int4 vectorized input loads (bulk path, N%4==0); the
// grid cap raised 1024 -> 4096 blocks (measured 64.8 -> 69.9 Gitems/s).
// The kernel is bandwidth-bound (200 MB / 0.72 ms = 277 GB/s, at the
// streaming wall measured by a read-only sum probe: 262 GB/s) — smem-atomic
// contention is NOT the limiter (warp-privatized 32 copies measured slower:
// 58.2 vs 64.8 Gitems/s — the 32 KB smem footprint + fold pass cost more
// than contention removal saves).
//
// input values are int32; valid iff 0 <= v < num_bins (reference filters
// with that mask before bincount).
__global__ void histogram_kernel(const int4* __restrict__ input4, int* histogram,
                                 int N4, int num_bins) {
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

// scalar fallback (N % 4 != 0): one int per thread, grid-stride.
__global__ void histogram_scalar_kernel(const int* input, int* histogram, int N, int num_bins) {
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

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    // NOTE: platform convention zeroes the out buffer before solve.
    int threads = 256;
    if (N >= 4096 && (N & 3) == 0) {
        int N4 = N >> 2;
        int blocks = (N4 + threads - 1) / threads;
        if (blocks > 4096) blocks = 4096;
        histogram_kernel<<<blocks, threads, num_bins * sizeof(int)>>>(
            reinterpret_cast<const int4*>(input), histogram, N4, num_bins);
    } else {
        int blocks = (N + threads - 1) / threads;
        if (blocks > 4096) blocks = 4096;
        if (blocks < 1) blocks = 1;
        histogram_scalar_kernel<<<blocks, threads, num_bins * sizeof(int)>>>(
            input, histogram, N, num_bins);
    }
    cudaDeviceSynchronize();
}
