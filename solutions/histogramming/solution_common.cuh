// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Histogram: count input values in [0, num_bins), ignore out-of-range.
// Design: privatized per-block histograms in shared memory (no atomics on
// global for the common case), then one atomicAdd per bin per block into the
// global histogram. For 256 bins this is a 1KB shared array per block.
//
// input values are int32; valid iff 0 <= v < num_bins (reference filters
// with that mask before bincount).
__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    extern __shared__ int local_hist[];
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) local_hist[i] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // grid-stride: blocks are launched with a capped count for large N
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
    int max_blocks = (N + threads - 1) / threads;
    // cap grid to keep shared atomics cheap: each block processes
    // ceil(N/blocks) elements via grid-stride
    int blocks = max_blocks < 1024 ? max_blocks : 1024;
    histogram_kernel<<<blocks, threads, num_bins * sizeof(int)>>>(input, histogram, N, num_bins);
    cudaDeviceSynchronize();
}
