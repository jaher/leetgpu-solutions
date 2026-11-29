// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Monte Carlo integration (LeetGPU #35): integral ≈ (b−a)·mean(y_samples).
// The samples arrive pre-drawn; the kernel is a mean reduction scaled by
// the interval width. N=10M (perf), tol 0.01.
// Reduction skeleton: float4 loads + warp shuffle + warp-leader atomicAdd
// (dot-product bench winner), then a 1-thread scale kernel.
__global__ void mean_float4_kernel(const float4* Y, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 y = Y[i];
        acc += y.x + y.y + y.z + y.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

__global__ void mean_tail_kernel(const float* Y, float* out, int start, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) atomicAdd(out, Y[i]);
}

__global__ void finalize_kernel(float* out, float scale) { out[0] *= scale; }

// y_samples, result are device pointers. Platform zeroes result.
extern "C" void solve(const float* y_samples, float* result, float a, float b, int n_samples) {
    int N4 = n_samples / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0) mean_float4_kernel<<<blocks, threads>>>((const float4*)y_samples, result, N4);
    if (n_samples % 4) {
        int tail = n_samples - N4 * 4;
        mean_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(y_samples, result,
                                                                      N4 * 4, n_samples);
    }
    finalize_kernel<<<1, 1>>>(result, (b - a) / n_samples);
    cudaDeviceSynchronize();
}
