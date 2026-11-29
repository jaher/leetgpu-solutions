// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Mean squared error: mse[0] = mean((pred - target)^2), fp32, N up to 50M.
// Same reduction structure as dot-product's winner: float4 loads, warp
// shuffle, warp-leader atomicAdd into the zeroed output.
__global__ void mse_float4_kernel(const float4* P, const float4* T, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 p = P[i];
        float4 t = T[i];
        float4 d = {p.x - t.x, p.y - t.y, p.z - t.z, p.w - t.w};
        acc += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

__global__ void mse_tail_kernel(const float* P, const float* T, float* out, int start, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) {
        float d = P[i] - T[i];
        atomicAdd(out, d * d);
    }
}

// predictions, targets, mse are device pointers. Platform zeroes the out.
// NOTE: the kernel accumulates the SUM; the mean requires /N — done by a
// tiny second kernel so the final value lands in mse[0].
__global__ void finalize_mean_kernel(float* out, float inv_n) {
    out[0] *= inv_n;
}

extern "C" void solve(const float* predictions, const float* targets, float* mse, int N) {
    int N4 = N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0)
        mse_float4_kernel<<<blocks, threads>>>((const float4*)predictions,
                                               (const float4*)targets, mse, N4);
    if (N % 4) {
        int tail = N - N4 * 4;
        mse_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(predictions, targets, mse,
                                                                     N4 * 4, N);
    }
    finalize_mean_kernel<<<1, 1>>>(mse, 1.0f / N);
    cudaDeviceSynchronize();
}
