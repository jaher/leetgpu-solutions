// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// RMS Normalization (LeetGPU #50): over a flat (N,) vector —
// rms = sqrt(mean(x²) + eps); output = gamma * x / rms + beta with scalar
// gamma/beta. Perf: N=100k.
// Design (2026-12-04 variant sweep, see transcript): one-pass sum-of-squares
// (float4 + warp shuffle + warp-leader atomicAdd), then the apply kernel
// computes inv_rms ON DEVICE (rsqrtf of the cached accumulator) — no
// per-call cudaMalloc, no H2D zero fill, no D2H round trip, one sync less.
// Measured: 0.0073 ms vs 0.0222 ms at N=100K (3.0x); ties at N=16M
// (0.8954 vs 0.8957 ms — both at the ~194 GB/s / 12-bytes-per-elt wall).
__global__ void sumsq_float4_kernel(const float4* X, float* out, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 x = X[i];
        acc += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

__global__ void sumsq_tail_kernel(const float* X, float* out, int start, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) {
        float v = X[i];
        atomicAdd(out, v * v);
    }
}

// apply with device-side inv_rms: every thread recomputes rsqrtf from the
// accumulator (a single 4B read, L2-broadcast — free next to the row work).
__global__ void rms_apply_kernel(const float* X, float* O, const float* sumsq, float gamma,
                                 float beta, int N, float eps) {
    float inv_rms = rsqrtf(*sumsq / N + eps);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) O[i] = gamma * X[i] * inv_rms + beta;
}

// input, output are device pointers.
extern "C" void solve(const float* input, float gamma, float beta, float* output, int N,
                      float eps) {
    // scratch accumulator cached across calls (per-call cudaMalloc/Free costs
    // more than the kernels at the perf shape — measured 3x at N=100K)
    static float* sumsq = nullptr;
    if (!sumsq) cudaMalloc(&sumsq, 4);
    cudaMemsetAsync(sumsq, 0, 4);

    int N4 = N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0) sumsq_float4_kernel<<<blocks, threads>>>((const float4*)input, sumsq, N4);
    if (N % 4) {
        int tail = N - N4 * 4;
        sumsq_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(input, sumsq, N4 * 4, N);
    }
    blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (blocks < 1) blocks = 1;
    rms_apply_kernel<<<blocks, threads>>>(input, output, sumsq, gamma, beta, N, eps);
    cudaDeviceSynchronize();
}
