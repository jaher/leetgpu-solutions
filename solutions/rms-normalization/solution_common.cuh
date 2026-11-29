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
// Design: one-pass sum-of-squares reduction (float4 + warp shuffle +
// warp-leader atomicAdd, the benchmarked skeleton), then a grid-stride
// apply kernel.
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

__global__ void rms_apply_kernel(const float* X, float* O, float inv_rms, float gamma, float beta,
                                 int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) O[i] = gamma * X[i] * inv_rms + beta;
}

// input, output are device pointers. Platform zeroes the result buffer? The
// stats need a zeroed accumulator — we use our own scratch instead of
// relying on output's initial state (output is the destination).
extern "C" void solve(const float* input, float gamma, float beta, float* output, int N,
                      float eps) {
    float* sumsq;
    cudaMalloc(&sumsq, 4);
    float zero = 0.0f;
    cudaMemcpy(sumsq, &zero, 4, cudaMemcpyHostToDevice);

    int N4 = N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0) sumsq_float4_kernel<<<blocks, threads>>>((const float4*)input, sumsq, N4);
    if (N % 4) {
        int tail = N - N4 * 4;
        sumsq_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(input, sumsq, N4 * 4, N);
    }
    cudaDeviceSynchronize();

    float s;
    cudaMemcpy(&s, sumsq, 4, cudaMemcpyDeviceToHost);
    float inv_rms = 1.0f / sqrtf(s / N + eps);

    blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    rms_apply_kernel<<<blocks, threads>>>(input, output, inv_rms, gamma, beta, N);
    cudaDeviceSynchronize();
    cudaFree(sumsq);
}
