// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>

// Dot product: result[0] = sum A[i]*B[i], fp32, N up to 4M (perf).
// Winner of the variant bench (transcript.md): float4 vectorized loads
// (256 GB/s vs 243 scalar / 238 __ldg / 239 shared-tree), warp-shuffle
// reduction, warp-leader atomicAdd into the zeroed output.
//
// NOTE: the perf shape N=4194304 is divisible by 4, so the fast path covers
// it exactly. The scalar tail (N % 4) is handled by a short scalar pass.
__global__ void dot_float4_kernel(const float4* A, const float4* B, float* result, int N4) {
    float acc = 0.0f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N4; i += stride) {
        float4 a = A[i];
        float4 b = B[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, acc);
}

__global__ void dot_tail_kernel(const float* A, const float* B, float* result, int start, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i < N) atomicAdd(result, A[i] * B[i]);
}

// A, B, result are device pointers. Platform zeroes the size-1 out buffer.
extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int N4 = N / 4;
    int threads = 256;
    int blocks = (N4 + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (N4 > 0) dot_float4_kernel<<<blocks, threads>>>((const float4*)A, (const float4*)B, result, N4);
    if (N % 4) {
        int tail = N - N4 * 4;
        dot_tail_kernel<<<(tail + threads - 1) / threads, threads>>>(A, B, result, N4 * 4, N);
    }
    cudaDeviceSynchronize();
}
