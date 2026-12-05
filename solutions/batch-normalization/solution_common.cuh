// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <stdint.h>

// Batch normalization (LeetGPU #40): input (N, C) row-major; per-channel
// mean and biased variance over dim 0; output = gamma * (x - mean) /
// sqrt(var + eps) + beta. Perf: N=5000, C=512.
//
// Design: two passes.
//   Pass 1: one warp per channel sums x and x² (coalesced column stride),
//           warp-reduces, computes mean/var, writes to a small stats array.
//   Pass 2: grid-stride elementwise normalize using the stats.
// Two-pass (not Welford) matches the reference's mean/var computation and
// keeps fp32 error inside the 1e-5 bar for N=5000 values in [-10,10].
__global__ void bn_stats_kernel(const float* input, float* mean, float* inv_std, int N, int C,
                                float eps) {
    int c = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (c >= C) return;
    int lane = threadIdx.x & 31;
    const float* col = input + c;
    float s = 0.0f, s2 = 0.0f;
    for (int i = lane; i < N; i += 32) {
        float v = col[(size_t)i * C];
        s += v;
        s2 += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
    }
    if (lane == 0) {
        float m = s / N;
        // biased variance: E[x²] - E[x]²
        float var = s2 / N - m * m;
        mean[c] = m;
        inv_std[c] = 1.0f / sqrtf(var + eps);
    }
}

__global__ void bn_apply_kernel(const float* input, const float* mean, const float* inv_std,
                                const float* gamma, const float* beta, float* output, long long total,
                                int C) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int c = idx % C;
        output[idx] = gamma[c] * (input[idx] - mean[c]) * inv_std[c] + beta[c];
    }
}

// input, gamma, beta, output are device pointers
extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output,
                      int N, int C, float eps) {
    // per-channel stats workspace cached across calls (round-1/2
    // workspace-caching pattern; at the perf shape the per-call
    // cudaMalloc/Free pair was a measurable fraction of the 77 µs total)
    static float* stats = nullptr;   // [mean | inv_std] packed, 2*C floats
    static int cap = 0;
    if (cap < C) {
        if (stats) cudaFree(stats);
        cudaMalloc(&stats, 2 * C * sizeof(float));
        cap = C;
    }
    float* mean = stats;
    float* inv_std = stats + C;
    bn_stats_kernel<<<(C + 7) / 8, 256>>>(input, mean, inv_std, N, C, eps);
    long long total = (long long)N * C;
    int blocks = (int)((total + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    bn_apply_kernel<<<blocks, 256>>>(input, mean, inv_std, gamma, beta, output, total, C);
    cudaDeviceSynchronize();
}
