// Arch-independent implementation: this problem has no arch-specific
// code path (no tensor cores, no async pipelines, no clusters) — the same
// CUDA-core kernel is optimal on sm_90, sm_100 and sm_121. Each per-arch
// file includes this header and is compiled only for its own target.
// (Any future arch-specific optimization goes in the per-arch file, not here.)
#include <cuda_runtime.h>
#include <math.h>

// Attention with Linear Biases (ALiBi, LeetGPU #55):
//   attn = softmax(Q·K^T / sqrt(d) + alpha·(m_query − n_key)) · V
// The bias is a per-(query,key) pair linear distance penalty. Perf:
// M=N=2048, d=1024 (score matrix 4M entries, d-scan per score).
//
// Design (softmax-attention structure + fused bias): three kernels —
// scores+bias fused (one thread per (m,n) computes the dot AND adds the
// bias inline, avoiding a 4M-element bias materialization), row softmax,
// weighted V sum.
// warp-cooperative scores (round-4 sweep winner): one warp per (m,n)
// pair, lanes stride d, shuffle-reduce — replaces the 1-thread-per-score
// naive dot (49.0 -> 16.8 ms at the perf shape with the combo below).
__global__ void alibi_scores_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                    float* scores, int M, int N, int d, float inv_scale,
                                    float alpha) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    long long total = (long long)M * N;
    long long stride = (long long)gridDim.x * (blockDim.x / 32);
    for (long long idx = warp; idx < total; idx += stride) {
        int m = (int)(idx / N);
        int n = (int)(idx % N);
        const float* q = Q + (size_t)m * d;
        const float* k = K + (size_t)n * d;
        float acc = 0.0f;
        for (int i = lane; i < d; i += 32) acc += q[i] * k[i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) scores[idx] = acc * inv_scale + alpha * (float)(m - n);
    }
}

__global__ void row_softmax_kernel(float* scores, int M, int N) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float* row = scores + (size_t)m * N;
    float mx = row[0];
    for (int n = 1; n < N; n++) mx = fmaxf(mx, row[n]);
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float e = __expf(row[n] - mx);
        row[n] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (int n = 0; n < N; n++) row[n] *= inv;
}

// warp-per-m weighted sum: warp m loops the d axis in 32-wide chunks;
// lanes hold j0+lane and read V rows coalesced. Replaces the
// thread-per-(m,j) column scan (which read V with stride d).
__global__ void weighted_sum_kernel(const float* __restrict__ p, const float* __restrict__ V,
                                    float* __restrict__ output, int M, int N, int d) {
    int m = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (m >= M) return;
    for (int j0 = 0; j0 < d; j0 += 32) {
        if (j0 + lane >= d) break;   // d may not be a multiple of 32
        float acc = 0.0f;
        for (int n = 0; n < N; n++)
            acc += p[(size_t)m * N + n] * V[(size_t)n * d + j0 + lane];
        output[(size_t)m * d + j0 + lane] = acc;
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d, float alpha) {
    float inv_scale = 1.0f / sqrtf((float)d);
    // scores workspace cached across calls (round-1 softmax/rms/prefix-sum
    // lesson: per-call cudaMalloc/Free is a measured pathology)
    static float* scores = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)M * N * sizeof(float);
    if (cap < need) {
        if (scores) cudaFree(scores);
        cudaMalloc(&scores, need);
        cap = need;
    }
    int thr = 256;
    int wpb = 8;
    long long mn = (long long)M * N;
    alibi_scores_kernel<<<(int)((mn + wpb - 1) / wpb), wpb * 32>>>(Q, K, scores, M, N, d,
                                                                         inv_scale, alpha);
    row_softmax_kernel<<<(M + thr - 1) / thr, thr>>>(scores, M, N);
    weighted_sum_kernel<<<(M + 7) / 8, 8 * 32>>>(scores, V, output, M, N, d);
    cudaDeviceSynchronize();
}
