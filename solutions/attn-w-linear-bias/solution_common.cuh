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
__global__ void alibi_scores_kernel(const float* Q, const float* K, float* scores, int M, int N,
                                    int d, float inv_scale, float alpha) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / N;
        int n = idx % N;
        const float* q = Q + (size_t)m * d;
        const float* k = K + (size_t)n * d;
        float acc = 0.0f;
        for (int i = 0; i < d; i++) acc += q[i] * k[i];
        scores[idx] = acc * inv_scale + alpha * (float)(m - n);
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

__global__ void weighted_sum_kernel(const float* p, const float* V, float* output, int M, int N,
                                    int d) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * d;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int m = idx / d;
        int j = idx % d;
        float acc = 0.0f;
        for (int n = 0; n < N; n++) acc += p[(size_t)m * N + n] * V[(size_t)n * d + j];
        output[(size_t)m * d + j] = acc;
    }
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d, float alpha) {
    float inv_scale = 1.0f / sqrtf((float)d);
    float* scores;
    cudaMalloc(&scores, (size_t)M * N * sizeof(float));
    int threads = 256;
    long long mn = (long long)M * N, md = (long long)M * d;
    alibi_scores_kernel<<<(int)((mn + threads - 1) / threads), threads>>>(Q, K, scores, M, N, d,
                                                                          inv_scale, alpha);
    row_softmax_kernel<<<(M + threads - 1) / threads, threads>>>(scores, M, N);
    weighted_sum_kernel<<<(int)((md + threads - 1) / threads), threads>>>(scores, V, output, M, N,
                                                                          d);
    cudaDeviceSynchronize();
    cudaFree(scores);
}
