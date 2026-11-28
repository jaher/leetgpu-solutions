#include <cuda_runtime.h>

// Softmax attention: output(M,d) = softmax_row(Q(M,d) K(N,d)^T / sqrt(d)) V(N,d)
// Row-wise softmax over the N keys. Simple three-kernel approach:
//   1. scores[m,n] = dot(Q[m,:], K[n,:]) / sqrt(d)
//   2. per-row softmax over scores[m,:]
//   3. output[m,:] = sum_n p[m,n] * V[n,:]
__global__ void scores_kernel(const float* Q, const float* K, float* scores, int M, int N,
                              int d, float scale) {
    // one thread per (m, n) score
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)M * N) return;
    int m = idx / N;
    int n = idx % N;
    const float* q = Q + (size_t)m * d;
    const float* k = K + (size_t)n * d;
    float acc = 0.0f;
    for (int i = 0; i < d; i++) acc += q[i] * k[i];
    scores[(size_t)m * N + n] = acc * scale;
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
    // one thread per (m, j) output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)M * d) return;
    int m = idx / d;
    int j = idx % d;
    float acc = 0.0f;
    for (int n = 0; n < N; n++) acc += p[(size_t)m * N + n] * V[(size_t)n * d + j];
    output[(size_t)m * d + j] = acc;
}

// Q, K, V, output are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N,
                      int d) {
    float scale = 1.0f / sqrtf((float)d);
    float* scores;
    cudaMalloc(&scores, (size_t)M * N * sizeof(float));

    int threads = 256;
    long long mn = (long long)M * N;
    long long md = (long long)M * d;
    scores_kernel<<<(int)((mn + threads - 1) / threads), threads>>>(Q, K, scores, M, N, d, scale);
    row_softmax_kernel<<<(M + threads - 1) / threads, threads>>>(scores, M, N);
    weighted_sum_kernel<<<(int)((md + threads - 1) / threads), threads>>>(scores, V, output, M, N,
                                                                          d);
    cudaDeviceSynchronize();
    cudaFree(scores);
}
