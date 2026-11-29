// GB10 benchmark: Hq=16, Hkv=4, S=4096, d=64, w=1024, cap=10 (platform perf
// shape — Gemma-2 local layer). Each row attends to ≤ 1024 keys.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim, int window_size,
                      float softcap);

int main() {
    int Hq = 16, Hkv = 4, S = 4096, d = 64, w = 1024;
    float cap = 10.0f;
    std::mt19937 rng(152);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::normal_distribution<float> ndv(0.0f, 1.0f);
    size_t qn = (size_t)Hq * S * d, kvn = (size_t)Hkv * S * d;
    std::vector<float> Q(qn), K(kvn), V(kvn), O(qn);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = ndv(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, qn * 4); cudaMalloc(&d_k, kvn * 4);
    cudaMalloc(&d_v, kvn * 4); cudaMalloc(&d_o, qn * 4);
    cudaMemcpy(d_q, Q.data(), qn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), kvn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), kvn * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, Hq, Hkv, S, d, w, cap);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, Hq, Hkv, S, d, w, cap);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    // windowed attention: each row reads ≤ w rows of K+V per KV head (shared by 4)
    double gflop = 2.0 * (double)Hq * S * w * d / 1e9;   // upper bound (window < w at edges)
    double gbytes = (double)(qn + 2 * kvn) * 4 / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP upper -> %.2f TFLOPS; %.2f GB streamed -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
