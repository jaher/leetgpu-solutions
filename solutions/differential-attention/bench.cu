// GB10 benchmark: S=4096, H=32, d=64 (2d=128 features; platform perf shape).
// Q+K+V+out = 4 · 4096 · 32 · 128 · 4 B ≈ 268 MB.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* lambdas,
                      float* output, int seq_len, int num_heads, int head_dim, float lambda_init);

int main() {
    int S = 4096, H = 32, d = 64;
    int D2 = 2 * d;
    std::mt19937 rng(148);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t n = (size_t)S * H * D2;
    std::vector<float> Q(n), K(n), V(n), O(n);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);
    std::vector<float> lam(H);
    for (int h = 0; h < H; h++) lam[h] = 0.2f + 0.6f * (rng() % 1000) / 1000.0f;
    float *d_q, *d_k, *d_v, *d_l, *d_o;
    cudaMalloc(&d_q, n * 4); cudaMalloc(&d_k, n * 4); cudaMalloc(&d_v, n * 4);
    cudaMalloc(&d_l, H * 4); cudaMalloc(&d_o, n * 4);
    cudaMemcpy(d_q, Q.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, lam.data(), H * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_l, d_o, S, H, d, 0.8f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_l, d_o, S, H, d, 0.8f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = 4.0 * S * (S + 1) / 2.0 * H * (double)d / 1e9;  // two causal maps + 2 PV
    double gbytes = 4.0 * n * 4 / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
