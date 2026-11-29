// GB10 benchmark: Hq=16, Hkv=4, S=4096, d=64 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

extern "C" void solve(const float* Q, const float* K, const float* V, const float* cos,
                      const float* sin, float* output, int num_q_heads, int num_kv_heads,
                      int seq_len, int head_dim);

int main() {
    int Hq = 16, Hkv = 4, S = 4096, d = 64;
    std::mt19937 rng(153);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t qn = (size_t)Hq * S * d, kvn = (size_t)Hkv * S * d;
    std::vector<float> Q(qn), K(kvn), V(kvn), O(qn);
    for (auto& x : Q) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);
    int half = d / 2;
    std::vector<float> cost((size_t)S * half), sint((size_t)S * half);
    for (int p = 0; p < S; p++)
        for (int j = 0; j < half; j++) {
            double theta = (double)p * std::pow(10000.0, -2.0 * j / d);
            cost[(size_t)p * half + j] = (float)std::cos(theta);
            sint[(size_t)p * half + j] = (float)std::sin(theta);
        }
    float *d_q, *d_k, *d_v, *d_c, *d_s, *d_o;
    cudaMalloc(&d_q, qn * 4); cudaMalloc(&d_k, kvn * 4); cudaMalloc(&d_v, kvn * 4);
    cudaMalloc(&d_c, cost.size() * 4); cudaMalloc(&d_s, sint.size() * 4);
    cudaMalloc(&d_o, qn * 4);
    cudaMemcpy(d_q, Q.data(), qn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), kvn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), kvn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, cost.data(), cost.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, sint.data(), sint.size() * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_c, d_s, d_o, Hq, Hkv, S, d);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_c, d_s, d_o, Hq, Hkv, S, d);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = 2.0 * (double)Hq * S * (S + 1) / 2.0 * d / 1e9;   // causal scores + PV
    double gbytes = ((double)qn + 2 * kvn + (double)qn) * 4 / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
