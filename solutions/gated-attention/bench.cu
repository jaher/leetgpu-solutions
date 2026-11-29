// GB10 benchmark: gated attention at perf shape M=4096, d_model=512, h=8.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V,
                      const float* X, const float* W_g, float* output,
                      int M, int d_model, int h);
int main() {
    int M = 4096, C = 512, h = 8;
    std::mt19937 rng(147);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q((size_t)M*C), K((size_t)M*C), V((size_t)M*C), X((size_t)M*C), Wg((size_t)C*C), O((size_t)M*C);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    for (auto& v : X) v = nd(rng);
    for (auto& v : Wg) v = 0.3f * nd(rng);
    float *d_q, *d_k, *d_v, *d_x, *d_w, *d_o;
    cudaMalloc(&d_q, Q.size()*4); cudaMalloc(&d_k, K.size()*4);
    cudaMalloc(&d_v, V.size()*4); cudaMalloc(&d_x, X.size()*4);
    cudaMalloc(&d_w, Wg.size()*4); cudaMalloc(&d_o, O.size()*4);
    cudaMemcpy(d_q, Q.data(), Q.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), K.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), V.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, X.data(), X.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, Wg.data(), Wg.size()*4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_x, d_w, d_o, M, C, h);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_x, d_w, d_o, M, C, h);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = (0.5 * 4.0 * h * M * M * (double)(C/h) + 2.0 * M * C * (double)C) / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
