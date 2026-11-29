// GB10 benchmark: SWA at perf shape M=5000, d=128, w=32 (values [-1,1]).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d, int window_size);
int main() {
    int M = 5000, d = 128, w = 32;
    std::mt19937 rng(59);
    std::uniform_real_distribution<float> ud1(-1.0f, 1.0f);
    std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d), O((size_t)M*d);
    for (auto& v : Q) v = ud1(rng);
    for (auto& v : K) v = ud1(rng);
    for (auto& v : V) v = ud1(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, Q.size()*4); cudaMalloc(&d_k, K.size()*4);
    cudaMalloc(&d_v, V.size()*4); cudaMalloc(&d_o, O.size()*4);
    cudaMemcpy(d_q, Q.data(), Q.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), K.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), V.size()*4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, M, d, w);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, M, d, w);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 2.0 * M * (2.0 * w + 1.0) * d / 1e9;
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
