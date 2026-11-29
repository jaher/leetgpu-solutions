// GB10 benchmark: linear attention at perf shape M=10000, d=128.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int d);
int main() {
    int M = 10000, d = 128;
    std::mt19937 rng(56);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
    std::vector<float> Q((size_t)M*d), K((size_t)M*d), V((size_t)M*d), O((size_t)M*d);
    for (auto& v : Q) v = ud(rng);
    for (auto& v : K) v = ud(rng);
    for (auto& v : V) v = ud(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, Q.size()*4); cudaMalloc(&d_k, K.size()*4);
    cudaMalloc(&d_v, V.size()*4); cudaMalloc(&d_o, O.size()*4);
    cudaMemcpy(d_q, Q.data(), Q.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), K.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), V.size()*4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, M, d);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, M, d);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = (2.0 * (double)M * d * d   // KV
               + 2.0 * M * d * (double)d   // num
               + 2.0 * M * d) / 1e9;       // den
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
