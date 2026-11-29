// GB10 benchmark: MHCA at perf shape M=1024, N=2048, H=16, D=128 (17.2 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V,
                      float* output, int M, int N, int H, int D);
int main() {
    int M = 1024, N = 2048, H = 16, D = 128;
    std::mt19937 rng(26);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Q((size_t)M*H*D), K((size_t)N*H*D), V((size_t)N*H*D), O((size_t)M*H*D);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, Q.size()*4); cudaMalloc(&d_k, K.size()*4);
    cudaMalloc(&d_v, V.size()*4); cudaMalloc(&d_o, O.size()*4);
    cudaMemcpy(d_q, Q.data(), Q.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), K.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), V.size()*4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, M, N, H, D);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, M, N, H, D);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 4.0 * (double)H * M * N * D / 1e9;   // scores + PV
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
