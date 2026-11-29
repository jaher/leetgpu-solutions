// GB10 benchmark: N=16384, C=4096 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* gamma, const float* mean, const float* rstd,
                      const float* dy, float* dx, float* dgamma, float* dbeta, int N, int C);
int main() {
    int N = 16384, C = 4096;
    std::vector<float> x((size_t)N * C), dy((size_t)N * C), gamma(C), mean(N), rstd(N);
    srand(15);
    for (auto& v : x) v = (rand() % 500001 - 250000) / 1000.0f;
    for (auto& v : dy) v = (rand() % 20001 - 10000) / 1000.0f;
    for (auto& v : gamma) v = (rand() % 40001 - 20000) / 10000.0f;
    for (int i = 0; i < N; i++) { mean[i] = (rand() % 5001 - 2500) / 1000.0f; rstd[i] = 0.05f + 0.05f * ((i % 7) + 1); }
    float *d_x, *d_g, *d_mu, *d_r, *d_dy, *d_dx, *d_dg, *d_db;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_g, C * 4); cudaMalloc(&d_mu, N * 4);
    cudaMalloc(&d_r, N * 4); cudaMalloc(&d_dy, dy.size() * 4); cudaMalloc(&d_dx, x.size() * 4);
    cudaMalloc(&d_dg, C * 4); cudaMalloc(&d_db, C * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), C * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mu, mean.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_r, rstd.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dy, dy.data(), dy.size() * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_g, d_mu, d_r, d_dy, d_dx, d_dg, d_db, N, C);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_g, d_mu, d_r, d_dy, d_dx, d_dg, d_db, N, C);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (~816 MB traffic -> %.0f GB/s)\n", best, 816.0 / best);
    return 0;
}
