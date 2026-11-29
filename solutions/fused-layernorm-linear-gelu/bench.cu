// GB10 benchmark: M=K=N=4096 (platform perf shape; 200 MB traffic, 137 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* gamma, const float* beta, const float* W,
                      const float* bias, float* y, int M, int K, int N, float eps);
int main() {
    int M = 4096, K = 4096, N = 4096;
    std::vector<float> x((size_t)M * K), gamma(K), beta(K), W((size_t)K * N), bias(N), y((size_t)M * N);
    srand(5);
    for (auto& v : x) v = -1000.0f + (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : gamma) v = 1.0f + (rand() % 201 - 100) / 1000.0f;
    for (auto& v : beta) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : W) v = (rand() % 2001 - 1000) / 2000.0f;
    for (auto& v : bias) v = (rand() % 2001 - 1000) / 1000.0f;
    float *d_x, *d_g, *d_b, *d_W, *d_bias, *d_y;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_g, K * 4); cudaMalloc(&d_b, K * 4);
    cudaMalloc(&d_W, W.size() * 4); cudaMalloc(&d_bias, N * 4); cudaMalloc(&d_y, y.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, beta.data(), K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), N * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_g, d_b, d_W, d_bias, d_y, M, K, N, 1e-5f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_g, d_b, d_W, d_bias, d_y, M, K, N, 1e-5f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 2.0 * M * K * N;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; 200 MB traffic)\n",
           best, flops / 1e9, flops / (best / 1000.0) / 1e12);
    return 0;
}
