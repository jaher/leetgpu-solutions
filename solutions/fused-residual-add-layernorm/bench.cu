// GB10 benchmark: fused residual+LN at perf shape N=16384, C=4096.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* residual, const float* gamma,
                      const float* beta, float* y, float* residual_out,
                      float* mean, float* rstd, int N, int C, float eps);
int main() {
    int N = 16384, C = 4096;
    std::mt19937 rng(143);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)N*C), res((size_t)N*C), gamma(C), beta(C);
    std::vector<float> y((size_t)N*C), ro((size_t)N*C), m(N), rs(N);
    for (auto& v : x) v = nd(rng);
    for (auto& v : res) v = nd(rng);
    for (auto& v : gamma) v = 0.5f + (rng() % 1000) / 1000.0f;
    for (auto& v : beta) v = 0.1f * nd(rng);
    float *d_x, *d_r, *d_g, *d_b, *d_y, *d_ro, *d_m, *d_rs;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_r, res.size()*4);
    cudaMalloc(&d_g, C*4); cudaMalloc(&d_b, C*4);
    cudaMalloc(&d_y, y.size()*4); cudaMalloc(&d_ro, ro.size()*4);
    cudaMalloc(&d_m, N*4); cudaMalloc(&d_rs, N*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_r, res.data(), res.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), C*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, beta.data(), C*4, cudaMemcpyHostToDevice);
    solve(d_x, d_r, d_g, d_b, d_y, d_ro, d_m, d_rs, N, C, 1e-6f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_r, d_g, d_b, d_y, d_ro, d_m, d_rs, N, C, 1e-6f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double nn = (double)N * C;
    double gb = (2.0*nn + nn + nn + 2.0*C + 2.0*N) * 4.0 / 1e9;  // x+res read, y+ro write, stats
    printf("BEST: %.3f ms  (%.2f GB moved -> %.0f GB/s)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
