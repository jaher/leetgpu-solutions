// GB10 benchmark at the PROBLEM.md perf shape: N=5000, C=512 (5-rep best,
// 3 runs; measurement only).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, const float* gamma, const float* beta,
                      float* output, int N, int C, float eps);
int main() {
    int N = 5000, C = 512; float eps = 1e-5f;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in((size_t)N * C), gamma(C), beta(C), out((size_t)N * C);
    for (auto& v : in) v = nd(rng);
    for (auto& v : gamma) v = nd(rng);
    for (auto& v : beta) v = nd(rng);
    float *d_in, *d_g, *d_b, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_g, gamma.size() * 4);
    cudaMalloc(&d_b, beta.size() * 4); cudaMalloc(&d_out, out.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_g, d_b, d_out, N, C, eps);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_g, d_b, d_out, N, C, eps);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
