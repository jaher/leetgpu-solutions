// GB10 benchmark: FFT at perf shape N=262144 (2^18).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* signal, float* spectrum, int n);
int main() {
    int n = 262144;
    std::mt19937 rng(39);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> s((size_t)n * 2);
    for (auto& v : s) v = nd(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, (size_t)n * 8); cudaMalloc(&d_out, (size_t)n * 8);
    cudaMemcpy(d_in, s.data(), (size_t)n * 8, cudaMemcpyHostToDevice);
    solve(d_in, d_out, n);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, n);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 5.0 * n * log2((double)n);   // 5 flops per butterfly, N/2*log2N butterflies
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f GFLOPS)\n", best, flops / 1e9, flops / (best / 1000.0) / 1e9);
    return 0;
}
