// GB10 benchmark: LR perf shape (F=8, n=16) and stress (F=128, n=4096).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* y, float* beta, int n_samples, int n_features);
static double bench(int n, int F, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> X((size_t)n*F), y(n), b(F);
    for (auto& v : X) v = nd(rng);
    for (auto& v : y) v = (rng() % 2) ? 1.0f : 0.0f;
    float *d_x, *d_y, *d_b;
    cudaMalloc(&d_x, (size_t)n*F*4); cudaMalloc(&d_y, n*4); cudaMalloc(&d_b, F*4);
    cudaMemcpy(d_x, X.data(), (size_t)n*F*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y.data(), n*4, cudaMemcpyHostToDevice);
    solve(d_x, d_y, d_b, n, F);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_y, d_b, n, F);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_b);
    return best;
}
int main() {
    std::mt19937 rng(34);
    printf("perf-shape n=16 F=8:    BEST %.4f ms\n", bench(16, 8, rng));
    printf("stress     n=4096 F=128: BEST %.3f ms\n", bench(4096, 128, rng));
    return 0;
}
