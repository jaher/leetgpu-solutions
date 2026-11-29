// GB10 benchmark: Floyd-Warshall at perf shape N=2048 (2048 sequential k-steps).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <limits>
extern "C" void solve(const float* dist, float* output, int N);
int main() {
    int N = 2048;
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> ud(0.0f, 8.0f);
    std::vector<float> d((size_t)N * N, std::numeric_limits<float>::infinity());
    for (int i = 0; i < N; i++) {
        d[(size_t)i * N + i] = 0.0f;
        for (int j = 0; j < N; j++)
            if (i != j && rng() % 2 == 0) d[(size_t)i * N + j] = ud(rng);
    }
    float *d_in, *d_out;
    cudaMalloc(&d_in, (size_t)N * N * 4); cudaMalloc(&d_out, (size_t)N * N * 4);
    cudaMemcpy(d_in, d.data(), (size_t)N * N * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 3; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, N);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double ops = (double)N * N * N;   // min-plus relaxations
    printf("BEST: %.3f ms  (%.2f G min-plus ops -> %.2f Gops/s)\n",
           best, ops / 1e9, ops / (best / 1000.0) / 1e9);
    return 0;
}
