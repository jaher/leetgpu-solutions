// GB10 benchmark: sort at perf shape N=1,000,000 fp32.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(float* data, int n);
int main() {
    int n = 1000000;
    std::mt19937 rng(15);
    std::uniform_real_distribution<float> ud(-1e6f, 1e6f);
    std::vector<float> v(n);
    for (auto& x : v) x = ud(rng);
    float* d;
    cudaMalloc(&d, (size_t)n * 4);
    cudaMemcpy(d, v.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    solve(d, n);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaMemcpy(d, v.data(), (size_t)n * 4, cudaMemcpyHostToDevice);  // reset
        cudaEventRecord(t0);
        solve(d, n);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (%.1f Mkeys/s)\n", best, n / (best / 1000.0) / 1e6);
    return 0;
}
