// GB10 benchmark: radix sort at perf shape N=50M (200MB in + 200MB out).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cstdint>
extern "C" void solve(const uint32_t* input, uint32_t* output, int n);
int main() {
    int n = 50000000;
    std::mt19937 rng(36);
    std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = ud(rng);
    uint32_t *d_in, *d_out;
    cudaMalloc(&d_in, (size_t)n*4); cudaMalloc(&d_out, (size_t)n*4);
    cudaMemcpy(d_in, v.data(), (size_t)n*4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, n);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 3; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, n);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gb = 4.0 * n * 4.0 / 1e9 * 4.0;   // 4 passes x (read + write) x 4 bytes
    printf("BEST: %.3f ms  (~%.1f GB moved -> %.0f GB/s effective)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
