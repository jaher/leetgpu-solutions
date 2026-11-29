// GB10 benchmark: N=2048, V=128256, T=2 (platform perf shape; 2.1 GB read).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* teacher_logits, const float* student_logits, float* kl, int N,
                      int V, float temperature);
int main() {
    int N = 2048, V = 128256;
    std::vector<float> t((size_t)N * V), s((size_t)N * V), kl(N);
    srand(19);
    for (auto& v : t) v = (rand() % 60001 - 30000) / 1000.0f;
    for (auto& v : s) v = (rand() % 60001 - 30000) / 1000.0f;
    float *d_t, *d_s, *d_kl;
    cudaMalloc(&d_t, t.size() * 4); cudaMalloc(&d_s, s.size() * 4); cudaMalloc(&d_kl, N * 4);
    cudaMemcpy(d_t, t.data(), t.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    solve(d_t, d_s, d_kl, N, V, 2.0f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_t, d_s, d_kl, N, V, 2.0f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (2.1 GB read -> %.0f GB/s)\n", best, 2100.0 / best);
    return 0;
}
