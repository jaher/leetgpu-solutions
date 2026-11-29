// GB10 benchmark: S=128, H=64, D=128 (platform perf shape; 2 MB read).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* partial_out, const float* partial_lse, float* output,
                      int num_splits, int num_heads, int head_dim);
int main() {
    int S = 128, H = 64, D = 128;
    std::vector<float> po((size_t)S * H * D), pl((size_t)S * H);
    srand(8);
    for (auto& x : po) x = (rand() % 10000 - 5000) / 1000.0f;
    for (auto& x : pl) x = (rand() % 20000 - 10000) / 1000.0f;
    float *d_po, *d_pl, *d_out;
    cudaMalloc(&d_po, po.size() * 4); cudaMalloc(&d_pl, pl.size() * 4);
    cudaMalloc(&d_out, (size_t)H * D * 4);
    cudaMemcpy(d_po, po.data(), po.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pl, pl.data(), pl.size() * 4, cudaMemcpyHostToDevice);
    solve(d_po, d_pl, d_out, S, H, D);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_po, d_pl, d_out, S, H, D);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.4f ms\n", r, ms);
    }
    printf("BEST: %.4f ms  (2.1 MB read + 32 KB write)\n", best);
    return 0;
}
