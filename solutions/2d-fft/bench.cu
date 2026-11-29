// GB10 benchmark: M=N=2048 (platform perf shape, 32 MB complex).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* signal, float* spectrum, int M, int N);
int main() {
    int M = 2048, N = 2048;
    std::vector<float> in((size_t)M * N * 2);
    srand(4);
    for (auto& x : in) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    float* d_in; cudaMalloc(&d_in, in.size() * 4);
    float* d_out; cudaMalloc(&d_out, in.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, M, N);   // warmup
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, M, N);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (32 MB complex; 4 passes: rows + transpose + rows + transpose)\n", best);
    return 0;
}
