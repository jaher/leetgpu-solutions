// GB10 benchmark: M=N=1024, momentum=0.9 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* G, const float* Buf, float* output, int M, int N,
                      float momentum);
int main() {
    int M = 1024, N = 1024;
    std::vector<float> G((size_t)M * N), Buf((size_t)M * N), out((size_t)M * N);
    srand(21);
    for (auto& v : G) v = (rand() % 20001 - 10000) / 10000.0f;
    for (auto& v : Buf) v = (rand() % 20001 - 10000) / 10000.0f;
    float *d_G, *d_B, *d_out;
    cudaMalloc(&d_G, G.size() * 4); cudaMalloc(&d_B, Buf.size() * 4); cudaMalloc(&d_out, out.size() * 4);
    cudaMemcpy(d_G, G.data(), G.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, Buf.data(), Buf.size() * 4, cudaMemcpyHostToDevice);
    solve(d_G, d_B, d_out, M, N, 0.9f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_G, d_B, d_out, M, N, 0.9f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 5.0 * (2.0 * (double)M * M * N + 2.0 * (double)M * M * M);
    printf("BEST: %.3f ms  (%.1f GFLOP in NS GEMMs -> %.2f TFLOPS)\n",
           best, flops / 1e9, flops / (best / 1000.0) / 1e12);
    return 0;
}
