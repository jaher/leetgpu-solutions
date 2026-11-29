// GB10 benchmark: N=16384, C=4096 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* x, const float* weight, const float* dy, float* dx,
                      float* dweight, int N, int C, float eps);
int main() {
    int N = 16384, C = 4096;
    std::vector<float> x((size_t)N * C), dy((size_t)N * C), w(C), dx((size_t)N * C), dw(C);
    srand(12);
    for (auto& v : x) v = (rand() % 500001 - 250000) / 1000.0f;
    for (auto& v : dy) v = (rand() % 20001 - 10000) / 1000.0f;
    for (auto& v : w) v = (rand() % 40001 - 20000) / 10000.0f;
    float *d_x, *d_w, *d_dy, *d_dx, *d_dw;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_w, C * 4); cudaMalloc(&d_dy, dy.size() * 4);
    cudaMalloc(&d_dx, dx.size() * 4); cudaMalloc(&d_dw, C * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), C * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dy, dy.data(), dy.size() * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_w, d_dy, d_dx, d_dw, N, C, 1e-5f);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_w, d_dy, d_dx, d_dw, N, C, 1e-5f);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (~800 MB traffic (x+dy once, dx out, partials) -> %.0f GB/s)\n",
           best, 672.0 / best);
    return 0;
}
