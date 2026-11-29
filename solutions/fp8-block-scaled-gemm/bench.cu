// GB10 benchmark: M=2048, N=4096, K=4096 (platform perf shape; 34.4 GFLOP fp32).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstdint>
extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K);
int main() {
    int M = 2048, N = 4096, K = 4096;
    std::vector<uint8_t> xq((size_t)M * K), wq((size_t)N * K);
    std::vector<float> xs((size_t)M * (K / 128)), ws((size_t)N * (K / 128));
    std::vector<__half> y((size_t)M * N);
    srand(37);
    // normal-ish payloads: exponents mostly -1..2
    for (auto& b : xq) { int e = 6 + rand() % 4; b = (uint8_t)((e << 3) | (rand() % 8)); if (rand() % 2) b |= 0x80; }
    for (auto& b : wq) { int e = 6 + rand() % 4; b = (uint8_t)((e << 3) | (rand() % 8)); if (rand() % 2) b |= 0x80; }
    for (auto& s : xs) s = 0.01f + (rand() % 400) / 100.0f;
    for (auto& s : ws) s = 0.01f + (rand() % 400) / 100.0f;
    uint8_t *d_xq, *d_wq; float *d_xs, *d_ws; __half* d_y;
    cudaMalloc(&d_xq, xq.size()); cudaMalloc(&d_wq, wq.size());
    cudaMalloc(&d_xs, xs.size() * 4); cudaMalloc(&d_ws, ws.size() * 4);
    cudaMalloc(&d_y, y.size() * 2);
    cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wq, wq.data(), wq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice);
    solve(d_xq, d_xs, d_wq, d_ws, d_y, M, N, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_xq, d_xs, d_wq, d_ws, d_y, M, N, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (34.4 GFLOP -> %.2f TFLOPS; inputs 16.8 MB fp8 + 0.5 MB scales)\n",
           best, 34.4 / best);
    return 0;
}
