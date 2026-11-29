// GB10 benchmark: M=2048, N=18432, K=3072 (platform perf shape; 232 GFLOP fp32
// accumulate). Inputs 37.7 MB fp4-packed + 7.1 MB scales; output 75.5 MB fp16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstdint>

extern "C" void solve(const uint8_t* x_q, const uint8_t* x_scales, const uint8_t* w_q,
                      const uint8_t* w_scales, float alpha, __half* y, int M, int N, int K);

int main() {
    int M = 2048, N = 18432, K = 3072;
    std::vector<uint8_t> xq((size_t)M * K / 2), wq((size_t)N * K / 2);
    std::vector<uint8_t> xs((size_t)M * (K / 16)), ws((size_t)N * (K / 16));
    std::vector<__half> y((size_t)M * N);
    unsigned seed = 37;
    auto rr = [&]() { seed = seed * 1103515245u + 12345u; return (seed >> 16) & 0x7FFF; };
    for (auto& b : xq) b = (uint8_t)((rr() & 0xF0) | (rr() & 0xF));
    for (auto& b : wq) b = (uint8_t)((rr() & 0xF0) | (rr() & 0xF));
    // encode scales in [0.5, 2) with the biased-field e4m3 encoder
    auto enc = [&](float v) -> uint8_t {
        int e = 0; float t = v;
        while (t >= 2.0f && e < 15) { t *= 0.5f; e++; }
        while (t < 1.0f && e > -9) { t *= 2.0f; e--; }
        int man = (int)((t - 1.0f) * 8.0f + 0.5f);
        if (man > 7) { man = 0; e++; }
        return (uint8_t)(((e + 7) << 3) | man);
    };
    for (auto& b : xs) b = enc(0.5f + 1.5f * (rr() % 1000) / 1000.0f);
    for (auto& b : ws) b = enc(0.5f + 1.5f * (rr() % 1000) / 1000.0f);
    uint8_t *d_xq, *d_xs, *d_wq, *d_ws; __half* d_y;
    cudaMalloc(&d_xq, xq.size()); cudaMalloc(&d_xs, xs.size());
    cudaMalloc(&d_wq, wq.size()); cudaMalloc(&d_ws, ws.size());
    cudaMalloc(&d_y, y.size() * 2);
    cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs, xs.data(), xs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wq, wq.data(), wq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, ws.data(), ws.size(), cudaMemcpyHostToDevice);
    double gflop = 2.0 * M * N * K / 1e9;
    solve(d_xq, d_xs, d_wq, d_ws, 1.0f / 64.0f, d_y, M, N, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_xq, d_xs, d_wq, d_ws, 1.0f / 64.0f, d_y, M, N, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; inputs 37.7 MB fp4 + 7.1 MB scales, output 75.5 MB fp16)\n",
           best, gflop, gflop / best);
    return 0;
}
