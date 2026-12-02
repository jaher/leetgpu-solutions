// GB10 benchmark at the PROBLEM.md perf shape: M=N=K=4096, group_size=128
// (5-rep best per run, 3 runs; measurement only — correctness is the suite's
// job). Generated 2026-12-02 to close the M27 evidence gap.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const half* x, const unsigned char* w_q, const half* scales,
                      half* y, int M, int N, int K, int group_size);
int main() {
    int M = 4096, N = 4096, K = 4096, group_size = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-8.f, 8.f);
    std::vector<half> x((size_t)M * K), sc((size_t)N * (K / group_size)), y((size_t)M * N);
    std::vector<unsigned char> wq((size_t)N * (K / 2));
    for (auto& v : x) v = __float2half(nd(rng));
    for (auto& v : sc) v = __float2half(ud(rng));
    for (auto& v : wq) v = (unsigned char)(rng() & 0xFF);
    half *d_x, *d_sc, *d_y; unsigned char* d_wq;
    cudaMalloc(&d_x, x.size() * 2); cudaMalloc(&d_sc, sc.size() * 2);
    cudaMalloc(&d_y, y.size() * 2); cudaMalloc(&d_wq, wq.size());
    cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wq, wq.data(), wq.size(), cudaMemcpyHostToDevice);
    solve(d_x, d_wq, d_sc, d_y, M, N, K, group_size);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_wq, d_sc, d_y, M, N, K, group_size);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
