// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* residual, const float* weight,
                      float* out, int N, int C, float eps);
int main() {
    int N = 4096, C = 4096; float eps = 1e-5f;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)N * C), res((size_t)N * C), w(C), out((size_t)N * C);
    for (auto& v : x) v = nd(rng);
    for (auto& v : res) v = nd(rng);
    for (auto& v : w) v = nd(rng);
    float *d_x, *d_r, *d_w, *d_o;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_r, res.size() * 4);
    cudaMalloc(&d_w, w.size() * 4); cudaMalloc(&d_o, out.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_r, res.data(), res.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_r, d_w, d_o, N, C, eps);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
