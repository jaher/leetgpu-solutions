// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz);
int main() {
    int M = 1000, N = 10000, nnz = 1000000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> A((size_t)M * N, 0.f), x(N), y(M);
    for (int i = 0; i < nnz; i++) A[rng() % ((size_t)M * N)] = nd(rng);
    for (auto& v : x) v = nd(rng);
    float *d_a, *d_x, *d_y;
    cudaMalloc(&d_a, A.size() * 4); cudaMalloc(&d_x, x.size() * 4);
    cudaMalloc(&d_y, y.size() * 4);
    cudaMemcpy(d_a, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_a, d_x, d_y, M, N, nnz);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
