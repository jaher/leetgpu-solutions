// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
extern "C" void solve(const float* A, const float* B, float* C, int M, int N);
int main() {
    int M = 25000000, N = 25000000;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> A(M), B(N), C((size_t)M + N);
    for (auto& v : A) v = ud(rng);
    for (auto& v : B) v = ud(rng);
    std::sort(A.begin(), A.end()); std::sort(B.begin(), B.end());
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, A.size() * 4); cudaMalloc(&d_b, B.size() * 4);
    cudaMalloc(&d_c, C.size() * 4);
    cudaMemcpy(d_a, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_a, d_b, d_c, M, N);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
