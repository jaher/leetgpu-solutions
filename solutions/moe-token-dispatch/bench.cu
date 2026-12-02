// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const int* expert_idx, float* dispatched_x,
                      int* token_counts, int T, int D, int E, int capacity);
int main() {
    int T = 16384, D = 512, E = 8, capacity = T;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ed(0, E - 1);
    std::vector<float> x((size_t)T * D), dx((size_t)E * capacity * D);
    std::vector<int> ei(T), tc(E);
    for (auto& v : x) v = nd(rng);
    for (auto& v : ei) v = ed(rng);
    float *d_x, *d_dx; int *d_ei, *d_tc;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_dx, dx.size() * 4);
    cudaMalloc(&d_ei, ei.size() * 4); cudaMalloc(&d_tc, tc.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ei, ei.data(), ei.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_tc, 0, tc.size() * 4);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_x, d_ei, d_dx, d_tc, T, D, E, capacity);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
