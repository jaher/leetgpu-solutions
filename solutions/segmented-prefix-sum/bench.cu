// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* values, const int* flags, float* output, int N);
int main() {
    int N = 50000000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> fd(0, 9);   // ~10% segment starts
    std::vector<float> vals(N), out(N);
    std::vector<int> flags(N);
    for (auto& v : vals) v = nd(rng);
    for (auto& v : flags) v = fd(rng) == 0 ? 1 : 0;
    flags[0] = 1;
    float *d_v, *d_o; int *d_f;
    cudaMalloc(&d_v, vals.size() * 4); cudaMalloc(&d_o, out.size() * 4);
    cudaMalloc(&d_f, flags.size() * 4);
    cudaMemcpy(d_v, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f, flags.data(), flags.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_v, d_f, d_o, N);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
