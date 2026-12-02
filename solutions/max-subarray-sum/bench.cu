// GB10 benchmark at the PROBLEM.md perf shape (5-rep best per run, 3 runs;
// measurement only — correctness is the suite's job). Generated 2026-12-02
// to close the M27 evidence gap (no recorded benchmark numbers).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const int* input, int* output, int N, int window_size);
int main() {
    int N = 50000, window_size = 1000;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> id(-100, 100);
    std::vector<int> in(N), out(N);
    for (auto& v : in) v = id(rng);
    int *d_in, *d_o;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_o, out.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_o, N, window_size);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
