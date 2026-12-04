// GB10 benchmark: MSE at the perf shape (N = 50,000,000). 5-rep best per
// run, 3 runs; reports ms + GB/s (2 streams read, 8 bytes/elt).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* predictions, const float* targets, float* mse, int N);
int main() {
    int N = 50000000;
    std::mt19937 rng(40);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> P(N), T(N);
    for (auto& v : P) v = nd(rng);
    for (auto& v : T) v = nd(rng);
    float *d_p, *d_t, *d_m;
    cudaMalloc(&d_p, N * 4); cudaMalloc(&d_t, N * 4); cudaMalloc(&d_m, 4);
    cudaMemcpy(d_p, P.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, T.data(), N * 4, cudaMemcpyHostToDevice);
    solve(d_p, d_t, d_m, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_m, 0, 4);
            cudaEventRecord(t0);
            solve(d_p, d_t, d_m, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 8.0 * N / 1e9;
    printf("BEST: %.4f ms  (%.1f GB/s)\n", best, gb / (best / 1e3));
    return 0;
}
