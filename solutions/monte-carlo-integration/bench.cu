// GB10 benchmark: monte-carlo integration at the perf shape
// (n_samples = 10,000,000, a=0, b=1). 5-rep best per run, 3 runs;
// reports ms + GB/s (single 4-byte stream read).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* y_samples, float* result, float a, float b, int n_samples);
int main() {
    int N = 10000000;
    std::mt19937 rng(35);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> Y(N);
    for (auto& v : Y) v = ud(rng);
    float *d_y, *d_r;
    cudaMalloc(&d_y, N * 4); cudaMalloc(&d_r, 4);
    cudaMemcpy(d_y, Y.data(), N * 4, cudaMemcpyHostToDevice);
    solve(d_y, d_r, 0.f, 1.f, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_r, 0, 4);
            cudaEventRecord(t0);
            solve(d_y, d_r, 0.f, 1.f, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 4.0 * N / 1e9;
    printf("BEST: %.4f ms  (%.1f GB/s)\n", best, gb / (best / 1e3));
    return 0;
}
