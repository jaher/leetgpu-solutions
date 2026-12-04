// GB10 benchmark: histogram at the perf shape (N = 50M, 256 bins) and
// N = 10M. 5-rep best per run, 3 runs; reports ms + Gitems/s.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const int* input, int* histogram, int N, int num_bins);
static void bench(int N, int bins, const int* d_in, int* d_hist) {
    cudaMemset(d_hist, 0, bins * 4);
    solve(d_in, d_hist, N, bins);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_hist, 0, bins * 4);
            cudaEventRecord(t0);
            solve(d_in, d_hist, N, bins);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("  N=%d bins=%d: %.4f ms  (%.2f Gitems/s)\n", N, bins, best, N / best / 1e6);
}
int main() {
    printf("histogramming bench:\n");
    std::mt19937 rng(13);
    std::uniform_int_distribution<int> ud(0, 255);
    int maxN = 50000000;
    std::vector<int> in(maxN);
    for (auto& v : in) v = ud(rng);
    int *d_in, *d_hist;
    cudaMalloc(&d_in, maxN * 4); cudaMalloc(&d_hist, 256 * 4);
    cudaMemcpy(d_in, in.data(), maxN * 4, cudaMemcpyHostToDevice);
    bench(50000000, 256, d_in, d_hist);
    bench(10000000, 256, d_in, d_hist);
    bench(50000000, 64, d_in, d_hist);
    cudaFree(d_in); cudaFree(d_hist);
    return 0;
}
