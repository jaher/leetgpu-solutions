// GB10 benchmark: matrix transpose at the perf shape (7000x6000) and 8192^2.
// 5-rep best per run, 3 runs; measurement only (correctness is the suite's
// job). Reports ms + effective GB/s (2 * rows * cols * 4 bytes moved).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int rows, int cols);
static double bench(int rows, int cols) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in((size_t)rows * cols), out((size_t)rows * cols);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, out.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, rows, cols);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_out, rows, cols);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return -1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 2.0 * rows * cols * 4 / 1e9;
    printf("  %dx%d: %.4f ms  (%.1f GB/s)\n", rows, cols, best, gb / (best / 1e3));
    cudaFree(d_in); cudaFree(d_out);
    return best;
}
int main() {
    printf("matrix-transpose bench:\n");
    bench(7000, 6000);
    bench(8192, 8192);
    return 0;
}
