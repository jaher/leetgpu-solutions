// GB10 benchmark: 1d cross-correlation at the perf shape (in=1,500,000,
// k=2047) and 8192x511. 5-rep best per run, 3 runs; reports ms + GFLOPS.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size);
static void bench(int isz, int ksz, const float* d_in, const float* d_k, float* d_out) {
    int osz = isz - ksz + 1;
    solve(d_in, d_k, d_out, isz, ksz);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_k, d_out, isz, ksz);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gf = 2.0 * osz * ksz / 1e9;
    printf("  in=%d k=%d: %.4f ms  (%.1f GFLOPS)\n", isz, ksz, best, gf / (best / 1e3));
}
int main() {
    printf("1d-convolution bench:\n");
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    int maxIn = 1500000, maxK = 2047;
    std::vector<float> in(maxIn), k(maxK);
    for (auto& v : in) v = ud(rng);
    for (auto& v : k) v = ud(rng);
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, maxIn * 4); cudaMalloc(&d_k, maxK * 4);
    cudaMalloc(&d_out, maxIn * 4);
    cudaMemcpy(d_in, in.data(), maxIn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), maxK * 4, cudaMemcpyHostToDevice);
    bench(1500000, 2047, d_in, d_k, d_out);
    bench(8192, 511, d_in, d_k, d_out);
    cudaFree(d_in); cudaFree(d_k); cudaFree(d_out);
    return 0;
}
