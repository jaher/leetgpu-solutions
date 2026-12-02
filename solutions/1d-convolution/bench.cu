// GB10 benchmark at the PROBLEM.md perf shape: input_size=1,500,000,
// kernel_size=2047 (5-rep best per run, 3 runs; measurement only).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size);
int main() {
    int input_size = 1500000, kernel_size = 2047;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(input_size), ker(kernel_size), out(input_size + kernel_size);
    for (auto& v : in) v = nd(rng);
    for (auto& v : ker) v = nd(rng);
    float *d_in, *d_ker, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_ker, ker.size() * 4);
    cudaMalloc(&d_out, out.size() * 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ker, ker.data(), ker.size() * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_ker, d_out, input_size, kernel_size);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_ker, d_out, input_size, kernel_size);
            cudaError_t e = cudaGetLastError();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
