// GB10 benchmark: 3072x3072 input, 15x15 kernel (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>

extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_rows, int input_cols, int kernel_rows,
                      int kernel_cols);

int main() {
    int ir = 3072, ic = 3072, kr = 15, kc = 15;
    size_t ni = (size_t)ir * ic, nk = (size_t)kr * kc;
    int orows = ir - kr + 1, ocols = ic - kc + 1;
    size_t no = (size_t)orows * ocols;
    std::vector<float> in(ni), k(nk);
    srand(4);
    for (auto& x : in) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    for (auto& x : k) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    float* d_in; cudaMalloc(&d_in, ni * 4);
    float* d_k; cudaMalloc(&d_k, nk * 4);
    float* d_out; cudaMalloc(&d_out, no * 4);
    cudaMemcpy(d_in, in.data(), ni * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), nk * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_k, d_out, ir, ic, kr, kc);  // warmup
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_k, d_out, ir, ic, kr, kc);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    // 2 * orows*ocols * kr*kc FLOPs
    double flops = 2.0 * (double)orows * ocols * kr * kc;
    printf("BEST: %.3f ms  (%.1f GFLOP, %.1f GFLOPS)\n", best,
           flops / 1e9, flops / (best * 1e6));
    return 0;
}
