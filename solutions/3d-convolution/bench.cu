// GB10 benchmark: 256x128x128 input, 5x5x5 kernel (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_depth, int input_rows, int input_cols,
                      int kernel_depth, int kernel_rows, int kernel_cols);
int main() {
    int id = 256, ir = 128, ic = 128, kd = 5, kr = 5, kc = 5;
    size_t ni = (size_t)id*ir*ic, nk = (size_t)kd*kr*kc;
    int od = id-kd+1, orw = ir-kr+1, oc = ic-kc+1;
    size_t no = (size_t)od*orw*oc;
    std::vector<float> in(ni), k(nk);
    srand(4);
    for (auto& x : in) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    for (auto& x : k) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in, ni*4); cudaMalloc(&d_k, nk*4); cudaMalloc(&d_out, no*4);
    cudaMemcpy(d_in, in.data(), ni*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), nk*4, cudaMemcpyHostToDevice);
    solve(d_in, d_k, d_out, id, ir, ic, kd, kr, kc);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_k, d_out, id, ir, ic, kd, kr, kc);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    double flops = 2.0 * no * kd * kr * kc;
    printf("BEST: %.3f ms (%.1f GFLOP, %.1f GFLOPS)\n", best, flops/1e9, flops/(best*1e6));
    return 0;
}
