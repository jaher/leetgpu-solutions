// GB10 benchmark: SwiGLU MLP at perf shape M=512, d=4096, dffn=14336 (181 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* W_gate, const float* W_up,
                      const float* W_down, float* output, int M, int d_model, int d_ffn);
int main() {
    int M = 512, D = 4096, F = 14336;
    std::mt19937 rng(84);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t)M*D), wg((size_t)D*F), wu((size_t)D*F), wd((size_t)F*D), out((size_t)M*D);
    for (auto& v : x) v = nd(rng);
    for (auto& v : wg) v = nd(rng);
    for (auto& v : wu) v = nd(rng);
    for (auto& v : wd) v = nd(rng);
    float *d_x, *d_wg, *d_wu, *d_wd, *d_out;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_wg, wg.size()*4);
    cudaMalloc(&d_wu, wu.size()*4); cudaMalloc(&d_wd, wd.size()*4);
    cudaMalloc(&d_out, out.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wg, wg.data(), wg.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wu, wu.data(), wu.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, wd.data(), wd.size()*4, cudaMemcpyHostToDevice);
    solve(d_x, d_wg, d_wu, d_wd, d_out, M, D, F);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_wg, d_wu, d_wd, d_out, M, D, F);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 2.0 * M * (2.0 * (double)D * F + (double)F * D) / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
