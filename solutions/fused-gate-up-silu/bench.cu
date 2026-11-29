// GB10 benchmark: fused gate-up at perf shape M=4096, H=4096, I=11008 (738 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* W_gate_up, float* output,
                      int M, int H, int I);
int main() {
    int M = 4096, H = 4096, I = 11008;
    std::mt19937 rng(146);
    std::normal_distribution<float> nds(0.0f, 0.03f);
    std::vector<float> x((size_t)M*H), W((size_t)H*2*I), O((size_t)M*I);
    for (auto& v : x) v = nds(rng);
    for (auto& v : W) v = nds(rng);
    float *d_x, *d_w, *d_o;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_w, W.size()*4); cudaMalloc(&d_o, O.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, W.data(), W.size()*4, cudaMemcpyHostToDevice);
    solve(d_x, d_w, d_o, M, H, I);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_w, d_o, M, H, I);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 4.0 * M * H * (double)I / 1e9;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
