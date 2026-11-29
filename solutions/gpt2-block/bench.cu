// GB10 benchmark: GPT-2 block at perf shape seq_len=1024 (d=768, 12 heads, ffn=3072).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* x, const float* weights, float* output, int seq_len);
int main() {
    int T = 1024, C = 768;
    std::mt19937 rng(74);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> x((size_t)T * C), w(7087872);
    for (auto& v : x) v = ud(rng);
    for (auto& v : w) v = nd(rng);
    float *d_x, *d_w, *d_o;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_w, w.size() * 4);
    cudaMalloc(&d_o, x.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_w, d_o, T);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_w, d_o, T);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gemm_flops = 2.0 * T * (768.0 * 2304 + 768 * 768 + 768 * 3072 + 3072 * 768);
    double attn_flops = 4.0 * 12 * T * T * 64.0;
    double gf = (gemm_flops + attn_flops) / 1e9;
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
