// GB10 benchmark: Llama block at perf shape seq_len=2048 (d=512, 8Q/2KV GQA,
// SwiGLU ffn=1408).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
extern "C" void solve(const float* x, const float* weights, const float* cos,
                      const float* sin, float* output, int seq_len);
int main() {
    int T = 2048, C = 512;
    std::mt19937 rng(93);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> x((size_t)T * C), w(2819072), cosT((size_t)T * 32), sinT((size_t)T * 32);
    for (auto& v : x) v = ud(rng);
    for (auto& v : w) v = nd(rng);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < 32; c++) {
            double th = pow(10000.0, -2.0 * c / 64.0) * t;
            cosT[(size_t)t * 32 + c] = (float)cos(th);
            sinT[(size_t)t * 32 + c] = (float)sin(th);
        }
    float *d_x, *d_w, *d_c, *d_s, *d_o;
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_w, w.size() * 4);
    cudaMalloc(&d_c, cosT.size() * 4); cudaMalloc(&d_s, sinT.size() * 4);
    cudaMalloc(&d_o, x.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, cosT.data(), cosT.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, sinT.data(), sinT.size() * 4, cudaMemcpyHostToDevice);
    solve(d_x, d_w, d_c, d_s, d_o, T);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_w, d_c, d_s, d_o, T);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gemm_flops = 2.0 * T * (512.0 * 512 + 2 * 512 * 128 + 512 * 512 +
                                   2 * 512 * 1408 + 1408 * 512);
    double attn_flops = 0.5 * 4.0 * 8 * T * T * 64.0;   // causal: half the score+PV work
    double gf = (gemm_flops + attn_flops) / 1e9;
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS)\n", best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
