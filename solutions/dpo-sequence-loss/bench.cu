// GB10 benchmark: DPO loss at perf shape B=65536.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* chosen_logps, const float* rejected_logps,
                      const float* chosen_ref_logps, const float* rejected_ref_logps,
                      float* output, float beta, int B);
int main() {
    int B = 65536;
    std::mt19937 rng(108);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> clp(B), rlp(B), clr(B), rlr(B), out(1);
    for (auto& v : clp) v = nd(rng);
    for (auto& v : rlp) v = nd(rng);
    for (auto& v : clr) v = nd(rng);
    for (auto& v : rlr) v = nd(rng);
    float *d_c, *d_r, *d_cr, *d_rr, *d_o;
    cudaMalloc(&d_c, B*4); cudaMalloc(&d_r, B*4); cudaMalloc(&d_cr, B*4);
    cudaMalloc(&d_rr, B*4); cudaMalloc(&d_o, 4);
    cudaMemcpy(d_c, clp.data(), B*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_r, rlp.data(), B*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cr, clr.data(), B*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rr, rlr.data(), B*4, cudaMemcpyHostToDevice);
    solve(d_c, d_r, d_cr, d_rr, d_o, 0.1f, B);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_c, d_r, d_cr, d_rr, d_o, 0.1f, B);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.4f ms\n", r, ms);
    }
    double gb = 4.0 * B * 4.0 / 1e9;
    printf("BEST: %.4f ms  (%.2f GB read -> %.0f GB/s)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
