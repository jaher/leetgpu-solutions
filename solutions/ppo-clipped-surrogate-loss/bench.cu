// GB10 benchmark: PPO loss at perf shape B=256, S=16384 (4.19M elements).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* advantages, const float* log_pi,
                      const float* log_pi_old, float* output, float clip_eps,
                      int B, int S);
int main() {
    int B = 256, S = 16384;
    long long n = (long long)B * S;
    std::mt19937 rng(107);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> adv(n), lpi(n), lpio(n), out(1);
    for (auto& v : adv) v = nd(rng);
    for (auto& v : lpi) v = 0.05f * nd(rng);
    for (auto& v : lpio) v = 0.05f * nd(rng);
    float *d_a, *d_p, *d_po, *d_o;
    cudaMalloc(&d_a, n*4); cudaMalloc(&d_p, n*4); cudaMalloc(&d_po, n*4); cudaMalloc(&d_o, 4);
    cudaMemcpy(d_a, adv.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, lpi.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_po, lpio.data(), n*4, cudaMemcpyHostToDevice);
    solve(d_a, d_p, d_po, d_o, 0.2f, B, S);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_a, d_p, d_po, d_o, 0.2f, B, S);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.4f ms\n", r, ms);
    }
    double gb = 3.0 * n * 4.0 / 1e9;
    printf("BEST: %.4f ms  (%.2f GB read -> %.0f GB/s)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
