// GB10 benchmark: GRPO at perf shape B=64, G=16, S=4096 (4.19M tokens).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* rewards, const float* log_pi,
                      const float* log_pi_old, const float* log_ref,
                      float* output, float clip_eps, float beta,
                      int B, int G, int S);
int main() {
    int B = 64, G = 16, S = 4096;
    long long n = (long long)B * G * S;
    std::mt19937 rng(109);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> ld(0.0f, 0.05f);
    std::vector<float> R((size_t)B*G), lpi(n), lpo(n), lref(n), out(1);
    for (auto& v : R) v = nd(rng);
    for (auto& v : lpi) v = ld(rng);
    for (auto& v : lpo) v = ld(rng);
    for (auto& v : lref) v = ld(rng);
    float *d_R, *d_p, *d_po, *d_ref, *d_o;
    cudaMalloc(&d_R, (size_t)B*G*4); cudaMalloc(&d_p, n*4);
    cudaMalloc(&d_po, n*4); cudaMalloc(&d_ref, n*4); cudaMalloc(&d_o, 4);
    cudaMemcpy(d_R, R.data(), (size_t)B*G*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, lpi.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_po, lpo.data(), n*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ref, lref.data(), n*4, cudaMemcpyHostToDevice);
    solve(d_R, d_p, d_po, d_ref, d_o, 0.2f, 0.01f, B, G, S);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_R, d_p, d_po, d_ref, d_o, 0.2f, 0.01f, B, G, S);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.4f ms\n", r, ms);
    }
    double gb = (1.0 + 3.0 * n) * 4.0 / 1e9;
    printf("BEST: %.4f ms  (%.2f GB read -> %.0f GB/s)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
