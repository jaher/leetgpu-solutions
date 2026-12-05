// GB10 benchmark: top-p sampling at the perf shape (vocab_size = 50,000).
// 5-rep best per run, 3 runs; reports ms.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* logits, const float* p, const int* seed,
                      int* sampled_token, int vocab_size);
int main() {
    int V = 50000;
    std::mt19937 rng(60);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> L(V);
    for (auto& v : L) v = nd(rng);
    float p = 0.9f;
    int seed = 42;
    float *d_l, *d_p; int *d_s, *d_seed;
    cudaMalloc(&d_l, V * 4); cudaMalloc(&d_p, 4);
    cudaMalloc(&d_s, 4); cudaMalloc(&d_seed, 4);
    cudaMemcpy(d_l, L.data(), V * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, &p, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_seed, &seed, 4, cudaMemcpyHostToDevice);
    solve(d_l, d_p, d_seed, d_s, V);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_l, d_p, d_seed, d_s, V);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    printf("BEST: %.4f ms\n", best);
    return 0;
}
