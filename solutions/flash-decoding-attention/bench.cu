// GB10 benchmark: T=1, S=65536, H=32, D=128 (platform perf shape — the
// flash-decoding regime: 67 MB of KV streamed once, 0.54 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int T, int S,
                      int H, int D);

int main() {
    int T = 1, S = 65536, H = 32, D = 128;
    std::mt19937 rng(141);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    size_t qn = (size_t)T * H * D, kn = (size_t)S * H * D;
    std::vector<float> Q(qn), K(kn), V(kn), O(qn);
    for (auto& x : Q) x = ud(rng);
    for (auto& x : K) x = ud(rng);
    for (auto& x : V) x = ud(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, qn * 4); cudaMalloc(&d_k, kn * 4);
    cudaMalloc(&d_v, kn * 4); cudaMalloc(&d_o, O.size() * 4);
    cudaMemcpy(d_q, Q.data(), qn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), kn * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), kn * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, T, S, H, D);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_q, d_k, d_v, d_o, T, S, H, D);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gflop = 2.0 * T * H * S * (double)D / 1e9;
    double gbytes = (double)(2 * kn + qn + O.size()) * 4 / 1e9;
    printf("BEST: %.3f ms  (%.2f GFLOP -> %.2f TFLOPS; %.2f GB -> %.0f GB/s)\n",
           best, gflop, gflop / best, gbytes, gbytes / best * 1000.0);
    return 0;
}
