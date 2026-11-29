// GB10 benchmark: perf shape M=8192, N=4096, K=2048 (68.7 G int8 MACs).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cstdint>
extern "C" void solve(const int8_t* A, const int8_t* B, int8_t* C,
                      float scale_A, float scale_B, float scale_C,
                      int zero_point_A, int zero_point_B, int zero_point_C,
                      int M, int N, int K);
int main() {
    int M = 8192, N = 4096, K = 2048;
    std::mt19937 rng(32);
    std::uniform_int_distribution<int> qb(-128, 127);
    std::vector<int8_t> A((size_t)M * K), B((size_t)K * N), C((size_t)M * N);
    for (auto& v : A) v = (int8_t)qb(rng);
    for (auto& v : B) v = (int8_t)qb(rng);
    int8_t *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, A.size()); cudaMalloc(&d_B, B.size()); cudaMalloc(&d_C, C.size());
    cudaMemcpy(d_A, A.data(), A.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), B.size(), cudaMemcpyHostToDevice);
    solve(d_A, d_B, d_C, 0.001f, 0.002f, 0.003f, -3, 4, 7, M, N, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_A, d_B, d_C, 0.001f, 0.002f, 0.003f, -3, 4, 7, M, N, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double ops = 2.0 * M * N * (double)K;
    printf("BEST: %.3f ms  (%.1f GFLOP int8 -> %.2f TFLOPS)\n",
           best, ops / 1e9, ops / (best / 1000.0) / 1e12);
    return 0;
}
