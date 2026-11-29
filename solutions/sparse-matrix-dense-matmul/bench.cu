// GB10 benchmark: M=4096, N=2048, K=512, ~67% sparse (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K, int nnz);
int main() {
    int M = 4096, N = 2048, K = 512;
    std::vector<float> A((size_t)M * N, 0.0f), B((size_t)N * K), C((size_t)M * K);
    srand(39);
    for (auto& v : A) if (rand() % 100 < 33) v = (rand() % 20001 - 10000) / 1000.0f;
    for (auto& v : B) v = (rand() % 20001 - 10000) / 1000.0f;
    int nnz = 0;
    for (auto v : A) if (v != 0) nnz++;
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, A.size() * 4); cudaMalloc(&d_B, B.size() * 4); cudaMalloc(&d_C, C.size() * 4);
    cudaMemcpy(d_A, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    solve(d_A, d_B, d_C, M, N, K, nnz);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_A, d_B, d_C, M, N, K, nnz);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    printf("BEST: %.3f ms  (nnz=%d = %.0f%%; nnz*K = %.2f GFLOP -> %.2f TFLOPS effective)\n",
           best, nnz, 100.0 * nnz / ((double)M * N), 2.0 * nnz * K / 1e9,
           2.0 * nnz * K / (best / 1000.0) / 1e12);
    return 0;
}
