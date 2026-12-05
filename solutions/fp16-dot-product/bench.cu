// GB10 benchmark: fp16 dot product at the perf shape (N = 100M, header
// comment; harness max alloc permitting). 5-rep best per run, 3 runs;
// reports ms + GB/s (2 fp16 streams = 4 bytes/elt).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const half* A, const half* B, half* result, int N);
int main() {
    long long Nll = 100000000LL;
    int N = (int)Nll;
    std::mt19937 rng(58);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<half> A(N), B(N);
    for (auto& v : A) v = __float2half(ud(rng));
    for (auto& v : B) v = __float2half(ud(rng));
    half *d_a, *d_b, *d_r;
    cudaMalloc(&d_a, (size_t)N * 2); cudaMalloc(&d_b, (size_t)N * 2);
    cudaMalloc(&d_r, 2);
    cudaMemcpy(d_a, A.data(), (size_t)N * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), (size_t)N * 2, cudaMemcpyHostToDevice);
    solve(d_a, d_b, d_r, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_r, 0, 2);
            cudaEventRecord(t0);
            solve(d_a, d_b, d_r, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 4.0 * N / 1e9;
    printf("BEST: %.4f ms  (%.1f GB/s)\n", best, gb / (best / 1e3));
    return 0;
}
