// GB10 benchmark: matmul at the perf shape M=8192, N=6144 (inner), K=4096.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);
int main() {
    int M = 8192, N = 6144, K = 4096;
    std::mt19937 rng(2);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A((size_t)M*N), B((size_t)N*K), C((size_t)M*K);
    for (auto& v : A) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, A.size()*4); cudaMalloc(&d_b, B.size()*4); cudaMalloc(&d_c, C.size()*4);
    cudaMemcpy(d_a, A.data(), A.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size()*4, cudaMemcpyHostToDevice);
    solve(d_a, d_b, d_c, M, N, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_a, d_b, d_c, M, N, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    double flops = 2.0 * M * N * K;
    printf("M=8192 N=6144 K=4096: %.3f ms  %.2f TFLOPS\n", best, flops/best/1e9);
    // fp64 spot-check on a corner (tolerance 1e-4 rel)
    std::vector<float> hc(16 * K);
    cudaMemcpy(hc.data(), d_c, (size_t)16*K*4, cudaMemcpyDeviceToHost);
    double worst = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double acc = 0;
            for (int k = 0; k < N; k++)
                acc += (double)A[(size_t)i*N+k] * B[(size_t)k*K+j];
            double diff = fabs(acc - (double)hc[(size_t)i*K+j]);
            double rel = diff / fabs(acc);
            if (rel > worst) worst = rel;
        }
    printf("corner worst rel: %.3e %s\n", worst, worst < 1e-4 ? "OK" : "FAIL");
    return 0;
}
