// GB10 benchmark: ALiBi attention at the perf shape (M=N=2048, d=1024,
// alpha=0.5 per the harness spec). 5-rep best per run, 3 runs; reports
// ms + GFLOPS (2*M*N*d for QK^T + 2*M*N*d for PV).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int M, int N, int d, float alpha);
int main() {
    int M = 2048, N = 2048, d = 1024;
    float alpha = 0.5f;
    std::mt19937 rng(55);
    std::normal_distribution<float> nd(0.f, 1.f);
    size_t nq = (size_t)M * d, nk = (size_t)N * d;
    std::vector<float> Q(nq), K(nk), V(nk), O(nq);
    for (auto& v : Q) v = nd(rng);
    for (auto& v : K) v = nd(rng);
    for (auto& v : V) v = nd(rng);
    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, nq * 4); cudaMalloc(&d_k, nk * 4);
    cudaMalloc(&d_v, nk * 4); cudaMalloc(&d_o, nq * 4);
    cudaMemcpy(d_q, Q.data(), nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, K.data(), nk * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, V.data(), nk * 4, cudaMemcpyHostToDevice);
    solve(d_q, d_k, d_v, d_o, M, N, d, alpha);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_q, d_k, d_v, d_o, M, N, d, alpha);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("kernel error: %s\n", cudaGetErrorString(e)); return 1; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gf = 4.0 * M * N * d / 1e9;
    printf("BEST: %.4f ms  (%.1f GFLOPS)\n", best, gf / (best / 1e3));
    return 0;
}
