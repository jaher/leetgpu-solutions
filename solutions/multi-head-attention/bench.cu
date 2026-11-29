// GB10 benchmark: N=1024, d_model=1024, h=16 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N,
                      int d_model, int h);
int main() {
    int N = 1024, dm = 1024, h = 16;
    std::vector<float> Q((size_t)N * dm), K((size_t)N * dm), V((size_t)N * dm), O((size_t)N * dm);
    srand(41);
    for (auto& v : Q) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : K) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : V) v = (rand() % 2001 - 1000) / 1000.0f;
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, Q.size() * 4); cudaMalloc(&d_K, K.size() * 4);
    cudaMalloc(&d_V, V.size() * 4); cudaMalloc(&d_O, O.size() * 4);
    cudaMemcpy(d_Q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, K.data(), K.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, V.data(), V.size() * 4, cudaMemcpyHostToDevice);
    solve(d_Q, d_K, d_V, d_O, N, dm, h);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_Q, d_K, d_V, d_O, N, dm, h);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 2.0 * h * (double)N * N * (dm / h) * 2;
    printf("BEST: %.3f ms  (%.2f GFLOP attention -> %.2f TFLOPS)\n",
           best, flops / 1e9, flops / (best / 1000.0) / 1e12);
    return 0;
}
