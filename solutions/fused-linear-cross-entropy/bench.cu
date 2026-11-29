// GB10 benchmark: N=4096, D=1024, V=32768 (platform perf shape; 275 GFLOP).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* X, const float* W, const int* targets, float* loss, int N, int D,
                      int V);
int main() {
    int N = 4096, D = 1024, V = 32768;
    std::vector<float> X((size_t)N * D), W((size_t)V * D);
    std::vector<int> t(N);
    srand(45);
    for (auto& v : X) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : W) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : t) v = rand() % V;
    float *d_X, *d_W, *d_loss; int* d_t;
    cudaMalloc(&d_X, X.size() * 4); cudaMalloc(&d_W, W.size() * 4);
    cudaMalloc(&d_t, N * 4); cudaMalloc(&d_loss, 4);
    cudaMemcpy(d_X, X.data(), X.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, t.data(), N * 4, cudaMemcpyHostToDevice);
    solve(d_X, d_W, d_t, d_loss, N, D, V);
    float l; cudaMemcpy(&l, d_loss, 4, cudaMemcpyDeviceToHost);
    printf("loss = %g\n", l);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_X, d_W, d_t, d_loss, N, D, V);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 2.0 * N * D * (double)V / 1e9;
    printf("BEST: %.3f ms  (%.0f GFLOP -> %.2f TFLOPS; logits never materialized)\n",
           best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
