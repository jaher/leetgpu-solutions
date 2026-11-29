// GB10 benchmark: G=64, M_total=32768, K=1024, N=512 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N);
int main() {
    int G = 64, M = 32768, K = 1024, N = 512;
    std::vector<float> X((size_t)M * K), dY((size_t)M * N), dW((size_t)G * K * N);
    std::vector<int> go(G + 1);
    srand(25);
    for (auto& v : X) v = (rand() % 4001 - 2000) / 1000.0f;
    for (auto& v : dY) v = (rand() % 4001 - 2000) / 1000.0f;
    go[0] = 0;
    for (int g = 1; g <= G; g++) go[g] = go[g - 1] + M / G;
    float *d_X, *d_dY, *d_dW; int* d_go;
    cudaMalloc(&d_X, X.size() * 4); cudaMalloc(&d_dY, dY.size() * 4);
    cudaMalloc(&d_dW, dW.size() * 4); cudaMalloc(&d_go, go.size() * 4);
    cudaMemcpy(d_X, X.data(), X.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dY, dY.data(), dY.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_go, go.data(), go.size() * 4, cudaMemcpyHostToDevice);
    solve(d_X, d_dY, d_go, d_dW, G, M, K, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_X, d_dY, d_go, d_dW, G, M, K, N);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double flops = 2.0 * G * (M / G) * (double)K * N;
    printf("BEST: %.3f ms  (%.1f GFLOP -> %.2f TFLOPS; dW 128 MB written)\n",
           best, flops / 1e9, flops / (best / 1000.0) / 1e12);
    return 0;
}
