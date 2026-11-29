// GB10 benchmark: M=N=K=4096 (platform perf shape; 137 GFLOP int8).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstdint>
extern "C" void solve(const float* x, const float* gamma, const int8_t* W, const float* w_scale,
                      float* output, int M, int N, int K);
int main() {
    int M = 4096, N = 4096, K = 4096;
    std::vector<float> x((size_t)M * K), gamma(K), ws(N), out((size_t)M * N);
    std::vector<int8_t> W((size_t)N * K);
    srand(55);
    for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.0f;
    for (auto& v : gamma) v = 0.5f + (rand() % 100) / 100.0f;
    for (auto& v : ws) v = 1.0f / (127.0f * sqrtf((float)K));
    for (auto& v : W) v = (int8_t)(rand() % 255 - 127);
    float *d_x, *d_g, *d_ws, *d_out; int8_t* d_W;
    cudaMalloc(&d_x, x.size()*4); cudaMalloc(&d_g, K*4); cudaMalloc(&d_ws, N*4);
    cudaMalloc(&d_W, W.size()); cudaMalloc(&d_out, out.size()*4);
    cudaMemcpy(d_x, x.data(), x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gamma.data(), K*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, ws.data(), N*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W.data(), W.size(), cudaMemcpyHostToDevice);
    solve(d_x, d_g, d_W, d_ws, d_out, M, N, K);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_x, d_g, d_W, d_ws, d_out, M, N, K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gf = 2.0 * M * N * (double)K / 1e9;
    printf("BEST: %.3f ms  (%.0f GFLOP int8/dp4a -> %.2f TFLOPS)\n",
           best, gf, gf / (best / 1000.0) / 1000.0);
    return 0;
}
