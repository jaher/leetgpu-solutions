// GB10 benchmark: H=W=8192 (platform perf shape, 256 MB fp32).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* input, float* output, int H, int W);
int main() {
    int H = 8192, W = 8192;
    std::vector<float> in((size_t)H * W);
    srand(3);
    for (auto& x : in) x = (float)(rand() % 20001 - 10000) / 100.0f;
    float* d_in; cudaMalloc(&d_in, (size_t)H * W * 4);
    float* d_out; cudaMalloc(&d_out, (size_t)H * W * 4);
    cudaMemcpy(d_in, in.data(), (size_t)H * W * 4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, H, W);   // warmup
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, H, W);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
        printf("run %d: %.3f ms\n", r, ms);
    }
    double gb = (double)H * W * 4 * 4 / 1e9;   // row pass r+w + col pass r+w
    printf("BEST: %.3f ms  (%.2f GB traffic -> %.0f GB/s)\n", best, gb, gb / (best / 1000.0));
    return 0;
}
