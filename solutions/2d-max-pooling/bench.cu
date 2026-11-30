// GB10 benchmark: N=4 C=64 H=W=256 k=3 s=2 p=1 (platform perf shape).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstdlib>
extern "C" void solve(const float* input, float* output, int N, int C, int H, int W,
                      int k, int stride, int padding);
int main() {
    int N = 4, C = 64, H = 256, W = 256, k = 3, s = 2, p = 1;
    int Ho = (H + 2*p - k)/s + 1, Wo = (W + 2*p - k)/s + 1;
    size_t ni = (size_t)N*C*H*W, no = (size_t)N*C*Ho*Wo;
    std::vector<float> in(ni);
    srand(4);
    for (auto& x : in) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    float *d_in, *d_out;
    cudaMalloc(&d_in, ni*4); cudaMalloc(&d_out, no*4);
    cudaMemcpy(d_in, in.data(), ni*4, cudaMemcpyHostToDevice);
    solve(d_in, d_out, N, C, H, W, k, s, p);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(t0);
        solve(d_in, d_out, N, C, H, W, k, s, p);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        if (ms < best) best = ms;
    }
    printf("BEST: %.4f ms (%.1f MB in, %.2f GB/s effective)\n", best, ni/1e6, ni*4/best/1e6);
    return 0;
}
