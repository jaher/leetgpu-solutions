// GB10 benchmark: rgb-to-grayscale at the PROBLEM.md perf shape
// (2048x2048 = 4.19M px) plus 4096x4096. 5-rep best per run, 3 runs;
// reports ms + GB/s (12 B/px read + 4 B/px write = 16 B/px).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int width, int height);
static void bench(int w, int h, const float* d_in, float* d_out) {
    solve(d_in, d_out, w, h);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(t0);
            solve(d_in, d_out, w, h);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  kernel error: %s\n", cudaGetErrorString(e)); return; }
            float ms; if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 16.0 * w * h / 1e9;
    printf("  %dx%d (%.2fM px): %.4f ms  (%.1f GB/s)\n", w, h, w * h / 1e6, best, gb / (best / 1e3));
}
int main() {
    printf("rgb-to-grayscale bench:\n");
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> ud(0.f, 255.f);
    int maxN = 4096 * 4096 * 3;
    std::vector<float> in(maxN);
    for (auto& v : in) v = ud(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, maxN * 4); cudaMalloc(&d_out, maxN / 3 * 4);
    cudaMemcpy(d_in, in.data(), maxN * 4, cudaMemcpyHostToDevice);
    bench(2048, 2048, d_in, d_out);
    bench(4096, 4096, d_in, d_out);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}
