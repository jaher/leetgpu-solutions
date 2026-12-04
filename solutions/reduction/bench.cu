// GB10 benchmark: sum reduction at the perf shape (N = 4,194,304) and
// N = 1<<24. 5-rep best per run, 3 runs; reports ms + GB/s (4 bytes/elt read).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
extern "C" void solve(const float* input, float* output, int N);
static void bench(int N, const float* d_in, float* d_out) {
    cudaMemset(d_out, 0, 4);
    solve(d_in, d_out, N);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    float best = 1e9f;
    for (int run = 0; run < 3; run++)
        for (int r = 0; r < 5; r++) {
            cudaMemset(d_out, 0, 4);
            cudaEventRecord(t0);
            solve(d_in, d_out, N);
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("  N=%d kernel error: %s\n", N, cudaGetErrorString(e)); return; }
            float ms = -1;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess && ms >= 0 && ms < best) best = ms;
        }
    double gb = 4.0 * N / 1e9;
    printf("  N=%d: %.4f ms  (%.1f GB/s)\n", N, best, gb / (best / 1e3));
}
int main() {
    printf("reduction bench:\n");
    std::mt19937 rng(4);
    std::normal_distribution<float> nd(0.f, 1.f);
    int maxN = 1 << 24;
    std::vector<float> in(maxN);
    for (auto& v : in) v = nd(rng);
    float *d_in, *d_out;
    cudaMalloc(&d_in, in.size() * 4); cudaMalloc(&d_out, 4);
    cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    bench(4194304, d_in, d_out);
    bench(maxN, d_in, d_out);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}
